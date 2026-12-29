# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Pure-Python diff data structures, unified-diff/patch parsers, and Markdown formatters.

Zero Git subprocesses and zero ForeRSI runtime imports. Owns:
  - immutable `WorkspaceDiffCollection` and `UnifiedDiffFileInfo` domain snapshots
  - single-pass unified-diff and `workspace.patch` parsing (`+added/-deleted` deltas & `Lstart-Lend` spans)
  - text/binary line counting, `difflib.SequenceMatcher` diff metrics, and `artifacts/` inventory
  - pure Markdown formatting for workspace numstats, `shared/` deltas, inventories, and largest modules
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

MAX_DIFFABLE_TEXT_BYTES = 2 * 1024 * 1024
WORKSPACE_PATCH_FILENAME = "workspace.patch"

_UNIFIED_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_MAX_SPANS_PER_FILE = 8
_MAX_ARTIFACT_INVENTORY_ENTRIES = 24

type WorkspaceDiffSource = Literal[
    "missing",
    "git_ref",
    "tree",
    "archived_patch",
    "plain_inventory",
]

__all__ = [
    "MAX_DIFFABLE_TEXT_BYTES",
    "WORKSPACE_PATCH_FILENAME",
    "UnifiedDiffFileInfo",
    "WorkspaceDiffCollection",
    "WorkspaceDiffSource",
    "classify_file_text_line_count",
    "diff_two_files_line_counts",
    "diff_two_files_line_spans",
    "format_largest_modified_module",
    "format_shared_authored_lines",
    "format_shared_reference_diff_lines",
    "format_workspace_diff_numstat_lines",
    "parse_archived_patch_file_deltas",
    "parse_unified_diff_line_spans",
    "read_file_text_line_count",
    "summarize_artifacts_inventory",
]


@dataclass(frozen=True, slots=True)
class UnifiedDiffFileInfo:
    """Single-pass per-file span and create/delete metadata parsed from unified-0 diff output."""

    spans: tuple[str, ...]
    is_new_file: bool = False
    is_deleted_file: bool = False


@dataclass(frozen=True, slots=True)
class WorkspaceDiffCollection:
    """Structured workspace change snapshot resolved against one physical baseline."""

    source: WorkspaceDiffSource
    diff_label: str
    clean_git_ref: str | None = None
    tracked_or_modified: tuple[tuple[str, int, int], ...] = ()
    deleted_files: tuple[tuple[str, int], ...] = ()
    created_or_untracked: tuple[tuple[str, int, int], ...] = ()
    archived_patch_path: Path | None = None
    patch_readable: bool = True
    is_root_baseline: bool = False

    def flat_deltas(self) -> tuple[tuple[str, int, int], ...]:
        """Flatten tracked/modified, deleted, and created/untracked entries to `(rel, add, del)`."""
        if self.source == "tree":
            return (
                *self.tracked_or_modified,
                *((rel, 0, del_lines) for rel, del_lines in self.deleted_files),
                *self.created_or_untracked,
            )
        if self.source == "git_ref":
            return (*self.tracked_or_modified, *self.created_or_untracked)
        if self.source == "archived_patch":
            return self.tracked_or_modified if self.patch_readable else ()
        return ()

    @property
    def has_changes(self) -> bool:
        """Return True when at least one file was modified, deleted, or created."""
        return bool(self.tracked_or_modified or self.deleted_files or self.created_or_untracked)


# ------------------------------------------------------------------
# Text/binary line counting and SequenceMatcher diff helpers
# ------------------------------------------------------------------


def classify_file_text_line_count(file_path: Path) -> tuple[int, bool]:
    """Return `(line_count, is_binary_or_oversized)` for `file_path`."""
    try:
        st = file_path.stat()
        if st.st_size <= 0:
            return 0, False
        if st.st_size > MAX_DIFFABLE_TEXT_BYTES:
            return 0, True
        raw = file_path.read_bytes()
    except OSError:
        return 0, False
    if b"\x00" in raw[:8192]:
        return 0, True
    return len(raw.decode("utf-8", errors="replace").splitlines()), False


def read_file_text_line_count(file_path: Path) -> int:
    """Count lines in a non-binary regular file up to `MAX_DIFFABLE_TEXT_BYTES`."""
    return classify_file_text_line_count(file_path)[0]


def _read_diffable_file_pair(
    old_file: Path,
    new_file: Path,
    *,
    binary_probe_bytes: int = 8192,
) -> tuple[list[str] | None, list[str] | None, bool, bool]:
    """Load a comparable file pair as `(old_lines, new_lines, is_modified, is_binary_or_large)`."""
    try:
        old_st = old_file.stat()
        new_st = new_file.stat()
        if old_st.st_size > MAX_DIFFABLE_TEXT_BYTES or new_st.st_size > MAX_DIFFABLE_TEXT_BYTES:
            return None, None, old_st.st_size != new_st.st_size, True
        old_bytes = old_file.read_bytes()
        new_bytes = new_file.read_bytes()
    except OSError:
        return None, None, False, True
    if old_bytes == new_bytes:
        return None, None, False, False
    if b"\x00" in old_bytes[:binary_probe_bytes] or b"\x00" in new_bytes[:binary_probe_bytes]:
        return None, None, True, True
    return (
        old_bytes.decode("utf-8", errors="replace").splitlines(),
        new_bytes.decode("utf-8", errors="replace").splitlines(),
        True,
        False,
    )


def diff_two_files_line_counts(old_file: Path, new_file: Path) -> tuple[int, int, bool]:
    """Return `(added_lines, deleted_lines, is_modified)` comparing `old_file` to `new_file`."""
    old_lines, new_lines, is_modified, is_binary = _read_diffable_file_pair(old_file, new_file)
    if not is_modified or is_binary or old_lines is None or new_lines is None:
        return 0, 0, is_modified
    added = deleted = 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
        a=old_lines, b=new_lines, autojunk=False
    ).get_opcodes():
        if tag == "replace":
            deleted += i2 - i1
            added += j2 - j1
        elif tag == "delete":
            deleted += i2 - i1
        elif tag == "insert":
            added += j2 - j1
    return added, deleted, True


def diff_two_files_line_spans(base_file: Path, cand_file: Path) -> tuple[str, ...]:
    """Compute post-edit `Lstart-Lend` spans between two text files up to `MAX_DIFFABLE_TEXT_BYTES`."""
    old_lines, new_lines, is_modified, is_binary = _read_diffable_file_pair(
        base_file, cand_file, binary_probe_bytes=4096
    )
    if not is_modified or is_binary or old_lines is None or new_lines is None:
        return ()
    spans: list[str] = []
    for tag, _, _, j1, j2 in difflib.SequenceMatcher(
        a=old_lines, b=new_lines, autojunk=False
    ).get_opcodes():
        if tag == "equal":
            continue
        start_line, count = j1 + 1, j2 - j1
        spans.append(
            f"L{max(1, start_line)} (deletion)"
            if count <= 0
            else (f"L{start_line}" if count == 1 else f"L{start_line}-L{j2}")
        )
    return _cap_spans(spans)


def _cap_spans(spans: Sequence[str]) -> tuple[str, ...]:
    if len(spans) > _MAX_SPANS_PER_FILE:
        return (*spans[:_MAX_SPANS_PER_FILE], f"+{len(spans) - _MAX_SPANS_PER_FILE} hunks")
    return tuple(spans)


# ------------------------------------------------------------------
# Unified-diff and archived `workspace.patch` single-pass parser
# ------------------------------------------------------------------


def _iter_unified_diff_file_records(
    diff_text: str,
) -> Iterator[tuple[str, int, int, list[str], bool, bool]]:
    """Yield `(rel_path, added, deleted, spans, is_new, is_deleted)` per file in unified diff text."""
    rel_path: str | None = None
    added = deleted = 0
    spans: list[str] = []
    is_new = is_deleted = False

    for raw_line in diff_text.splitlines():
        if raw_line.startswith("diff --git "):
            if rel_path is not None:
                yield rel_path, added, deleted, spans, is_new, is_deleted
            tokens = raw_line.split()
            rel_path = tokens[3].removeprefix("b/") if len(tokens) >= 4 else None
            added = deleted = 0
            spans = []
            is_new = is_deleted = False
        elif raw_line.startswith("new file mode "):
            is_new = True
        elif raw_line.startswith("deleted file mode "):
            is_deleted = True
        elif raw_line.startswith("--- "):
            source = raw_line.removeprefix("--- ").split("\t", 1)[0].strip()
            if source == "/dev/null":
                is_new = True
            elif rel_path is None:
                rel_path = source.removeprefix("a/")
        elif raw_line.startswith("+++ "):
            target = raw_line.removeprefix("+++ ").split("\t", 1)[0].strip()
            if target == "/dev/null":
                is_deleted = True
            else:
                rel_path = target.removeprefix("b/")
        elif rel_path is not None:
            if raw_line.startswith("@@ "):
                if not is_deleted and (match := _UNIFIED_HUNK_HEADER_RE.match(raw_line)):
                    new_start = int(match.group(3))
                    new_count = int(match.group(4)) if match.group(4) is not None else 1
                    spans.append(
                        f"L{max(1, new_start)} (deletion)"
                        if new_count <= 0
                        else (
                            f"L{new_start}"
                            if new_count == 1
                            else f"L{new_start}-L{new_start + new_count - 1}"
                        )
                    )
            elif raw_line.startswith("+") and not raw_line.startswith("+++"):
                added += 1
            elif raw_line.startswith("-") and not raw_line.startswith("---"):
                deleted += 1

    if rel_path is not None:
        yield rel_path, added, deleted, spans, is_new, is_deleted


def parse_archived_patch_file_deltas(
    patch_path: Path,
) -> tuple[tuple[str, int, int], ...] | None:
    """Parse `(relative_path, added_lines, deleted_lines)` tuples from an archived `workspace.patch`."""
    try:
        patch_text = patch_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    return tuple(
        (rel, added, deleted)
        for rel, added, deleted, _, _, _ in _iter_unified_diff_file_records(patch_text)
    )


def parse_unified_diff_line_spans(diff_text: str) -> dict[str, UnifiedDiffFileInfo]:
    """Extract per-file post-edit `Lstart-Lend` spans and create/delete flags from unified-0 diff."""
    spans_by_file: dict[str, list[str]] = {}
    flags_by_file: dict[str, tuple[bool, bool]] = {}
    for rel, _, _, spans, is_new, is_deleted in _iter_unified_diff_file_records(diff_text):
        spans_by_file.setdefault(rel, []).extend(spans)
        prev_new, prev_del = flags_by_file.get(rel, (False, False))
        flags_by_file[rel] = (prev_new or is_new, prev_del or is_deleted)
    return {
        rel: UnifiedDiffFileInfo(
            spans=_cap_spans(spans_by_file[rel]) if spans_by_file[rel] else (),
            is_new_file=flags_by_file[rel][0],
            is_deleted_file=flags_by_file[rel][1],
        )
        for rel in flags_by_file
    }


# ------------------------------------------------------------------
# Pure Markdown formatters and artifacts inventory
# ------------------------------------------------------------------


def _format_summary_tail(entries: Sequence[str], limit: int) -> str:
    shown = list(entries[:limit])
    extra = f" (+{len(entries) - len(shown)} more)" if len(entries) > len(shown) else ""
    return ", ".join(shown) + extra


def _format_core_source_inventory_line(
    workspace_path: Path,
    rel_files: Sequence[str],
    *,
    max_files: int = 10,
) -> str:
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
    return (
        f"  current workspace source inventory ({len(ranked)} file(s), {total_lines} lines): "
        + _format_summary_tail([f"`{rel}` ({cnt}L)" for cnt, rel in ranked], max_files)
    )


def _format_plain_workspace_inventory_lines(
    workspace_path: Path,
    rel_files: Sequence[str],
    *,
    max_files: int,
) -> list[str]:
    total_lines = 0
    shown: list[str] = []
    cap = min(max_files, 8)
    for rel_posix in rel_files:
        line_count = read_file_text_line_count(workspace_path / rel_posix)
        total_lines += line_count
        if len(shown) < cap:
            shown.append(f"`{rel_posix}` ({line_count}L)")
    lines = [
        f"- baseline workspace `{workspace_path}`: {len(rel_files)} non-ignored file(s) "
        f"({total_lines} lines)"
    ]
    if shown:
        extra = f" (+{len(rel_files) - len(shown)} more)" if len(rel_files) > len(shown) else ""
        lines.append("  files: " + ", ".join(shown) + extra)
    return lines


def format_workspace_diff_numstat_lines(
    workspace_path: Path,
    diff: WorkspaceDiffCollection,
    *,
    max_files: int,
    include_unchanged_inventory: bool = True,
    inventory_rel_files: Sequence[str] = (),
) -> list[str]:
    """Render a `WorkspaceDiffCollection` into canonical per-file `+added/-deleted` Markdown lines."""
    if diff.source == "missing":
        return [f"- checkout `{workspace_path}` is not present on disk"]

    if diff.source == "archived_patch":
        assert diff.archived_patch_path is not None
        if not diff.patch_readable:
            return [f"- archived diff (`{diff.archived_patch_path.name}`): (unreadable)"]
        entries = diff.tracked_or_modified
        t_add = sum(a for _, a, _ in entries)
        t_del = sum(d for _, _, d in entries)
        lines = [
            f"- archived changes vs {diff.diff_label} in `{diff.archived_patch_path.name}`: "
            f"{len(entries)} file(s) (+{t_add}/-{t_del} lines)"
        ]
        if entries:
            lines.append(
                "  modified files: "
                + _format_summary_tail([f"`{n}` (+{a}/-{d})" for n, a, d in entries], max_files)
            )
        return lines

    if diff.source == "plain_inventory":
        if not include_unchanged_inventory:
            if diff.is_root_baseline:
                return [f"- baseline workspace `{workspace_path}`: no code changes (+0/-0 lines)"]
            return [
                f"- workspace `{workspace_path}` vs {diff.diff_label}: no code changes (+0/-0 lines)"
            ]
        return _format_plain_workspace_inventory_lines(
            workspace_path, inventory_rel_files, max_files=max_files
        )

    if not diff.has_changes and not include_unchanged_inventory:
        return [
            f"- workspace `{workspace_path}` vs {diff.diff_label}: no code changes (+0/-0 lines)"
        ]

    if diff.source == "git_ref":
        tracked, untracked = diff.tracked_or_modified, diff.created_or_untracked
        mod_count, mod_kind = len(tracked), "tracked file(s)"
        mod_add, mod_del = sum(a for _, a, _ in tracked), sum(r for _, _, r in tracked)
        mod_entries = [f"`{r}` (+{a}/-{d})" for r, a, d in tracked]
        new_add = sum(a for _, a, _ in untracked)
        new_txt = (
            f"{len(untracked)} untracked new file(s) (+{new_add} lines)"
            if untracked
            else "0 untracked new file(s)"
        )
        new_label = "new untracked files"
        new_entries = [f"`{r}` (+{a}L)" for r, a, _ in untracked]
    else:
        modified, deleted_files, created = (
            diff.tracked_or_modified,
            diff.deleted_files,
            diff.created_or_untracked,
        )
        mod_count, mod_kind = len(modified) + len(deleted_files), "modified/deleted file(s)"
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
        new_add = sum(a for _, a, _ in created)
        new_txt = f"{len(created)} new file(s) (+{new_add} lines)" if created else "0 new file(s)"
        new_label = "new files"
        new_entries = [f"`{r}` (+{a}L)" for r, a, _ in created]

    lines = [
        f"- workspace `{workspace_path}` changes vs {diff.diff_label} (use only to locate files, "
        f"then read full modules): {mod_count} {mod_kind} (+{mod_add}/-{mod_del} lines), {new_txt}"
    ]
    if mod_entries:
        lines.append("  modified files: " + _format_summary_tail(mod_entries, max_files))
    if new_entries:
        lines.append(f"  {new_label}: " + _format_summary_tail(new_entries, 8))
    if (
        not diff.has_changes
        and include_unchanged_inventory
        and (
            inv := _format_core_source_inventory_line(
                workspace_path, inventory_rel_files, max_files=min(max_files, 10)
            )
        )
    ):
        lines.append(inv)
    return lines


def format_shared_reference_diff_lines(
    reference_label: str,
    *,
    changed_summaries: Sequence[str],
    changed_total: int,
    unchanged_count: int,
    total_added: int,
    total_deleted: int,
) -> list[str]:
    """Render `<session>/shared/` diff summary lines against a `--reference` baseline."""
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


def format_shared_authored_lines(
    authored_entries: Sequence[tuple[bool, int, str]],
    *,
    total_authored_lines: int,
    max_files: int,
) -> list[str]:
    """Render cold-start `<session>/shared/` authored-file summary lines."""
    if not authored_entries:
        return []
    ordered = sorted(authored_entries, key=lambda item: (item[0], item[2].count("/"), item[2]))
    shown = [
        f"`shared/{rel}` (binary)" if is_bin else f"`shared/{rel}` (+{cnt}L)"
        for is_bin, cnt, rel in ordered[:max_files]
    ]
    extra = f" (+{len(ordered) - max_files} more)" if len(ordered) > max_files else ""
    return [
        f"- `shared/` files written since session start: {len(ordered)} file(s) "
        f"(+{total_authored_lines}/-0 lines): " + ", ".join(shown) + extra
    ]


def format_largest_modified_module(
    ws: Path | None,
    bws: Path | None,
    cum_deltas: Sequence[tuple[str, int, int]],
) -> str:
    """Identify and format the largest modified module across `cum_deltas`."""
    best_k, best_row = (-1, -1), ("", None, None, 0, 0)
    for rel, add, rem in cum_deltas:
        cur_l = read_file_text_line_count(ws / rel) if (ws and (ws / rel).is_file()) else None
        orig_l = (
            read_file_text_line_count(bws / rel)
            if (bws and (bws / rel).is_file())
            else (max(0, cur_l - (add - rem)) if cur_l is not None else None)
        )
        rk = (cur_l if cur_l is not None else max(0, add - rem), add + rem)
        if rk > best_k:
            best_k, best_row = rk, (rel, orig_l, cur_l, add, rem)
    rel_p, orig_l, cur_l, add_n, rem_n = best_row
    sp = f"{orig_l}L -> {cur_l}L, " if orig_l is not None and cur_l is not None else ""
    return f"largest modified module: `{rel_p}` ({sp}net {add_n - rem_n:+d}L, +{add_n}/-{rem_n})"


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
