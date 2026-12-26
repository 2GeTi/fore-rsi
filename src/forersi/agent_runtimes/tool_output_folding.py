# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Oversized command and MCP tool output folding (`> 16 KB` head + diagnostics + tail + disk log).

Spills 100% unfiltered oversized tool outputs to `<session>/runtime/tool_outputs/` while returning
a compact inline summary (`<= 12 KB`) keeping head context, middle high-signal error/metric lines,
tail lines, and the exact on-disk log path so compiler or profiler dumps never flood LLM context.
"""

from __future__ import annotations

import hashlib
import re
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from forersi.utils.paths import write_private_text

_MAX_INLINE_TOOL_OUTPUT_BYTES = 16_384
_MAX_SPILL_FILES = 128
_MAX_SPILL_TOTAL_BYTES = 64 * 1024 * 1024
_HEAD_KEEP_BYTES = 4_600
_DIAG_KEEP_BYTES = 2_200
_TAIL_KEEP_BYTES = 4_600
_SAFE_TOOL_TOKEN_RE = re.compile(r"[^A-Za-z0-9._-]+")
_HIGH_SIGNAL_LINE_RE = re.compile(
    r"(?:\berror\b|\bexception\b|\btraceback\b|\bfatal\b|\bfailed\b|\bpanic\b|\bwarning\b|"
    r"\boom\b|\bassert(?:ion)?\b|\bsummary\b|\bresult\b|\bscore\b|\bmetric\b|\bthroughput\b|\blatency\b)",
    flags=re.IGNORECASE,
)

__all__ = [
    "fold_oversized_mcp_result",
    "fold_oversized_text",
]


def _prune_spill_directory(spill_dir: Path, *, keep_path: Path) -> None:
    """Bound `<session>/runtime/tool_outputs/` to `_MAX_SPILL_FILES` and `_MAX_SPILL_TOTAL_BYTES`."""
    entries: list[tuple[int, int, Path]] = []
    total_bytes = 0
    with suppress(OSError):
        for entry in spill_dir.glob("*.log"):
            with suppress(OSError):
                st = entry.stat()
                entries.append((st.st_mtime_ns, st.st_size, entry))
                total_bytes += st.st_size
    if len(entries) <= _MAX_SPILL_FILES and total_bytes <= _MAX_SPILL_TOTAL_BYTES:
        return
    entries.sort(key=lambda item: (item[0], item[2].name))
    remaining_count = len(entries)
    for _, size, path in entries:
        if remaining_count <= _MAX_SPILL_FILES and total_bytes <= _MAX_SPILL_TOTAL_BYTES:
            break
        if path == keep_path:
            continue
        with suppress(OSError):
            path.unlink(missing_ok=True)
            remaining_count -= 1
            total_bytes = max(0, total_bytes - size)


def fold_oversized_text(
    text: str,
    *,
    log_directory: Path | None,
    tool_name: str = "tool",
    max_inline_bytes: int = _MAX_INLINE_TOOL_OUTPUT_BYTES,
) -> tuple[str, Path | None]:
    """Fold `text` exceeding `max_inline_bytes`, spilling 100% unfiltered output to `log_directory`."""
    if max_inline_bytes <= 0:
        return text, None
    encoded = text.encode("utf-8", errors="replace")
    total_bytes = len(encoded)
    if total_bytes <= max_inline_bytes:
        return text, None

    spill_path: Path | None = None
    if log_directory is not None:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        safe_tool = _SAFE_TOOL_TOKEN_RE.sub("-", tool_name.strip()).strip("-")[:40] or "tool"
        digest = hashlib.sha256(encoded).hexdigest()[:10]
        candidate = log_directory.expanduser().resolve() / f"{stamp}-{safe_tool}-{digest}.log"
        try:
            candidate.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            write_private_text(candidate, text)
            _prune_spill_directory(candidate.parent, keep_path=candidate)
            spill_path = candidate
        except OSError:
            spill_path = None

    lines = text.splitlines()
    total_lines = len(lines)
    scale = min(
        1.0,
        max(
            0.35,
            (max_inline_bytes - 512)
            / float(_HEAD_KEEP_BYTES + _DIAG_KEEP_BYTES + _TAIL_KEEP_BYTES),
        ),
    )
    head_budget = max(512, int(_HEAD_KEEP_BYTES * scale))
    diag_budget = max(256, int(_DIAG_KEEP_BYTES * scale))
    tail_budget = max(512, int(_TAIL_KEEP_BYTES * scale))

    head_lines, head_end_idx = _take_head_lines(lines, head_budget)
    tail_lines, tail_start_idx = _take_tail_lines(lines, tail_budget, min_index=head_end_idx)

    diag_lines: list[str] = []
    if tail_start_idx > head_end_idx:
        diag_used = 0
        for idx in range(head_end_idx, tail_start_idx):
            raw_ln = lines[idx]
            if not _HIGH_SIGNAL_LINE_RE.search(raw_ln):
                continue
            tagged = f"L{idx + 1}: {raw_ln[:260]}"
            cost = len(tagged.encode("utf-8", errors="replace")) + 1
            if diag_used + cost > diag_budget:
                break
            diag_lines.append(tagged)
            diag_used += cost

    omitted_lines = max(0, tail_start_idx - head_end_idx)
    path_note = (
        f"full unfiltered output saved at `{spill_path}`; inspect targeted line ranges via `read_file` or `rg`"
        if spill_path is not None
        else "redirect verbose stdout/stderr to `./tmp/` when full logs are needed"
    )
    sections: list[str] = []
    if head_lines:
        sections.append("\n".join(head_lines))
    sections.append(
        f"... [{omitted_lines} middle line(s) folded from {total_bytes:,} bytes / {total_lines:,} lines; {path_note}] ..."
    )
    if diag_lines:
        sections.append("[High-signal middle diagnostic lines]\n" + "\n".join(diag_lines))
    if tail_lines:
        sections.append("\n".join(tail_lines))

    folded = "\n".join(sections)
    if len(folded.encode("utf-8", errors="replace")) > max_inline_bytes:
        folded = (
            folded.encode("utf-8", errors="replace")[: max(128, max_inline_bytes - 4)]
            .decode("utf-8", errors="ignore")
            .rstrip()
            + "\n..."
        )
    return folded, spill_path


def fold_oversized_mcp_result(
    result: Any,
    *,
    log_directory: Path | None,
    tool_name: str,
    max_inline_bytes: int = _MAX_INLINE_TOOL_OUTPUT_BYTES,
) -> Any:
    """Fold oversized `str` or `dict` string fields without breaking typed MCP return schemas."""
    if isinstance(result, str):
        return fold_oversized_text(
            result,
            log_directory=log_directory,
            tool_name=tool_name,
            max_inline_bytes=max_inline_bytes,
        )[0]
    if not isinstance(result, dict) or not result:
        return result

    str_entries = [
        (key, len(val.encode("utf-8", errors="replace")))
        for key, val in result.items()
        if isinstance(val, str) and len(val) > 1024
    ]
    total_str_bytes = sum(sz for _, sz in str_entries)
    if total_str_bytes <= max_inline_bytes:
        return result

    updated = dict(result)
    per_field_cap = max(4_096, max_inline_bytes // max(1, len(str_entries)))
    for key, sz in str_entries:
        if sz > per_field_cap:
            folded_val, _ = fold_oversized_text(
                updated[key],
                log_directory=log_directory,
                tool_name=f"{tool_name}-{key}",
                max_inline_bytes=per_field_cap,
            )
            updated[key] = folded_val
    return updated


def _take_head_lines(lines: list[str], budget_bytes: int) -> tuple[list[str], int]:
    """Take leading lines up to `budget_bytes`, clipping single giant lines safely."""
    kept: list[str] = []
    used = 0
    for idx, line in enumerate(lines):
        cost = len(line.encode("utf-8", errors="replace")) + (1 if kept else 0)
        if used + cost > budget_bytes:
            if not kept:
                clipped = (
                    line.encode("utf-8", errors="replace")[: max(64, budget_bytes - 4)].decode(
                        "utf-8", errors="ignore"
                    )
                    + "..."
                )
                return [clipped], 1
            return kept, idx
        kept.append(line)
        used += cost
    return kept, len(lines)


def _take_tail_lines(
    lines: list[str],
    budget_bytes: int,
    *,
    min_index: int,
) -> tuple[list[str], int]:
    """Take trailing lines after `min_index` up to `budget_bytes`."""
    kept_rev: list[str] = []
    used = 0
    start_idx = len(lines)
    for idx in range(len(lines) - 1, min_index - 1, -1):
        line = lines[idx]
        cost = len(line.encode("utf-8", errors="replace")) + (1 if kept_rev else 0)
        if used + cost > budget_bytes:
            if not kept_rev and idx >= min_index:
                clipped = "..." + line.encode("utf-8", errors="replace")[
                    -max(64, budget_bytes - 4) :
                ].decode("utf-8", errors="ignore")
                return [clipped], idx
            break
        kept_rev.append(line)
        used += cost
        start_idx = idx
    kept_rev.reverse()
    return kept_rev, start_idx
