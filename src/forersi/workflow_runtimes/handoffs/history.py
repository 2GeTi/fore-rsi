# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Lossless raw-archive shift index for seat handoffs and post-compaction re-anchoring.

Replaces lossy intermediate handoff writers (`shift_*.md` stitchers and `_live_heritage.md`
principle dumps) with a single `<= 8 KB` rolling directory index pointing directly to each
shift's raw original on-disk transcript files:
  - Cross-window rotation (2 compactions + 55% refill): successor reads the latest 3 shifts'
    complete raw original transcripts from start to finish in parallel `<42 KB` (`<= 720` line)
    slices and opens any earlier shift from the index on demand.
  - Same-window `512K` compaction: appends a plain-language tail note pointing to the active
    shift's complete raw original transcript(s), `operator_intent.md`, `exploration_map.md`
    (or `frontier_brief.md`), active worktree/worker dir, and seat working register so the seat
    restores the full causal arc from start to finish without altering the system prefix.
  - Blind `Checker`: strictly returns empty bundles/lines so zero author history leaks.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from forersi.agent_runtimes.usage.saved_transcript import (
    collect_seat_lineage_transcripts,
    list_saved_member_transcript_files,
)
from forersi.agent_runtimes.usage.transcript_heritage import (
    resolve_heritage_transcript_paths,
    resolve_logical_seat_identity,
)
from forersi.config import WorkflowConfig
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.exploration_pool import EXPLORATIONS_DIR_NAME
from forersi.workflow_runtimes.handoffs.briefing import BRIEFINGS_DIR_NAME, utf8_clip
from forersi.workflow_runtimes.handoffs.register import (
    SEAT_SCRATCHPAD_HEADING,
    build_and_persist_working_register,
    working_register_path,
)

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_agent import BaseAgent

LIVE_HERITAGE_DIR_NAME = "heritage"
MAX_LINEAGE_TOC_BYTES = 8_192
DEFAULT_SLICE_MAX_BYTES = 40_000
DEFAULT_SLICE_MAX_LINES = 720
RECENT_FULL_READ_SHIFTS = 3

_SAFE_SEAT_TOKEN_RE = re.compile(r"[^A-Za-z0-9._-]+")

__all__ = [
    "BRIEFINGS_DIR_NAME",
    "DEFAULT_SLICE_MAX_BYTES",
    "DEFAULT_SLICE_MAX_LINES",
    "LIVE_HERITAGE_DIR_NAME",
    "MAX_LINEAGE_TOC_BYTES",
    "SeatHeritageBundle",
    "build_compaction_heritage_lines",
    "build_seat_heritage_handoff_lines",
    "compute_read_file_slices",
    "format_read_file_slice_plan",
    "lineage_heritage_path",
    "live_heritage_path",
    "persist_rotation_seat_heritage",
    "session_briefings_directory",
    "session_live_heritage_directory",
]


@dataclass(frozen=True, slots=True)
class SeatHeritageBundle:
    """Resolved raw transcript paths, rolling `<= 8 KB` index path, and seat register path."""

    shift_file: Path | None = None
    shift_files: tuple[Path, ...] = ()
    lineage_file: Path | None = None
    live_file: Path | None = None
    register_file: Path | None = None
    generation_count: int = 0
    recent_shift_count: int = 0


def session_briefings_directory(session_directory: Path) -> Path:
    """Return `<session>/runtime/briefings` storing pending Turn-1 markers and rotation ledgers."""
    return (
        session_directory.expanduser().resolve()
        / WorkflowConfig.RUNTIME_DIR_NAME
        / BRIEFINGS_DIR_NAME
    )


def session_live_heritage_directory(session_directory: Path) -> Path:
    """Return `<session>/runtime/workflow/heritage` storing the `<= 8 KB` raw-archive index."""
    return (
        session_directory.expanduser().resolve()
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / LIVE_HERITAGE_DIR_NAME
    )


def _qualified_seat_token(workgroup_name: str, agent_name: str) -> str:
    _, qualified_seat, _ = resolve_logical_seat_identity(workgroup_name, agent_name)
    return _SAFE_SEAT_TOKEN_RE.sub("--", qualified_seat.strip().strip("/")).strip("-") or "seat"


def lineage_heritage_path(
    session_directory: Path,
    workgroup_name: str,
    agent_name: str,
) -> Path:
    """Return `<session>/runtime/workflow/heritage/<workgroup>--<seat_base>_index.md`."""
    token = _qualified_seat_token(workgroup_name, agent_name)
    return session_live_heritage_directory(session_directory) / f"{token}_index.md"


def live_heritage_path(
    session_directory: Path,
    workgroup_name: str,
    agent_name: str,
) -> Path:
    """Return the rolling index path (legacy `_live_heritage.md` duplication is retired)."""
    return lineage_heritage_path(session_directory, workgroup_name, agent_name)


def compute_read_file_slices(
    path: Path,
    max_bytes: int = DEFAULT_SLICE_MAX_BYTES,
    max_lines: int = DEFAULT_SLICE_MAX_LINES,
) -> tuple[tuple[int, int], ...]:
    """Compute contiguous 1-indexed `(StartLine, EndLine)` slices (`<= max_bytes`, `<= max_lines`)."""
    try:
        raw_bytes = path.read_bytes()
    except OSError:
        return ()
    if not raw_bytes:
        return ()
    eff_max_bytes = max(1_024, int(max_bytes))
    eff_max_lines = max(1, int(max_lines))
    lines = raw_bytes.decode("utf-8", errors="replace").splitlines(keepends=True)
    if not lines:
        return ()

    slices: list[tuple[int, int]] = []
    slice_start = 1
    slice_bytes = 0
    for lineno, line in enumerate(lines, start=1):
        line_bytes = len(line.encode("utf-8"))
        if lineno > slice_start and (
            (lineno - slice_start + 1) > eff_max_lines or (slice_bytes + line_bytes) > eff_max_bytes
        ):
            slices.append((slice_start, lineno - 1))
            slice_start = lineno
            slice_bytes = line_bytes
        else:
            slice_bytes += line_bytes
    slices.append((slice_start, len(lines)))
    return tuple(slices)


def format_read_file_slice_plan(
    path: Path,
    *,
    max_bytes: int = DEFAULT_SLICE_MAX_BYTES,
    max_lines: int = DEFAULT_SLICE_MAX_LINES,
) -> str:
    """Format concise `read_file(StartLine=..., EndLine=...)` coordinates for `path`."""
    resolved = path.expanduser().resolve()
    slices = compute_read_file_slices(resolved, max_bytes=max_bytes, max_lines=max_lines)
    if not slices:
        return f"`{resolved}`"
    if len(slices) == 1:
        s, e = slices[0]
        return f"`{resolved}` (`StartLine={s}, EndLine={e}`)"
    shown = ", ".join(f"`{s}-{e}`" for s, e in slices[:8])
    extra = f" (+{len(slices) - 8} slices)" if len(slices) > 8 else ""
    return f"`{resolved}` ({len(slices)} `<42KB` slices: {shown}{extra})"


def _collect_seat_raw_shifts(
    agent: BaseAgent,
    *,
    session_dir: Path,
    wg_name: str,
    agent_short: str,
    predecessor_member: str | None = None,
    extra_transcript_files: Sequence[Path] = (),
) -> list[tuple[str, tuple[Path, ...]]]:
    """Collect chronological `(shift_label, raw_transcript_paths)` across all shifts of a seat."""
    seat_base, _, _ = resolve_logical_seat_identity(wg_name, agent_short)
    shifts: list[tuple[str, tuple[Path, ...]]] = []
    seen_labels: dict[str, int] = {}

    def merge_shift(label: str, raw_paths: Sequence[Path]) -> None:
        resolved_paths = tuple(resolve_heritage_transcript_paths(raw_paths))
        if not resolved_paths:
            return
        if label in seen_labels:
            idx = seen_labels[label]
            existing_label, existing_paths = shifts[idx]
            merged = tuple(resolve_heritage_transcript_paths((*existing_paths, *resolved_paths)))
            shifts[idx] = (existing_label, merged)
        else:
            seen_labels[label] = len(shifts)
            shifts.append((label, resolved_paths))

    for gen_label, gen_files in collect_seat_lineage_transcripts(
        session_dir,
        wg_name,
        agent_short,
        predecessor_member=predecessor_member,
    ):
        merge_shift(gen_label, gen_files)

    for retired_member, retired_paths in tuple(agent.workgroup.retired_records.items()):
        ret_wg, sep, ret_short = retired_member.strip().strip("/").partition("/")
        if (
            sep
            and ret_wg == wg_name
            and ret_short
            and resolve_logical_seat_identity(ret_wg, ret_short)[0] == seat_base
        ):
            merge_shift(f"{ret_wg}/{ret_short}", retired_paths)

    if predecessor_member:
        pred_wg, sep, pred_short = predecessor_member.strip().strip("/").partition("/")
        if sep and pred_wg and pred_short:
            pred_files = list_saved_member_transcript_files(session_dir, pred_wg, pred_short)
            if pred_files:
                merge_shift(f"{pred_wg}/{pred_short}", pred_files)

    live_files = tuple(
        resolve_heritage_transcript_paths(
            (*extra_transcript_files, *agent.agent_runtime.conversation_files())
        )
    )
    source_label = agent.get_full_name()
    if live_files:
        covered = {p.resolve() for _, grp in shifts for p in grp}
        uncovered = tuple(p for p in live_files if p.resolve() not in covered)
        if uncovered:
            merge_shift(source_label, uncovered)

    return shifts


def _resolve_session_map_path(session_directory: Path) -> Path | None:
    """Return `<session>/explorations/exploration_map.md` (falling back to `frontier_brief.md`)."""
    explorations_dir = session_directory.expanduser().resolve() / EXPLORATIONS_DIR_NAME
    for filename in ("exploration_map.md", "frontier_brief.md"):
        candidate = explorations_dir / filename
        if candidate.is_file():
            return candidate
    return None


def _collect_agent_active_workspace_paths(agent: BaseAgent) -> tuple[Path, ...]:
    """Return active candidate worktree paths and logical-seat worker dirs owned by `agent`."""
    found: list[Path] = []
    pool = getattr(agent.base_workflow, "exploration_pool", None)
    if pool is not None:
        for node_id in agent.resolved_active_work_node_ids():
            if not node_id:
                continue
            with suppress(OSError, ValueError, FileNotFoundError, sqlite3.Error):
                item = pool.get(node_id)
                if item.code_workspace_path:
                    ws = Path(item.code_workspace_path).expanduser().resolve()
                    if ws.is_dir() and ws not in found:
                        found.append(ws)
    if agent.role_name == "Experimenter":
        worker_dir = agent.seat_eval_worker_directory()
        if worker_dir.is_dir() and worker_dir not in found:
            found.append(worker_dir)
    return tuple(found)


def _render_raw_shift_directory_index(
    *,
    qualified_seat: str,
    current_label: str,
    shifts: Sequence[tuple[str, tuple[Path, ...]]],
) -> str:
    """Render a `<= 8 KB` rolling raw-archive directory indexing all shifts (newest first)."""
    lines: list[str] = [
        f"# Raw Shift Archive Index ({qualified_seat})",
        f"- Active member: `{current_label}` | Logical seat: `{qualified_seat}` | Recorded shifts: `{len(shifts)}`",
        (
            f"- Reading rule: anchor first on live on-disk files (`operator_intent.md`, "
            f"`exploration_map.md`, active `record.md`, workspace code, and seat register), then "
            f"strategically and selectively inspect the latest {RECENT_FULL_READ_SHIFTS} shifts' "
            "compact `transcript.jsonl` across the full arc from early decisions to recent turns "
            "(never skim only the tail, and never dump multi-megabyte raw logs or "
            "`transcript_full.jsonl` verbatim into context; open a specific line in "
            "`transcript_full.jsonl` only when `truncated_fields` hides a needed detail)."
        ),
        "",
        "## Shifts (Newest First)",
    ]
    total = len(shifts)
    for rev_idx, (shift_num, (label, paths)) in enumerate(
        reversed(list(enumerate(shifts, start=1))), start=1
    ):
        tag = (
            "(latest 3 shifts; inspect strategically across full arc, never tail-only)"
            if rev_idx <= RECENT_FULL_READ_SHIFTS
            else "(earlier shift; open on demand)"
        )
        file_parts: list[str] = []
        for path in paths:
            size_bytes = 0
            line_count = 0
            with suppress(OSError):
                raw = path.read_bytes()
                size_bytes = len(raw)
                line_count = raw.count(b"\n") + (1 if raw and not raw.endswith(b"\n") else 0)
            file_parts.append(f"`{path}` ({line_count}L, {size_bytes:,}B)")
        lines.append(
            f"- Shift `#{shift_num:02d}/{total:02d}` (`{label}`) {tag}: " + ", ".join(file_parts)
        )
    rendered = "\n".join(lines).rstrip() + "\n"
    if len(rendered.encode("utf-8")) > MAX_LINEAGE_TOC_BYTES:
        return utf8_clip(rendered, MAX_LINEAGE_TOC_BYTES - 2).rstrip() + "\n"
    return rendered


def persist_rotation_seat_heritage(
    agent: BaseAgent,
    *,
    predecessor_member: str | None = None,
    target_agent_name: str | None = None,
    extra_transcript_files: Sequence[Path] = (),
) -> SeatHeritageBundle:
    """Write the `<= 8 KB` raw-archive index for a non-blind seat without generating lossy handoffs."""
    if agent.role_name == "Checker":
        return SeatHeritageBundle()

    session_dir = agent.base_workflow.session_directory.expanduser().resolve()
    wg_name = agent.workgroup.workgroup_name
    agent_short = (target_agent_name or "").strip().strip("/") or agent.agent_name
    current_label = f"{wg_name}/{agent_short}"
    _, qualified_seat, _ = resolve_logical_seat_identity(wg_name, agent_short)

    shifts = _collect_seat_raw_shifts(
        agent,
        session_dir=session_dir,
        wg_name=wg_name,
        agent_short=agent_short,
        predecessor_member=predecessor_member,
        extra_transcript_files=extra_transcript_files,
    )

    index_file = lineage_heritage_path(session_dir, wg_name, agent_short)
    written_index: Path | None = index_file if index_file.is_file() else None
    if shifts:
        index_md = _render_raw_shift_directory_index(
            qualified_seat=qualified_seat,
            current_label=current_label,
            shifts=shifts,
        )
        try:
            write_private_text(index_file, index_md)
            written_index = index_file
        except OSError as error:
            logger.warning("Failed to persist raw shift index {}: {}", index_file, error)

    recent_shifts = shifts[-RECENT_FULL_READ_SHIFTS:]
    recent_raw_files: list[Path] = []
    for _, shift_paths in recent_shifts:
        for path in shift_paths:
            if path not in recent_raw_files:
                recent_raw_files.append(path)

    register_file = (
        working_register_path(session_dir, current_label)
        if agent_short != agent.agent_name
        else agent.persistent_register_path()
    )
    if (
        register_file is not None
        and not register_file.is_file()
        and agent.role_name != "Coordinator"
    ):
        with suppress(OSError, ValueError):
            build_and_persist_working_register(
                session_dir,
                active_step=agent.active_step_name,
                active_member=current_label,
                compaction_events=agent.observed_compaction_events,
            )
    if register_file is not None and not register_file.is_file():
        register_file = None

    return SeatHeritageBundle(
        shift_file=recent_raw_files[-1] if recent_raw_files else None,
        shift_files=tuple(recent_raw_files),
        lineage_file=written_index,
        live_file=None,
        register_file=register_file,
        generation_count=len(shifts),
        recent_shift_count=len(recent_shifts),
    )


def build_seat_heritage_handoff_lines(
    bundle: SeatHeritageBundle,
    *,
    agent: BaseAgent | None = None,
) -> tuple[str, ...]:
    """Emit raw original transcript paths for the latest 3 shifts, core anchors, index, and register."""
    rows: list[str] = []
    recent_files = list(reversed(bundle.shift_files))
    if not recent_files and bundle.shift_file is not None and bundle.shift_file.is_file():
        recent_files = [bundle.shift_file]

    shown_shifts = (
        bundle.recent_shift_count
        if bundle.recent_shift_count > 0
        else min(bundle.generation_count or len(recent_files), len(recent_files))
    )
    if recent_files:
        plans = "; ".join(format_read_file_slice_plan(p) for p in recent_files)
        file_note = f", {len(recent_files)} file(s)" if len(recent_files) != shown_shifts else ""
        rows.append(
            f"- Latest {shown_shifts} shift(s) raw original record(s) (read in full from start "
            f"to finish on Turn 1{file_note}; never skim only the tail or rely on summaries): {plans}"
        )

    if bundle.lineage_file is not None and bundle.lineage_file.is_file():
        older = max(0, bundle.generation_count - shown_shifts)
        older_note = (
            f" (indexes {older} earlier shift(s) for selective raw reads)"
            if older > 0
            else " (indexes all recorded shifts)"
        )
        rows.append(
            f"- Full shift directory index (`<= 8 KB`){older_note}: `{bundle.lineage_file}`"
        )

    if bundle.register_file is not None and bundle.register_file.is_file():
        rows.append(
            f"- Logical seat working register (`{SEAT_SCRATCHPAD_HEADING}`): `{bundle.register_file}`"
        )

    if agent is not None and agent.role_name != "Checker":
        from forersi.workflow_runtimes.knowledge.shared_docs import (
            OPERATOR_INTENT_FILENAME,
            resolve_session_brief_path,
        )

        intent_dir = agent.resolve_operator_intent_session_dir()
        intent_file = resolve_session_brief_path(intent_dir, OPERATOR_INTENT_FILENAME)
        if intent_file.is_file():
            rows.append(f"- Operator intent: `{intent_file}`")
        map_file = _resolve_session_map_path(intent_dir) or _resolve_session_map_path(
            agent.base_workflow.session_directory
        )
        if map_file is not None:
            rows.append(f"- Exploration map: `{map_file}`")
        active_workspaces = _collect_agent_active_workspace_paths(agent)
        if active_workspaces:
            rows.append(
                "- Active worktree / seat workspace directory on disk (preserved under logical "
                f"seat `{agent.logical_seat_full_name}`): "
                + ", ".join(f"`{ws}`" for ws in active_workspaces)
            )
        reanchor_files = [
            p
            for p in agent.compaction_reanchor_paths()
            if p not in recent_files
            and p != bundle.lineage_file
            and p != bundle.register_file
            and p != intent_file
            and p != map_file
        ]
        if reanchor_files:
            rows.append(
                "- Additional primary reference files on disk: "
                + ", ".join(f"`{p}`" for p in reanchor_files[:6])
            )
    return tuple(rows)


def build_compaction_heritage_lines(agent: BaseAgent) -> tuple[str, ...]:
    """Emit complete raw transcript slices and core on-disk paths after same-window `512K` compaction."""
    if agent.role_name == "Checker":
        return ()
    session_dir = agent.base_workflow.session_directory.expanduser().resolve()
    intent_dir = agent.resolve_operator_intent_session_dir()
    wg_name = agent.workgroup.workgroup_name
    active_raw = resolve_heritage_transcript_paths(agent.agent_runtime.conversation_files())
    if not active_raw:
        saved = list_saved_member_transcript_files(session_dir, wg_name, agent.agent_name)
        active_raw = resolve_heritage_transcript_paths(saved[-1:])

    rows: list[str] = []
    if active_raw:
        plans = "; ".join(format_read_file_slice_plan(p) for p in active_raw[-2:])
        rows.append(
            f"- Compact transcript of this shift (inspect strategically across the full arc from "
            f"early decisions to recent turns—never only the tail, and never dump multi-megabyte "
            f"`transcript_full.jsonl` verbatim; open a specific `_full` line only when "
            f"`truncated_fields` matters): {plans}"
        )
    from forersi.workflow_runtimes.knowledge.shared_docs import (
        OPERATOR_INTENT_FILENAME,
        resolve_session_brief_path,
    )

    intent_file = resolve_session_brief_path(intent_dir, OPERATOR_INTENT_FILENAME)
    if intent_file.is_file():
        rows.append(f"- Operator intent: `{intent_file}`")
    map_file = _resolve_session_map_path(intent_dir) or _resolve_session_map_path(session_dir)
    if map_file is not None:
        rows.append(f"- Exploration map: `{map_file}`")
    active_workspaces = _collect_agent_active_workspace_paths(agent)
    if active_workspaces:
        rows.append(
            "- Active worktree / seat workspace directory on disk: "
            + ", ".join(f"`{ws}`" for ws in active_workspaces)
        )
    reg_file = agent.persistent_register_path()
    if reg_file is not None and reg_file.is_file():
        rows.append(f"- Seat working register: `{reg_file}`")
    index_file = lineage_heritage_path(session_dir, wg_name, agent.agent_name)
    if index_file.is_file():
        rows.append(f"- Earlier shifts raw directory index: `{index_file}`")
    return tuple(rows)
