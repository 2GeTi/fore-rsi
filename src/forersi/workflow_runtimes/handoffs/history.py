# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner lossless seat heritage persistence across rotations and intra-seat compactions.

Owns zero-truncation, tool-noise-stripped Markdown heritage files across all four CLI harnesses
(`agy`, `codex`, `claude_code`, `pi`) and all non-blind roles (`Coordinator`, `Explorer`,
`Experimenter`, `Watchdog`, `Supervisor`, `Knowledge`, `Maintainer`), while strictly returning empty
paths for zero-poisoning blind `Checker` verification and directional `kick_and_respawn` resets:
  - Individual per-shift files (`<session>/runtime/workflow/heritage/<wg>--<seat_base>/shift_<NN>_<gen>.md`)
  - Compact (`<= 8 KB`) all-shift decision TOC (`<session>/runtime/workflow/heritage/<wg>--<seat_base>_lineage_heritage.md`)
  - Active-shift `512K` live compaction heritage (`<session>/runtime/workflow/heritage/<wg>--<seat_base>_live_heritage.md`)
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
    extract_human_dialogue_heritage,
    extract_settled_step_heritage,
    resolve_heritage_transcript_paths,
    resolve_logical_seat_identity,
)
from forersi.config import WorkflowConfig
from forersi.utils.paths import safe_expanduser, write_private_text
from forersi.workflow_runtimes.exploration_pool import (
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
    ExplorationPool,
)
from forersi.workflow_runtimes.handoffs.briefing import BRIEFINGS_DIR_NAME, utf8_clip
from forersi.workflow_runtimes.handoffs.register import (
    SEAT_SCRATCHPAD_HEADING,
    build_and_persist_working_register,
    read_task_goal_and_constraints,
    working_register_path,
)
from forersi.workflow_runtimes.knowledge.store import (
    KnowledgeStore,
    list_knowledge_companion_files,
)

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_agent import BaseAgent

LIVE_HERITAGE_DIR_NAME = "heritage"
MAX_LINEAGE_TOC_BYTES = 8_192
DEFAULT_SLICE_MAX_BYTES = 40_000
DEFAULT_SLICE_MAX_LINES = 720
MAX_INLINE_SETTLEMENT_BYTES = 900

_SAFE_SEAT_TOKEN_RE = re.compile(r"[^A-Za-z0-9._-]+")
_SHIFT_GEN_TAG_RE = re.compile(r"<!--\s*FORERSI_SHIFT_GEN:\s*([^\n>]+?)\s*-->")
_LINEAGE_GEN_BLOCK_RE = re.compile(
    r"<!--\s*FORERSI_GEN_START:\s*([^\n>]+?)\s*-->\n(.*?)\n<!--\s*FORERSI_GEN_END:\s*\1\s*-->",
    flags=re.DOTALL,
)
_NODE_ID_REF_RE = re.compile(r"#(\d+)\b")
_FINAL_SHIFT_ENTRY_RE = re.compile(
    r"(?m)^(?:Settled step \d+:|Turn \d+ \(User\):|Turn \d+ \(Autonomous Coordinator\):|"
    r"Latest user message still awaiting a prose reply before handoff:)"
)

__all__ = [
    "BRIEFINGS_DIR_NAME",
    "DEFAULT_SLICE_MAX_BYTES",
    "DEFAULT_SLICE_MAX_LINES",
    "LIVE_HERITAGE_DIR_NAME",
    "MAX_INLINE_SETTLEMENT_BYTES",
    "MAX_LINEAGE_TOC_BYTES",
    "SeatHeritageBundle",
    "build_compaction_heritage_lines",
    "build_seat_heritage_handoff_lines",
    "collect_role_dimension4_anchors",
    "compute_read_file_slices",
    "format_read_file_slice_plan",
    "lineage_heritage_path",
    "live_heritage_path",
    "per_shift_heritage_path",
    "persist_rotation_seat_heritage",
    "refresh_seat_live_heritage",
    "seat_shifts_directory",
    "session_briefings_directory",
    "session_live_heritage_directory",
    "shift_heritage_path",
]


@dataclass(frozen=True, slots=True)
class SeatHeritageBundle:
    """Resolved on-disk heritage and seat-register paths persisted for a non-blind agent seat."""

    shift_file: Path | None = None
    shift_files: tuple[Path, ...] = ()
    lineage_file: Path | None = None
    live_file: Path | None = None
    register_file: Path | None = None
    generation_count: int = 0


def session_briefings_directory(session_directory: Path) -> Path:
    """Return `<session>/runtime/briefings` storing pending Turn-1 markers and rotation ledgers."""
    return (
        session_directory.expanduser().resolve()
        / WorkflowConfig.RUNTIME_DIR_NAME
        / BRIEFINGS_DIR_NAME
    )


def session_live_heritage_directory(session_directory: Path) -> Path:
    """Return `<session>/runtime/workflow/heritage` storing per-shift, TOC, and live heritage."""
    return (
        session_directory.expanduser().resolve()
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / LIVE_HERITAGE_DIR_NAME
    )


def _qualified_seat_token(workgroup_name: str, agent_name: str) -> str:
    _, qualified_seat, _ = resolve_logical_seat_identity(workgroup_name, agent_name)
    return _SAFE_SEAT_TOKEN_RE.sub("--", qualified_seat.strip().strip("/")).strip("-") or "seat"


def seat_shifts_directory(
    session_directory: Path,
    workgroup_name: str,
    agent_name: str,
) -> Path:
    """Return `<session>/runtime/workflow/heritage/<workgroup>--<seat_base>` for per-shift files."""
    return session_live_heritage_directory(session_directory) / _qualified_seat_token(
        workgroup_name, agent_name
    )


def per_shift_heritage_path(
    session_directory: Path,
    workgroup_name: str,
    agent_name: str,
    shift_index: int,
    gen_label: str,
) -> Path:
    """Return `<session>/runtime/workflow/heritage/<workgroup>--<seat_base>/shift_<NN>_<gen>.md`."""
    raw_gen = gen_label.strip().strip("/").rsplit("/", 1)[-1].replace("#", "-")
    gen_token = _SAFE_SEAT_TOKEN_RE.sub("-", raw_gen).strip("-") or f"gen-{shift_index:02d}"
    return (
        seat_shifts_directory(session_directory, workgroup_name, agent_name)
        / f"shift_{max(1, shift_index):02d}_{gen_token}.md"
    )


def shift_heritage_path(
    session_directory: Path,
    workgroup_name: str,
    agent_name: str,
) -> Path:
    """Return the latest persisted `shift_<NN>_<gen>.md` path for `(workgroup_name, agent_name)`."""
    shifts_dir = seat_shifts_directory(session_directory, workgroup_name, agent_name)
    if shifts_dir.is_dir():
        existing = sorted(p for p in shifts_dir.glob("shift_*.md") if p.is_file())
        if existing:
            return existing[-1]
    return per_shift_heritage_path(session_directory, workgroup_name, agent_name, 1, agent_name)


def lineage_heritage_path(
    session_directory: Path,
    workgroup_name: str,
    agent_name: str,
) -> Path:
    """Return `<session>/runtime/workflow/heritage/<workgroup>--<seat_base>_lineage_heritage.md`."""
    token = _qualified_seat_token(workgroup_name, agent_name)
    return session_live_heritage_directory(session_directory) / f"{token}_lineage_heritage.md"


def live_heritage_path(
    session_directory: Path,
    workgroup_name: str,
    agent_name: str,
) -> Path:
    """Return `<session>/runtime/workflow/heritage/<workgroup>--<seat_base>_live_heritage.md`."""
    token = _qualified_seat_token(workgroup_name, agent_name)
    return session_live_heritage_directory(session_directory) / f"{token}_live_heritage.md"


def compute_read_file_slices(
    path: Path,
    max_bytes: int = DEFAULT_SLICE_MAX_BYTES,
    max_lines: int = DEFAULT_SLICE_MAX_LINES,
) -> tuple[tuple[int, int], ...]:
    """Compute contiguous 1-indexed `(StartLine, EndLine)` slices (`<= max_bytes`, `<= max_lines`).

    Guarantees 100% zero-truncation line coverage (`1..N`) across `read_file` tool limits
    (`800` lines / `46,080` bytes) with zero gaps and zero overlapping lines.
    """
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
    """Format explicit mandatory `read_file(StartLine=..., EndLine=...)` slice coordinates for `path`."""
    resolved = path.expanduser().resolve()
    slices = compute_read_file_slices(resolved, max_bytes=max_bytes, max_lines=max_lines)
    if not slices:
        return f"`{resolved}`"
    if len(slices) == 1:
        start_line, end_line = slices[0]
        return f"`{resolved}` (`read_file` `StartLine={start_line}, EndLine={end_line}`)"
    coords = ", ".join(f"`StartLine={s}, EndLine={e}`" for s, e in slices)
    return f"`{resolved}` ({len(slices)} parallel `<42KB` `read_file` slices: {coords})"


def persist_rotation_seat_heritage(
    agent: BaseAgent,
    *,
    predecessor_member: str | None = None,
    target_agent_name: str | None = None,
    extra_transcript_files: Sequence[Path] = (),
) -> SeatHeritageBundle:
    """Persist per-shift files (`shift_<NN>_<gen>.md`), `<= 8 KB` lineage TOC, and seat register.

    Accepts optional `extra_transcript_files` captured immediately before an in-place conversation
    reset so Generation-2+ pre-reset trajectories are preserved across shifts.
    """
    return _persist_seat_heritage(
        agent,
        predecessor_member=predecessor_member,
        target_agent_name=target_agent_name,
        extra_transcript_files=extra_transcript_files,
        write_rotation_files=True,
        write_live_file=False,
    )


def refresh_seat_live_heritage(
    agent: BaseAgent,
    *,
    predecessor_member: str | None = None,
    extra_transcript_files: Sequence[Path] = (),
) -> Path | None:
    """Refresh `<workgroup>--<seat_base>_live_heritage.md` strictly for the active shift on compaction.

    Called off the event loop (`asyncio.to_thread`) by `BaseAgent` mid-turn or at step boundaries
    after `512K` compaction. Preserves 100% of the active shift's pre-compaction turns without
    re-dumping retired predecessor shifts into the post-compaction `55%` token runway.
    Strictly returns `None` for zero-context blind `Checker`.
    """
    return _persist_seat_heritage(
        agent,
        predecessor_member=predecessor_member,
        target_agent_name=None,
        extra_transcript_files=extra_transcript_files,
        write_rotation_files=False,
        write_live_file=True,
    ).live_file


def _persist_seat_heritage(
    agent: BaseAgent,
    *,
    predecessor_member: str | None,
    target_agent_name: str | None,
    extra_transcript_files: Sequence[Path] = (),
    write_rotation_files: bool,
    write_live_file: bool,
) -> SeatHeritageBundle:
    """Extract and atomically write per-shift files, `<= 8 KB` all-turn TOC, and active live heritage."""
    if agent.role_name == "Checker":
        return SeatHeritageBundle()

    session_dir = agent.base_workflow.session_directory.expanduser().resolve()
    target_session_dir = agent.resolve_operator_intent_session_dir()
    wg_name = agent.workgroup.workgroup_name
    agent_short = (target_agent_name or "").strip().strip("/") or agent.agent_name
    current_label = f"{wg_name}/{agent_short}"
    source_label = agent.get_full_name()
    seat_base, qualified_seat, _ = resolve_logical_seat_identity(wg_name, agent_short)
    is_human_chat_role = agent.agent_runtime.operator_chat_owned or agent.role_name == "Coordinator"

    shifts_dir = seat_shifts_directory(session_dir, wg_name, agent_short)
    lineage_file = lineage_heritage_path(session_dir, wg_name, agent_short)
    live_file = live_heritage_path(session_dir, wg_name, agent_short)
    legacy_lineage_file = (
        session_briefings_directory(session_dir)
        / f"{_SAFE_SEAT_TOKEN_RE.sub('--', seat_base.strip().strip('/')).strip('-') or 'seat'}_lineage_heritage.md"
    )

    runtime_live_files: tuple[Path, ...] = ()
    with suppress(OSError):
        runtime_live_files = tuple(
            resolve_heritage_transcript_paths(
                (*extra_transcript_files, *agent.agent_runtime.conversation_files())
            )
        )

    goal, constraint_lines = read_task_goal_and_constraints(target_session_dir)
    node_lineage_lines, falsified_lines = _collect_pool_lineage_context(
        target_session_dir,
        bound_nodes=tuple(nid for nid in agent.active_usage_node_ids() if nid),
    )

    written_shift_files: list[Path] = []
    written_lineage: Path | None = lineage_file if lineage_file.is_file() else None
    written_live: Path | None = None

    if write_rotation_files:
        rotation_generations = _collect_rotation_generations(
            agent,
            session_dir=session_dir,
            wg_name=wg_name,
            agent_short=agent_short,
            seat_base=seat_base,
            current_label=current_label,
            source_label=source_label,
            predecessor_member=predecessor_member,
            runtime_live_files=runtime_live_files,
        )
        prior_blocks, prior_order = _load_seeded_shift_bodies(
            shifts_dir=shifts_dir,
            legacy_seed_files=(lineage_file, legacy_lineage_file, live_file),
        )
        for gen_label, _ in rotation_generations:
            base_member, sep, shift_num = gen_label.partition("#shift-")
            if sep and shift_num == "1" and base_member in prior_blocks:
                old_block = prior_blocks.pop(base_member, "")
                if old_block:
                    prior_blocks.setdefault(gen_label, old_block)
                if base_member in prior_order:
                    idx_old = prior_order.index(base_member)
                    if gen_label in prior_order:
                        prior_order.pop(idx_old)
                    else:
                        prior_order[idx_old] = gen_label

        for gen_label, gen_files in rotation_generations:
            rendered_body = _render_shift_document_body(
                role_name=agent.role_name,
                session_name=session_dir.name,
                qualified_seat=qualified_seat,
                gen_label=gen_label,
                gen_files=gen_files,
                is_human_chat_role=is_human_chat_role,
            )
            if rendered_body:
                target_label = gen_label
                existing_body = prior_blocks.get(gen_label, "").strip()
                if existing_body and "#shift-" not in gen_label:
                    existing_sources = _extract_shift_source_transcript_keys(existing_body)
                    current_sources = _normalize_shift_source_transcript_keys(gen_files)
                    if (
                        existing_sources
                        and current_sources
                        and existing_sources.isdisjoint(current_sources)
                    ):
                        shift_prefix = f"{gen_label}#shift-"
                        matching_existing = next(
                            (
                                lbl
                                for lbl in prior_order
                                if lbl.startswith(shift_prefix)
                                and not _extract_shift_source_transcript_keys(
                                    prior_blocks.get(lbl, "")
                                ).isdisjoint(current_sources)
                            ),
                            None,
                        )
                        if matching_existing is not None:
                            target_label = matching_existing
                        else:
                            shift_nums = [
                                int(suffix)
                                for lbl in prior_order
                                if lbl.startswith(shift_prefix)
                                and (suffix := lbl.removeprefix(shift_prefix)).isdigit()
                            ]
                            next_num = max(shift_nums, default=1) + 1
                            target_label = f"{shift_prefix}{next_num}"
                if target_label not in prior_order:
                    prior_order.append(target_label)
                prior_blocks[target_label] = rendered_body

        expected_names: set[str] = set()
        for idx, gen_label in enumerate(prior_order, start=1):
            body = prior_blocks.get(gen_label, "").strip()
            if not body:
                continue
            shift_path = per_shift_heritage_path(
                session_dir,
                wg_name,
                agent_short,
                idx,
                gen_label,
            )
            tagged_doc = (
                body
                if body.startswith("<!-- FORERSI_SHIFT_GEN:")
                else f"<!-- FORERSI_SHIFT_GEN: {gen_label} -->\n{body}"
            ).rstrip() + "\n"
            if _atomic_write_markdown(shift_path, tagged_doc):
                written_shift_files.append(shift_path)
                expected_names.add(shift_path.name)

        if shifts_dir.is_dir() and expected_names:
            with suppress(OSError):
                for stale in shifts_dir.glob("shift_*.md"):
                    if stale.name not in expected_names:
                        stale.unlink(missing_ok=True)

        if written_shift_files or node_lineage_lines or falsified_lines:
            toc_md = _render_compact_lineage_toc(
                qualified_seat=qualified_seat,
                seat_base=seat_base,
                current_label=current_label,
                goal=goal,
                constraint_lines=constraint_lines,
                node_lineage_lines=node_lineage_lines,
                falsified_lines=falsified_lines,
                shift_entries=tuple(
                    zip(prior_order[: len(written_shift_files)], written_shift_files, strict=False)
                ),
            )
            if _atomic_write_markdown(lineage_file, toc_md):
                written_lineage = lineage_file
        # Clear any stale predecessor `_live_heritage.md` when rotating onto a fresh successor window.
        if agent_short != agent.agent_name and live_file.is_file():
            with suppress(OSError):
                live_file.unlink(missing_ok=True)
    elif shifts_dir.is_dir():
        written_shift_files = sorted(p for p in shifts_dir.glob("shift_*.md") if p.is_file())
        if written_shift_files and not lineage_file.is_file():
            seeded_blocks, seeded_order = _load_seeded_shift_bodies(
                shifts_dir=shifts_dir,
                legacy_seed_files=(legacy_lineage_file,),
            )
            _ = seeded_blocks
            toc_md = _render_compact_lineage_toc(
                qualified_seat=qualified_seat,
                seat_base=seat_base,
                current_label=current_label,
                goal=goal,
                constraint_lines=constraint_lines,
                node_lineage_lines=node_lineage_lines,
                falsified_lines=falsified_lines,
                shift_entries=tuple(
                    zip(seeded_order[: len(written_shift_files)], written_shift_files, strict=False)
                ),
            )
            if _atomic_write_markdown(lineage_file, toc_md):
                written_lineage = lineage_file

    if write_live_file:
        active_files = runtime_live_files
        if not active_files:
            saved_own = list_saved_member_transcript_files(session_dir, wg_name, agent.agent_name)
            if saved_own:
                active_files = (
                    (saved_own[-1],)
                    if (len(saved_own) > 1 and is_human_chat_role)
                    else tuple(saved_own)
                )
        live_md = _render_active_live_heritage_markdown(
            role_name=agent.role_name,
            session_name=session_dir.name,
            qualified_seat=qualified_seat,
            current_label=source_label,
            active_files=active_files,
            is_human_chat_role=is_human_chat_role,
            goal=goal,
            constraint_lines=constraint_lines,
            node_lineage_lines=node_lineage_lines,
            lineage_toc_file=written_lineage,
            prior_shift_count=len(written_shift_files),
        )
        if live_md and _atomic_write_markdown(live_file, live_md):
            written_live = live_file

    register_file = (
        working_register_path(session_dir, current_label)
        if agent_short != agent.agent_name
        else agent.persistent_register_path()
    )
    if (
        write_rotation_files
        and register_file is not None
        and not register_file.is_file()
        and agent.role_name != "Coordinator"
    ):
        with suppress(OSError, sqlite3.Error, ValueError):
            build_and_persist_working_register(
                session_dir,
                active_step=agent.active_step_name,
                active_member=current_label,
                compaction_events=agent.observed_compaction_events,
            )
    if register_file is not None and not register_file.is_file():
        register_file = None

    return SeatHeritageBundle(
        shift_file=written_shift_files[-1] if written_shift_files else None,
        shift_files=tuple(written_shift_files),
        lineage_file=written_lineage,
        live_file=written_live,
        register_file=register_file,
        generation_count=len(written_shift_files),
    )


def _collect_rotation_generations(
    agent: BaseAgent,
    *,
    session_dir: Path,
    wg_name: str,
    agent_short: str,
    seat_base: str,
    current_label: str,
    source_label: str,
    predecessor_member: str | None,
    runtime_live_files: Sequence[Path],
) -> list[tuple[str, tuple[Path, ...]]]:
    """Collect chronological `(gen_label, transcript_paths)` across retired and predecessor seats."""
    rotation_generations = list(
        collect_seat_lineage_transcripts(
            session_dir,
            wg_name,
            agent_short,
            predecessor_member=predecessor_member,
        )
    )
    for retired_member, retired_paths in tuple(agent.workgroup.retired_records.items()):
        ret_wg, sep, ret_short = retired_member.strip().strip("/").partition("/")
        if not (sep and ret_wg == wg_name and ret_short):
            continue
        if resolve_logical_seat_identity(ret_wg, ret_short)[0] != seat_base:
            continue
        resolved_retired = tuple(resolve_heritage_transcript_paths(retired_paths))
        if not resolved_retired:
            continue
        ret_label = f"{ret_wg}/{ret_short}"
        existing_idx = next(
            (idx for idx, (lbl, _) in enumerate(rotation_generations) if lbl == ret_label),
            None,
        )
        if existing_idx is not None:
            lbl, existing_files = rotation_generations[existing_idx]
            rotation_generations[existing_idx] = (
                lbl,
                tuple(resolve_heritage_transcript_paths((*existing_files, *resolved_retired))),
            )
        else:
            rotation_generations.append((ret_label, resolved_retired))

    if not rotation_generations and predecessor_member:
        pred_wg, sep, pred_short = predecessor_member.strip().strip("/").partition("/")
        if sep and pred_wg and pred_short:
            fallback_files = tuple(
                list_saved_member_transcript_files(session_dir, pred_wg, pred_short)
            )
            if fallback_files:
                rotation_generations.append((f"{pred_wg}/{pred_short}", fallback_files))

    pred_clean = (predecessor_member or "").strip().strip("/")
    if runtime_live_files and (source_label != current_label or not pred_clean):
        src_idx = next(
            (
                idx
                for idx, (lbl, _) in enumerate(rotation_generations)
                if lbl == source_label or lbl.startswith(f"{source_label}#shift-")
            ),
            None,
        )
        if src_idx is not None and rotation_generations[src_idx][0] == source_label:
            lbl, existing_files = rotation_generations[src_idx]
            rotation_generations[src_idx] = (
                lbl,
                tuple(resolve_heritage_transcript_paths((*existing_files, *runtime_live_files))),
            )
        elif src_idx is None:
            rotation_generations.append((source_label, tuple(runtime_live_files)))
        else:
            covered_in_rot = {p.resolve() for _, g_files in rotation_generations for p in g_files}
            uncovered_rot = tuple(
                p for p in runtime_live_files if p.resolve() not in covered_in_rot
            )
            if uncovered_rot:
                shift_prefix = f"{source_label}#shift-"
                shift_nums = [
                    int(suffix)
                    for lbl, _ in rotation_generations
                    if lbl.startswith(shift_prefix)
                    and (suffix := lbl.removeprefix(shift_prefix)).isdigit()
                ]
                next_shift_lbl = (
                    f"{shift_prefix}{max(shift_nums) + 1}" if shift_nums else source_label
                )
                rotation_generations.append((next_shift_lbl, uncovered_rot))
    return rotation_generations


def _normalize_shift_source_transcript_keys(paths: Sequence[Path | str]) -> frozenset[str]:
    """Normalize shift transcript paths for overlap checks (`transcript_full` == `transcript`)."""
    keys: set[str] = set()
    for raw in paths:
        text = str(raw).strip()
        if not text:
            continue
        cand = safe_expanduser(text) or Path(text)
        with suppress(OSError):
            cand = cand.resolve()
        if cand.name == "transcript_full.jsonl":
            cand = cand.with_name("transcript.jsonl")
        keys.add(str(cand).replace("\\", "/").lower())
    return frozenset(keys)


def _extract_shift_source_transcript_keys(shift_body: str) -> frozenset[str]:
    """Extract normalized `- Source transcripts (...): ...` header paths from a shift document."""
    for line in shift_body.splitlines()[:10]:
        if line.startswith("- Source transcripts"):
            _, sep, tail = line.partition(": ")
            if sep:
                return _normalize_shift_source_transcript_keys(re.findall(r"`([^`]+)`", tail))
    return frozenset()


def _load_seeded_shift_bodies(
    *,
    shifts_dir: Path,
    legacy_seed_files: Sequence[Path],
) -> tuple[dict[str, str], list[str]]:
    """Load persisted `shift_<NN>_<gen>.md` files (plus legacy `FORERSI_GEN_START` blocks) oldest-first."""
    blocks: dict[str, str] = {}
    order: list[str] = []
    if shifts_dir.is_dir():
        for shift_path in sorted(p for p in shifts_dir.glob("shift_*.md") if p.is_file()):
            with suppress(OSError, UnicodeDecodeError):
                raw_md = shift_path.read_text(encoding="utf-8", errors="replace").strip()
                if not raw_md:
                    continue
                tag_match = _SHIFT_GEN_TAG_RE.search(raw_md)
                gen_key = (
                    tag_match.group(1).strip()
                    if tag_match is not None
                    else shift_path.stem.split("_", 2)[-1]
                )
                clean_body = _SHIFT_GEN_TAG_RE.sub("", raw_md, count=1).strip()
                if gen_key and clean_body:
                    if gen_key not in blocks:
                        order.append(gen_key)
                    blocks[gen_key] = clean_body

    for seed_file in legacy_seed_files:
        if not seed_file.is_file():
            continue
        with suppress(OSError, UnicodeDecodeError):
            existing_md = seed_file.read_text(encoding="utf-8", errors="replace")
            file_entries = [
                (m.group(1).strip(), m.group(2).strip())
                for m in _LINEAGE_GEN_BLOCK_RE.finditer(existing_md)
            ]
            for g_key, g_body in reversed(file_entries):
                if g_key and g_body and g_key not in blocks:
                    order.append(g_key)
                    blocks[g_key] = g_body
    return blocks, order


def _render_shift_document_body(
    *,
    role_name: str,
    session_name: str,
    qualified_seat: str,
    gen_label: str,
    gen_files: Sequence[Path],
    is_human_chat_role: bool,
) -> str:
    """Render one standalone noise-stripped shift file body, or `""` when empty."""
    source_desc = (
        "tool stdout/stderr stripped; 100% of visible Q&A preserved"
        if is_human_chat_role
        else (
            "tool outputs and intermediate tool-turn narrations stripped; final step conclusions, "
            "structured submissions, and peer notices preserved"
        )
    )
    lines = [
        f"# Shift Heritage Record (`{gen_label}`)",
        f"- Seat: `{qualified_seat}` | Role: `{role_name}` | Session: `{session_name}`",
        f"- Source transcripts ({source_desc}): " + ", ".join(f"`{p}`" for p in gen_files),
    ]
    if is_human_chat_role:
        u_spine, full_qa = extract_human_dialogue_heritage(gen_files)
        if not (u_spine or full_qa):
            return ""
        if u_spine:
            lines.extend(["## 1. Complete Chronological User Input Spine (Verbatim)", *u_spine])
        if full_qa:
            lines.extend(
                [
                    "## 2. Complete Visible User-Assistant Dialogue & Autonomous Actions (100% Uncapped)",
                    *full_qa,
                ]
            )
        return "\n\n".join(lines).rstrip()
    full_steps = extract_settled_step_heritage(gen_files)
    if not full_steps:
        return ""
    deduped_steps = _deduplicate_live_heritage_entries(full_steps, is_human_chat_role=False)
    lines.extend(
        [
            "## Settled Step Final Conclusions, Structured Submissions & Peer Notices",
            *deduped_steps,
        ]
    )
    return "\n\n".join(lines).rstrip()


def _render_active_live_heritage_markdown(
    *,
    role_name: str,
    session_name: str,
    qualified_seat: str,
    current_label: str,
    active_files: Sequence[Path],
    is_human_chat_role: bool,
    goal: str,
    constraint_lines: Sequence[str],
    node_lineage_lines: Sequence[str],
    lineage_toc_file: Path | None,
    prior_shift_count: int,
) -> str:
    """Render 100% uncapped pre-compaction heritage strictly for the active conversation shift."""
    header = [
        f"# Active Shift Pre-Compaction Live Heritage (`{current_label}`)",
        f"- Seat: `{qualified_seat}` | Role: `{role_name}` | Session: `{session_name}`",
    ]
    if lineage_toc_file is not None and lineage_toc_file.is_file():
        header.append(
            f"- Prior retired shifts ({prior_shift_count}) remain indexed separately in `{lineage_toc_file}` "
            "so post-compaction recovery keeps the 55% token runway focused on this active shift."
        )
    if active_files:
        header.append("- Active shift transcript(s): " + ", ".join(f"`{p}`" for p in active_files))
    blocks: list[str] = ["\n".join(header)]
    if goal or constraint_lines:
        sec_goal = ["## 1. Active Task Goal & Hard Invariants"]
        if goal:
            sec_goal.append(f"- Goal: {goal}")
        sec_goal.extend(constraint_lines[:8])
        blocks.append("\n".join(sec_goal))
    if node_lineage_lines:
        blocks.append(
            "\n".join(["## 2. Bound Active Node & Settled Stage Measurements", *node_lineage_lines])
        )

    if is_human_chat_role:
        u_spine, full_qa = extract_human_dialogue_heritage(active_files)
        if not (u_spine or full_qa):
            return ""
        deduped_qa = _deduplicate_live_heritage_entries(full_qa, is_human_chat_role=True)
        if u_spine:
            blocks.append(
                "\n\n".join(
                    ["## 3. Active Shift Chronological User Input Spine (Verbatim)", *u_spine]
                )
            )
        if deduped_qa:
            blocks.append(
                "\n\n".join(
                    [
                        "## 4. Active Shift Pre-Compaction Visible Dialogue & Actions (100% Uncapped)",
                        *deduped_qa,
                    ]
                )
            )
        return "\n\n".join(blocks).rstrip() + "\n"

    full_steps = extract_settled_step_heritage(active_files)
    if not full_steps:
        return ""
    deduped_steps = _deduplicate_live_heritage_entries(full_steps, is_human_chat_role=False)
    blocks.append(
        "\n\n".join(
            [
                "## 3. Active Shift Pre-Compaction Settled Step Conclusions, Submissions & Notices",
                *deduped_steps,
            ]
        )
    )
    return "\n\n".join(blocks).rstrip() + "\n"


_MIN_DEDUP_PARAGRAPH_BYTES = 120


def _fence_run(stripped: str) -> tuple[str, int, str] | None:
    """Return `(fence_char, run_length, trailing_text)` when `stripped` starts with `>=3` `` ` `` or `~`."""
    if not stripped or stripped[0] not in ("`", "~"):
        return None
    ch = stripped[0]
    run = len(stripped) - len(stripped.lstrip(ch))
    return (ch, run, stripped[run:]) if run >= 3 else None


def _is_atx_heading(block: str) -> bool:
    """Return `True` only for single-line ATX Markdown headings (`1..6` `#` + space/tab/EOL)."""
    if "\n" in block:
        return False
    stripped = block.lstrip()
    hashes = len(stripped) - len(stripped.lstrip("#"))
    return 1 <= hashes <= 6 and (hashes == len(stripped) or stripped[hashes] in (" ", "\t"))


def _split_prose_blocks(prose: str) -> list[tuple[str, bool]]:
    """Split `prose` into `(block, is_fenced)` paragraphs while keeping fenced code blocks intact."""
    blocks: list[tuple[str, bool]] = []
    buf: list[str] = []
    fence_char = ""
    fence_len = 0
    has_fence = False
    for line in prose.splitlines():
        stripped = line.lstrip()
        fence = _fence_run(stripped)
        if not fence_char and fence is not None and (fence[0] == "~" or "`" not in fence[2]):
            fence_char, fence_len, has_fence = fence[0], fence[1], True
            buf.append(line)
        elif (
            fence_char
            and fence is not None
            and fence[0] == fence_char
            and fence[1] >= fence_len
            and not fence[2].strip()
        ):
            fence_char, fence_len = "", 0
            buf.append(line)
        elif not fence_char and not line.strip():
            if buf:
                blocks.append(("\n".join(buf).strip(), has_fence))
                buf.clear()
                has_fence = False
        else:
            buf.append(line)
    if buf:
        blocks.append(("\n".join(buf).strip(), has_fence))
    return blocks


def _split_assistant_prose(entry: str, *, is_human_chat_role: bool) -> tuple[str, str, str]:
    """Split a heritage entry into `(preserved_prefix, marker, assistant_prose)` without regexes."""
    if not is_human_chat_role:
        lines = entry.splitlines()
        if not lines or not lines[0].startswith("Settled step "):
            return entry, "", ""
        for idx in range(1, len(lines)):
            line = lines[idx]
            if line.startswith("- Final conclusion:"):
                prefix = "\n".join(lines[:idx]).rstrip()
                head = line[len("- Final conclusion:") :].lstrip()
                tail = "\n".join(lines[idx + 1 :])
                body = f"{head}\n{tail}".strip() if head and tail else (head or tail).strip()
                return prefix, "- Final conclusion:", body
            if not line.startswith(("- Incoming notice:", "- Submitted:")):
                break
        return entry, "", ""

    first_line = entry.partition("\n")[0]
    if not first_line.startswith("Turn ") or not first_line.endswith(
        ("(User):", "(Autonomous Coordinator):")
    ):
        return entry, "", ""
    turn_no = first_line.split(" ", 2)[1]
    marker = f"Turn {turn_no} (Assistant):"
    needle = f"\n{marker}\n"
    pos = entry.rfind(needle)
    if pos < 0:
        return entry, "", ""
    return entry[:pos].rstrip(), marker, entry[pos + len(needle) :].strip()


def _deduplicate_live_heritage_entries(
    entries: Sequence[str],
    *,
    is_human_chat_role: bool,
) -> tuple[str, ...]:
    """Fold exact cross-turn duplicate long paragraphs across assistant prose, keeping the latest copy."""
    if len(entries) <= 1:
        return tuple(entries)
    seen_across_turns: set[str] = set()
    kept_reversed: list[str] = []

    for entry in reversed(entries):
        prefix, marker, body = _split_assistant_prose(entry, is_human_chat_role=is_human_chat_role)
        if not marker or not body:
            kept_reversed.append(entry)
            continue
        turn_seen: set[str] = set()
        kept_blocks: list[tuple[str, bool, bool]] = []
        for block, is_fenced in _split_prose_blocks(body):
            is_heading = _is_atx_heading(block)
            norm = " ".join(block.split())
            dedup_eligible = (
                not is_fenced
                and not is_heading
                and len(norm.encode("utf-8")) >= _MIN_DEDUP_PARAGRAPH_BYTES
            )
            if dedup_eligible and norm in seen_across_turns:
                if kept_blocks and kept_blocks[-1][1]:
                    kept_blocks[-1] = (kept_blocks[-1][0], True, True)
                continue
            kept_blocks.append((block, is_heading, False))
            if dedup_eligible:
                turn_seen.add(norm)
        seen_across_turns.update(turn_seen)
        pruned_blocks = [
            block
            for idx, (block, is_heading, had_drop) in enumerate(kept_blocks)
            if not (
                is_heading
                and had_drop
                and (idx + 1 >= len(kept_blocks) or kept_blocks[idx + 1][1])
            )
        ]
        rebuilt_body = "\n\n".join(pruned_blocks).strip()
        if not rebuilt_body:
            kept_reversed.append(entry)
            continue
        sep = "\n" if is_human_chat_role else " "
        rebuilt = f"{prefix}\n{marker}{sep}{rebuilt_body}" if prefix else f"{marker}{sep}{rebuilt_body}"
        kept_reversed.append(rebuilt)

    return tuple(reversed(kept_reversed))


def _summarize_shift_all_turns(shift_path: Path, *, char_budget: int) -> tuple[int, int, str]:
    """Summarize ALL steps, human turns, candidate nodes, and key decisions/disproofs in `shift_path`."""
    try:
        raw_bytes = shift_path.read_bytes()
    except OSError:
        return 0, 0, "no persisted content"
    text = raw_bytes.decode("utf-8", errors="replace")
    line_count = len(text.splitlines())
    byte_count = len(raw_bytes)

    nodes: list[str] = []
    for match in _NODE_ID_REF_RE.finditer(text):
        tag = f"#{match.group(1)}"
        if tag not in nodes:
            nodes.append(tag)

    turn_events: list[str] = []
    # Collect state-machine settled steps (`Settled step k:`).
    step_splits = list(re.finditer(r"(?m)^Settled step (\d+):\s*$", text))
    if step_splits:
        for idx, match in enumerate(step_splits):
            step_no = match.group(1)
            chunk_end = step_splits[idx + 1].start() if idx + 1 < len(step_splits) else len(text)
            chunk = text[match.end() : chunk_end]
            submitted = re.findall(r"(?m)^- Submitted:\s*(.+)$", chunk)
            conclusions = re.findall(r"(?m)^- Final conclusion:\s*(.+)$", chunk)
            if submitted:
                sub_clean = " ".join(submitted[-1].split())
                turn_events.append(f"S{step_no} {sub_clean[:140]}")
            elif conclusions:
                conc_clean = " ".join(conclusions[0].split())
                turn_events.append(f"S{step_no} {conc_clean[:120]}")
            else:
                first_line = next(
                    (" ".join(ln.lstrip("- ").split()) for ln in chunk.splitlines() if ln.strip()),
                    "",
                )
                if first_line:
                    turn_events.append(f"S{step_no} {first_line[:100]}")
    else:
        # Collect human & autonomous Coordinator turns across the entire shift.
        turn_splits = list(
            re.finditer(
                r"(?m)^Turn (\d+) \((User|Autonomous Coordinator)\):\s*$",
                text,
            )
        )
        for idx, match in enumerate(turn_splits):
            t_no, kind = match.group(1), match.group(2)
            chunk_end = turn_splits[idx + 1].start() if idx + 1 < len(turn_splits) else len(text)
            chunk = text[match.end() : chunk_end].strip()
            if kind == "User":
                user_body = chunk.split("\nTurn ", 1)[0].split("\n- Action:", 1)[0]
                topic = " ".join(user_body.split())[:110]
                actions = re.findall(r"(?m)^- Action:\s*(.+)$", chunk)
                act_tag = f" -> {' '.join(actions[-1].split())[:80]}" if actions else ""
                turn_events.append(f"U{t_no} {topic}{act_tag}")
            else:
                actions = re.findall(r"(?m)^- Action:\s*(.+)$", chunk)
                summary = (
                    " ".join(actions[-1].split())[:110]
                    if actions
                    else " ".join(chunk.split())[:100]
                )
                turn_events.append(f"A{t_no} {summary}")

    prefix_bits: list[str] = []
    if nodes:
        shown_nodes = ",".join(nodes[:10]) + (f"+{len(nodes) - 10}" if len(nodes) > 10 else "")
        prefix_bits.append(f"nodes={shown_nodes}")
    if turn_events:
        prefix_bits.append(f"turns={len(turn_events)}")
    meta_prefix = ("[" + " | ".join(prefix_bits) + "] ") if prefix_bits else ""

    avail_chars = max(96, char_budget - len(meta_prefix))
    if not turn_events:
        fallback = " ".join(
            ln.strip()
            for ln in text.splitlines()
            if ln.strip() and not ln.lstrip().startswith(("#", "<!--", "- Seat:", "- Source"))
        )
        return line_count, byte_count, (meta_prefix + fallback[:avail_chars]).strip()

    joined_all = " ; ".join(turn_events)
    if len(joined_all) <= avail_chars:
        return line_count, byte_count, f"{meta_prefix}{joined_all}"

    # Sample evenly across ALL turns of the shift (never just turn 1 or the last turn) with per-turn cap.
    max_slots = max(3, min(len(turn_events), avail_chars // 64))
    if max_slots >= len(turn_events):
        selected_indices = list(range(len(turn_events)))
    else:
        selected_indices = sorted(
            {
                0,
                len(turn_events) - 1,
                *(
                    round(i * (len(turn_events) - 1) / (max_slots - 1))
                    for i in range(1, max_slots - 1)
                ),
            }
        )
    per_event_cap = max(36, (avail_chars - 4 * len(selected_indices)) // len(selected_indices))
    sampled = [turn_events[i][:per_event_cap].rstrip() for i in selected_indices]
    return line_count, byte_count, f"{meta_prefix}{' ; '.join(sampled)}"[:char_budget].rstrip()


def _render_compact_lineage_toc(
    *,
    qualified_seat: str,
    seat_base: str,
    current_label: str,
    goal: str,
    constraint_lines: Sequence[str],
    node_lineage_lines: Sequence[str],
    falsified_lines: Sequence[str],
    shift_entries: Sequence[tuple[str, Path]],
) -> str:
    """Render a pure `<= 8 KB` all-shift decision TOC indexing every turn, node, and slice range."""

    def build_with_budget(per_shift_chars: int, max_falsified: int) -> str:
        blocks: list[str] = [
            f"# All-Shift Seat Lineage Directory (`{qualified_seat}`)",
            (
                f"- Logical seat: `{qualified_seat}` (`{seat_base}`) | Active member: `{current_label}` "
                f"| Persisted shifts: `{len(shift_entries)}`"
            ),
            (
                "- Turn-1 reading contract: cross-window rotations read this full directory plus all "
                "`<42KB` (`<=720` line) slices of the latest shift (`[Turn-1 mandatory full read]`) "
                "in parallel; open earlier `[on-demand by topic]` shifts via their exact slice ranges "
                "when their indexed nodes or disproofs match your current direction."
            ),
        ]
        if goal:
            blocks.append(f"- North-star goal: {' '.join(goal.split())[:360]}")
        if constraint_lines:
            compact_constraints = "; ".join(
                " ".join(ln.lstrip("- ").split())[:120] for ln in constraint_lines[:4]
            )
            if compact_constraints:
                blocks.append(f"- Hard invariants: {compact_constraints}")
        if node_lineage_lines:
            blocks.append(
                "\n".join(
                    [
                        "## 1. Bound Active Node & Quantitative Stage Summary",
                        *node_lineage_lines[:4],
                    ]
                )
            )
        if falsified_lines and max_falsified > 0:
            blocks.append(
                "\n".join(
                    [
                        "## 2. Recent Falsified Dead Ends Across Session",
                        *falsified_lines[-max_falsified:],
                    ]
                )
            )
        toc_rows = ["## 3. All-Shift Turn, Node & Decision Directory (Newest First)"]
        for rev_pos, (shift_idx, (gen_label, shift_path)) in enumerate(
            reversed(list(enumerate(shift_entries, start=1))),
            start=1,
        ):
            tier = "[Turn-1 mandatory full read]" if rev_pos == 1 else "[on-demand by topic]"
            slices = compute_read_file_slices(shift_path)
            slice_desc = ", ".join(f"{s}-{e}" for s, e in slices) if slices else "1-1"
            lines_cnt, bytes_cnt, summary = _summarize_shift_all_turns(
                shift_path,
                char_budget=per_shift_chars,
            )
            toc_rows.append(
                f"- Shift `#{shift_idx:02d}` (`{gen_label}`) {tier}: `{shift_path}` "
                f"({lines_cnt}L, {bytes_cnt:,}B, `<42KB` slices `{slice_desc}`) | {summary}"
            )
        blocks.append("\n".join(toc_rows))
        return "\n\n".join(blocks).rstrip() + "\n"

    n_shifts = max(1, len(shift_entries))
    initial_per_shift = max(120, min(720, 4_600 // n_shifts))
    rendered = build_with_budget(initial_per_shift, max_falsified=6)
    if len(rendered.encode("utf-8")) <= MAX_LINEAGE_TOC_BYTES:
        return rendered
    tight_per_shift = max(72, 2_800 // n_shifts)
    rendered = build_with_budget(tight_per_shift, max_falsified=2)
    if len(rendered.encode("utf-8")) <= MAX_LINEAGE_TOC_BYTES:
        return rendered
    minimal_per_shift = max(40, 1_600 // n_shifts)
    rendered = build_with_budget(minimal_per_shift, max_falsified=0)
    return utf8_clip(rendered, MAX_LINEAGE_TOC_BYTES - 2).rstrip() + "\n"


def collect_role_dimension4_anchors(
    agent: BaseAgent,
    *,
    exclude_paths: Sequence[Path | None] = (),
) -> tuple[tuple[Path, ...], tuple[Path, ...]]:
    """Resolve `(mandatory_primary_files, targeted_ecosystem_files)` for Dimension 4 on disk.

    Mandatory primary files receive explicit `<42KB` (`<=720` line) `StartLine..EndLine` parallel
    `read_file` slice coordinates (`target_profile.md`, active bound candidate/parent `record.md`,
    mounted knowledge `INDEX.md`, and touched workflow standards). Secondary ecosystem archives and
    companion scripts are listed cleanly for targeted lookup.
    """
    if agent.role_name == "Checker":
        return (), ()

    target_session_dir = agent.resolve_operator_intent_session_dir()
    inlined_intent = (target_session_dir / "shared" / "operator_intent.md").resolve()
    excluded: set[Path] = {inlined_intent}
    for item in exclude_paths:
        if item is not None:
            with suppress(OSError):
                excluded.add(item.expanduser().resolve())

    mandatory: list[Path] = []

    def add_mandatory(cand: Path) -> None:
        with suppress(OSError):
            resolved = cand.expanduser().resolve()
            if resolved not in excluded and resolved not in mandatory and resolved.is_file():
                mandatory.append(resolved)

    add_mandatory(target_session_dir / "shared" / "target_profile.md")

    bound_nodes = tuple(nid for nid in agent.active_usage_node_ids() if nid)
    db_path = target_session_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME
    if bound_nodes and db_path.is_file():
        with suppress(OSError, sqlite3.Error, ValueError):
            pool = ExplorationPool(target_session_dir, read_only=True)
            items_by_id = {it.exploration_id: it for it in pool.list() if it.exploration_id}
            parent_ids: list[str] = []
            for nid in bound_nodes[:3]:
                if (bound_item := items_by_id.get(nid)) is not None:
                    add_mandatory(
                        pool.item_directory(nid, bound_item.name)
                        / bound_item.exploration_record_path
                    )
                    for pid in bound_item.parent_exploration_ids[:2]:
                        if pid and pid not in bound_nodes and pid not in parent_ids:
                            parent_ids.append(pid)
            for pid in parent_ids[:2]:
                if (parent_item := items_by_id.get(pid)) is not None:
                    add_mandatory(
                        pool.item_directory(pid, parent_item.name)
                        / parent_item.exploration_record_path
                    )

    add_mandatory(target_session_dir / "knowledge" / "index.md")
    session_kb_store = KnowledgeStore(target_session_dir)
    session_kb_entries = session_kb_store.list_session()
    shadowed_relpaths = set(session_kb_store.shadowed_package_map())
    active_mounted_slices: list[tuple[Path, str | None]] = []
    for kb, sub, _ in agent.mounted_knowledge_slices():
        kb_root_resolved = kb.directory.resolve()
        slice_cards = KnowledgeStore(
            target_session_dir,
            directory=kb_root_resolved,
            package_roots=(),
        ).list_session()
        if sub:
            slice_cards = [entry for entry in slice_cards if entry.category == sub]
        if not slice_cards or (
            shadowed_relpaths
            and all(entry.relative_path in shadowed_relpaths for entry in slice_cards)
        ):
            continue
        active_mounted_slices.append((kb_root_resolved, sub))
        add_mandatory(kb.index_path)

    for std_path in agent.base_workflow.compaction_reanchor_paths(agent):
        add_mandatory(std_path)

    mandatory_capped = tuple(mandatory[:6])
    mandatory_set = set(mandatory_capped)

    ecosystem: list[Path] = []

    def add_ecosystem(cand: Path) -> None:
        with suppress(OSError):
            resolved = cand.expanduser().resolve()
            if (
                resolved not in mandatory_set
                and resolved not in ecosystem
                and resolved != inlined_intent
                and resolved not in excluded
                and resolved.is_file()
            ):
                ecosystem.append(resolved)

    for extra_mandatory in mandatory[6:]:
        add_ecosystem(extra_mandatory)
    for rel_doc in (
        "shared/codebase_hotspots.md",
        "explorations/frontier_brief.md",
        "shared/experiment_runbook.md",
    ):
        add_ecosystem(target_session_dir / rel_doc)
    for entry in reversed(session_kb_entries[-4:]):
        add_ecosystem(entry.path)
    if (session_kb_dir := (target_session_dir / "knowledge").resolve()).is_dir():
        for comp_file in list_knowledge_companion_files(session_kb_dir)[:4]:
            add_ecosystem(comp_file)
    for kb_root_resolved, sub in active_mounted_slices:
        for comp_file in list_knowledge_companion_files(kb_root_resolved, category=sub):
            resolved_comp = comp_file.resolve()
            if resolved_comp.is_relative_to(kb_root_resolved):
                rel_parts = resolved_comp.relative_to(kb_root_resolved).parts
                if (
                    len(rel_parts) >= 2
                    and f"{rel_parts[0]}/{rel_parts[1]}.md" in shadowed_relpaths
                ):
                    continue
            add_ecosystem(resolved_comp)
            if len(ecosystem) >= 8:
                break

    return mandatory_capped, tuple(ecosystem[:8])


def build_seat_heritage_handoff_lines(
    bundle: SeatHeritageBundle,
    *,
    agent: BaseAgent | None = None,
) -> tuple[str, ...]:
    """Render unclippable 4D Turn-1 coordinates with `<42KB` (`<=720` line) mandatory slice plans.

    Emits explicit `read_file(StartLine=..., EndLine=...)` slices for the latest slimmed shift
    (`shift_N`), the `<= 8 KB` all-shift TOC `_lineage_heritage.md` (indexing earlier shifts for
    selective on-demand reads), the seat's persistent `working_register`, and active primary role
    anchors on disk, plus a compact (`<= 900 B`) inline preview of the immediate predecessor's
    final settled conclusion/exchange.
    """
    rows: list[str] = []
    latest_shift = next((p for p in reversed(bundle.shift_files) if p.is_file()), None)
    if latest_shift is None and bundle.shift_file is not None and bundle.shift_file.is_file():
        latest_shift = bundle.shift_file

    if latest_shift is not None:
        rows.append(
            "- Dimension 1 (Latest Shift Archive on Disk; mandatory Turn-1 full `read_file` "
            f"across every `<42KB` slice for continuity): {format_read_file_slice_plan(latest_shift)}"
        )
        _, _, final_entry = _extract_final_shift_entry(
            latest_shift,
            max_bytes=MAX_INLINE_SETTLEMENT_BYTES,
        )
        if final_entry:
            indented_entry = "\n".join(
                f"    {line}" if line.strip() else "" for line in final_entry.splitlines()
            )
            rows.append(
                f"  * Predecessor final settled conclusion / visible exchange (`<= {MAX_INLINE_SETTLEMENT_BYTES} B` preview):\n"
                f"{indented_entry}"
            )

    if bundle.lineage_file is not None and bundle.lineage_file.is_file():
        older_count = max(0, bundle.generation_count - (1 if latest_shift is not None else 0))
        older_clause = (
            f"; indexes all turns/nodes of {older_count} earlier shift(s) for selective topic-matched reads"
            if older_count > 0
            else "; indexes all turns, nodes, and decisions across shifts"
        )
        rows.append(
            f"- Dimension 2 (All-Shift Decision Directory `<= 8 KB` on Disk; mandatory Turn-1 full "
            f"`read_file`{older_clause}): {format_read_file_slice_plan(bundle.lineage_file)}"
        )

    if bundle.register_file is not None and bundle.register_file.is_file():
        rows.append(
            f"- Dimension 3 (Seat-Persistent Live Working Register & protected bottom "
            f"`{SEAT_SCRATCHPAD_HEADING}` scratchpad on Disk; mandatory Turn-1 full "
            f"`read_file`): {format_read_file_slice_plan(bundle.register_file)}"
        )

    if agent is not None and agent.role_name != "Checker":
        mandatory_anchors, ecosystem_files = collect_role_dimension4_anchors(
            agent,
            exclude_paths=(
                *bundle.shift_files,
                bundle.lineage_file,
                bundle.register_file,
                bundle.live_file,
            ),
        )
        if mandatory_anchors or ecosystem_files:
            dim4_parts: list[str] = []
            if mandatory_anchors:
                dim4_parts.append(
                    "mandatory Turn-1 parallel `read_file` primary anchors: "
                    + "; ".join(format_read_file_slice_plan(p) for p in mandatory_anchors)
                )
            if ecosystem_files:
                dim4_parts.append(
                    "targeted ecosystem & companion `<category>/<slug>/*.py` lookup paths: "
                    + ", ".join(f"`{p}`" for p in ecosystem_files)
                )
            rows.append(
                "- Dimension 4 (Active Primary Role Anchors & Session Ecosystem on Disk): "
                + " | ".join(dim4_parts)
            )

    return tuple(rows)


def build_compaction_heritage_lines(agent: BaseAgent) -> tuple[str, ...]:
    """Render mandatory `<42KB` parallel `read_file` slice plans after same-window `512K` compaction.

    Flushes `_live_heritage.md` immediately and emits explicit `<42KB` (`<=720` line) slice ranges
    for **this active shift's `_live_heritage.md`**, the seat's persistent `working_register`, and
    active primary role files/standards on disk without re-dumping retired predecessor shifts into
    the post-compaction `55%` token runway. Strictly returns `()` for zero-context blind `Checker`.
    """
    if agent.role_name == "Checker":
        return ()

    session_dir = agent.base_workflow.session_directory.expanduser().resolve()
    wg_name = agent.workgroup.workgroup_name
    live_file = live_heritage_path(session_dir, wg_name, agent.agent_name)
    with suppress(OSError, sqlite3.Error, ValueError):
        refreshed = refresh_seat_live_heritage(agent)
        if refreshed is not None:
            live_file = refreshed
    lineage_file = lineage_heritage_path(session_dir, wg_name, agent.agent_name)
    shift_fallback = shift_heritage_path(session_dir, wg_name, agent.agent_name)

    rows: list[str] = []
    primary_archive = (
        live_file if live_file.is_file() else (shift_fallback if shift_fallback.is_file() else None)
    )
    if primary_archive is not None:
        rows.append(
            "- Dimension 1 (Active Shift Pre-Compaction Live Heritage on Disk; mandatory parallel "
            "`read_file` across every `<42KB` slice below to recover 100% of this shift's "
            f"pre-compaction decisions): {format_read_file_slice_plan(primary_archive)}"
        )
        _, _, final_entry = _extract_final_shift_entry(
            primary_archive,
            max_bytes=MAX_INLINE_SETTLEMENT_BYTES,
        )
        if final_entry:
            indented_entry = "\n".join(
                f"    {line}" if line.strip() else "" for line in final_entry.splitlines()
            )
            rows.append(
                f"  * Latest pre-compaction settled conclusion / visible exchange (`<= {MAX_INLINE_SETTLEMENT_BYTES} B` preview):\n"
                f"{indented_entry}"
            )

    if lineage_file.is_file() and lineage_file != primary_archive:
        rows.append(
            "- Dimension 2 (All-Shift Decision Directory `<= 8 KB` on Disk; prior retired shifts "
            "stay indexed here to preserve your post-compaction `55%` token runway): "
            f"{format_read_file_slice_plan(lineage_file)}"
        )

    reg_file = agent.persistent_register_path()
    if reg_file is not None and reg_file.is_file():
        rows.append(
            f"- Dimension 3 (Seat-Persistent Live Working Register & protected bottom "
            f"`{SEAT_SCRATCHPAD_HEADING}` scratchpad on Disk; mandatory full "
            f"`read_file`): {format_read_file_slice_plan(reg_file)}"
        )

    mandatory_anchors, ecosystem_files = collect_role_dimension4_anchors(
        agent,
        exclude_paths=(primary_archive, lineage_file, reg_file),
    )
    if mandatory_anchors or ecosystem_files:
        dim4_parts: list[str] = []
        if mandatory_anchors:
            dim4_parts.append(
                "mandatory parallel `read_file` primary anchors & touched standards: "
                + "; ".join(format_read_file_slice_plan(p) for p in mandatory_anchors)
            )
        if ecosystem_files:
            dim4_parts.append(
                "targeted ecosystem & companion `<category>/<slug>/*.py` lookup paths: "
                + ", ".join(f"`{p}`" for p in ecosystem_files)
            )
        rows.append(
            "- Dimension 4 (Active Primary Role Files & Touched Standards on Disk): "
            + " | ".join(dim4_parts)
        )
    return tuple(rows)


def _collect_pool_lineage_context(
    target_session_dir: Path,
    *,
    bound_nodes: Sequence[str],
) -> tuple[list[str], list[str]]:
    """Collect bound active-node stage measurements and verified retired dead-end summaries."""
    node_lines: list[str] = []
    falsified_lines: list[str] = []
    seen_falsified_keys: set[tuple[str, str]] = set()
    db_path = target_session_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME
    bound_set = set(bound_nodes)
    if db_path.is_file():
        with suppress(OSError, sqlite3.Error, ValueError):
            pool = ExplorationPool(target_session_dir, read_only=True)
            for item in pool.list():
                eid = item.exploration_id or ""
                if eid in bound_set:
                    rec_path = pool.item_directory(eid, item.name) / item.exploration_record_path
                    node_lines.append(
                        f"- Bound node `#{eid}` (`{item.name}`, status=`{item.status}`, "
                        f"parents={list(item.parent_exploration_ids)}): "
                        f"workspace=`{item.code_workspace_path}`, record=`{rec_path}`"
                    )
                    for stage in item.prior_stage_evaluations:
                        m_bits = [
                            f"{m.condition}/{m.metric}={m.value} ({m.status})"
                            for m in stage.measurements
                            if m.value is not None
                        ]
                        if m_bits:
                            node_lines.append(
                                f"  * Stage {stage.stage} settled measurements: "
                                + ", ".join(m_bits)
                            )
                if item.status == "retired" and (item.branch_stop_reason or item.analysis_summary):
                    why = " ".join((item.branch_stop_reason or item.analysis_summary or "").split())
                    norm_key = (eid, " ".join(item.name.split()).lower())
                    if why and norm_key not in seen_falsified_keys:
                        seen_falsified_keys.add(norm_key)
                        falsified_lines.append(f"- `#{eid}` ({item.name}): {why[:240]}")
    return node_lines, falsified_lines


def _atomic_write_markdown(target: Path, content: str) -> bool:
    """Atomically write private Markdown `content` to `target`, logging loudly on I/O failure."""
    try:
        write_private_text(target, content)
    except OSError as error:
        logger.warning("Failed to persist seat heritage markdown {}: {}", target, error)
        return False
    return True


def _extract_final_shift_entry(
    shift_file: Path,
    *,
    max_bytes: int = MAX_INLINE_SETTLEMENT_BYTES,
) -> tuple[int, int, str]:
    """Return `(line_count, byte_size, compact_latest_entry)` capped cleanly at `max_bytes`."""
    try:
        raw_bytes = shift_file.read_bytes()
    except OSError:
        return 0, 0, ""
    text = raw_bytes.decode("utf-8", errors="replace")
    lines = text.splitlines()
    gen_match = _LINEAGE_GEN_BLOCK_RE.search(text)
    scope_text = gen_match.group(2) if gen_match is not None else text

    def clean_tail(raw_entry: str) -> str:
        cleaned = re.sub(r"\n*<!--\s*FORERSI_[^\n>]*-->\s*$", "", raw_entry).strip()
        for injected_heading in (
            "\n# Live Working Register",
            "\n# Active Task Requirements",
            "\n# Task Requirements Update",
            "\n### Four-Dimensional Lossless",
        ):
            if injected_heading in cleaned:
                cleaned = cleaned.split(injected_heading, 1)[0].strip()
        return utf8_clip(cleaned, max_bytes) if max_bytes > 0 else cleaned

    turn_matches = list(re.finditer(r"(?m)^(?:Settled step \d+:|Turn \d+ \()", scope_text))
    if turn_matches:
        return len(lines), len(raw_bytes), clean_tail(scope_text[turn_matches[-1].start() :])
    fallback_matches = list(_FINAL_SHIFT_ENTRY_RE.finditer(scope_text))
    if fallback_matches:
        return len(lines), len(raw_bytes), clean_tail(scope_text[fallback_matches[-1].start() :])
    section_parts = re.split(r"(?m)^##\s+[^\n]+\n?", scope_text)
    if len(section_parts) >= 2 and section_parts[-1].strip():
        return len(lines), len(raw_bytes), clean_tail(section_parts[-1])
    body_lines = [
        ln.rstrip()
        for ln in scope_text.splitlines()
        if ln.strip()
        and not ln.lstrip().startswith(("#", "<!--", "- Seat:", "- Source transcripts"))
    ]
    return len(lines), len(raw_bytes), clean_tail("\n".join(body_lines))
