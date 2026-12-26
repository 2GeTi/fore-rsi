# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner lossless seat heritage persistence across rotations and intra-seat compactions.

Owns zero-truncation, tool-noise-stripped Markdown heritage files across all four CLI harnesses
(`agy`, `codex`, `claude_code`, `pi`) and all non-blind roles (`Coordinator`, `Explorer`,
`Experimenter`, `Watchdog`, `Supervisor`, `Knowledge`, `Maintainer`), while strictly returning empty
paths for zero-poisoning blind `Checker` verification and directional `kick_and_respawn` resets:
  - Immediate shift heritage (`<session>/runtime/briefings/<seat>_shift_heritage.md`)
  - Cumulative multi-shift lineage (`<session>/runtime/briefings/<seat_base>_lineage_heritage.md`)
  - Intra-seat `512K` live compaction heritage (`<session>/runtime/workflow/heritage/<wg>--<seat_base>_live_heritage.md`)
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.agent_runtimes.saved_transcript import (
    collect_seat_lineage_transcripts,
    list_saved_member_transcript_files,
)
from forersi.agent_runtimes.transcript_heritage import (
    extract_human_dialogue_heritage,
    extract_settled_step_heritage,
    resolve_heritage_transcript_paths,
    resolve_logical_seat_identity,
)
from forersi.config import WorkflowConfig
from forersi.utils.paths import replace_path, write_private_text
from forersi.workflow_runtimes.exploration_pool import (
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
    ExplorationPool,
)
from forersi.workflow_runtimes.turn1_briefing import BRIEFINGS_DIR_NAME
from forersi.workflow_runtimes.working_register import (
    build_and_persist_working_register,
    read_task_goal_and_constraints,
    working_register_path,
)

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_agent import BaseAgent

LIVE_HERITAGE_DIR_NAME = "heritage"
_SAFE_SEAT_TOKEN_RE = re.compile(r"[^A-Za-z0-9._-]+")
_LINEAGE_GEN_BLOCK_RE = re.compile(
    r"<!--\s*FORERSI_GEN_START:\s*([^\n>]+?)\s*-->\n(.*?)\n<!--\s*FORERSI_GEN_END:\s*\1\s*-->",
    flags=re.DOTALL,
)

__all__ = [
    "BRIEFINGS_DIR_NAME",
    "LIVE_HERITAGE_DIR_NAME",
    "SeatHeritageBundle",
    "build_compaction_heritage_lines",
    "build_seat_heritage_handoff_lines",
    "lineage_heritage_path",
    "live_heritage_path",
    "persist_rotation_seat_heritage",
    "refresh_seat_live_heritage",
    "session_briefings_directory",
    "session_live_heritage_directory",
    "shift_heritage_path",
]


@dataclass(frozen=True, slots=True)
class SeatHeritageBundle:
    """Resolved on-disk heritage and seat-register paths persisted for a non-blind agent seat."""

    shift_file: Path | None = None
    lineage_file: Path | None = None
    live_file: Path | None = None
    register_file: Path | None = None
    generation_count: int = 0


def session_briefings_directory(session_directory: Path) -> Path:
    """Return `<session>/runtime/briefings` storing uncapped shift and cumulative lineage files."""
    return (
        session_directory.expanduser().resolve()
        / WorkflowConfig.RUNTIME_DIR_NAME
        / BRIEFINGS_DIR_NAME
    )


def session_live_heritage_directory(session_directory: Path) -> Path:
    """Return `<session>/runtime/workflow/heritage` storing live intra-seat compaction heritage."""
    return (
        session_directory.expanduser().resolve()
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / LIVE_HERITAGE_DIR_NAME
    )


def shift_heritage_path(
    session_directory: Path,
    workgroup_name: str,
    agent_name: str,
) -> Path:
    """Return `<session>/runtime/briefings/<seat>_shift_heritage.md` for an immediate shift."""
    _ = workgroup_name
    token = _SAFE_SEAT_TOKEN_RE.sub("--", agent_name.strip().strip("/")).strip("-") or "member"
    return session_briefings_directory(session_directory) / f"{token}_shift_heritage.md"


def lineage_heritage_path(
    session_directory: Path,
    workgroup_name: str,
    agent_name: str,
) -> Path:
    """Return `<session>/runtime/briefings/<seat_base>_lineage_heritage.md` across `-1..-k`."""
    seat_base, _, _ = resolve_logical_seat_identity(workgroup_name, agent_name)
    token = _SAFE_SEAT_TOKEN_RE.sub("--", seat_base.strip().strip("/")).strip("-") or "seat"
    return session_briefings_directory(session_directory) / f"{token}_lineage_heritage.md"


def live_heritage_path(
    session_directory: Path,
    workgroup_name: str,
    agent_name: str,
) -> Path:
    """Return `<session>/runtime/workflow/heritage/<workgroup>--<seat_base>_live_heritage.md`."""
    _, qualified_seat, _ = resolve_logical_seat_identity(workgroup_name, agent_name)
    token = _SAFE_SEAT_TOKEN_RE.sub("--", qualified_seat.strip().strip("/")).strip("-") or "seat"
    return session_live_heritage_directory(session_directory) / f"{token}_live_heritage.md"


def persist_rotation_seat_heritage(
    agent: BaseAgent,
    *,
    predecessor_member: str | None = None,
    target_agent_name: str | None = None,
) -> SeatHeritageBundle:
    """Persist 4D rotation heritage files (`shift`, `lineage`, `live`, `register`) for healthy shifts.

    Accepts optional `target_agent_name` (such as `watchdog-1-2`) so pre-spawn successor handoffs
    write `<successor>_shift_heritage.md` directly after `discard_member` archives the predecessor.
    """
    return _persist_seat_heritage(
        agent,
        predecessor_member=predecessor_member,
        target_agent_name=target_agent_name,
        write_rotation_files=True,
        write_live_file=True,
    )


def refresh_seat_live_heritage(
    agent: BaseAgent,
    *,
    predecessor_member: str | None = None,
) -> Path | None:
    """Refresh `<workgroup>--<seat_base>_live_heritage.md` on intra-seat `512K` compaction.

    Called off the event loop (`asyncio.to_thread`) by `BaseAgent` before post-compaction prompts.
    Strictly returns `None` for zero-context blind `Checker`.
    """
    return _persist_seat_heritage(
        agent,
        predecessor_member=predecessor_member,
        target_agent_name=None,
        write_rotation_files=False,
        write_live_file=True,
    ).live_file


def _persist_seat_heritage(
    agent: BaseAgent,
    *,
    predecessor_member: str | None,
    target_agent_name: str | None,
    write_rotation_files: bool,
    write_live_file: bool,
) -> SeatHeritageBundle:
    """Extract and atomically write noise-stripped multi-generation and live seat heritage files."""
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

    runtime_live_files: tuple[Path, ...] = ()
    with suppress(OSError):
        runtime_live_files = tuple(
            resolve_heritage_transcript_paths(agent.agent_runtime.conversation_files())
        )
    if runtime_live_files and source_label != current_label:
        src_idx = next(
            (idx for idx, (lbl, _) in enumerate(rotation_generations) if lbl == source_label),
            None,
        )
        if src_idx is not None:
            lbl, existing_files = rotation_generations[src_idx]
            rotation_generations[src_idx] = (
                lbl,
                tuple(resolve_heritage_transcript_paths((*existing_files, *runtime_live_files))),
            )
        else:
            rotation_generations.append((source_label, runtime_live_files))

    all_generations = list(rotation_generations)
    if runtime_live_files:
        already_covered = {p.resolve() for _, g_files in all_generations for p in g_files}
        uncovered_live = tuple(
            p for p in runtime_live_files if p.resolve() not in already_covered
        )
        if uncovered_live:
            live_owner_label = source_label if source_label != current_label else current_label
            shift_prefix = f"{live_owner_label}#shift-"
            existing_shift_nums = [
                int(suffix)
                for lbl, _ in all_generations
                if lbl.startswith(shift_prefix)
                and (suffix := lbl.removeprefix(shift_prefix)).isdigit()
            ]
            if existing_shift_nums:
                live_owner_label = f"{shift_prefix}{max(existing_shift_nums) + 1}"
            cur_idx = next(
                (idx for idx, (lbl, _) in enumerate(all_generations) if lbl == live_owner_label),
                None,
            )
            if cur_idx is not None:
                lbl, existing_files = all_generations[cur_idx]
                all_generations[cur_idx] = (
                    lbl,
                    tuple(resolve_heritage_transcript_paths((*existing_files, *uncovered_live))),
                )
            else:
                all_generations.append((live_owner_label, uncovered_live))

    lineage_file = lineage_heritage_path(session_dir, wg_name, agent_short)
    live_file = live_heritage_path(session_dir, wg_name, agent_short)
    prior_gen_blocks, prior_gen_order = _load_seeded_generation_blocks((lineage_file, live_file))

    target_gens = (
        rotation_generations if (write_rotation_files and not write_live_file) else all_generations
    )
    # When an in-place seat advances from 1 shift (`<wg>/<agent>`) to 2+ shifts (`<wg>/<agent>#shift-1`),
    # upgrade the legacy unnumbered shift-1 slot in place so shift 1 is never duplicated.
    for gen_label, _ in target_gens:
        base_member, sep, shift_num = gen_label.partition("#shift-")
        if sep and shift_num == "1" and base_member in prior_gen_blocks:
            old_block = prior_gen_blocks.pop(base_member, "")
            if old_block:
                prior_gen_blocks.setdefault(gen_label, old_block)
            if base_member in prior_gen_order:
                idx_old = prior_gen_order.index(base_member)
                if gen_label in prior_gen_order:
                    prior_gen_order.pop(idx_old)
                else:
                    prior_gen_order[idx_old] = gen_label

    for gen_label, gen_files in target_gens:
        rendered_gen = _render_generation_heritage_block(
            gen_label,
            gen_files,
            is_human_chat_role=is_human_chat_role,
        )
        if rendered_gen:
            if gen_label not in prior_gen_order:
                prior_gen_order.append(gen_label)
            prior_gen_blocks[gen_label] = rendered_gen

    written_shift: Path | None = None
    if write_rotation_files and rotation_generations:
        shift_file = shift_heritage_path(session_dir, wg_name, agent_short)
        pred_clean = (predecessor_member or "").strip().strip("/")
        imm_label, imm_files = next(
            (
                pair
                for pair in reversed(rotation_generations)
                if pred_clean and pair[0] == pred_clean
            ),
            next(
                (pair for pair in reversed(rotation_generations) if pair[0] != current_label),
                rotation_generations[-1],
            ),
        )
        shift_md = _render_immediate_shift_markdown(
            role_name=agent.role_name,
            target_member=current_label,
            session_name=session_dir.name,
            qualified_seat=qualified_seat,
            imm_label=imm_label,
            imm_files=imm_files,
            is_human_chat_role=is_human_chat_role,
        )
        if shift_md and _atomic_write_markdown(shift_file, shift_md):
            written_shift = shift_file

    goal, constraint_lines = read_task_goal_and_constraints(target_session_dir)
    node_lineage_lines, falsified_lines = _collect_pool_lineage_context(
        target_session_dir,
        bound_nodes=tuple(nid for nid in agent.active_usage_node_ids() if nid),
    )

    def render_cumulative_doc(title_prefix: str) -> str:
        doc: list[str] = [
            f"# {title_prefix} (`{qualified_seat}`)",
            "",
            f"- Logical seat: `{qualified_seat}` (`{seat_base}`) | Current member: `{current_label}` | Preserved shifts: `{len(prior_gen_order)}`",
        ]
        if goal or constraint_lines:
            doc.append("\n## 1. User Origin Goal & Hard Invariants")
            if goal:
                doc.append(f"- Origin goal: {goal}")
            doc.extend(constraint_lines)
        if node_lineage_lines:
            doc.append("\n## 2. Bound Active Node & Quantitative Stage History")
            doc.extend(node_lineage_lines)
        if falsified_lines:
            doc.append("\n## 3. Verified Falsified Dead Ends Across Session Lineage")
            doc.extend(falsified_lines[-24:])
        if prior_gen_order:
            doc.append(
                "\n## 4. Chronological Cross-Generation & Live Pre-Compaction Record (100% Uncapped, Tool Noise Stripped)"
            )
            for g_key in prior_gen_order:
                doc.append(
                    f"<!-- FORERSI_GEN_START: {g_key} -->\n{prior_gen_blocks[g_key]}\n<!-- FORERSI_GEN_END: {g_key} -->"
                )
        return "\n\n".join(doc).rstrip() + "\n"

    written_lineage: Path | None = None
    if (
        write_rotation_files
        and (prior_gen_order or node_lineage_lines or falsified_lines)
        and _atomic_write_markdown(
            lineage_file,
            render_cumulative_doc("Cumulative Multi-Generation Seat Lineage Heritage"),
        )
    ):
        written_lineage = lineage_file

    written_live: Path | None = None
    if (
        write_live_file
        and prior_gen_order
        and _atomic_write_markdown(
            live_file,
            render_cumulative_doc("Live Intra-Seat Pre-Compaction & Multi-Generation Heritage"),
        )
    ):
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
        shift_file=written_shift,
        lineage_file=written_lineage,
        live_file=written_live,
        register_file=register_file,
        generation_count=len(prior_gen_order),
    )


def _load_seeded_generation_blocks(seed_files: Sequence[Path]) -> tuple[dict[str, str], list[str]]:
    """Read previously persisted `FORERSI_GEN_START..END` blocks from existing seat heritage files."""
    blocks: dict[str, str] = {}
    order: list[str] = []
    for seed_file in seed_files:
        if not seed_file.is_file():
            continue
        with suppress(OSError, UnicodeDecodeError):
            existing_md = seed_file.read_text(encoding="utf-8", errors="replace")
            for match in _LINEAGE_GEN_BLOCK_RE.finditer(existing_md):
                g_key, g_body = match.group(1).strip(), match.group(2).strip()
                if g_key and g_body:
                    if g_key not in blocks:
                        order.append(g_key)
                    blocks[g_key] = g_body
    return blocks, order


def _render_generation_heritage_block(
    gen_label: str,
    gen_files: Sequence[Path],
    *,
    is_human_chat_role: bool,
) -> str:
    """Render one noise-stripped generation block for human-conversational or state-machine roles."""
    files_tag = ", ".join(f"`{p}`" for p in gen_files)
    header = f"### Generation `{gen_label}` (transcripts: {files_tag})"
    if is_human_chat_role:
        g_spine, g_qa = extract_human_dialogue_heritage(gen_files)
        if not (g_spine or g_qa):
            return ""
        parts = [header]
        if g_spine:
            parts.extend(["#### Chronological User Requests", *g_spine])
        if g_qa:
            parts.extend(["#### Complete Visible User-Assistant Q&A & Actions", *g_qa])
        return "\n\n".join(parts).strip()
    g_steps = extract_settled_step_heritage(gen_files)
    return "\n\n".join([header, *g_steps]).strip() if g_steps else ""


def _render_immediate_shift_markdown(
    *,
    role_name: str,
    target_member: str,
    session_name: str,
    qualified_seat: str,
    imm_label: str,
    imm_files: Sequence[Path],
    is_human_chat_role: bool,
) -> str:
    """Render 100% uncapped immediate-predecessor shift heritage Markdown, or `""` when empty."""
    lines = [
        f"# Immediate Predecessor Shift Heritage (`{imm_label}` -> `{target_member}`)",
        f"- Seat: `{qualified_seat}` | Role: `{role_name}` | Session: `{session_name}`",
        "- Source transcripts (raw tool stdout/stderr stripped; 100% of visible Q&A or settled step conclusions preserved without byte or turn caps): "
        + ", ".join(f"`{p}`" for p in imm_files),
    ]
    if is_human_chat_role:
        u_spine, full_qa = extract_human_dialogue_heritage(imm_files)
        if not (u_spine or full_qa):
            return ""
        if u_spine:
            lines.extend(["## 1. Complete Chronological User Input Spine (Verbatim)", *u_spine])
        if full_qa:
            lines.extend(
                [
                    "## 2. Complete Visible User-Assistant Dialogue & Actions (100% Uncapped)",
                    *full_qa,
                ]
            )
        return "\n\n".join(lines).rstrip() + "\n"
    full_steps = extract_settled_step_heritage(imm_files)
    if not full_steps:
        return ""
    lines.extend(
        [
            "## Complete Settled Step Conclusions, Structured Submissions & Peer Notices (100% Uncapped)",
            *full_steps,
        ]
    )
    return "\n\n".join(lines).rstrip() + "\n"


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
                    if (
                        why
                        and (eid, " ".join(item.name.split()).lower()) not in seen_falsified_keys
                    ):
                        seen_falsified_keys.add((eid, " ".join(item.name.split()).lower()))
                        falsified_lines.append(f"- `#{eid}` ({item.name}): {why[:320]}")
    return node_lines, falsified_lines


def _atomic_write_markdown(target: Path, content: str) -> bool:
    """Atomically write private Markdown `content` to `target` via `<target>.tmp`."""
    with suppress(OSError):
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        tmp_path = target.with_suffix(".md.tmp")
        write_private_text(tmp_path, content)
        replace_path(tmp_path, target)
        return True
    return False


_FINAL_SHIFT_ENTRY_RE = re.compile(
    r"(?m)^(?:Settled step \d+:|Turn \d+ \(User\):|Latest user message still awaiting a prose reply before handoff:)"
)


def build_seat_heritage_handoff_lines(bundle: SeatHeritageBundle) -> tuple[str, ...]:
    """Render uncapped Turn-1 handoff lines for on-disk 4D seat heritage archives.

    Inlines the immediate predecessor's complete final settled exchange or step conclusion without
    byte or line truncation while pointing to the uncapped `shift_heritage.md`,
    `lineage_heritage.md` (with per-generation `Lstart-Lend` spans), and seat working register.
    """
    rows: list[str] = []
    if bundle.shift_file is not None and bundle.shift_file.is_file():
        shift_lines, shift_bytes, final_entry = _extract_final_shift_entry(bundle.shift_file)
        rows.append(
            f"- Dimension 1 (Immediate Predecessor 100% Lossless Shift Archive on disk, "
            f"{shift_lines} lines, {shift_bytes:,} bytes; inspect earlier turns via `rg` or "
            f"`read_file` line ranges as needed): `{bundle.shift_file}`"
        )
        if final_entry:
            indented_entry = "\n".join(
                f"    {line}" if line.strip() else "" for line in final_entry.splitlines()
            )
            rows.append(
                "  * Predecessor final settled conclusion / visible exchange (100% uncapped):\n"
                f"{indented_entry}"
            )

    if bundle.lineage_file is not None and bundle.lineage_file.is_file():
        lin_lines, lin_bytes, gen_spans = _inspect_lineage_generation_spans(bundle.lineage_file)
        span_clause = f"; generation spans: {', '.join(gen_spans)}" if gen_spans else ""
        rows.append(
            f"- Dimension 2 (Cumulative Multi-Generation Lineage Archive across "
            f"{max(1, bundle.generation_count)} shift(s), {lin_lines} lines, {lin_bytes:,} bytes"
            f"{span_clause}): `{bundle.lineage_file}`"
        )

    if bundle.register_file is not None and bundle.register_file.is_file():
        rows.append(
            f"- Dimension 3 (Seat-Persistent Live Working Register on disk): `{bundle.register_file}`"
        )

    return tuple(rows)


def build_compaction_heritage_lines(agent: BaseAgent) -> tuple[str, ...]:
    """Render uncapped 4D re-anchor lines after intra-seat context compaction.

    Surfaces Dimension 1 (pre-compaction live archive path + uncapped final settled step conclusion
    or visible Q&A), Dimension 2 (cross-generation `Lstart-Lend` spans), Dimension 3 (persistent
    seat working register path), and Dimension 4 (session ecosystem & reference files on disk)
    with zero byte or line truncation.
    """
    if agent.role_name == "Checker":
        return ()

    session_dir = agent.base_workflow.session_directory.expanduser().resolve()
    target_session_dir = agent.resolve_operator_intent_session_dir()
    wg_name = agent.workgroup.workgroup_name
    live_file = live_heritage_path(session_dir, wg_name, agent.agent_name)
    if not live_file.is_file():
        with suppress(OSError, sqlite3.Error, ValueError):
            refreshed = refresh_seat_live_heritage(agent)
            if refreshed is not None:
                live_file = refreshed
    shift_file = shift_heritage_path(session_dir, wg_name, agent.agent_name)
    lineage_file = lineage_heritage_path(session_dir, wg_name, agent.agent_name)

    rows: list[str] = []
    primary_archive = (
        live_file if live_file.is_file() else (shift_file if shift_file.is_file() else None)
    )
    if primary_archive is not None:
        arch_lines, arch_bytes, final_entry = _extract_final_shift_entry(primary_archive)
        rows.append(
            f"- Dimension 1 (Pre-Compaction 100% Lossless Live Heritage Archive on disk, "
            f"{arch_lines} lines, {arch_bytes:,} bytes; inspect earlier turns via `rg` or "
            f"`read_file` line ranges as needed): `{primary_archive}`"
        )
        if final_entry:
            indented_entry = "\n".join(
                f"    {line}" if line.strip() else "" for line in final_entry.splitlines()
            )
            rows.append(
                "  * Pre-compaction final settled conclusion / visible exchange (100% uncapped):\n"
                f"{indented_entry}"
            )

    span_source = (
        live_file if live_file.is_file() else (lineage_file if lineage_file.is_file() else None)
    )
    if span_source is not None:
        lin_lines, lin_bytes, gen_spans = _inspect_lineage_generation_spans(span_source)
        if gen_spans or lineage_file.is_file():
            span_clause = f"; generation spans: {', '.join(gen_spans)}" if gen_spans else ""
            extra_lineage = (
                f" (cumulative shift archive: `{lineage_file}`)"
                if lineage_file.is_file() and lineage_file != span_source
                else ""
            )
            rows.append(
                f"- Dimension 2 (Cross-Generation & Intra-Seat Lineage Archive on disk, "
                f"{lin_lines} lines, {lin_bytes:,} bytes{span_clause}): "
                f"`{span_source}`{extra_lineage}"
            )

    reg_file = agent.persistent_register_path()
    if reg_file is not None and reg_file.is_file():
        rows.append(
            f"- Dimension 3 (Seat-Persistent Live Working Register on disk, also included in full below): `{reg_file}`"
        )

    ecosystem_paths: list[Path] = []
    for rel_doc in (
        "shared/operator_intent.md",
        "shared/codebase_hotspots.md",
        "explorations/frontier_brief.md",
        "knowledge/index.md",
        "shared/target_profile.md",
        "shared/experiment_runbook.md",
    ):
        cand = (target_session_dir / rel_doc).resolve()
        if cand.is_file() and cand not in ecosystem_paths:
            ecosystem_paths.append(cand)
    for ref_path in agent.compaction_reanchor_paths():
        resolved_ref = ref_path.resolve()
        if (
            resolved_ref.is_file()
            and resolved_ref not in ecosystem_paths
            and resolved_ref not in (primary_archive, lineage_file, reg_file)
        ):
            ecosystem_paths.append(resolved_ref)
    if ecosystem_paths:
        rows.append(
            "- Dimension 4 (Lossless Session Ecosystem & Reference Files on disk, open targeted sections on demand): "
            + ", ".join(f"`{p}`" for p in ecosystem_paths)
        )
    return tuple(rows)


def _extract_final_shift_entry(shift_file: Path) -> tuple[int, int, str]:
    """Return `(line_count, byte_size, uncapped_final_entry)` from `shift_file` or `live_file`."""
    try:
        raw_bytes = shift_file.read_bytes()
    except OSError:
        return 0, 0, ""
    text = raw_bytes.decode("utf-8", errors="replace")
    lines = text.splitlines()

    def clean_tail(raw_entry: str) -> str:
        return re.sub(r"\n*<!--\s*FORERSI_GEN_END:[^\n>]*-->\s*$", "", raw_entry).strip()

    turn_matches = list(re.finditer(r"(?m)^(?:Settled step \d+:|Turn \d+ \(User\):)", text))
    if turn_matches:
        return len(lines), len(raw_bytes), clean_tail(text[turn_matches[-1].start() :])
    fallback_matches = list(_FINAL_SHIFT_ENTRY_RE.finditer(text))
    if fallback_matches:
        return len(lines), len(raw_bytes), clean_tail(text[fallback_matches[-1].start() :])
    section_parts = re.split(r"(?m)^##\s+[^\n]+\n?", text)
    if len(section_parts) >= 2 and section_parts[-1].strip():
        return len(lines), len(raw_bytes), clean_tail(section_parts[-1])
    body_lines = [
        ln.rstrip()
        for ln in lines
        if ln.strip()
        and not ln.lstrip().startswith(("#", "<!--", "- Seat:", "- Source transcripts"))
    ]
    return len(lines), len(raw_bytes), clean_tail("\n".join(body_lines))


def _inspect_lineage_generation_spans(lineage_file: Path) -> tuple[int, int, list[str]]:
    """Return `(line_count, byte_size, ['gen@Lstart-Lend', ...])` from `lineage_file`."""
    try:
        raw_bytes = lineage_file.read_bytes()
    except OSError:
        return 0, 0, []
    lines = raw_bytes.decode("utf-8", errors="replace").splitlines()
    starts: dict[str, int] = {}
    spans: list[tuple[str, int, int]] = []
    for lineno, raw_line in enumerate(lines, 1):
        stripped = raw_line.strip()
        if stripped.startswith("<!-- FORERSI_GEN_START:") and stripped.endswith("-->"):
            gen = stripped.removeprefix("<!-- FORERSI_GEN_START:").removesuffix("-->").strip()
            if gen:
                starts[gen] = lineno
        elif stripped.startswith("<!-- FORERSI_GEN_END:") and stripped.endswith("-->"):
            gen = stripped.removeprefix("<!-- FORERSI_GEN_END:").removesuffix("-->").strip()
            if gen and gen in starts:
                spans.append((gen, starts.pop(gen), lineno))
    shown = spans[-6:]
    formatted = [f"`{gen.rsplit('/', 1)[-1]}` `L{s}-L{e}`" for gen, s, e in shown]
    if len(spans) > len(shown):
        formatted.insert(0, f"+{len(spans) - len(shown)} earlier")
    return len(lines), len(raw_bytes), formatted
