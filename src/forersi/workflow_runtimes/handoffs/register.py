# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner disk persistence and recovery for seat working registers and intent delivery.

Owns two per-seat runtime persistence boundaries across all four CLI harnesses (`codex`,
`claude_code`, `antigravity`, `pi`):
  - `<session>/runtime/registers/<seat>.md`: off-lock projection plus locked in-place overwrites
    preserving the seat-owned scratchpad block, `kick_and_respawn` archival/reset, header
    staleness checks, and KV-cache-safe full vs compact tail reminders.
  - `<session>/runtime/intent_delivery/<member>.json`: Pydantic-validated per-conversation
    `shared/operator_intent.md` delivery watermarks with JSONL transcript fallback recovery.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError

from forersi.agent_runtimes.usage.store import encode_member_stem
from forersi.agent_runtimes.usage.transcript_heritage import (
    resolve_heritage_transcript_paths,
    resolve_logical_seat_identity,
)
from forersi.config import WorkflowConfig
from forersi.utils.paths import exclusive_file_lock, write_private_text
from forersi.utils.prompt_renderer import format_human_kv, format_human_list
from forersi.workflow_runtimes.exploration_pool import (
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
    ExplorationItem,
    ExplorationPool,
    task_state,
)
from forersi.workflow_runtimes.handoffs.intent_projection import (
    OPERATOR_INTENT_CONTEXT_HEADING,
    OPERATOR_INTENT_DELTA_HEADING,
    build_operator_intent_pointer_lines,
    is_charter_block_heading,
    read_latest_task_submission,
    read_operator_intent_block_signatures,
    read_operator_intent_note_signatures,
    read_operator_intent_snapshot,
    split_intent_sections,
    strip_duplicate_intent_boilerplate,
)
from forersi.workflow_runtimes.handoffs.register_projection import (
    WorkingRegisterSnapshot,
    collect_knowledge_anchor_lines,
    collect_pool_register_state,
    format_register_live_focus_line,
    format_working_register_reminder,
    match_sensitive_principle_paths,
    render_compact_working_register_pointer,
    render_working_register_body,
    resolve_register_target_session,
)
from forersi.workflow_runtimes.knowledge.shared_docs import (
    OPERATOR_INTENT_FILENAME,
    SHARED_DIR_NAME,
    count_cached_corpus_entries,
)
from forersi.workflow_runtimes.monitoring.telemetry_snapshot import resolve_cache_subdirs
from forersi.workflow_runtimes.standards import PrincipleTopic

__all__ = [
    "SEAT_SCRATCHPAD_HEADING",
    "WORKING_REGISTER_FILENAME",
    "OperatorIntentDeliveryState",
    "append_working_register_reminder",
    "archive_and_clear_seat_scratchpad",
    "build_and_persist_working_register",
    "clear_operator_intent_delivery",
    "extract_live_probe_commands",
    "persist_operator_intent_delivery",
    "read_task_goal_and_constraints",
    "restore_operator_intent_delivery",
    "working_register_path",
]

WORKING_REGISTER_FILENAME = "working_register.md"
SEAT_SCRATCHPAD_HEADING = "## Persistent Seat Scratchpad & Suspended Branches"
_SEAT_SCRATCHPAD_DIVIDER = "<!-- FORERSI_SEAT_SCRATCHPAD_BELOW -->"
_SEAT_SCRATCHPAD_PLACEHOLDER = (
    "<!-- Seat-owned persistent notes: edit below this marker to keep suspended branches, "
    "deferred leads, and unfinished hypotheses across steps and -2/-3 shifts. -->"
)

_WORKING_REGISTERS_DIR_NAME = "registers"
_INTENT_DELIVERY_DIRNAME = "intent_delivery"
_MEMBER_SLUG_SANITIZE_RE = re.compile(r"[^A-Za-z0-9_.-]+")
_PROBE_CMD_RE = re.compile(
    r"`((?:[A-Z_][A-Z0-9_]*=\S+\s+)*(?:uv\s+run|pytest|python3?|bash|sh|mpirun|torchrun|cargo|forersi|\./\S+)[^`\n]{1,200})`"
    r"|(?:^|\n)\s*(?:\$\s*)?((?:[A-Z_][A-Z0-9_]*=\S+\s+)*(?:uv\s+run|pytest|python3?|bash|sh|mpirun|torchrun|cargo|forersi|\./\S+)[^\n]{1,200})",
)
_PROBE_CMD_LEADING_RE = re.compile(
    r"^(?:[A-Z_][A-Z0-9_]*=\S+\s+)*(?:uv\s+run|pytest|python3?|bash|sh|mpirun|torchrun|cargo|forersi|\./\S+)(?:\s|$)"
)
_DELIVERED_INTENT_SOURCE_RE = re.compile(
    r"^- Source:\s+`[^`\n]+`\s+\((?:revision=(\d+),\s+)?sha256=`([0-9a-f]{16})`",
    re.MULTILINE,
)
_CHARTER_REV_HEADING_RE = re.compile(
    r"Task requirements \(revision #(\d+)\)|Updated goal \(`rev #\d+ -> #(\d+)`\)",
    re.IGNORECASE,
)
_DELIVERED_INTENT_POINTER_RE = re.compile(
    r"^- Task requirements\s+\(`[^`\n]*operator_intent\.md`,\s*(?:revision=(\d+),\s*)?"
    r"sha256=`([0-9a-f]{16})`,\s*[\d,]+\s+bytes(?:;\s+latest entry\s+`([^\n]+?)`)?\):\s+"
    r"(?:delivered in full|summary delivered)",
    re.MULTILINE,
)
_FULL_WORKING_REGISTER_SECTION_MARKER = (
    "\n## Verified Fast Probes, Code Footprint & Primary Research Anchors\n"
)
_STANDARD_WORKING_REGISTER_HEADINGS = frozenset(
    {
        "1. Task Goal, Requirements & Invariants",
        "2. Recent Task & Watchdog Notes",
        "Agent / Maintainer Live Scratch Register",
        "Persistent Seat Scratchpad & Suspended Branches",
        "Verified Fast Probes, Code Footprint & Primary Research Anchors",
        "Recently Falsified Dead Ends (Do Not Repeat)",
        "Mandatory Self-Verification Standards on Disk (Full Modules, Callers, Rendered Prompts & Raw Outputs Beyond `git diff`)",
    }
)


@dataclass(frozen=True, slots=True)
class OperatorIntentDeliveryState:
    """Single-owner persisted `shared/operator_intent.md` delivery watermark for one active conversation."""

    digest: str = ""
    delivered_blocks: tuple[str, ...] = ()
    delivered_task_revision: int = 0
    seen_note_blocks: tuple[str, ...] = ()


class _PersistedIntentDeliveryRecord(BaseModel):
    """Pydantic boundary schema for `<session>/runtime/intent_delivery/<member>.json`.

    Distinguishes missing legacy fields (`None`) from explicit empty lists (`()`) written when a
    non-Coordinator seat received a compact Turn-1 summary.
    """

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    conversation_key: str = ""
    transcript_tokens: tuple[str, ...] = ()
    delivered_digest: str = ""
    delivered_blocks: tuple[str, ...] | None = None
    delivered_task_revision: StrictInt = Field(default=0, ge=0)
    seen_note_blocks: tuple[str, ...] | None = None


# ------------------------------------------------------------------
# Live Working Register paths, lightweight disk readers, and persistence
# ------------------------------------------------------------------


def working_register_path(session_directory: Path, active_member: str | None = None) -> Path:
    """Return `<session>/runtime/registers/<seat>.md` canonicalized by logical seat across `-1..-k` shifts.

    Called by `base_agent`, `history`, `forersi-maintain`, and `register` persistence helpers.
    Falls back to `<session>/runtime/working_register.md` when no active member is specified.
    """
    runtime_dir = session_directory.expanduser().resolve() / WorkflowConfig.RUNTIME_DIR_NAME
    if active_member and active_member.strip():
        raw_member = active_member.strip().strip("/")
        if "/" in raw_member:
            workgroup, _, short_name = raw_member.partition("/")
            _, qualified_seat, _ = resolve_logical_seat_identity(workgroup, short_name)
        else:
            qualified_seat, _, _ = resolve_logical_seat_identity("", raw_member)
        if slug := _MEMBER_SLUG_SANITIZE_RE.sub("--", qualified_seat).strip("-"):
            return runtime_dir / _WORKING_REGISTERS_DIR_NAME / f"{slug}.md"
    return runtime_dir / WORKING_REGISTER_FILENAME


def extract_live_probe_commands(shared_dir: Path) -> list[str]:
    """Extract runnable probe and benchmark commands from `target_profile.md` and `experiment_runbook.md`.

    Called by `briefing.extract_probe_and_cache_anchors` and `build_and_persist_working_register`.
    """
    commands: list[str] = []
    seen: set[str] = set()
    for doc_name in ("target_profile.md", "experiment_runbook.md"):
        text = _read_text_quiet(shared_dir / doc_name)
        for match in _PROBE_CMD_RE.finditer(text):
            cmd = (match.group(1) or match.group(2) or "").strip()
            if (
                cmd
                and (" " in cmd or "/" in cmd)
                and not cmd.endswith((".", ",", ":", ";"))
                and _PROBE_CMD_LEADING_RE.match(cmd) is not None
                and cmd not in seen
            ):
                seen.add(cmd)
                commands.append(f"`{doc_name}`: `{cmd}`")
                if len(commands) >= 8:
                    return commands
    return commands


def read_task_goal_and_constraints(session_dir: Path) -> tuple[str, list[str]]:
    """Read the latest `TaskRevision` goal and stop conditions without duplicating `operator_intent.md`.

    Called by `briefing`, `history`, and `build_and_persist_working_register`.
    """
    if (loaded := read_latest_task_submission(session_dir)) is None:
        return "", []
    _, submission = loaded
    intent_exists = (session_dir / SHARED_DIR_NAME / OPERATOR_INTENT_FILENAME).is_file()
    goal = "" if intent_exists else " ".join(str(submission.get("goal") or "").split())
    details: list[str] = []
    if isinstance(constraints := submission.get("constraints"), Mapping):
        if isinstance(stops := constraints.get("stop_conditions"), list) and stops:
            clean_stops = [
                " ".join(str(item).split())
                for item in stops
                if item is not None and str(item).strip()
            ]
            if clean_stops:
                details.append(f"- Stop conditions: {format_human_list(clean_stops)}")
        if (
            not intent_exists
            and isinstance(common := constraints.get("common_constraints"), Mapping)
            and common
        ):
            details.append(f"- Common invariants: {format_human_kv(common)}")
    return goal, details


def build_and_persist_working_register(
    session_directory: Path,
    *,
    target_session_directory: Path | None = None,
    active_step: str | None = None,
    active_member: str | None = None,
    compaction_events: int = 0,
    compaction_reanchor_due: bool = False,
    latest_steers: Sequence[str] = (),
    dynamic_sections: Sequence[tuple[str, Sequence[str]]] = (),
    touched_paths: Sequence[str | Path] = (),
    planned_paths: Sequence[str | Path] = (),
    active_workspace: Path | None = None,
    repository_root: Path | None = None,
    default_topics: Sequence[PrincipleTopic] = (),
    items: Sequence[ExplorationItem] | None = None,
) -> tuple[str, tuple[Path, ...]]:
    """Project live truths off-lock and atomically overwrite `<session>/runtime/registers/<seat>.md`.

    Called by `append_working_register_reminder` and `history.persist_rotation_seat_heritage`.
    Returns `(rendered_markdown, matched_reanchor_paths)`.

    Persistence flow:
        read SQLite / footprint / knowledge / cache (unlocked) --> build WorkingRegisterSnapshot
          --> acquire exclusive_file_lock(<seat>.md.lock)
          --> single read of existing <seat>.md to preserve seat scratchpad notes
          --> write_private_text(<seat>.md) --> release lock
    """
    resolved = session_directory.expanduser().resolve()
    target_session = resolve_register_target_session(resolved, target_session_directory)

    if items is not None:
        resolved_items = list(items)
    else:
        resolved_items = []
        if (target_session / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME).is_file():
            with suppress(OSError, sqlite3.Error, ValueError):
                resolved_items = ExplorationPool(target_session, read_only=True).list()

    goal, constraint_lines = read_task_goal_and_constraints(target_session)
    target_has_intent = (target_session / SHARED_DIR_NAME / OPERATOR_INTENT_FILENAME).is_file()
    is_attached_subworkflow = (
        resolved != target_session
        and resolved.parent.name == WorkflowConfig.SUBWORKFLOWS_DIR_NAME
        and len(resolved.parents) >= 2
        and resolved.parents[1] == target_session
    )
    if (
        not goal
        and target_session != resolved
        and not (is_attached_subworkflow and target_has_intent)
    ):
        goal, local_constraints = read_task_goal_and_constraints(resolved)
        if not constraint_lines:
            constraint_lines = local_constraints

    intent_ptr = tuple(
        dict.fromkeys(
            (
                *(
                    build_operator_intent_pointer_lines(resolved)
                    if target_session != resolved
                    else ()
                ),
                *build_operator_intent_pointer_lines(target_session),
            )
        )
    )
    dead_ends, footprint_lines, resolved_ws = collect_pool_register_state(
        target_session, resolved_items, active_workspace_override=active_workspace
    )
    lit_dir, repos_dir = resolve_cache_subdirs(target_session)
    papers_n, repos_n = count_cached_corpus_entries(
        literature_dir=lit_dir, repos_dir=repos_dir, session_dir=target_session
    )
    worktree_notes = ""
    if (
        resolved_ws is not None
        and (wt_reg := resolved_ws / ".git" / "forersi_register.md").is_file()
        and (raw_note := _read_text_quiet(wt_reg).strip())
    ):
        worktree_notes = f"Source `{wt_reg}`:\n{raw_note}"

    reanchor_paths = match_sensitive_principle_paths(
        touched_paths,
        planned_paths=planned_paths,
        repository_root=repository_root
        or (resolved_ws if resolved_ws and (resolved_ws / "docs").is_dir() else None),
        compacted=compaction_reanchor_due,
        default_topics=default_topics,
    )
    snapshot = WorkingRegisterSnapshot(
        focus_line=format_register_live_focus_line(
            resolved,
            active_member=active_member,
            active_step=active_step,
            compaction_events=compaction_events,
            compaction_reanchor_due=compaction_reanchor_due,
        ),
        goal=goal,
        constraint_lines=tuple(constraint_lines),
        intent_pointer_lines=intent_ptr,
        latest_steers=tuple(s.strip() for s in latest_steers if s and s.strip()),
        dynamic_sections=tuple(
            (title.strip(), tuple(r.rstrip() for r in rows if r and r.strip()))
            for title, rows in dynamic_sections
            if title.strip() and any(r and r.strip() for r in rows)
        ),
        worktree_notes=worktree_notes,
        probe_commands=tuple(extract_live_probe_commands(target_session / SHARED_DIR_NAME)),
        footprint_lines=tuple(footprint_lines),
        knowledge_anchor_lines=tuple(
            collect_knowledge_anchor_lines(resolved_session=resolved, target_session=target_session)
        ),
        literature_dir=lit_dir,
        literature_count=papers_n,
        repos_dir=repos_dir,
        repos_count=repos_n,
        dead_ends=tuple(dead_ends),
        reanchor_paths=reanchor_paths,
    )
    body_markdown = render_working_register_body(snapshot)

    # Stage: hold exclusive file lock strictly around scratchpad preservation and atomic write.
    reg_file = working_register_path(resolved, active_member)
    branchless_sidecar = _is_branchless_sidecar_member(active_member)
    with exclusive_file_lock(reg_file.with_suffix(f"{reg_file.suffix}.lock")):
        preserved_scratchpad = _extract_preserved_scratchpad_notes(_read_text_quiet(reg_file))
        rendered = (
            body_markdown.rstrip() + "\n"
            if branchless_sidecar and not preserved_scratchpad
            else _attach_seat_scratchpad(body_markdown, notes=preserved_scratchpad)
        )
        write_private_text(reg_file, rendered)
    return rendered, reanchor_paths


def archive_and_clear_seat_scratchpad(
    session_directory: Path,
    active_member: str | None = None,
    *,
    reason: str = "",
    archive_prefix: str = "kick",
) -> Path | None:
    """Archive non-empty seat scratchpad notes and reset the scratchpad block cleanly.

    Called on directional resets (`archive_prefix="kick"`), stateless sidecar shift rotations
    (`archive_prefix="shift"`), and periodic Watchdog reflections (`archive_prefix="reflection"`).
    Holds `<seat>.md.lock` across read, archive, and reset.
    """
    reg_file = working_register_path(session_directory, active_member)
    if not reg_file.is_file():
        return None
    clean_prefix = _MEMBER_SLUG_SANITIZE_RE.sub("-", archive_prefix.strip()).strip("-") or "kick"
    branchless_sidecar = _is_branchless_sidecar_member(active_member)
    with exclusive_file_lock(reg_file.with_suffix(f"{reg_file.suffix}.lock")):
        top_half, notes = _split_register_scratchpad(_read_text_quiet(reg_file))
        archive_path: Path | None = None
        if notes:
            seq = (
                len(list(reg_file.parent.glob(f"{reg_file.stem}.{clean_prefix}-*.archived.md"))) + 1
            )
            archive_path = reg_file.with_name(f"{reg_file.stem}.{clean_prefix}-{seq}.archived.md")
            title_suffix = (
                "Before Kick Respawn"
                if clean_prefix == "kick"
                else f"At {clean_prefix.capitalize()} Boundary"
            )
            header = (
                f"# Archived Seat Scratchpad {title_suffix} (`{active_member or reg_file.stem}`)\n"
                f"- Reason: {reason.strip() or 'boundary_reset'}\n\n"
            )
            try:
                write_private_text(archive_path, header + notes + "\n")
            except OSError as error:
                logger.warning("Failed to archive seat scratchpad to {}: {}", archive_path, error)
                return None
        try:
            cleared_text = (
                top_half.rstrip() + "\n"
                if branchless_sidecar
                else _attach_seat_scratchpad(top_half, notes="")
            )
            write_private_text(reg_file, cleared_text)
        except OSError as error:
            logger.warning("Failed to clear seat scratchpad in {}: {}", reg_file, error)
    return archive_path


def append_working_register_reminder(
    prompt: str,
    session_directory: Path,
    *,
    target_session_directory: Path | None = None,
    active_step: str | None = None,
    active_member: str | None = None,
    compaction_events: int = 0,
    compaction_reanchor_due: bool = False,
    latest_steers: Sequence[str] = (),
    dynamic_sections: Sequence[tuple[str, Sequence[str]]] = (),
    touched_paths: Sequence[str | Path] = (),
    planned_paths: Sequence[str | Path] = (),
    active_workspace: Path | None = None,
    repository_root: Path | None = None,
    default_topics: Sequence[PrincipleTopic] = (),
    items: Sequence[ExplorationItem] | None = None,
) -> str:
    """Refresh `<seat>.md` when stale and append or upgrade a full re-anchor or compact pointer tail.

    Called by `turn_anchoring` and every built-in workflow step-prompt builder.

    Tail update flow:
        existing register heading in prompt?
          +-- already full or no full upgrade needed --> return prompt unchanged
          +-- upgrade compact -> full               --> strip old tail, restore disk dynamic sections
        stale header / full / dynamic / touched?
          +-- yes --> build_and_persist_working_register(<seat>.md)
          +-- no  --> skip disk write
        render tail (full on compaction/steer; compact pointer otherwise) --> append reminder
    """
    needs_full_register = compaction_reanchor_due or any(s and s.strip() for s in latest_steers)
    base_prompt = prompt
    effective_dynamic = dynamic_sections
    heading = WorkflowConfig.WORKING_REGISTER_HEADING
    if heading in prompt:
        heading_pos = prompt.rfind(heading)
        if not needs_full_register or _FULL_WORKING_REGISTER_SECTION_MARKER in prompt[heading_pos:]:
            return prompt
        base_prompt = prompt[:heading_pos].rstrip()
        if not effective_dynamic:
            effective_dynamic = _extract_persisted_dynamic_sections(
                working_register_path(session_directory, active_member)
            )

    resolved_session = session_directory.expanduser().resolve()
    reg_file = working_register_path(resolved_session, active_member)
    expected_focus_line = format_register_live_focus_line(
        resolved_session,
        active_member=active_member,
        active_step=active_step,
        compaction_events=compaction_events,
        compaction_reanchor_due=compaction_reanchor_due,
    )
    has_dynamic_update = any(
        title.strip() and any(row and row.strip() for row in rows)
        for title, rows in effective_dynamic
    )
    should_refresh_disk = (
        needs_full_register
        or has_dynamic_update
        or bool(touched_paths or planned_paths)
        or _register_header_is_stale(reg_file, expected_focus_line=expected_focus_line)
    )
    if should_refresh_disk:
        register_md, reanchor_paths = build_and_persist_working_register(
            resolved_session,
            target_session_directory=target_session_directory,
            active_step=active_step,
            active_member=active_member,
            compaction_events=compaction_events,
            compaction_reanchor_due=compaction_reanchor_due,
            latest_steers=latest_steers,
            dynamic_sections=effective_dynamic,
            touched_paths=touched_paths,
            planned_paths=planned_paths,
            active_workspace=active_workspace,
            repository_root=repository_root,
            default_topics=default_topics,
            items=items,
        )
    else:
        register_md, reanchor_paths = "", ()

    tail_body = (
        register_md
        if needs_full_register
        else render_compact_working_register_pointer(
            resolved_session,
            register_file=reg_file,
            scratchpad_heading=(
                "" if _is_branchless_sidecar_member(active_member) else SEAT_SCRATCHPAD_HEADING
            ),
            target_session_directory=target_session_directory,
            active_step=active_step,
            active_member=active_member,
            compaction_events=compaction_events,
            dynamic_sections=effective_dynamic,
        )
    )
    reminder = format_working_register_reminder(
        tail_body,
        reanchor_paths=reanchor_paths,
        require_self_read=bool(compaction_reanchor_due or touched_paths or planned_paths),
        compacted=compaction_reanchor_due,
        compaction_events=compaction_events,
    )
    if not reminder:
        return base_prompt
    return f"{base_prompt.rstrip()}\n\n{reminder}" if base_prompt.strip() else reminder


# ------------------------------------------------------------------
# Per-conversation `operator_intent.md` delivery persistence & recovery
# ------------------------------------------------------------------


def persist_operator_intent_delivery(
    session_directory: Path,
    workgroup_name: str,
    agent_name: str,
    *,
    delivered_digest: str,
    delivered_blocks: Sequence[str],
    delivered_task_revision: int = 0,
    seen_note_blocks: Sequence[str] = (),
    conversation_key: str = "",
    transcript_files: Sequence[Path] = (),
) -> None:
    """Persist the exact `OperatorIntentDeliveryState` accepted by an active conversation.

    Called by `turn_anchoring.commit_delivered_operator_intent` and `restore_operator_intent_delivery`.
    Writes atomically under `<member>.json.lock`.
    """
    if not (clean_digest := delivered_digest.strip()):
        return
    target = _intent_delivery_ledger_path(session_directory, workgroup_name, agent_name)
    record = _PersistedIntentDeliveryRecord(
        conversation_key=conversation_key.strip(),
        transcript_tokens=_transcript_identity_tokens(transcript_files),
        delivered_digest=clean_digest,
        delivered_blocks=tuple(sig for sig in delivered_blocks if isinstance(sig, str) and sig),
        delivered_task_revision=max(0, int(delivered_task_revision)),
        seen_note_blocks=tuple(sig for sig in seen_note_blocks if isinstance(sig, str) and sig),
    )
    with suppress(OSError):
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with exclusive_file_lock(target.with_suffix(".json.lock")):
            write_private_text(target, record.model_dump_json() + "\n")


def clear_operator_intent_delivery(
    session_directory: Path,
    workgroup_name: str,
    agent_name: str,
) -> None:
    """Clear persisted intent-delivery state when a member archives or resets its conversation."""
    with suppress(OSError):
        _intent_delivery_ledger_path(session_directory, workgroup_name, agent_name).unlink(
            missing_ok=True
        )


def restore_operator_intent_delivery(
    session_directory: Path,
    workgroup_name: str,
    agent_name: str,
    *,
    intent_session_dir: Path,
    conversation_key: str = "",
    transcript_files: Sequence[Path] = (),
) -> OperatorIntentDeliveryState:
    """Restore the single-owner `OperatorIntentDeliveryState` for an active saved conversation.

    Called by `base_agent.hydrate_operator_intent_delivery_if_needed` on resume.

    Recovery flow:
        validate <member>.json with _PersistedIntentDeliveryRecord
          +-- digest & conversation/transcript tokens match --> backfill missing legacy fields --> return
          +-- missing/mismatched --> scan active JSONL (preferring transcript_full.jsonl)
                +-- digest found --> persist ledger cache --> return
                +-> none found   --> return empty OperatorIntentDeliveryState()
    """
    ledger_path = _intent_delivery_ledger_path(session_directory, workgroup_name, agent_name)
    active_tokens = set(_transcript_identity_tokens(transcript_files))
    clean_conv = conversation_key.strip()

    if ledger_path.is_file():
        with suppress(OSError, UnicodeDecodeError, ValidationError):
            record = _PersistedIntentDeliveryRecord.model_validate_json(
                ledger_path.read_text(encoding="utf-8")
            )
            saved_tokens = set(record.transcript_tokens)
            matches_id = (
                bool(
                    clean_conv and record.conversation_key and clean_conv == record.conversation_key
                )
                or bool(
                    active_tokens and saved_tokens and not active_tokens.isdisjoint(saved_tokens)
                )
                or (
                    not clean_conv
                    and not record.conversation_key
                    and not active_tokens
                    and not saved_tokens
                )
            )
            if record.delivered_digest and matches_id:
                blocks = record.delivered_blocks or ()
                seen_notes = record.seen_note_blocks or ()
                saved_rev = record.delivered_task_revision
                if (
                    record.delivered_blocks is None
                    or record.seen_note_blocks is None
                    or saved_rev == 0
                ):
                    snap = read_operator_intent_snapshot(intent_session_dir)
                    if snap.digest and record.delivered_digest == snap.digest:
                        if record.delivered_blocks is None:
                            blocks = read_operator_intent_block_signatures(snap.full_text)
                        if record.seen_note_blocks is None:
                            seen_notes = read_operator_intent_note_signatures(snap.full_text)
                        if saved_rev == 0:
                            saved_rev, _ = task_state.read_latest_task_revision_with_number(
                                intent_session_dir
                            )
                return OperatorIntentDeliveryState(
                    digest=record.delivered_digest,
                    delivered_blocks=blocks,
                    delivered_task_revision=saved_rev,
                    seen_note_blocks=seen_notes,
                )

    if transcript_files:
        recovered = _extract_delivered_intent_from_transcript(
            transcript_files[-1], intent_session_dir=intent_session_dir
        )
        if recovered.digest:
            persist_operator_intent_delivery(
                session_directory,
                workgroup_name,
                agent_name,
                delivered_digest=recovered.digest,
                delivered_blocks=recovered.delivered_blocks,
                delivered_task_revision=recovered.delivered_task_revision,
                seen_note_blocks=recovered.seen_note_blocks,
                conversation_key=clean_conv,
                transcript_files=transcript_files,
            )
            return recovered
    return OperatorIntentDeliveryState()


# ------------------------------------------------------------------
# Internal scratchpad parsing, staleness checks, and JSONL fallback recovery
# ------------------------------------------------------------------


def _is_branchless_sidecar_member(active_member: str | None) -> bool:
    """Return `True` for disk-backed sidecar seats (`Watchdog`, `Knowledge`) that own no code branches."""
    if not active_member or not active_member.strip():
        return False
    raw = active_member.strip().lower()
    wg, _, agent = raw.partition("/")
    short = agent or wg
    return wg in ("watchdogs", "knowledge") or short.startswith(("watchdog", "knowledge"))


def _read_text_quiet(path: Path) -> str:
    """Read UTF-8 text from `path`, returning `""` if missing or unreadable."""
    if not path.is_file():
        return ""
    with suppress(OSError, UnicodeDecodeError):
        return path.read_text(encoding="utf-8", errors="replace")
    return ""


def _split_register_scratchpad(raw_text: str) -> tuple[str, str]:
    """Split `<seat>.md` into `(managed_top_half, cleaned_seat_scratchpad_notes)`."""
    if not raw_text.strip():
        return "", ""
    if _SEAT_SCRATCHPAD_DIVIDER in raw_text:
        top_half, tail = raw_text.split(_SEAT_SCRATCHPAD_DIVIDER, 1)
    elif SEAT_SCRATCHPAD_HEADING in raw_text:
        top_half, tail = raw_text.split(SEAT_SCRATCHPAD_HEADING, 1)
    else:
        return raw_text, ""
    cleaned_lines = [
        line.rstrip()
        for line in tail.splitlines()
        if line.strip() not in (SEAT_SCRATCHPAD_HEADING, _SEAT_SCRATCHPAD_PLACEHOLDER)
    ]
    return top_half, "\n".join(cleaned_lines).strip()


def _extract_preserved_scratchpad_notes(raw_text: str) -> str:
    """Combine bottom scratchpad notes and any manual inline scratch register notes."""
    top_half, bottom_notes = _split_register_scratchpad(raw_text)
    inline_notes: list[str] = []
    if top_half.strip():
        for chunk in re.split(r"(?m)^##\s+", top_half)[1:]:
            head, _, body = chunk.partition("\n")
            if head.strip() == "Agent / Maintainer Live Scratch Register":
                cleaned_body = body.strip()
                if cleaned_body and not cleaned_body.startswith("Source `"):
                    inline_notes.append(cleaned_body)
    joined_inline = "\n\n".join(inline_notes).strip()
    if bottom_notes and joined_inline and joined_inline not in bottom_notes:
        return f"{bottom_notes}\n\n{joined_inline}"
    return bottom_notes or joined_inline


def _attach_seat_scratchpad(top_half: str, *, notes: str) -> str:
    """Append the canonical seat scratchpad footer onto `top_half`."""
    parts = [
        top_half.rstrip(),
        "",
        _SEAT_SCRATCHPAD_DIVIDER,
        SEAT_SCRATCHPAD_HEADING,
        _SEAT_SCRATCHPAD_PLACEHOLDER,
        *([notes] if notes else []),
    ]
    return "\n".join(parts).rstrip() + "\n"


def _extract_persisted_dynamic_sections(register_file: Path) -> list[tuple[str, list[str]]]:
    """Read custom driver `dynamic_sections` from `<seat>.md` before upgrading a compact pointer."""
    top_half, _ = _split_register_scratchpad(_read_text_quiet(register_file))
    if not top_half.strip():
        return []
    preserved: list[tuple[str, list[str]]] = []
    for chunk in re.split(r"(?m)^##\s+", top_half)[1:]:
        head, _, body = chunk.partition("\n")
        title = head.strip()
        if not title or title in _STANDARD_WORKING_REGISTER_HEADINGS:
            continue
        if rows := [line.rstrip() for line in body.splitlines() if line.strip()]:
            preserved.append((title, rows))
    return preserved


def _register_header_is_stale(register_file: Path, *, expected_focus_line: str) -> bool:
    """Return `True` when `register_file` is absent or its `- Live focus:` header no longer matches."""
    if not register_file.is_file():
        return True
    with (
        suppress(OSError, UnicodeDecodeError),
        register_file.open("r", encoding="utf-8", errors="replace") as handle,
    ):
        for _ in range(4):
            if not (line := handle.readline()):
                break
            if line.startswith("- Live focus: "):
                return line.strip() != expected_focus_line.strip()
    return True


def _intent_delivery_ledger_path(
    session_directory: Path,
    workgroup_name: str,
    agent_name: str,
) -> Path:
    """Return `<session>/runtime/intent_delivery/<encoded_member>.json`."""
    return (
        session_directory.expanduser().resolve()
        / WorkflowConfig.RUNTIME_DIR_NAME
        / _INTENT_DELIVERY_DIRNAME
        / f"{encode_member_stem(workgroup_name, agent_name)}.json"
    )


def _transcript_identity_tokens(transcript_files: Sequence[Path]) -> tuple[str, ...]:
    """Extract stable active-conversation file and parent-UUID tokens from `transcript_files`."""
    if not transcript_files:
        return ()
    latest = transcript_files[-1]
    tokens = [latest.name]
    for ancestor in latest.parents:
        if ancestor.name in ("conversations", "harnesses", "runtime"):
            break
        if ancestor.name not in (".system_generated", "logs") and ancestor.name not in tokens:
            tokens.append(ancestor.name)
            break
    return tuple(tokens)


def _collect_intent_strings_from_json(node: object, out: list[str]) -> None:
    """Recursively collect decoded strings carrying injected `operator_intent.md` headings or pointers."""
    if isinstance(node, str):
        if (
            OPERATOR_INTENT_CONTEXT_HEADING in node
            or OPERATOR_INTENT_DELTA_HEADING in node
            or ("- Task requirements (`" in node and "sha256=`" in node)
        ):
            out.append(node)
    elif isinstance(node, Mapping):
        for value in node.values():
            _collect_intent_strings_from_json(value, out)
    elif isinstance(node, list):
        for item in node:
            _collect_intent_strings_from_json(item, out)


def _extract_delivered_intent_from_single_jsonl(
    transcript_path: Path,
    *,
    intent_session_dir: Path,
) -> OperatorIntentDeliveryState:
    """Recover `OperatorIntentDeliveryState` from one JSONL transcript file."""
    if not transcript_path.is_file():
        return OperatorIntentDeliveryState()
    candidates: list[str] = []
    with suppress(OSError), transcript_path.open("r", encoding="utf-8", errors="replace") as stream:
        for raw_line in stream:
            if (
                OPERATOR_INTENT_FILENAME not in raw_line
                and OPERATOR_INTENT_CONTEXT_HEADING not in raw_line
                and OPERATOR_INTENT_DELTA_HEADING not in raw_line
            ):
                continue
            if (stripped := raw_line.strip()).startswith("{"):
                with suppress(ValueError):
                    if isinstance(record := json.loads(stripped), Mapping):
                        _collect_intent_strings_from_json(record, candidates)
    if not candidates:
        return OperatorIntentDeliveryState()

    last_digest = pointer_digest = pointer_latest_heading = ""
    last_was_compact_summary = False
    observed_task_rev = 0
    norm_segments: list[str] = []
    register_split = f"\n{WorkflowConfig.WORKING_REGISTER_HEADING}"
    for text in candidates:
        has_full = OPERATOR_INTENT_CONTEXT_HEADING in text
        has_delta = OPERATOR_INTENT_DELTA_HEADING in text
        if has_full or has_delta:
            anchor = OPERATOR_INTENT_CONTEXT_HEADING if has_full else OPERATOR_INTENT_DELTA_HEADING
            segment = text[text.find(anchor) :].split(register_split, 1)[0]
            if (src_match := _DELIVERED_INTENT_SOURCE_RE.search(segment)) is not None:
                if src_match.group(1) == "1" and observed_task_rev == 0:
                    observed_task_rev = 1
                last_digest = src_match.group(2)
                if has_full:
                    norm_segments.clear()
                    last_was_compact_summary = (
                        "open directly via `read_file` whenever you need exact verbatim clauses"
                        in segment
                    )
                else:
                    last_was_compact_summary = False
                norm_segments.append(" ".join(segment.split()))
                for rev_match in _CHARTER_REV_HEADING_RE.finditer(segment):
                    if (rev_tok := rev_match.group(1) or rev_match.group(2)) and rev_tok.isdigit():
                        observed_task_rev = max(observed_task_rev, int(rev_tok))
        if (
            "\n## 2. Recent Task & Watchdog Notes\n" not in text
            and (ptr_match := _DELIVERED_INTENT_POINTER_RE.search(text)) is not None
        ):
            pointer_digest = ptr_match.group(2)
            pointer_latest_heading = (ptr_match.group(3) or "").strip()
            if (
                pointer_latest_heading
                and (hm := _CHARTER_REV_HEADING_RE.search(pointer_latest_heading))
                and (tok := hm.group(1) or hm.group(2))
                and tok.isdigit()
            ):
                observed_task_rev = max(observed_task_rev, int(tok))

    effective_digest = last_digest or pointer_digest
    if not effective_digest:
        return OperatorIntentDeliveryState()
    snap = read_operator_intent_snapshot(intent_session_dir)
    current_task_rev, _ = task_state.read_latest_task_revision_with_number(intent_session_dir)
    if snap.digest and effective_digest == snap.digest:
        return OperatorIntentDeliveryState(
            digest=effective_digest,
            delivered_blocks=(
                ()
                if last_was_compact_summary
                else read_operator_intent_block_signatures(snap.full_text)
            ),
            delivered_task_revision=max(observed_task_rev, current_task_rev),
            seen_note_blocks=read_operator_intent_note_signatures(snap.full_text),
        )

    blocks = split_intent_sections(snap.full_text)[1] if snap.full_text else []
    if not norm_segments:
        cutoff_idx = (
            next(
                (
                    idx
                    for idx in range(len(blocks) - 1, -1, -1)
                    if blocks[idx][0].splitlines()[0].strip().removeprefix("## ").strip()
                    == pointer_latest_heading
                ),
                -1,
            )
            if blocks and pointer_latest_heading
            else -1
        )
        if cutoff_idx < 0:
            return OperatorIntentDeliveryState(
                digest=effective_digest,
                delivered_task_revision=observed_task_rev,
            )
        prefix_blocks = blocks[: cutoff_idx + 1]
        return OperatorIntentDeliveryState(
            digest=effective_digest,
            delivered_blocks=tuple(dict.fromkeys(sig for _, sig in prefix_blocks if sig)),
            delivered_task_revision=observed_task_rev,
            seen_note_blocks=tuple(
                dict.fromkeys(
                    sig
                    for full_sec, sig in prefix_blocks
                    if sig and not is_charter_block_heading(full_sec.splitlines()[0])
                )
            ),
        )

    delivered_sigs: list[str] = []
    seen_note_sigs: list[str] = []
    corpus = "\n".join(norm_segments)
    for idx, (full_sec, sig) in enumerate(blocks):
        if not sig or sig in delivered_sigs:
            continue
        is_charter = is_charter_block_heading(full_sec.splitlines()[0])
        matched = (idx == 0 and not last_was_compact_summary) or sig in corpus
        if not matched:
            stripped_sec = strip_duplicate_intent_boilerplate(
                full_sec, seen_boilerplate_norms=set()
            )
            if len(stripped_sec) > 1:
                stripped_sig = " ".join(" ".join(stripped_sec[1:]).split())
                matched = bool(stripped_sig and stripped_sig in corpus)
        if matched:
            if not last_was_compact_summary:
                delivered_sigs.append(sig)
            if not is_charter:
                seen_note_sigs.append(sig)
    return OperatorIntentDeliveryState(
        digest=effective_digest,
        delivered_blocks=tuple(delivered_sigs),
        delivered_task_revision=observed_task_rev,
        seen_note_blocks=tuple(seen_note_sigs),
    )


def _extract_delivered_intent_from_transcript(
    transcript_path: Path,
    *,
    intent_session_dir: Path,
) -> OperatorIntentDeliveryState:
    """Recover `OperatorIntentDeliveryState` preferring untruncated `transcript_full.jsonl`."""
    ordered_paths = resolve_heritage_transcript_paths([transcript_path])
    if transcript_path.is_file():
        raw_resolved = transcript_path.resolve()
        if raw_resolved not in ordered_paths:
            ordered_paths.append(raw_resolved)
    for candidate_path in ordered_paths:
        state = _extract_delivered_intent_from_single_jsonl(
            candidate_path, intent_session_dir=intent_session_dir
        )
        if state.digest:
            return state
    return OperatorIntentDeliveryState()
