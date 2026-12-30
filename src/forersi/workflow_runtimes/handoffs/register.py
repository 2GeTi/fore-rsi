# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Workflow-neutral Live Working Register (`runtime/registers/<seat>.md`) and intent-digest ledger."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path

from loguru import logger

from forersi.agent_runtimes.usage.store import encode_member_stem
from forersi.agent_runtimes.usage.transcript_heritage import resolve_logical_seat_identity
from forersi.config import WorkflowConfig
from forersi.utils.paths import exclusive_file_lock, read_json_object, write_private_text
from forersi.utils.prompt_renderer import format_human_kv, format_human_list
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, task_state
from forersi.workflow_runtimes.knowledge.shared_docs import (
    OPERATOR_INTENT_FILENAME,
    SHARED_DIR_NAME,
    extract_operator_intent_headings,
    resolve_session_brief_path,
    split_operator_intent_document,
)
from forersi.workflow_runtimes.standards import PrincipleTopic, resolve_principle_paths

__all__ = [
    "OPERATOR_INTENT_CONTEXT_HEADING",
    "OPERATOR_INTENT_DELTA_HEADING",
    "SEAT_SCRATCHPAD_DIVIDER",
    "SEAT_SCRATCHPAD_HEADING",
    "WORKING_REGISTER_FILENAME",
    "WORKING_REGISTER_HEADING",
    "append_working_register_reminder",
    "archive_and_clear_seat_scratchpad",
    "build_and_persist_working_register",
    "build_operator_intent_pointer_lines",
    "clear_operator_intent_delivery",
    "extract_live_probe_commands",
    "extract_seat_scratchpad_notes",
    "format_operator_intent_context_block",
    "format_operator_intent_delta_block",
    "format_working_register_reminder",
    "match_sensitive_principle_paths",
    "persist_operator_intent_delivery",
    "read_active_operator_intent_lines",
    "read_operator_intent_block_signatures",
    "read_operator_intent_snapshot",
    "read_task_goal_and_constraints",
    "restore_operator_intent_delivery",
    "working_register_path",
]

OPERATOR_INTENT_CONTEXT_HEADING = WorkflowConfig.OPERATOR_INTENT_CONTEXT_HEADING
OPERATOR_INTENT_DELTA_HEADING = "# Task Requirements Update (`operator_intent.md` delta)"
WORKING_REGISTER_FILENAME = "working_register.md"
WORKING_REGISTER_HEADING = WorkflowConfig.WORKING_REGISTER_HEADING
SEAT_SCRATCHPAD_DIVIDER = "<!-- FORERSI_SEAT_SCRATCHPAD_BELOW -->"
SEAT_SCRATCHPAD_HEADING = "## Persistent Seat Scratchpad & Suspended Branches"
_SEAT_SCRATCHPAD_PLACEHOLDER = (
    "<!-- Seat-owned persistent notes preserved across steps and -2/-3 shifts. -->"
)

_WORKING_REGISTERS_DIR_NAME = "registers"
_INTENT_DELIVERY_DIRNAME = "intent_delivery"
_FULL_WORKING_REGISTER_SECTION_MARKER = "\n## 1. Task Goal, Requirements & Invariants"
_STANDARD_WORKING_REGISTER_HEADINGS = frozenset(
    {
        "1. Task Goal, Requirements & Invariants",
        "2. Recent Notes",
        "Reference Standards on Disk",
        "Persistent Seat Scratchpad & Suspended Branches",
    }
)
_MEMBER_SLUG_SANITIZE_RE = re.compile(r"[^A-Za-z0-9_.-]+")
_REVISION_FILE_NUM_RE = re.compile(r"^revision_(\d+)$")
_PROBE_CMD_RE = re.compile(
    r"`((?:[A-Z_][A-Z0-9_]*=\S+\s+)*(?:uv\s+run|pytest|python3?|bash|sh|mpirun|torchrun|cargo|forersi|\./\S+)[^`\n]{1,200})`"
)


def working_register_path(session_directory: Path, active_member: str | None = None) -> Path:
    """Return `<session>/runtime/registers/<seat>.md` canonicalized by logical seat across rotations."""
    runtime_dir = session_directory.expanduser().resolve() / WorkflowConfig.RUNTIME_DIR_NAME
    if active_member and active_member.strip():
        raw_member = active_member.strip().strip("/")
        if "/" in raw_member:
            wg, _, short = raw_member.partition("/")
            _, qualified_seat, _ = resolve_logical_seat_identity(wg, short)
        else:
            qualified_seat, _, _ = resolve_logical_seat_identity("", raw_member)
        if slug := _MEMBER_SLUG_SANITIZE_RE.sub("--", qualified_seat).strip("-"):
            return runtime_dir / _WORKING_REGISTERS_DIR_NAME / f"{slug}.md"
    return runtime_dir / WORKING_REGISTER_FILENAME


def match_sensitive_principle_paths(
    touched_paths: Sequence[str | Path] = (),
    *,
    planned_paths: Sequence[str | Path] = (),
    repository_root: Path | None = None,
    compacted: bool = False,
    default_topics: Sequence[PrincipleTopic] = (),
) -> tuple[Path, ...]:
    """Resolve on-disk topic principle files triggered by compaction, planned, or touched paths."""
    topics: list[PrincipleTopic] = list(default_topics)

    def add_topics(*items: PrincipleTopic) -> None:
        for item in items:
            if item not in topics:
                topics.append(item)

    if compacted:
        add_topics("code_style", "code_review", "oversight", "eval")
    for raw_path in (*touched_paths, *planned_paths):
        norm = str(raw_path).strip().replace("\\", "/").lower()
        if not norm:
            continue
        if norm.endswith(".j2") or "/prompts/" in norm or "/workflows/" in norm:
            add_topics("code_style", "oversight", "ui_copy")
        if (
            norm.endswith((".tsx", ".jsx", ".css", ".html", ".svg", ".png"))
            or "/ui/" in norm
            or "/site/" in norm
        ):
            add_topics("ui_copy")
        if norm.endswith(".md") or "/docs/" in norm or "readme" in norm:
            add_topics("doc_style", "ui_copy")
        if norm.endswith((".py", ".rs")) or "verify_local" in norm:
            add_topics("code_style", "code_review")
    return resolve_principle_paths(topics, repository_root=repository_root)


def extract_live_probe_commands(shared_dir: Path) -> list[str]:
    """Extract runnable probe commands from `target_profile.md` and `experiment_runbook.md`."""
    commands: list[str] = []
    seen: set[str] = set()
    for doc_name in ("target_profile.md", "experiment_runbook.md"):
        doc_path = shared_dir / doc_name
        if not doc_path.is_file():
            continue
        text = ""
        with suppress(OSError, UnicodeDecodeError):
            text = doc_path.read_text(encoding="utf-8", errors="replace")
        for match in _PROBE_CMD_RE.finditer(text):
            cmd = match.group(1).strip()
            if cmd and (" " in cmd or "/" in cmd) and cmd not in seen:
                seen.add(cmd)
                commands.append(f"`{doc_name}`: `{cmd}`")
                if len(commands) >= 6:
                    return commands
    return commands


def _latest_task_submission(session_dir: Path) -> tuple[int, Mapping[str, object]] | None:
    """Return `(revision_number, task_submission_mapping)` from `runtime/task/revision_*.json`."""
    rev_num, payload = task_state.read_latest_task_revision_with_number(session_dir)
    if (
        payload is None
        and (task_dir := session_dir / WorkflowConfig.RUNTIME_DIR_NAME / "task").is_dir()
    ):
        numbered = [
            (int(m.group(1)), p)
            for p in task_dir.glob("revision_*.json")
            if (m := _REVISION_FILE_NUM_RE.match(p.stem))
        ]
        if numbered:
            rev_num, latest_path = max(numbered, key=lambda item: item[0])
            payload = read_json_object(latest_path)
    if not isinstance(payload, Mapping):
        return None
    sub = nested if isinstance(nested := payload.get("task_submission"), Mapping) else payload
    return (rev_num, sub) if isinstance(sub, Mapping) else None


def read_task_goal_and_constraints(session_dir: Path) -> tuple[str, list[str]]:
    """Read the latest `TaskRevision` goal and stop conditions without duplicating `operator_intent.md`."""
    loaded = _latest_task_submission(session_dir)
    if loaded is None:
        return "", []
    _, sub = loaded
    intent_exists = resolve_session_brief_path(session_dir, OPERATOR_INTENT_FILENAME).is_file()
    goal = "" if intent_exists else " ".join(str(sub.get("goal") or "").split())
    details: list[str] = []
    if isinstance(constraints := sub.get("constraints"), Mapping):
        if isinstance(stops := constraints.get("stop_conditions"), list) and stops:
            clean_stops = [
                " ".join(str(s).split()) for s in stops if s is not None and str(s).strip()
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


def read_operator_intent_snapshot(session_dir: Path) -> tuple[Path, str, int, str]:
    """Return `(resolved_path, sha256_prefix, revision, full_text)` for `operator_intent.md`."""
    resolved = session_dir.expanduser().resolve()
    intent_path = resolve_session_brief_path(resolved, OPERATOR_INTENT_FILENAME)
    if not intent_path.is_file():
        return intent_path, "", 0, ""
    raw_bytes = b""
    with suppress(OSError):
        raw_bytes = intent_path.read_bytes()
    raw_text = raw_bytes.decode("utf-8", errors="replace").strip() if raw_bytes else ""
    if not raw_text:
        return intent_path, "", 0, ""
    digest = hashlib.sha256(raw_bytes).hexdigest()[:16]
    revision = 0
    rev_file = resolved / WorkflowConfig.RUNTIME_DIR_NAME / ".operator-intent-revision.json"
    if isinstance(parsed := read_json_object(rev_file), Mapping) and isinstance(
        parsed.get("revision"), int
    ):
        revision = max(0, int(parsed["revision"]))
    return intent_path, digest, revision, raw_text


def read_active_operator_intent_lines(
    shared_dir: Path, *, raw_text: str | None = None
) -> list[str]:
    """Return non-empty lines of `operator_intent.md` verbatim without lossy filtering."""
    if raw_text is None:
        intent_path = (
            shared_dir / OPERATOR_INTENT_FILENAME
            if (shared_dir / OPERATOR_INTENT_FILENAME).is_file()
            else resolve_session_brief_path(shared_dir, OPERATOR_INTENT_FILENAME)
        )
        if intent_path.is_file():
            with suppress(OSError, UnicodeDecodeError):
                raw_text = intent_path.read_text(encoding="utf-8", errors="replace")
    raw = (raw_text or "").strip()
    return [ln.rstrip() for ln in raw.splitlines() if ln.strip()] if raw else []


def read_operator_intent_block_signatures(raw_text: str) -> tuple[str, ...]:
    """Return normalized body signatures for `## [...]` entries in `operator_intent.md`."""
    if not raw_text.strip():
        return ()
    preamble, parsed = split_operator_intent_document(raw_text)
    if parsed:
        return tuple(sig for _, _, body in parsed if (sig := " ".join(body.split())))
    return (norm_p,) if (norm_p := " ".join(preamble.split())) else ()


def format_operator_intent_context_block(session_dir: Path) -> tuple[str, str]:
    """Render `operator_intent.md` in full for Turn-1 or compaction re-anchor turns."""
    intent_path, digest, revision, full_text = read_operator_intent_snapshot(session_dir)
    if not full_text:
        return "", ""
    rev_c = f"revision={revision}, " if revision > 0 else ""
    header = (
        f"{OPERATOR_INTENT_CONTEXT_HEADING}\n- Source: `{intent_path}` ({rev_c}sha256=`{digest}`)"
    )
    return f"{header}\n\n{full_text}", digest


def format_operator_intent_delta_block(
    session_dir: Path,
    *,
    delivered_blocks: Sequence[str],
) -> tuple[str, str, tuple[str, ...]]:
    """Render newly added or modified `## [...]` blocks from `operator_intent.md`."""
    intent_path, digest, revision, full_text = read_operator_intent_snapshot(session_dir)
    if not full_text:
        return "", "", ()
    current_sigs = read_operator_intent_block_signatures(full_text)
    _, parsed = split_operator_intent_document(full_text)
    if not delivered_blocks or not parsed:
        return format_operator_intent_context_block(session_dir)[0], digest, current_sigs
    delivered_set = set(delivered_blocks)
    deltas = [
        full_sec
        for full_sec, _, body in parsed
        if (sig := " ".join(body.split())) and sig not in delivered_set
    ]
    if not deltas:
        return "", digest, current_sigs
    rev_c = f"revision={revision}, " if revision > 0 else ""
    header = (
        f"{OPERATOR_INTENT_DELTA_HEADING}\n- Source: `{intent_path}` ({rev_c}sha256=`{digest}`)"
    )
    return f"{header}\n\n" + "\n\n".join(deltas).strip(), digest, current_sigs


def build_operator_intent_pointer_lines(session_dir: Path) -> list[str]:
    """Build single-line `operator_intent.md` disk pointer for ordinary steps."""
    intent_path, digest, revision, raw_text = read_operator_intent_snapshot(session_dir)
    if not raw_text:
        return []
    headings = extract_operator_intent_headings(raw_text)
    latest_c = f"; latest `{headings[-1]}`" if headings else ""
    rev_c = f"revision={revision}, " if revision > 0 else ""
    return [
        f"- Task requirements (`{intent_path}`, {rev_c}sha256=`{digest}`, "
        f"{len(raw_text.encode('utf-8')):,} bytes{latest_c}): read directly via `read_file` when needed."
    ]


# ------------------------------------------------------------------
# Lightweight per-conversation intent-delivery digest ledger
# ------------------------------------------------------------------


def _intent_delivery_ledger_path(
    session_directory: Path, workgroup_name: str, agent_name: str
) -> Path:
    return (
        session_directory.expanduser().resolve()
        / WorkflowConfig.RUNTIME_DIR_NAME
        / _INTENT_DELIVERY_DIRNAME
        / f"{encode_member_stem(workgroup_name, agent_name)}.json"
    )


def persist_operator_intent_delivery(
    session_directory: Path,
    workgroup_name: str,
    agent_name: str,
    *,
    delivered_digest: str,
    delivered_blocks: Sequence[str],
    conversation_key: str = "",
    transcript_files: Sequence[Path] = (),
) -> None:
    """Persist `(delivered_digest, delivered_blocks)` for the active conversation."""
    _ = transcript_files
    if not (clean_digest := delivered_digest.strip()):
        return
    target = _intent_delivery_ledger_path(session_directory, workgroup_name, agent_name)
    payload = {
        "conversation_key": conversation_key.strip(),
        "delivered_digest": clean_digest,
        "delivered_blocks": [sig for sig in delivered_blocks if isinstance(sig, str) and sig],
    }
    with suppress(OSError):
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_private_text(target, json.dumps(payload, ensure_ascii=False) + "\n")


def clear_operator_intent_delivery(
    session_directory: Path, workgroup_name: str, agent_name: str
) -> None:
    """Clear persisted intent-delivery state when archiving or resetting a conversation."""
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
) -> tuple[str, tuple[str, ...]]:
    """Restore `(delivered_digest, delivered_blocks)` from the small JSON ledger (zero transcript forensics)."""
    _ = transcript_files
    parsed = read_json_object(
        _intent_delivery_ledger_path(session_directory, workgroup_name, agent_name)
    )
    if not isinstance(parsed, Mapping):
        return "", ()
    saved_digest = str(parsed.get("delivered_digest") or "").strip()
    saved_conv = str(parsed.get("conversation_key") or "").strip()
    clean_conv = conversation_key.strip()
    if not saved_digest or (clean_conv and saved_conv and clean_conv != saved_conv):
        return "", ()
    raw_b = parsed.get("delivered_blocks")
    blocks = (
        tuple(str(b) for b in raw_b if isinstance(b, str) and b) if isinstance(raw_b, list) else ()
    )
    if not blocks:
        _, cur_digest, _, cur_text = read_operator_intent_snapshot(intent_session_dir)
        if cur_digest and saved_digest == cur_digest:
            blocks = read_operator_intent_block_signatures(cur_text)
    return saved_digest, blocks


# ------------------------------------------------------------------
# Live Working Register assembly and scratchpad preservation
# ------------------------------------------------------------------


def extract_seat_scratchpad_notes(register_file: Path) -> str:
    """Extract seat-authored notes below `SEAT_SCRATCHPAD_DIVIDER` in `register_file`."""
    if not register_file.is_file():
        return ""
    raw = ""
    with suppress(OSError, UnicodeDecodeError):
        raw = register_file.read_text(encoding="utf-8", errors="replace")
    tail = (
        raw.split(SEAT_SCRATCHPAD_DIVIDER, 1)[1]
        if SEAT_SCRATCHPAD_DIVIDER in raw
        else (raw.split(SEAT_SCRATCHPAD_HEADING, 1)[1] if SEAT_SCRATCHPAD_HEADING in raw else "")
    )
    if not tail:
        return ""
    return "\n".join(
        ln.rstrip()
        for ln in tail.splitlines()
        if ln.strip() not in (SEAT_SCRATCHPAD_HEADING, _SEAT_SCRATCHPAD_PLACEHOLDER)
    ).strip()


def archive_and_clear_seat_scratchpad(
    session_directory: Path,
    active_member: str | None = None,
    *,
    reason: str = "",
) -> Path | None:
    """Archive non-empty seat scratchpad notes on `kick_and_respawn` and reset the scratchpad block."""
    reg_file = working_register_path(session_directory, active_member)
    if not reg_file.is_file():
        return None
    with exclusive_file_lock(reg_file.with_suffix(f"{reg_file.suffix}.lock")):
        notes = extract_seat_scratchpad_notes(reg_file)
        raw = ""
        with suppress(OSError, UnicodeDecodeError):
            raw = reg_file.read_text(encoding="utf-8", errors="replace")
        top_half = raw.split(SEAT_SCRATCHPAD_DIVIDER, 1)[0].split(SEAT_SCRATCHPAD_HEADING, 1)[0]
        archive_path: Path | None = None
        if notes:
            seq = len(list(reg_file.parent.glob(f"{reg_file.stem}.kick-*.archived.md"))) + 1
            archive_path = reg_file.with_name(f"{reg_file.stem}.kick-{seq}.archived.md")
            header = (
                f"# Archived Seat Scratchpad (`{active_member or reg_file.stem}`)\n"
                f"- Reason: {reason.strip() or 'directional_reset'}\n\n"
            )
            try:
                write_private_text(archive_path, header + notes + "\n")
            except OSError as error:
                logger.warning("Failed to archive seat scratchpad to {}: {}", archive_path, error)
        cleared = (
            f"{top_half.rstrip()}\n\n{SEAT_SCRATCHPAD_DIVIDER}\n"
            f"{SEAT_SCRATCHPAD_HEADING}\n{_SEAT_SCRATCHPAD_PLACEHOLDER}\n"
        )
        with suppress(OSError):
            write_private_text(reg_file, cleared)
    return archive_path


def _resolve_target_session(session_directory: Path, target_session_directory: Path | None) -> Path:
    resolved = session_directory.expanduser().resolve()
    if target_session_directory is not None:
        return target_session_directory.expanduser().resolve()
    if (
        resolved.parent.name == "subworkflows"
        and not resolve_session_brief_path(resolved, OPERATOR_INTENT_FILENAME).is_file()
        and (
            resolve_session_brief_path(resolved.parents[1], OPERATOR_INTENT_FILENAME).is_file()
            or (resolved.parents[1] / SHARED_DIR_NAME).is_dir()
        )
    ):
        return resolved.parents[1]
    return resolved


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
    """Overwrite `<session>/runtime/registers/<seat>.md` in place while preserving seat scratchpad notes."""
    _ = items
    resolved = session_directory.expanduser().resolve()
    target_session = _resolve_target_session(resolved, target_session_directory)
    goal, constraint_lines = read_task_goal_and_constraints(target_session)
    intent_ptr = list(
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
    reg_file = working_register_path(resolved, active_member)
    with exclusive_file_lock(reg_file.with_suffix(f"{reg_file.suffix}.lock")):
        preserved_scratchpad = extract_seat_scratchpad_notes(reg_file)
        reanchor_paths = match_sensitive_principle_paths(
            touched_paths,
            planned_paths=planned_paths,
            repository_root=repository_root
            or (
                active_workspace
                if active_workspace and (active_workspace / "docs").is_dir()
                else None
            ),
            compacted=compaction_reanchor_due,
            default_topics=default_topics,
        )
        focus_bits = [
            f"session=`{resolved.name}`",
            *([f"member=`{active_member}`"] if active_member else []),
            *([f"step=`{active_step}`"] if active_step else []),
            f"compactions={compaction_events}",
        ]
        lines: list[str] = [WORKING_REGISTER_HEADING, "- Live focus: " + " | ".join(focus_bits)]
        if goal or constraint_lines or intent_ptr:
            lines.extend(
                [
                    "\n## 1. Task Goal, Requirements & Invariants",
                    *([f"- Goal: {goal}"] if goal else []),
                    *constraint_lines,
                    *intent_ptr,
                ]
            )
        if clean_steers := [s.strip() for s in latest_steers if s and s.strip()]:
            lines.extend(["\n## 2. Recent Notes", *(f"- {s}" for s in clean_steers)])
        for sec_title, sec_rows in dynamic_sections:
            if sec_title.strip() and (
                clean_rows := [r.rstrip() for r in sec_rows if r and r.strip()]
            ):
                lines.extend([f"\n## {sec_title.strip()}", *clean_rows])
        if reanchor_paths:
            lines.extend(
                ["\n## Reference Standards on Disk", *(f"- `{p}`" for p in reanchor_paths)]
            )
        lines.extend(
            [
                f"\n{SEAT_SCRATCHPAD_DIVIDER}",
                SEAT_SCRATCHPAD_HEADING,
                _SEAT_SCRATCHPAD_PLACEHOLDER,
                *([preserved_scratchpad] if preserved_scratchpad else []),
            ]
        )
        rendered = "\n".join(lines).rstrip() + "\n"
        write_private_text(reg_file, rendered)
    return rendered, reanchor_paths


def format_working_register_reminder(
    register_markdown: str,
    *,
    reanchor_paths: Sequence[Path] = (),
    require_self_read: bool = False,
    compacted: bool = False,
    compaction_events: int = 0,
) -> str:
    """Format `register_markdown` as a concise KV-cache-safe prompt tail."""
    _ = compacted, compaction_events
    cleaned = register_markdown.strip()
    if not cleaned:
        return ""
    if not (require_self_read and reanchor_paths):
        return cleaned
    joined = ", ".join(f"`{p}`" for p in reanchor_paths)
    return (
        f"{cleaned}\n\nBefore you settle this step: inspect complete post-edit modules, callers, "
        f"raw `artifacts/`, and {joined} on disk beyond `git diff`, then call the active step exit "
        "tool in the same turn."
    )


def _extract_persisted_dynamic_sections(register_file: Path) -> list[tuple[str, list[str]]]:
    """Read custom driver `dynamic_sections` from an existing `<seat>.md` before upgrading a pointer."""
    if not register_file.is_file():
        return []
    text = ""
    with suppress(OSError, UnicodeDecodeError):
        text = register_file.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        return []
    text = text.split(SEAT_SCRATCHPAD_DIVIDER, 1)[0].split(f"\n{SEAT_SCRATCHPAD_HEADING}", 1)[0]
    preserved: list[tuple[str, list[str]]] = []
    for chunk in re.split(r"(?m)^##\s+", text)[1:]:
        head, _, body = chunk.partition("\n")
        title = head.strip()
        if not title or title in _STANDARD_WORKING_REGISTER_HEADINGS:
            continue
        rows = [ln.rstrip() for ln in body.splitlines() if ln.strip()]
        if rows:
            preserved.append((title, rows))
    return preserved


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
    """Persist `<session>/runtime/registers/<seat>.md` and append a compact pointer or re-anchor tail."""
    needs_full = compaction_reanchor_due or any(s and s.strip() for s in latest_steers)
    base_prompt = prompt
    effective_dynamic: Sequence[tuple[str, Sequence[str]]] = dynamic_sections
    reg_file = working_register_path(session_directory, active_member)
    if WORKING_REGISTER_HEADING in prompt:
        heading_pos = prompt.rfind(WORKING_REGISTER_HEADING)
        existing_tail = prompt[heading_pos:]
        if not needs_full or _FULL_WORKING_REGISTER_SECTION_MARKER in existing_tail:
            return prompt
        base_prompt = prompt[:heading_pos].rstrip()
        if not effective_dynamic:
            effective_dynamic = _extract_persisted_dynamic_sections(reg_file)

    header_stale = False
    if reg_file.is_file():
        expected_step = f"step={active_step}" if active_step else ""
        expected_comp = f"compactions={compaction_events}"
        with suppress(OSError):
            first_lines = "\n".join(
                reg_file.read_text(encoding="utf-8", errors="replace").splitlines()[:6]
            )
            header_stale = (bool(expected_step) and expected_step not in first_lines) or (
                expected_comp not in first_lines
            )
    should_write = (
        needs_full
        or not reg_file.is_file()
        or header_stale
        or bool(touched_paths or planned_paths or effective_dynamic)
    )
    if should_write:
        register_md, reanchor_paths = build_and_persist_working_register(
            session_directory,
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
        register_md = ""
        reanchor_paths = ()

    if needs_full:
        tail_body = register_md
    else:
        resolved = session_directory.expanduser().resolve()
        target_session = _resolve_target_session(resolved, target_session_directory)
        intent_lines = list(
            dict.fromkeys(
                (
                    *build_operator_intent_pointer_lines(resolved),
                    *(
                        build_operator_intent_pointer_lines(target_session)
                        if target_session != resolved
                        else ()
                    ),
                )
            )
        )
        focus = [
            f"session=`{resolved.name}`",
            *([f"member=`{active_member}`"] if active_member else []),
            *([f"step=`{active_step}`"] if active_step else []),
            f"compactions={compaction_events}",
            f"register=`{reg_file}`",
        ]
        dynamic_preview = [
            f"- {sec_title.strip()}: {first_row}"
            for sec_title, sec_rows in effective_dynamic
            if sec_title.strip()
            and (
                first_row := next(
                    (row.strip().lstrip("- ").strip() for row in sec_rows if row and row.strip()),
                    "",
                )
            )
        ]
        tail_body = "\n".join(
            [
                WORKING_REGISTER_HEADING,
                "- Live focus: " + " | ".join(focus),
                *dynamic_preview,
                *intent_lines,
            ]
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
