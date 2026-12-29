# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Workflow-neutral non-compressed Live Working Register (`runtime/registers/<member>.md`).

Maintains an in-place overwritten (zero chronological diary bloat, zero arbitrary line-count
caps) live working register isolated per active member (falling back to `runtime/working_register.md`
when no member is specified), persists exact per-conversation `shared/operator_intent.md` delivery
digests across host restarts so pause-time task edits dispatch strictly as deltas, and appends a
conversational closing note at the three prefix-KV-cache-safe physical boundaries across all four
CLI harnesses (`codex`, `claude_code`, `antigravity`, `pi`).
"""

from __future__ import annotations

import difflib
import hashlib
import json
import re
import sqlite3
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from loguru import logger

from forersi.agent_runtimes.usage.store import encode_member_stem
from forersi.agent_runtimes.usage.transcript_heritage import (
    resolve_heritage_transcript_paths,
    resolve_logical_seat_identity,
)
from forersi.config import WorkflowConfig
from forersi.utils.paths import exclusive_file_lock, safe_expanduser, write_private_text
from forersi.utils.prompt_renderer import format_human_kv, format_human_list
from forersi.workflow_runtimes.exploration_pool import (
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
    ExplorationItem,
    ExplorationPool,
    collect_workspace_code_footprint,
    task_state,
)
from forersi.workflow_runtimes.knowledge.shared_docs import (
    CODEBASE_HOTSPOTS_FILENAME,
    SHARED_DIR_NAME,
    count_cached_corpus_entries,
    extract_operator_intent_headings,
    split_operator_intent_document,
)
from forersi.workflow_runtimes.knowledge.store import (
    KnowledgeStore,
    list_knowledge_companion_files,
    read_snapshot_package_provenance,
    resolve_sibling_local_overlay_dir,
)
from forersi.workflow_runtimes.monitoring.telemetry_snapshot import resolve_cache_subdirs
from forersi.workflow_runtimes.standards import PrincipleTopic, resolve_principle_paths
from forersi.workflow_runtimes.types import BASELINE_ID

__all__ = [
    "DEFAULT_COMPACT_OPERATOR_INTENT_MAX_BYTES",
    "OPERATOR_INTENT_CONTEXT_HEADING",
    "OPERATOR_INTENT_DELTA_HEADING",
    "SEAT_SCRATCHPAD_DIVIDER",
    "SEAT_SCRATCHPAD_HEADING",
    "WORKING_REGISTER_FILENAME",
    "WORKING_REGISTER_HEADING",
    "OperatorIntentDeliveryState",
    "append_working_register_reminder",
    "archive_and_clear_seat_scratchpad",
    "build_and_persist_working_register",
    "build_operator_intent_pointer_lines",
    "clear_operator_intent_delivery",
    "extract_seat_scratchpad_notes",
    "format_operator_intent_compact_summary_block",
    "format_operator_intent_context_block",
    "format_operator_intent_delta_block",
    "format_working_register_reminder",
    "match_sensitive_principle_paths",
    "persist_operator_intent_delivery",
    "read_active_operator_intent_lines",
    "read_operator_intent_block_signatures",
    "read_operator_intent_note_signatures",
    "read_operator_intent_snapshot",
    "restore_operator_intent_delivery",
    "working_register_path",
]

DEFAULT_COMPACT_OPERATOR_INTENT_MAX_BYTES = 1536
OPERATOR_INTENT_CONTEXT_HEADING = WorkflowConfig.OPERATOR_INTENT_CONTEXT_HEADING
OPERATOR_INTENT_DELTA_HEADING = "# Task Requirements Update (`shared/operator_intent.md` delta)"
WORKING_REGISTER_FILENAME = "working_register.md"
WORKING_REGISTER_HEADING = WorkflowConfig.WORKING_REGISTER_HEADING
SEAT_SCRATCHPAD_DIVIDER = "<!-- FORERSI_SEAT_SCRATCHPAD_BELOW -->"
SEAT_SCRATCHPAD_HEADING = "## Persistent Seat Scratchpad & Suspended Branches"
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
_CONSOLIDATED_SUPERSEDED_RE = re.compile(
    r"^##\s+\[Active revision #(\d+)\]\s+Consolidated task revision updates\b",
    re.IGNORECASE,
)
_TASK_REVISION_UPDATE_HEADING_RE = re.compile(
    r"^##\s+\[[^\]]+\]\s+Task revision #(\d+) update\b",
    flags=re.IGNORECASE,
)
_COMMON_CONSTRAINT_DELTA_RE = re.compile(
    r"^-\s*(?:Added|Updated|Removed)\s+`common_constraints\[([^\]]+)\]`"
)
_REVISION_FILE_NUM_RE = re.compile(r"^revision_(\d+)$")
_CHARTER_SOURCE_PREFIXES: tuple[str, ...] = (
    "Task requirements (revision #",
    "Active task requirements (revision #",
    "Consolidated active task requirements (revisions #",
    "Coordinator expanded task charter (revision #",
    "Task revision #",
)
_GENERIC_INTENT_BOILERPLATE_HEADINGS = frozenset(
    {"### follow-up checks", "### required downstream expansion"}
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
        "Seat Working Notes",
        "Verified Fast Probes, Code Footprint & Primary Research Anchors",
        "Recently Falsified Dead Ends (Do Not Repeat)",
        "Mandatory Self-Verification Standards on Disk (Full Modules, Callers, Rendered Prompts & Raw Outputs Beyond `git diff`)",
    }
)


# ------------------------------------------------------------------
# Register paths, principle matching, and task/intent projection
# ------------------------------------------------------------------


def working_register_path(session_directory: Path, active_member: str | None = None) -> Path:
    """Return `<session>/runtime/registers/<seat>.md` canonicalized by logical seat across `-1..-k` rotations."""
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
    """Resolve full on-disk topic principle files triggered by compaction, planned, or touched surfaces."""
    topics: list[PrincipleTopic] = list(default_topics)

    def add_topics(*items: PrincipleTopic) -> None:
        for topic in items:
            if topic not in topics:
                topics.append(topic)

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
    """Extract runnable probe and benchmark commands from `target_profile.md` and `experiment_runbook.md`."""
    commands: list[str] = []
    seen: set[str] = set()
    for doc_name in ("target_profile.md", "experiment_runbook.md"):
        if not (doc_path := shared_dir / doc_name).is_file():
            continue
        text = ""
        with suppress(OSError, UnicodeDecodeError):
            text = doc_path.read_text(encoding="utf-8", errors="replace")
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
            with suppress(OSError, UnicodeDecodeError, json.JSONDecodeError):
                if isinstance(raw := json.loads(latest_path.read_text(encoding="utf-8")), Mapping):
                    payload = raw
    if not isinstance(payload, Mapping):
        return None
    sub = nested if isinstance(nested := payload.get("task_submission"), Mapping) else payload
    return (rev_num, sub) if isinstance(sub, Mapping) else None


def read_task_goal_and_constraints(session_dir: Path) -> tuple[str, list[str]]:
    """Read the latest `TaskRevision` goal and stop conditions without duplicating `operator_intent.md`."""
    if (loaded := _latest_task_submission(session_dir)) is None:
        return "", []
    _, sub = loaded
    intent_exists = (session_dir / SHARED_DIR_NAME / "operator_intent.md").is_file()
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
    """Return `(resolved_path, sha256_prefix, revision, full_text)` for `shared/operator_intent.md`."""
    resolved = session_dir.expanduser().resolve()
    intent_path = (resolved / SHARED_DIR_NAME / "operator_intent.md").resolve()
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
    if (
        rev_file := resolved / WorkflowConfig.RUNTIME_DIR_NAME / ".operator-intent-revision.json"
    ).is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError, ValueError, TypeError):
            parsed = json.loads(rev_file.read_text(encoding="utf-8"))
            if isinstance(parsed, Mapping) and isinstance(parsed.get("revision"), int):
                revision = max(0, int(parsed["revision"]))
    return intent_path, digest, revision, raw_text


def read_active_operator_intent_lines(
    shared_dir: Path, *, raw_text: str | None = None
) -> list[str]:
    """Read root task requirements, all active revision sections, and user notes with zero section loss.

    Preserves 100% of historical `User request` notes, `Underlying goal & context`
    (`interpreted_intent`), and `Expanded checks` (`expanded_checks`) across every revision while
    stripping repeated generic `Follow-up checks` boilerplate and pruning only scalar machine-delta
    lines (`- Updated 'goal':` or `common_constraints[k]`) that a later revision explicitly
    overwrote.
    """
    if raw_text is None and (intent_path := shared_dir / "operator_intent.md").is_file():
        with suppress(OSError, UnicodeDecodeError):
            raw_text = intent_path.read_text(encoding="utf-8", errors="replace")
    if not (raw := (raw_text or "").strip()):
        return []
    preamble, blocks = _split_intent_sections(raw)
    if not blocks:
        return [ln.rstrip() for ln in raw.splitlines() if ln.strip()]

    seen_bp: set[str] = set()
    root_block, _ = blocks[0]
    kept: list[str] = [
        *(ln.rstrip() for ln in preamble.splitlines() if ln.strip()),
        *_strip_duplicate_intent_boilerplate(root_block, seen_boilerplate_norms=seen_bp),
    ]
    if len(blocks) == 1:
        return kept

    rev_indices = {
        idx
        for idx in range(1, len(blocks))
        if _TASK_REVISION_UPDATE_HEADING_RE.match(blocks[idx][0].splitlines()[0].strip())
    }
    latest_goal_idx = -1
    latest_cc_idx_by_key: dict[str, int] = {}
    if len(rev_indices) > 1:
        for idx in sorted(rev_indices):
            for ln in blocks[idx][0].splitlines():
                stripped_ln = ln.strip()
                if stripped_ln.startswith("- Updated `goal`:"):
                    latest_goal_idx = idx
                elif cc_match := _COMMON_CONSTRAINT_DELTA_RE.match(stripped_ln):
                    latest_cc_idx_by_key[cc_match.group(1)] = idx

    seen_bodies = {" ".join(root_block.partition("\n")[2].split()).lower()}
    for idx in range(1, len(blocks)):
        full_block, _ = blocks[idx]
        cleaned = _strip_duplicate_intent_boilerplate(full_block, seen_boilerplate_norms=seen_bp)
        if idx in rev_indices and len(rev_indices) > 1:
            filtered: list[str] = []
            for ln in cleaned:
                stripped_ln = ln.strip()
                if (
                    latest_goal_idx != -1
                    and idx != latest_goal_idx
                    and stripped_ln.startswith("- Updated `goal`:")
                ):
                    continue
                if (
                    cc_match := _COMMON_CONSTRAINT_DELTA_RE.match(stripped_ln)
                ) and latest_cc_idx_by_key.get(cc_match.group(1), idx) != idx:
                    continue
                filtered.append(ln)
            cleaned = _prune_empty_intent_subheadings(filtered)
        if (
            len(cleaned) > 1
            and (body_norm := " ".join(" ".join(ln.split()) for ln in cleaned[1:]).lower())
            and body_norm not in seen_bodies
        ):
            seen_bodies.add(body_norm)
            kept.extend(cleaned)
    return kept


def _prune_empty_intent_subheadings(lines: Sequence[str]) -> list[str]:
    """Drop `### ...` subheadings whose scalar lines were completely superseded by a newer revision."""
    if not lines:
        return []
    out: list[str] = [lines[0]]
    idx = 1
    while idx < len(lines):
        if lines[idx].lstrip().startswith("### "):
            nxt = idx + 1
            while nxt < len(lines) and not lines[nxt].lstrip().startswith("### "):
                nxt += 1
            if nxt > idx + 1:
                out.extend(lines[idx:nxt])
            idx = nxt
        else:
            out.append(lines[idx])
            idx += 1
    return out


def _strip_duplicate_intent_boilerplate(
    block_text: str,
    *,
    seen_boilerplate_norms: set[str],
) -> list[str]:
    """Drop repeated generic `Follow-up checks` / `Required downstream expansion` template tails."""
    raw_lines = [ln.rstrip() for ln in block_text.splitlines() if ln.strip()]
    kept: list[str] = []
    idx = 0
    while idx < len(raw_lines):
        if raw_lines[idx].strip().lower() in _GENERIC_INTENT_BOILERPLATE_HEADINGS:
            cursor = idx + 1
            while cursor < len(raw_lines) and not raw_lines[cursor].lstrip().startswith("### "):
                cursor += 1
            tail = raw_lines[idx + 1 : cursor]
            if (
                norm_tail := " ".join(" ".join(t.split()) for t in tail).lower()
            ) and norm_tail not in seen_boilerplate_norms:
                seen_boilerplate_norms.add(norm_tail)
                kept.extend([raw_lines[idx], *tail])
            idx = cursor
        else:
            kept.append(raw_lines[idx])
            idx += 1
    return kept


def _split_intent_sections(raw_text: str) -> tuple[str, list[tuple[str, str]]]:
    """Split `operator_intent.md` into `(preamble, [(full_section_block, body_signature), ...])`."""
    preamble, parsed = split_operator_intent_document(raw_text)
    blocks = [(full_block, " ".join(body.split())) for full_block, _, body in parsed]
    return preamble, blocks


def read_operator_intent_block_signatures(raw_text: str) -> tuple[str, ...]:
    """Return normalized body signatures for all `## [...]` entries in `operator_intent.md`."""
    if not raw_text.strip():
        return ()
    preamble, blocks = _split_intent_sections(raw_text)
    if blocks:
        return tuple(sig for _, sig in blocks if sig)
    return (norm_p,) if (norm_p := " ".join(preamble.split())) else ()


def read_operator_intent_note_signatures(raw_text: str) -> tuple[str, ...]:
    """Return normalized body signatures for all non-charter `## [...]` note blocks in `operator_intent.md`."""
    if not raw_text.strip():
        return ()
    _, blocks = _split_intent_sections(raw_text)
    return tuple(
        sig
        for full_sec, sig in blocks
        if full_sec and sig and not _is_charter_block_heading(full_sec.splitlines()[0])
    )


@dataclass(frozen=True, slots=True)
class OperatorIntentDeliveryState:
    """Single-owner persisted `shared/operator_intent.md` delivery watermark for one active conversation."""

    digest: str = ""
    delivered_blocks: tuple[str, ...] = ()
    delivered_task_revision: int = 0
    seen_note_blocks: tuple[str, ...] = ()


def _utf8_trim_boundary(text: str, max_bytes: int) -> str:
    """Trim UTF-8 text cleanly at a word or sentence boundary within `max_bytes`."""
    cleaned = " ".join(text.split())
    if max_bytes <= 0 or not cleaned:
        return ""
    encoded = cleaned.encode("utf-8")
    if len(encoded) <= max_bytes:
        return cleaned
    if max_bytes <= 3:
        return encoded[:max_bytes].decode("utf-8", errors="ignore")
    budget = max_bytes - 3
    prefix = encoded[:budget].decode("utf-8", errors="ignore").rstrip()
    if " " in prefix:
        cut = prefix.rsplit(" ", 1)[0].rstrip(",;:")
        if len(cut.encode("utf-8")) >= max(16, budget // 2):
            prefix = cut
    return f"{prefix}..."


def format_operator_intent_compact_summary_block(
    session_dir: Path,
    *,
    max_bytes: int = DEFAULT_COMPACT_OPERATOR_INTENT_MAX_BYTES,
) -> tuple[str, str, tuple[str, ...]]:
    """Render a compact (`<= 1.5 KB`) goal & contract summary plus disk pointer for non-Coordinator seats.

    Returns `(block_text, digest, delivered_blocks)`:
    - When the active body fits within `max_bytes`, returns the full active block verbatim together
      with all current `## [...]` block signatures.
    - When summarized, reserves byte budget upfront for the latest charter heading and recent
      non-root steering/revision entries (`User note`, `Task revision #2+`) so long initial
      comment lists never starve mid-run steering, and returns `()` for `delivered_blocks` so
      undelivered full sections are never falsely marked as delivered.
    """
    intent_path, digest, revision, full_text = read_operator_intent_snapshot(session_dir)
    if not full_text:
        return "", "", ()
    current_sigs = read_operator_intent_block_signatures(full_text)
    total_bytes = len(full_text.encode("utf-8"))
    rev_c = f"revision={revision}, " if revision > 0 else ""
    full_header = (
        f"{OPERATOR_INTENT_CONTEXT_HEADING}\n- Source: `{intent_path}` ({rev_c}sha256=`{digest}`)"
    )
    active_lines = read_active_operator_intent_lines(intent_path.parent, raw_text=full_text)
    active_body = "\n".join(active_lines).strip() if active_lines else full_text
    inline_candidate = f"{full_header}\n\n{active_body}"
    if len(inline_candidate.encode("utf-8")) <= max_bytes:
        return inline_candidate, digest, current_sigs

    header = (
        f"{OPERATOR_INTENT_CONTEXT_HEADING}\n"
        f"- Source: `{intent_path}` ({rev_c}sha256=`{digest}`) "
        f"[compact summary of {total_bytes:,} bytes; open directly via `read_file` whenever you need exact verbatim clauses]"
    )
    resolved_session = session_dir.expanduser().resolve()
    goal_raw = ""
    stop_raw = ""
    invariant_raw = ""
    comments_raw = ""
    if (loaded := _latest_task_submission(resolved_session)) is not None:
        _, sub = loaded
        goal_raw = " ".join(str(sub.get("goal") or "").split())
        if isinstance(constraints := sub.get("constraints"), Mapping):
            if isinstance(stops := constraints.get("stop_conditions"), list) and stops:
                clean_stops = [
                    " ".join(str(s).split()) for s in stops if s is not None and str(s).strip()
                ]
                if clean_stops:
                    stop_raw = format_human_list(clean_stops)
            if isinstance(common := constraints.get("common_constraints"), Mapping) and common:
                invariant_raw = format_human_kv(common)
        if isinstance(raw_comments := sub.get("task_comments"), list) and raw_comments:
            clean_comments = [
                " ".join(str(c).split()) for c in raw_comments if c is not None and str(c).strip()
            ]
            if clean_comments:
                comments_raw = "; ".join(clean_comments)

    if not goal_raw:
        body_candidates = [
            ln.lstrip("-* ").strip()
            for ln in active_lines
            if ln.strip() and not ln.lstrip().startswith("#")
        ]
        goal_raw = " ".join(body_candidates[:4])

    headings = extract_operator_intent_headings(full_text)
    latest_heading_raw = f"`{headings[-1]}`" if len(headings) > 1 else ""
    _, parsed_sections = _split_intent_sections(full_text)
    recent_updates: list[str] = []
    for full_sec, _ in reversed(parsed_sections[1:]):
        sec_lines = [ln.strip() for ln in full_sec.splitlines() if ln.strip()]
        if not sec_lines:
            continue
        sec_head = sec_lines[0].removeprefix("## ").strip()
        sec_body_parts = [
            ln.lstrip("-* ").strip() for ln in sec_lines[1:] if not ln.lstrip().startswith("#")
        ]
        sec_body = " ".join(sec_body_parts)
        snippet = f"{sec_head}: {sec_body}" if sec_body else sec_head
        if snippet and snippet not in recent_updates:
            recent_updates.append(snippet)
        if len(recent_updates) >= 2:
            break
    recent_updates.reverse()
    recent_updates_raw = " | ".join(recent_updates)

    header_bytes = len(header.encode("utf-8"))
    remaining = max(0, max_bytes - header_bytes - 2)
    if remaining < 48:
        return header, digest, ()

    tail_lines: list[str] = []

    def _reserve_tail(prefix: str, content: str, cap: int) -> None:
        nonlocal remaining
        if not content or remaining < len(prefix.encode("utf-8")) + 16:
            return
        sep = 1
        line_budget = min(cap, remaining - sep)
        text_budget = line_budget - len(prefix.encode("utf-8"))
        if text_budget < 16:
            return
        trimmed = _utf8_trim_boundary(content, text_budget)
        if not trimmed:
            return
        line = f"{prefix}{trimmed}"
        tail_lines.append(line)
        remaining -= sep + len(line.encode("utf-8"))

    if latest_heading_raw:
        _reserve_tail("- Latest charter entry: ", latest_heading_raw, min(160, remaining))
    if recent_updates_raw:
        _reserve_tail(
            "- Recent steering & revisions: ",
            recent_updates_raw,
            max(180, min(360, remaining // 2)),
        )

    summary_lines: list[str] = []

    def _try_append(prefix: str, content: str, cap: int) -> None:
        nonlocal remaining
        if not content or remaining < len(prefix.encode("utf-8")) + 16:
            return
        sep = 1 if summary_lines else 0
        line_budget = min(cap, remaining - sep)
        text_budget = line_budget - len(prefix.encode("utf-8"))
        if text_budget < 16:
            return
        trimmed = _utf8_trim_boundary(content, text_budget)
        if not trimmed:
            return
        line = f"{prefix}{trimmed}"
        summary_lines.append(line)
        remaining -= sep + len(line.encode("utf-8"))

    _try_append("- Goal summary: ", goal_raw, max(200, int(remaining * 0.45)))
    if stop_raw:
        _try_append("- Stop conditions: ", stop_raw, max(140, int(remaining * 0.40)))
    if invariant_raw:
        _try_append("- Hard invariants: ", invariant_raw, max(140, int(remaining * 0.55)))
    if comments_raw:
        _try_append("- Key requirements: ", comments_raw, remaining)

    summary_lines.extend(reversed(tail_lines))
    if not summary_lines:
        return header, digest, ()
    return f"{header}\n" + "\n".join(summary_lines), digest, ()


def format_operator_intent_context_block(session_dir: Path) -> tuple[str, str]:
    """Render active `shared/operator_intent.md` in full for Turn-1, rotation, and compaction anchors."""
    intent_path, digest, revision, full_text = read_operator_intent_snapshot(session_dir)
    if not full_text:
        return "", ""
    rev_c = f"revision={revision}, " if revision > 0 else ""
    header = (
        f"{OPERATOR_INTENT_CONTEXT_HEADING}\n- Source: `{intent_path}` ({rev_c}sha256=`{digest}`)"
    )
    active_lines = read_active_operator_intent_lines(intent_path.parent, raw_text=full_text)
    body = "\n".join(active_lines).strip() if active_lines else full_text
    return f"{header}\n\n{body}", digest


def _read_all_task_revisions(session_dir: Path) -> dict[int, Mapping[str, object]]:
    """Load persisted `runtime/task/revision_*.json` submissions keyed by revision number."""
    task_dir = session_dir.expanduser().resolve() / WorkflowConfig.RUNTIME_DIR_NAME / "task"
    if not task_dir.is_dir():
        return {}
    revisions: dict[int, Mapping[str, object]] = {}
    with suppress(OSError):
        for path in task_dir.glob("revision_*.json"):
            if (match := _REVISION_FILE_NUM_RE.match(path.stem)) is None:
                continue
            with suppress(OSError, UnicodeDecodeError, json.JSONDecodeError):
                raw = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(raw, Mapping):
                    sub = (
                        nested
                        if isinstance(nested := raw.get("task_submission"), Mapping)
                        else raw
                    )
                    if isinstance(sub, Mapping):
                        revisions[int(match.group(1))] = sub
    return revisions


def _build_task_revision_delta_lines(
    session_dir: Path,
    *,
    previous_revision: int = 0,
    max_bytes: int = DEFAULT_COMPACT_OPERATOR_INTENT_MAX_BYTES,
) -> tuple[int, list[str]]:
    """Compute concise changed-field bullet lines between a prior and latest `TaskRevision`."""
    revs = _read_all_task_revisions(session_dir)
    if not revs:
        return 0, []
    ordered_nums = sorted(revs)
    latest_num = ordered_nums[-1]
    if len(ordered_nums) < 2:
        return latest_num, []

    if previous_revision >= latest_num:
        return latest_num, []
    if previous_revision > 0:
        earlier = [n for n in ordered_nums if n <= previous_revision]
        base_num = earlier[-1] if earlier else ordered_nums[-2]
    else:
        base_num = ordered_nums[-2]
    if base_num >= latest_num:
        return latest_num, []

    prev_sub = revs[base_num]
    cur_sub = revs[latest_num]
    delta_lines: list[str] = []

    prev_goal = str(prev_sub.get("goal") or "").strip()
    cur_goal = str(cur_sub.get("goal") or "").strip()
    if cur_goal != prev_goal:
        prev_lines = [ln.strip() for ln in prev_goal.splitlines() if ln.strip()]
        cur_lines = [ln.strip() for ln in cur_goal.splitlines() if ln.strip()]
        matcher = difflib.SequenceMatcher(a=prev_lines, b=cur_lines, autojunk=False)
        added_goal: list[str] = []
        removed_goal: list[str] = []
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag in ("insert", "replace"):
                added_goal.extend(cur_lines[j1:j2])
            if tag in ("delete", "replace"):
                removed_goal.extend(prev_lines[i1:i2])
        if added_goal:
            joined_add = _utf8_trim_boundary(" | ".join(added_goal), max(240, max_bytes // 3))
            delta_lines.append(
                f"- Updated goal (`rev #{base_num} -> #{latest_num}`): {joined_add}"
            )
        if removed_goal:
            joined_rem = _utf8_trim_boundary(" | ".join(removed_goal), 200)
            delta_lines.append(
                f"- Removed/superseded goal clauses (`rev #{base_num} -> #{latest_num}`): {joined_rem}"
            )

    def _clean_str_list(raw: object) -> list[str]:
        if not isinstance(raw, list):
            return []
        return [str(x).strip() for x in raw if x is not None and str(x).strip()]

    prev_comments = _clean_str_list(prev_sub.get("task_comments"))
    cur_comments = _clean_str_list(cur_sub.get("task_comments"))
    prev_c_set, cur_c_set = set(prev_comments), set(cur_comments)
    added_comments = [c for c in cur_comments if c not in prev_c_set]
    removed_comments = [c for c in prev_comments if c not in cur_c_set]
    for item in added_comments[:6]:
        delta_lines.append(f"- Added requirement: {_utf8_trim_boundary(item, 240)}")
    if len(added_comments) > 6:
        delta_lines.append(f"- (+{len(added_comments) - 6} more added requirement(s) on disk)")
    for item in removed_comments[:4]:
        delta_lines.append(f"- Removed requirement: {_utf8_trim_boundary(item, 180)}")

    raw_prev_cons = prev_sub.get("constraints")
    prev_cons: Mapping[str, object] = raw_prev_cons if isinstance(raw_prev_cons, Mapping) else {}
    raw_cur_cons = cur_sub.get("constraints")
    cur_cons: Mapping[str, object] = raw_cur_cons if isinstance(raw_cur_cons, Mapping) else {}
    prev_stops = _clean_str_list(prev_cons.get("stop_conditions"))
    cur_stops = _clean_str_list(cur_cons.get("stop_conditions"))
    if cur_stops != prev_stops:
        added_stops = [s for s in cur_stops if s not in set(prev_stops)]
        removed_stops = [s for s in prev_stops if s not in set(cur_stops)]
        if added_stops:
            delta_lines.append(f"- Added stop condition(s): {format_human_list(added_stops)}")
        if removed_stops:
            delta_lines.append(f"- Removed stop condition(s): {format_human_list(removed_stops)}")

    raw_prev_cc = prev_cons.get("common_constraints")
    prev_cc = dict(raw_prev_cc) if isinstance(raw_prev_cc, Mapping) else {}
    raw_cur_cc = cur_cons.get("common_constraints")
    cur_cc = dict(raw_cur_cc) if isinstance(raw_cur_cc, Mapping) else {}
    for k in sorted(set(prev_cc) | set(cur_cc)):
        if k not in prev_cc:
            delta_lines.append(f"- Added invariant `{k}` = `{cur_cc[k]}`")
        elif k not in cur_cc:
            delta_lines.append(f"- Removed invariant `{k}`")
        elif prev_cc[k] != cur_cc[k]:
            delta_lines.append(f"- Updated invariant `{k}`: `{prev_cc[k]}` -> `{cur_cc[k]}`")

    budget_changes: list[str] = []
    for field_name, label in (
        ("time_budget", "time_budget"),
        ("token_budget", "token_budget"),
        ("cost_budget", "cost_budget"),
    ):
        if prev_cons.get(field_name) != cur_cons.get(field_name):
            budget_changes.append(f"`{label}`: {prev_cons.get(field_name)} -> {cur_cons.get(field_name)}")
    if budget_changes:
        delta_lines.append("- Updated budget limits: " + ", ".join(budget_changes))

    return latest_num, delta_lines


def _is_charter_block_heading(first_line: str) -> bool:
    """Return whether a `## [...] <source>` heading belongs to the active synthesized task charter."""
    _, _, source_title = first_line.strip().partition("] ")
    return source_title.strip().startswith(_CHARTER_SOURCE_PREFIXES)


def format_operator_intent_delta_block(
    session_dir: Path,
    *,
    delivered_blocks: Sequence[str],
    delivered_task_revision: int = 0,
    seen_note_blocks: Sequence[str] = (),
    max_bytes: int = DEFAULT_COMPACT_OPERATOR_INTENT_MAX_BYTES,
) -> tuple[str, str, tuple[str, ...]]:
    """Render concise revision deltas and all newly added/updated note blocks without re-dumping full text.

    Protects active members' KV caches across mid-run `submit_task` and steering edits:
    - Computes exact changed fields (`goal` additions & removals, added/removed `task_comments`,
      `stop_conditions`, `common_constraints`, budgets) from `runtime/task/revision_*.json`.
    - Compares non-charter `## [...]` note blocks against exact seen signatures (`seen_note_blocks`
      or `delivered_blocks`), delivering every newly added or in-place-updated note in order
      without relying on file `st_mtime` or tail-only indexing.
    - Never falls back to blasting a multi-KB full charter back into an already-running seat.
    """
    intent_path, digest, revision, full_text = read_operator_intent_snapshot(session_dir)
    if not full_text:
        return "", "", ()
    current_sigs = read_operator_intent_block_signatures(full_text)
    _, blocks = _split_intent_sections(full_text)
    had_full_blocks = bool(delivered_blocks)
    return_blocks = current_sigs if had_full_blocks else ()
    rev_c = f"revision={revision}, " if revision > 0 else ""
    header = (
        f"{OPERATOR_INTENT_DELTA_HEADING}\n"
        f"- Source: `{intent_path}` ({rev_c}sha256=`{digest}`; "
        "open directly via `read_file` whenever you need full verbatim clauses)"
    )

    _, rev_delta_lines = _build_task_revision_delta_lines(
        session_dir,
        previous_revision=delivered_task_revision,
        max_bytes=max_bytes,
    )
    seen_notes_set = set(seen_note_blocks) | set(delivered_blocks)
    note_blocks = [
        (full_sec, sig)
        for full_sec, sig in blocks
        if full_sec and not _is_charter_block_heading(full_sec.splitlines()[0])
    ]
    new_notes = [
        full_sec for full_sec, sig in note_blocks if sig and sig not in seen_notes_set
    ]

    body_sections: list[str] = []
    if rev_delta_lines:
        body_sections.append("\n".join(rev_delta_lines))
    if new_notes:
        trimmed_notes: list[str] = []
        note_budget = max(1024, max_bytes)
        used = 0
        for note_sec in new_notes:
            cleaned_note = "\n".join(
                _strip_duplicate_intent_boilerplate(note_sec, seen_boilerplate_norms=set())
            ).strip()
            if not cleaned_note:
                continue
            cost = len(cleaned_note.encode("utf-8"))
            if used + cost <= note_budget or not trimmed_notes:
                trimmed_notes.append(
                    cleaned_note
                    if cost <= note_budget
                    else _utf8_trim_boundary(cleaned_note, note_budget)
                )
                used += cost
            else:
                remaining_notes = len(new_notes) - len(trimmed_notes)
                trimmed_notes.append(
                    f"- (+{remaining_notes} additional steering note(s) on disk at `{intent_path}`)"
                )
                break
        if trimmed_notes:
            body_sections.append("\n\n".join(trimmed_notes))

    if body_sections:
        rendered = f"{header}\n\n" + "\n\n".join(body_sections).strip()
        return rendered, digest, return_blocks

    # Fallback when `operator_intent.md` was modified directly on disk without a new
    # `revision_*.json` or note block: emit a compact bounded summary pointer, never a full dump.
    compact_block, _, _ = format_operator_intent_compact_summary_block(
        session_dir,
        max_bytes=max_bytes,
    )
    if compact_block:
        delta_compact = compact_block.replace(
            OPERATOR_INTENT_CONTEXT_HEADING,
            OPERATOR_INTENT_DELTA_HEADING,
            1,
        )
        return delta_compact, digest, return_blocks
    return header, digest, return_blocks


def build_operator_intent_pointer_lines(session_dir: Path) -> list[str]:
    """Build single-owner `shared/operator_intent.md` pointer lines for ordinary intermediate steps."""
    intent_path, digest, revision, raw_text = read_operator_intent_snapshot(session_dir)
    if not raw_text:
        return []
    headings = extract_operator_intent_headings(raw_text)
    latest_c = f"; latest entry `{headings[-1]}`" if headings else ""
    rev_c = f"revision={revision}, " if revision > 0 else ""
    return [
        f"- Task requirements (`{intent_path}`, {rev_c}sha256=`{digest}`, {len(raw_text.encode('utf-8')):,} bytes{latest_c}): "
        "summary delivered on Turn 1 and updates re-injected automatically after any compaction, rotation, reset, or task edit; "
        "open directly via `read_file` anytime you need exact verbatim wording."
    ]


# ------------------------------------------------------------------
# Per-conversation `operator_intent.md` delivery persistence & recovery
# ------------------------------------------------------------------


def _intent_delivery_ledger_path(
    session_directory: Path, workgroup_name: str, agent_name: str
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
    """Persist the exact `OperatorIntentDeliveryState` accepted by the active conversation."""
    if not (clean_digest := delivered_digest.strip()):
        return
    target = _intent_delivery_ledger_path(session_directory, workgroup_name, agent_name)
    payload = {
        "conversation_key": conversation_key.strip(),
        "transcript_tokens": list(_transcript_identity_tokens(transcript_files)),
        "delivered_digest": clean_digest,
        "delivered_blocks": [sig for sig in delivered_blocks if isinstance(sig, str) and sig],
        "delivered_task_revision": max(0, int(delivered_task_revision)),
        "seen_note_blocks": [sig for sig in seen_note_blocks if isinstance(sig, str) and sig],
    }
    with suppress(OSError):
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with exclusive_file_lock(target.with_suffix(".json.lock")):
            write_private_text(target, json.dumps(payload, ensure_ascii=False) + "\n")


def clear_operator_intent_delivery(
    session_directory: Path, workgroup_name: str, agent_name: str
) -> None:
    """Clear persisted intent-delivery state when a member archives or resets its conversation."""
    with suppress(OSError):
        _intent_delivery_ledger_path(session_directory, workgroup_name, agent_name).unlink(
            missing_ok=True
        )


def _collect_intent_strings_from_json(node: object, out: list[str]) -> None:
    """Recursively collect decoded string fields carrying injected `operator_intent.md` headings or pointers."""
    if isinstance(node, str):
        if (
            OPERATOR_INTENT_CONTEXT_HEADING in node
            or OPERATOR_INTENT_DELTA_HEADING in node
            or ("- Task requirements (`" in node and "sha256=`" in node)
        ):
            out.append(node)
    elif isinstance(node, Mapping):
        for val in node.values():
            _collect_intent_strings_from_json(val, out)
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
                "operator_intent.md" not in raw_line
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

    last_digest = ""
    last_was_compact_summary = False
    pointer_digest = ""
    pointer_latest_heading = ""
    pointer_revision = 0
    observed_task_rev = 0
    norm_segments: list[str] = []
    consolidated_up_to_rev = 0
    for text in candidates:
        has_full = OPERATOR_INTENT_CONTEXT_HEADING in text
        has_delta = OPERATOR_INTENT_DELTA_HEADING in text
        if has_full or has_delta:
            anchor = OPERATOR_INTENT_CONTEXT_HEADING if has_full else OPERATOR_INTENT_DELTA_HEADING
            segment = text[text.find(anchor) :].split(f"\n{WORKING_REGISTER_HEADING}", 1)[0]
            if (src_match := _DELIVERED_INTENT_SOURCE_RE.search(segment)) is not None:
                if src_match.group(1) and src_match.group(1) == "1" and observed_task_rev == 0:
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
                    rev_tok = rev_match.group(1) or rev_match.group(2)
                    if rev_tok and rev_tok.isdigit():
                        observed_task_rev = max(observed_task_rev, int(rev_tok))
                for full_sec, _ in _split_intent_sections(segment)[1]:
                    head = full_sec.splitlines()[0].strip()
                    for pat in (_CONSOLIDATED_SUPERSEDED_RE, _TASK_REVISION_UPDATE_HEADING_RE):
                        if m := pat.match(head):
                            consolidated_up_to_rev = max(consolidated_up_to_rev, int(m.group(1)))
                            observed_task_rev = max(observed_task_rev, int(m.group(1)))
        if (
            "\n## 2. Recent Task & Watchdog Notes\n" not in text
            and (ptr_match := _DELIVERED_INTENT_POINTER_RE.search(text)) is not None
        ):
            pointer_revision = int(ptr_match.group(1)) if ptr_match.group(1) else 0
            pointer_digest = ptr_match.group(2)
            pointer_latest_heading = (ptr_match.group(3) or "").strip()
            if pointer_latest_heading and (
                hm := _CHARTER_REV_HEADING_RE.search(pointer_latest_heading)
            ):
                tok = hm.group(1) or hm.group(2)
                if tok and tok.isdigit():
                    observed_task_rev = max(observed_task_rev, int(tok))

    effective_digest = last_digest or pointer_digest
    if not effective_digest:
        return OperatorIntentDeliveryState()
    _, current_digest, _, full_text = read_operator_intent_snapshot(intent_session_dir)
    current_task_rev, _ = task_state.read_latest_task_revision_with_number(intent_session_dir)
    if current_digest and effective_digest == current_digest:
        resolved_rev = max(observed_task_rev, current_task_rev)
        current_note_sigs = read_operator_intent_note_signatures(full_text)
        if last_was_compact_summary:
            return OperatorIntentDeliveryState(
                digest=effective_digest,
                delivered_blocks=(),
                delivered_task_revision=resolved_rev,
                seen_note_blocks=current_note_sigs,
            )
        return OperatorIntentDeliveryState(
            digest=effective_digest,
            delivered_blocks=read_operator_intent_block_signatures(full_text),
            delivered_task_revision=resolved_rev,
            seen_note_blocks=current_note_sigs,
        )

    blocks = _split_intent_sections(full_text)[1] if full_text else []
    if not norm_segments:
        if not blocks or not pointer_latest_heading:
            return OperatorIntentDeliveryState(
                digest=effective_digest,
                delivered_task_revision=observed_task_rev,
            )
        cutoff_idx = next(
            (
                i
                for i in range(len(blocks) - 1, -1, -1)
                if blocks[i][0].splitlines()[0].strip().removeprefix("## ").strip()
                == pointer_latest_heading
            ),
            -1,
        )
        if cutoff_idx < 0:
            return OperatorIntentDeliveryState(
                digest=effective_digest,
                delivered_task_revision=observed_task_rev,
            )
        delivered_ptr_sigs: list[str] = []
        seen_ptr_notes: list[str] = []
        for full_sec, sig in blocks[: cutoff_idx + 1]:
            if not sig or sig in delivered_ptr_sigs:
                continue
            rev_m = _TASK_REVISION_UPDATE_HEADING_RE.match(full_sec.splitlines()[0].strip())
            if rev_m and pointer_revision > 0 and int(rev_m.group(1)) > pointer_revision:
                continue
            delivered_ptr_sigs.append(sig)
            if not _is_charter_block_heading(full_sec.splitlines()[0]):
                seen_ptr_notes.append(sig)
        return OperatorIntentDeliveryState(
            digest=effective_digest,
            delivered_blocks=tuple(delivered_ptr_sigs),
            delivered_task_revision=observed_task_rev,
            seen_note_blocks=tuple(seen_ptr_notes),
        )

    delivered_sigs: list[str] = []
    seen_note_sigs: list[str] = []
    corpus = "\n".join(norm_segments)
    for idx, (full_sec, sig) in enumerate(blocks):
        if not sig or sig in delivered_sigs:
            continue
        is_charter = _is_charter_block_heading(full_sec.splitlines()[0])
        rev_m = _TASK_REVISION_UPDATE_HEADING_RE.match(full_sec.splitlines()[0].strip())
        matched = (
            (idx == 0 and not last_was_compact_summary)
            or sig in corpus
            or bool(rev_m and int(rev_m.group(1)) <= consolidated_up_to_rev)
        )
        if (
            not matched
            and len(
                stripped_sec := _strip_duplicate_intent_boilerplate(
                    full_sec, seen_boilerplate_norms=set()
                )
            )
            > 1
        ):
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
            candidate_path,
            intent_session_dir=intent_session_dir,
        )
        if state.digest:
            return state
    return OperatorIntentDeliveryState()


def restore_operator_intent_delivery(
    session_directory: Path,
    workgroup_name: str,
    agent_name: str,
    *,
    intent_session_dir: Path,
    conversation_key: str = "",
    transcript_files: Sequence[Path] = (),
) -> OperatorIntentDeliveryState:
    """Restore the single-owner `OperatorIntentDeliveryState` for an active saved conversation in one read."""
    ledger_path = _intent_delivery_ledger_path(session_directory, workgroup_name, agent_name)
    active_tokens = set(_transcript_identity_tokens(transcript_files))
    clean_conv = conversation_key.strip()

    if ledger_path.is_file():
        with suppress(OSError, UnicodeDecodeError, json.JSONDecodeError):
            if isinstance(parsed := json.loads(ledger_path.read_text(encoding="utf-8")), Mapping):
                saved_digest = str(parsed.get("delivered_digest") or "").strip()
                saved_conv = str(parsed.get("conversation_key") or "").strip()
                raw_toks = parsed.get("transcript_tokens")
                saved_tokens = (
                    {str(t).strip() for t in raw_toks if str(t).strip()}
                    if isinstance(raw_toks, list)
                    else set()
                )
                matches_id = (
                    bool(clean_conv and saved_conv and clean_conv == saved_conv)
                    or bool(
                        active_tokens
                        and saved_tokens
                        and not active_tokens.isdisjoint(saved_tokens)
                    )
                    or (
                        not clean_conv and not saved_conv and not active_tokens and not saved_tokens
                    )
                )
                if saved_digest and matches_id:
                    has_explicit_blocks = "delivered_blocks" in parsed and isinstance(
                        parsed.get("delivered_blocks"), list
                    )
                    raw_b = parsed.get("delivered_blocks")
                    blocks = (
                        tuple(str(b) for b in raw_b if isinstance(b, str) and b)
                        if isinstance(raw_b, list)
                        else ()
                    )
                    raw_rev = parsed.get("delivered_task_revision")
                    saved_rev = (
                        int(raw_rev)
                        if isinstance(raw_rev, int) and not isinstance(raw_rev, bool) and raw_rev > 0
                        else 0
                    )
                    raw_notes = parsed.get("seen_note_blocks")
                    has_explicit_notes = isinstance(raw_notes, list)
                    seen_notes = (
                        tuple(str(n) for n in raw_notes if isinstance(n, str) and n)
                        if isinstance(raw_notes, list)
                        else ()
                    )
                    if not has_explicit_blocks or not has_explicit_notes or saved_rev == 0:
                        _, cur_digest, _, cur_text = read_operator_intent_snapshot(
                            intent_session_dir
                        )
                        if cur_digest and saved_digest == cur_digest:
                            if not has_explicit_blocks:
                                blocks = read_operator_intent_block_signatures(cur_text)
                            if not has_explicit_notes:
                                seen_notes = read_operator_intent_note_signatures(cur_text)
                            if saved_rev == 0:
                                saved_rev, _ = task_state.read_latest_task_revision_with_number(
                                    intent_session_dir
                                )
                    return OperatorIntentDeliveryState(
                        digest=saved_digest,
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
# Live Working Register assembly and KV-cache-safe tail reminder
# ------------------------------------------------------------------


def _settled_item_fp(item: ExplorationItem | None) -> str | None:
    """Return an immutable content fingerprint for settled `mature` or `retired` items."""
    if item is None or item.status not in ("mature", "retired"):
        return None
    return item.verified_workspace_fingerprint or item.submitted_workspace_fingerprint


def collect_pool_register_state(
    session_dir: Path,
    items: Sequence[ExplorationItem],
    *,
    active_workspace_override: Path | None = None,
) -> tuple[list[str], list[str], Path | None]:
    """Collect recent falsified dead ends, code footprint lines, and the active workspace path."""
    dead_ends: list[str] = []
    seen_dead: set[tuple[str, str]] = set()
    for item in reversed(items):
        why = (item.branch_stop_reason or item.analysis_summary or "").strip()
        if (
            item.exploration_id
            and item.exploration_id != BASELINE_ID
            and item.status == "retired"
            and why
            and (item.exploration_id, " ".join(item.name.split()).lower()) not in seen_dead
        ):
            dead_ends.append(f"- `#{item.exploration_id}` ({item.name}): {why}")
            seen_dead.add((item.exploration_id, " ".join(item.name.split()).lower()))
            if len(dead_ends) >= 5:
                break
    dead_ends.reverse()

    base_item = next((it for it in items if it.exploration_id == BASELINE_ID), None)
    base_lines: int | None = None
    if base_item and base_item.code_workspace_path:
        bfp = collect_workspace_code_footprint(
            Path(base_item.code_workspace_path), workspace_fingerprint=_settled_item_fp(base_item)
        )
        if (
            isinstance(sf := bfp.get("source_files"), int)
            and sf > 0
            and isinstance(rt := bfp.get("total_lines"), int)
        ):
            base_lines = rt

    target_ws, target_prefix, target_label, target_fp = (
        active_workspace_override,
        "Active workspace",
        "worktree",
        None,
    )
    if target_ws is not None:
        res_ovr = target_ws.expanduser().resolve()
        matched = next(
            (
                it
                for it in reversed(items)
                if it.exploration_id
                and it.code_workspace_path
                and (ws_exp := safe_expanduser(it.code_workspace_path)) is not None
                and ws_exp.resolve() == res_ovr
            ),
            None,
        )
        if matched and matched.exploration_id:
            target_label = f"#{matched.exploration_id}"
    else:
        lead = next(
            (
                it
                for it in reversed(items)
                if it.exploration_id != BASELINE_ID
                and it.status == "mature"
                and it.code_workspace_path
                and Path(it.code_workspace_path).is_dir()
            ),
            base_item,
        )
        if lead and lead.code_workspace_path:
            target_ws = Path(lead.code_workspace_path)
            target_prefix = (
                "Baseline workspace"
                if lead.exploration_id == BASELINE_ID
                else "Latest mature frontier workspace"
            )
            target_label = f"#{lead.exploration_id}"
            target_fp = _settled_item_fp(lead)

    footprint_lines: list[str] = []
    if target_ws is not None and target_ws.is_dir():
        fp = collect_workspace_code_footprint(
            target_ws, baseline_total_lines=base_lines, workspace_fingerprint=target_fp
        )
        raw_top = fp.get("top_largest_files")
        top_txt = (
            ", ".join(f"`{n}` ({c}L)" for n, c in raw_top)
            if isinstance(raw_top, list) and raw_top
            else "none"
        )
        d_txt = (
            f" (vs `#0`: {dv:+d}L)"
            if isinstance(dv := fp.get("delta_vs_baseline_lines"), int)
            else ""
        )
        footprint_lines.append(
            f"- {target_prefix} `{target_label}` (`{target_ws}`): {fp['source_files']} source files, "
            f"{fp['total_lines']} total lines{d_txt} | Largest files: {top_txt}"
        )
    if (hotspots_file := session_dir / SHARED_DIR_NAME / CODEBASE_HOTSPOTS_FILENAME).is_file():
        footprint_lines.append(
            f"- Codebase hotspot symbol map (`Lstart-Lend` spans): `{hotspots_file.resolve()}`"
        )
    if (
        arch_root := session_dir / WorkflowConfig.RUNTIME_DIR_NAME / "reference_shared_archive"
    ).is_dir() and (arch_refs := sorted(p.name for p in arch_root.iterdir() if p.is_dir())):
        footprint_lines.append(
            f"- Read-only `--reference` shared archive(s): `{arch_root}` ({', '.join(arch_refs)})"
        )
    return dead_ends, footprint_lines, target_ws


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
    """Overwrite `<session>/runtime/registers/<seat>.md` in place with live non-compressed truths."""
    resolved = session_directory.expanduser().resolve()
    target_session = (
        target_session_directory.expanduser().resolve()
        if target_session_directory is not None
        else (
            resolved.parents[1]
            if not (resolved / SHARED_DIR_NAME).is_dir()
            and resolved.parent.name == "subworkflows"
            and (resolved.parents[1] / SHARED_DIR_NAME).is_dir()
            else resolved
        )
    )
    shared_dir = target_session / SHARED_DIR_NAME
    if items is not None:
        resolved_items = list(items)
    else:
        resolved_items = []
        if (target_session / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME).is_file():
            with suppress(OSError, sqlite3.Error, ValueError):
                resolved_items = ExplorationPool(target_session, read_only=True).list()

    goal, constraint_lines = read_task_goal_and_constraints(target_session)
    target_has_intent = (target_session / SHARED_DIR_NAME / "operator_intent.md").is_file()
    is_attached_subworkflow = (
        resolved != target_session
        and resolved.parent.name == WorkflowConfig.SUBWORKFLOWS_DIR_NAME
        and len(resolved.parents) >= 2
        and resolved.parents[1] == target_session
    )
    if not goal and target_session != resolved and not (is_attached_subworkflow and target_has_intent):
        goal, local_constraints = read_task_goal_and_constraints(resolved)
        if not constraint_lines:
            constraint_lines = local_constraints
    intent_ptr = [
        *(build_operator_intent_pointer_lines(resolved) if target_session != resolved else ()),
        *build_operator_intent_pointer_lines(target_session),
    ]
    intent_ptr = list(dict.fromkeys(intent_ptr))
    dead_ends, footprint_lines, resolved_ws = collect_pool_register_state(
        target_session, resolved_items, active_workspace_override=active_workspace
    )
    lit_dir, repos_dir = resolve_cache_subdirs(target_session)
    papers_n, repos_n = count_cached_corpus_entries(
        literature_dir=lit_dir,
        repos_dir=repos_dir,
        session_dir=target_session,
    )

    reg_file = working_register_path(resolved, active_member)
    reg_lock_path = reg_file.with_suffix(f"{reg_file.suffix}.lock")
    with exclusive_file_lock(reg_lock_path):
        bottom_notes = extract_seat_scratchpad_notes(reg_file)
        inline_notes = _extract_inline_scratch_notes(reg_file)
        if bottom_notes and inline_notes and inline_notes not in bottom_notes:
            preserved_scratchpad = f"{bottom_notes}\n\n{inline_notes}"
        else:
            preserved_scratchpad = bottom_notes or inline_notes
        worktree_notes = ""
        if (
            resolved_ws is not None
            and (wt_reg := resolved_ws / ".git" / "forersi_register.md").is_file()
        ):
            with suppress(OSError, UnicodeDecodeError):
                if raw_note := wt_reg.read_text(encoding="utf-8", errors="replace").strip():
                    worktree_notes = f"Source `{wt_reg}`:\n{raw_note}"

        reanchor_paths = match_sensitive_principle_paths(
            touched_paths,
            planned_paths=planned_paths,
            repository_root=repository_root
            or (resolved_ws if resolved_ws and (resolved_ws / "docs").is_dir() else None),
            compacted=compaction_reanchor_due,
            default_topics=default_topics,
        )
        focus_line = _format_register_live_focus_line(
            resolved,
            active_member=active_member,
            active_step=active_step,
            compaction_events=compaction_events,
            compaction_reanchor_due=compaction_reanchor_due,
        )
        lines: list[str] = [WORKING_REGISTER_HEADING, focus_line]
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
            lines.extend(
                ["\n## 2. Recent Task & Watchdog Notes", *(f"- {s}" for s in clean_steers)]
            )
        for sec_title, sec_rows in dynamic_sections:
            if sec_title.strip() and (
                clean_rows := [r.rstrip() for r in sec_rows if r and r.strip()]
            ):
                lines.extend([f"\n## {sec_title.strip()}", *clean_rows])
        if worktree_notes:
            lines.extend(["\n## Agent / Maintainer Live Scratch Register", worktree_notes])

        knowledge_anchor_lines: list[str] = []
        kb_roots: list[tuple[str, Path]] = []
        seen_kb_roots: set[Path] = set()
        seen_package_names: set[str] = set()

        def _register_kb_root(label: str, path: Path, *, package_key: str | None = None) -> None:
            resolved_kb = path.resolve()
            if resolved_kb in seen_kb_roots:
                return
            if package_key is not None:
                norm_pkg = package_key.strip().lower()
                if norm_pkg and norm_pkg in seen_package_names:
                    return
                if norm_pkg:
                    seen_package_names.add(norm_pkg)
            seen_kb_roots.add(resolved_kb)
            kb_roots.append((label, resolved_kb))

        scan_sessions: tuple[tuple[str, Path], ...] = (
            (("", target_session), ("local:", resolved))
            if resolved != target_session
            else (("", target_session),)
        )
        session_shadowed_keys: set[str] = set()
        for prefix, sess_root in scan_sessions:
            session_kb_index = sess_root / "knowledge" / "index.md"
            if session_kb_index.is_file():
                sess_entries = KnowledgeStore(sess_root, package_roots=()).list_session()
                session_shadowed_keys.update(entry.relative_path for entry in sess_entries)
                if not prefix or sess_entries:
                    _register_kb_root(
                        f"{prefix}session" if prefix else "session",
                        session_kb_index.parent,
                    )
            runtime_kb_root = sess_root / WorkflowConfig.RUNTIME_DIR_NAME / "knowledge"
            if runtime_kb_root.is_dir():
                with suppress(OSError):
                    for pkg_dir in sorted(runtime_kb_root.iterdir()):
                        pkg_index = pkg_dir / "index.md"
                        if not pkg_dir.is_symlink() and pkg_dir.is_dir() and pkg_index.is_file():
                            manifest_name, _, _ = read_snapshot_package_provenance(pkg_dir)
                            logical_pkg = manifest_name or pkg_dir.name
                            _register_kb_root(
                                logical_pkg,
                                pkg_dir,
                                package_key=logical_pkg,
                            )
        for kb_label, kb_root in kb_roots:
            is_session_kb = kb_label == "session" or kb_label.endswith(":session")
            if not is_session_kb:
                pkg_entries = KnowledgeStore(
                    target_session,
                    directory=kb_root,
                    package_roots=(),
                ).list_session()
                if not pkg_entries or (
                    session_shadowed_keys
                    and all(
                        entry.relative_path in session_shadowed_keys for entry in pkg_entries
                    )
                ):
                    continue
            comp_files = list_knowledge_companion_files(kb_root)
            if not is_session_kb and session_shadowed_keys and comp_files:
                overlay_root = resolve_sibling_local_overlay_dir(kb_root)
                filtered_comp: list[Path] = []
                for comp_file in comp_files:
                    resolved_comp = comp_file.resolve()
                    rel_parts: tuple[str, ...] = ()
                    if resolved_comp.is_relative_to(kb_root):
                        rel_parts = resolved_comp.relative_to(kb_root).parts
                    elif overlay_root is not None and resolved_comp.is_relative_to(overlay_root):
                        rel_parts = resolved_comp.relative_to(overlay_root).parts
                    if (
                        len(rel_parts) >= 2
                        and f"{rel_parts[0]}/{rel_parts[1]}.md" in session_shadowed_keys
                    ):
                        continue
                    filtered_comp.append(comp_file)
                comp_files = tuple(filtered_comp)
            if comp_files:
                rel_companions = [
                    f"`{(comp_file.resolve().relative_to(kb_root).as_posix() if comp_file.resolve().is_relative_to(kb_root) else comp_file.resolve().as_posix())}`"
                    for comp_file in comp_files[:6]
                ]
                more_suffix = f" (+{len(comp_files) - 6} more)" if len(comp_files) > 6 else ""
                comp_clause = (
                    "companion `<category>/<slug>/*` scripts & `<15s` probes: "
                    + ", ".join(rel_companions)
                    + more_suffix
                )
            else:
                comp_clause = "inspect `<category>/<slug>.md` cards and sibling `<category>/<slug>/*` scripts/probes"
            knowledge_anchor_lines.append(
                f"- Knowledge `{kb_label}` (`{kb_root / 'index.md'}`): {comp_clause}"
            )

        lines.extend(
            [
                "\n## Verified Fast Probes, Code Footprint & Primary Research Anchors",
                *(
                    f"- Fast probe / command anchor: {c}"
                    for c in extract_live_probe_commands(shared_dir)
                ),
                *footprint_lines,
                *knowledge_anchor_lines,
                f"- Primary cache inventory: literature=`{lit_dir}` ({papers_n} unpacked) | repos=`{repos_dir}` ({repos_n} cloned)",
            ]
        )
        if dead_ends:
            lines.extend(["\n## Recently Falsified Dead Ends (Do Not Repeat)", *dead_ends])
        if reanchor_paths:
            lines.extend(
                [
                    "\n## Mandatory Self-Verification Standards on Disk (Full Modules, Callers, Rendered Prompts & Raw Outputs Beyond `git diff`)",
                    *(f"- `{p}`" for p in reanchor_paths),
                ]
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


def extract_seat_scratchpad_notes(register_file: Path) -> str:
    """Extract seat-authored notes stored below `SEAT_SCRATCHPAD_DIVIDER` in `register_file`."""
    if not register_file.is_file():
        return ""
    raw = ""
    with suppress(OSError, UnicodeDecodeError):
        raw = register_file.read_text(encoding="utf-8", errors="replace")
    if not raw.strip():
        return ""
    tail = ""
    if SEAT_SCRATCHPAD_DIVIDER in raw:
        tail = raw.split(SEAT_SCRATCHPAD_DIVIDER, 1)[1]
    elif SEAT_SCRATCHPAD_HEADING in raw:
        tail = raw.split(SEAT_SCRATCHPAD_HEADING, 1)[1]
    if not tail:
        return ""
    cleaned_lines: list[str] = []
    for line in tail.splitlines():
        stripped = line.strip()
        if stripped in (SEAT_SCRATCHPAD_HEADING, _SEAT_SCRATCHPAD_PLACEHOLDER):
            continue
        cleaned_lines.append(line.rstrip())
    return "\n".join(cleaned_lines).strip()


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
    reg_lock_path = reg_file.with_suffix(f"{reg_file.suffix}.lock")
    with exclusive_file_lock(reg_lock_path):
        notes = extract_seat_scratchpad_notes(reg_file)
        raw = ""
        with suppress(OSError, UnicodeDecodeError):
            raw = reg_file.read_text(encoding="utf-8", errors="replace")
        top_half = raw
        if SEAT_SCRATCHPAD_DIVIDER in top_half:
            top_half = top_half.split(SEAT_SCRATCHPAD_DIVIDER, 1)[0]
        elif SEAT_SCRATCHPAD_HEADING in top_half:
            top_half = top_half.split(SEAT_SCRATCHPAD_HEADING, 1)[0]
        archive_path: Path | None = None
        if notes:
            seq = len(list(reg_file.parent.glob(f"{reg_file.stem}.kick-*.archived.md"))) + 1
            archive_path = reg_file.with_name(f"{reg_file.stem}.kick-{seq}.archived.md")
            header = (
                f"# Archived Seat Scratchpad Before Kick Respawn (`{active_member or reg_file.stem}`)\n"
                f"- Kick reason: {reason.strip() or 'directional_reset'}\n\n"
            )
            try:
                write_private_text(archive_path, header + notes + "\n")
            except OSError as error:
                logger.warning("Failed to archive seat scratchpad to {}: {}", archive_path, error)
        cleared = (
            f"{top_half.rstrip()}\n\n{SEAT_SCRATCHPAD_DIVIDER}\n"
            f"{SEAT_SCRATCHPAD_HEADING}\n{_SEAT_SCRATCHPAD_PLACEHOLDER}\n"
        )
        try:
            write_private_text(reg_file, cleared)
        except OSError as error:
            logger.warning("Failed to clear seat scratchpad in {}: {}", reg_file, error)
    return archive_path


def format_working_register_reminder(
    register_markdown: str,
    *,
    reanchor_paths: Sequence[Path] = (),
    require_self_read: bool = False,
    compacted: bool = False,
    compaction_events: int = 0,
) -> str:
    """Render `register_markdown` as a clean tail section preserving prefix KV-cache."""
    if not (cleaned := register_markdown.strip()):
        return ""
    if not (require_self_read and reanchor_paths):
        return cleaned
    joined = ", ".join(f"`{p}`" for p in reanchor_paths)
    if compacted and compaction_events > 0:
        lead = (
            f"because your context just compacted (with active `shared/operator_intent.md` "
            f"requirements included inline above), use `git diff` only to locate changed paths "
            f"and re-open {joined} as needed alongside"
        )
    elif compacted:
        lead = (
            f"on this anchor turn (with active `shared/operator_intent.md` requirements or summary "
            f"above; open the file directly via `read_file` whenever you need exact verbatim "
            f"clauses), use `git diff` only to locate changed paths and re-open {joined} as "
            f"needed alongside"
        )
    else:
        lead = (
            f"because you are touching core code, prompt, or doc files, use `git diff` only to "
            f"locate changed paths and read {joined} in full (plus `shared/operator_intent.md` if "
            f"not already fresh in context),"
        )
    return (
        f"{cleaned}\n\nBefore you settle this step: {lead} the complete post-edit target modules "
        "(plus their callers and consumers), full rendered prompts or doc sections outside the "
        "diff, and raw runtime outputs in `artifacts/`. Share your concrete technical findings "
        "plainly in your reply, then call the active step exit tool in this same turn."
    )


def _build_compact_working_register_pointer(
    session_directory: Path,
    *,
    target_session_directory: Path | None = None,
    active_step: str | None,
    active_member: str | None,
    compaction_events: int,
    dynamic_sections: Sequence[tuple[str, Sequence[str]]],
) -> str:
    """Build a compact disk-pointer tail for uncompacted ordinary intermediate steps."""
    resolved = session_directory.expanduser().resolve()
    target_session = (
        target_session_directory.expanduser().resolve()
        if target_session_directory is not None
        else (
            resolved.parents[1]
            if not (resolved / SHARED_DIR_NAME).is_dir()
            and resolved.parent.name == "subworkflows"
            and (resolved.parents[1] / SHARED_DIR_NAME).is_dir()
            else resolved
        )
    )
    reg_file = working_register_path(resolved, active_member)
    focus_bits = [
        f"session=`{resolved.name}`",
        *([f"member=`{active_member}`"] if active_member else []),
        *([f"step=`{active_step}`"] if active_step else []),
        f"compactions={compaction_events}",
        f"register=`{reg_file}`",
    ]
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
    lines = [
        WORKING_REGISTER_HEADING,
        "- Live focus: " + " | ".join(focus_bits),
        *intent_lines,
        (
            f"- Persistent seat scratchpad: edit `{SEAT_SCRATCHPAD_HEADING}` at the bottom of "
            f"`{reg_file}` to retain suspended branches and deferred leads across steps and shifts."
        ),
    ]
    hotspots_candidate = target_session / SHARED_DIR_NAME / CODEBASE_HOTSPOTS_FILENAME
    if hotspots_candidate.is_file():
        lines.append(f"- Hotspot symbol spans (`Lstart-Lend`): `{hotspots_candidate.resolve()}`")
    session_kb_index = target_session / "knowledge" / "index.md"
    if session_kb_index.is_file():
        session_kb_store = KnowledgeStore(target_session)
        session_kb_entries = session_kb_store.list_session()
        if session_kb_entries:
            shadowed_map = session_kb_store.shadowed_package_map()
            preview = ", ".join(
                (
                    f"`{entry.relative_path}` [overrides {', '.join(overridden)}]"
                    if (overridden := shadowed_map.get(entry.relative_path))
                    else f"`{entry.relative_path}`"
                )
                for entry in session_kb_entries[-6:]
            )
            more = f" (+{len(session_kb_entries) - 6} more)" if len(session_kb_entries) > 6 else ""
            lines.append(
                f"- Live session knowledge (`{session_kb_index.resolve()}`, "
                f"{len(session_kb_entries)} card(s), authoritative over mounted packages): "
                f"{preview}{more}"
            )
    for _, sec_rows in dynamic_sections:
        clean_rows = [r.rstrip() for r in sec_rows if r and r.strip()]
        if clean_rows:
            lines.append(clean_rows[0])
    return "\n".join(lines)


def _extract_inline_scratch_notes(register_file: Path) -> str:
    """Preserve agent-authored scratch notes inside `<seat>.md` across workflow overwrites."""
    if not register_file.is_file():
        return ""
    text = ""
    with suppress(OSError, UnicodeDecodeError):
        text = register_file.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        return ""
    text = text.split(SEAT_SCRATCHPAD_DIVIDER, 1)[0].split(f"\n{SEAT_SCRATCHPAD_HEADING}", 1)[0]
    notes: list[str] = []
    for chunk in re.split(r"(?m)^##\s+", text)[1:]:
        head, _, body = chunk.partition("\n")
        title = head.strip()
        if title in ("Agent / Maintainer Live Scratch Register", "Seat Working Notes"):
            cleaned_body = body.strip()
            if cleaned_body and not cleaned_body.startswith("Source `"):
                notes.append(cleaned_body)
    return "\n\n".join(notes).strip()


def _extract_persisted_dynamic_sections(register_file: Path) -> list[tuple[str, list[str]]]:
    """Read custom driver `dynamic_sections` from an existing `<seat>.md` before upgrading a compact pointer."""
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


def _format_register_live_focus_line(
    resolved_session: Path,
    *,
    active_member: str | None,
    active_step: str | None,
    compaction_events: int,
    compaction_reanchor_due: bool,
) -> str:
    """Format the canonical line-2 `- Live focus:` header written to `runtime/registers/<seat>.md`."""
    focus_bits = [
        f"session=`{resolved_session.name}`",
        *([f"member=`{active_member}`"] if active_member else []),
        *([f"step=`{active_step}`"] if active_step else []),
        f"compactions={compaction_events}",
        f"reanchor_due={'yes' if compaction_reanchor_due else 'no'}",
    ]
    return "- Live focus: " + " | ".join(focus_bits)


def _register_header_is_stale(register_file: Path, *, expected_focus_line: str) -> bool:
    """Return `True` when `register_file` is absent or its `- Live focus:` header no longer matches."""
    if not register_file.is_file():
        return True
    with (
        suppress(OSError, UnicodeDecodeError),
        register_file.open("r", encoding="utf-8", errors="replace") as handle,
    ):
        for _ in range(4):
            line = handle.readline()
            if not line:
                break
            if line.startswith("- Live focus: "):
                return line.strip() != expected_focus_line.strip()
    return True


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
    """Persist `runtime/registers/<seat>.md` on disk and append or upgrade full re-anchor vs compact pointer tail."""
    needs_full_register = compaction_reanchor_due or any(s and s.strip() for s in latest_steers)
    base_prompt = prompt
    effective_dynamic = dynamic_sections
    if WORKING_REGISTER_HEADING in prompt:
        heading_pos = prompt.rfind(WORKING_REGISTER_HEADING)
        existing_tail = prompt[heading_pos:]
        if not needs_full_register or _FULL_WORKING_REGISTER_SECTION_MARKER in existing_tail:
            return prompt
        base_prompt = prompt[:heading_pos].rstrip()
        if not effective_dynamic:
            reg_file = working_register_path(session_directory, active_member)
            effective_dynamic = _extract_persisted_dynamic_sections(reg_file)

    resolved_session = session_directory.expanduser().resolve()
    reg_file = working_register_path(resolved_session, active_member)
    expected_focus_line = _format_register_live_focus_line(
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
        register_md = ""
        reanchor_paths = ()
    if needs_full_register:
        tail_body = register_md
    else:
        tail_body = _build_compact_working_register_pointer(
            resolved_session,
            target_session_directory=target_session_directory,
            active_step=active_step,
            active_member=active_member,
            compaction_events=compaction_events,
            dynamic_sections=effective_dynamic,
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
