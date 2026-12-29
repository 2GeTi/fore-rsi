# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Read-only `shared/operator_intent.md` and `TaskRevision` projection and block formatting.

Owns immutable snapshots, active-clause deduplication, block/note signatures, compact Turn-1
summaries (`<= 1.5 KB`), full re-anchor blocks, exact field-level revision deltas, and ordinary
turn disk pointers without holding file locks or mutating runtime state.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from forersi.config import WorkflowConfig
from forersi.utils.prompt_renderer import format_human_kv, format_human_list
from forersi.workflow_runtimes.exploration_pool import task_state
from forersi.workflow_runtimes.knowledge.shared_docs import (
    OPERATOR_INTENT_FILENAME,
    SHARED_DIR_NAME,
    extract_operator_intent_headings,
    is_task_charter_intent_source,
    split_operator_intent_document,
)

__all__ = [
    "DEFAULT_COMPACT_OPERATOR_INTENT_MAX_BYTES",
    "OPERATOR_INTENT_CONTEXT_HEADING",
    "OPERATOR_INTENT_DELTA_HEADING",
    "OperatorIntentSnapshot",
    "build_operator_intent_pointer_lines",
    "format_operator_intent_compact_summary_block",
    "format_operator_intent_context_block",
    "format_operator_intent_delta_block",
    "is_charter_block_heading",
    "read_active_operator_intent_lines",
    "read_latest_task_submission",
    "read_operator_intent_block_signatures",
    "read_operator_intent_note_signatures",
    "read_operator_intent_snapshot",
    "split_intent_sections",
    "strip_duplicate_intent_boilerplate",
]

DEFAULT_COMPACT_OPERATOR_INTENT_MAX_BYTES = 1536
OPERATOR_INTENT_CONTEXT_HEADING = WorkflowConfig.OPERATOR_INTENT_CONTEXT_HEADING
OPERATOR_INTENT_DELTA_HEADING = "# Task Requirements Update (`shared/operator_intent.md` delta)"

_REVISION_FILE_NUM_RE = re.compile(r"^revision_(\d+)$")
_FOLLOW_UP_BOILERPLATE_HEADING = "### follow-up checks"


@dataclass(frozen=True, slots=True)
class OperatorIntentSnapshot:
    """Immutable on-disk snapshot of `<session>/shared/operator_intent.md`."""

    path: Path
    digest: str = ""
    revision: int = 0
    full_text: str = ""

    @property
    def is_present(self) -> bool:
        """Return whether non-empty `shared/operator_intent.md` content exists on disk."""
        return bool(self.full_text)


# ------------------------------------------------------------------
# Read-only snapshots, clause deduplication, and block signatures
# ------------------------------------------------------------------


def read_operator_intent_snapshot(session_dir: Path) -> OperatorIntentSnapshot:
    """Read `<session>/shared/operator_intent.md` once into an immutable `OperatorIntentSnapshot`.

    Called by `turn_anchoring`, `register`, and block formatters. Returns an empty snapshot with
    the resolved path when absent or blank; never mutates disk state.
    """
    resolved = session_dir.expanduser().resolve()
    intent_path = (resolved / SHARED_DIR_NAME / OPERATOR_INTENT_FILENAME).resolve()
    if not intent_path.is_file():
        return OperatorIntentSnapshot(path=intent_path)
    raw_bytes = b""
    with suppress(OSError):
        raw_bytes = intent_path.read_bytes()
    raw_text = raw_bytes.decode("utf-8", errors="replace").strip() if raw_bytes else ""
    if not raw_text:
        return OperatorIntentSnapshot(path=intent_path)
    digest = hashlib.sha256(raw_bytes).hexdigest()[:16]
    revision = 0
    rev_file = resolved / WorkflowConfig.RUNTIME_DIR_NAME / ".operator-intent-revision.json"
    if rev_file.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError, ValueError, TypeError):
            parsed = json.loads(rev_file.read_text(encoding="utf-8"))
            if isinstance(parsed, Mapping) and isinstance(parsed.get("revision"), int):
                revision = max(0, int(parsed["revision"]))
    return OperatorIntentSnapshot(
        path=intent_path, digest=digest, revision=revision, full_text=raw_text
    )


def read_latest_task_submission(session_dir: Path) -> tuple[int, Mapping[str, object]] | None:
    """Return `(revision_number, task_submission_mapping)` from `runtime/task/revision_*.json`.

    Called by `intent_projection` and `register.read_task_goal_and_constraints`. Falls back to
    numbered globbing when revision numbering has gaps; returns `None` when absent.
    """
    rev_num, payload = task_state.read_latest_task_revision_with_number(session_dir)
    if isinstance(payload, Mapping):
        nested = payload.get("task_submission")
        sub = nested if isinstance(nested, Mapping) else payload
        return (rev_num, sub) if isinstance(sub, Mapping) else None
    revs = _read_all_task_revisions(session_dir)
    if not revs:
        return None
    latest_num = max(revs)
    return latest_num, revs[latest_num]


def read_active_operator_intent_lines(
    shared_dir: Path,
    *,
    raw_text: str | None = None,
) -> list[str]:
    """Read the active task charter and all unique user/steering notes with duplicate boilerplate stripped.

    Called by `turn_anchoring` and full/compact block formatters. Preserves 100% of historical
    `User request`, `Underlying goal & context`, and `Expanded checks` clauses while collapsing
    repeated `### Follow-up checks` tails and exact duplicate note bodies.
    """
    if raw_text is None and (intent_path := shared_dir / OPERATOR_INTENT_FILENAME).is_file():
        with suppress(OSError, UnicodeDecodeError):
            raw_text = intent_path.read_text(encoding="utf-8", errors="replace")
    if not (raw := (raw_text or "").strip()):
        return []
    preamble, blocks = split_intent_sections(raw)
    if not blocks:
        return [line.rstrip() for line in raw.splitlines() if line.strip()]

    seen_boilerplate: set[str] = set()
    root_block, _ = blocks[0]
    kept: list[str] = [
        *(line.rstrip() for line in preamble.splitlines() if line.strip()),
        *strip_duplicate_intent_boilerplate(root_block, seen_boilerplate_norms=seen_boilerplate),
    ]
    seen_bodies = {" ".join(root_block.partition("\n")[2].split()).lower()}
    for full_block, _ in blocks[1:]:
        cleaned = strip_duplicate_intent_boilerplate(
            full_block, seen_boilerplate_norms=seen_boilerplate
        )
        if (
            len(cleaned) > 1
            and (body_norm := " ".join(" ".join(line.split()) for line in cleaned[1:]).lower())
            and body_norm not in seen_bodies
        ):
            seen_bodies.add(body_norm)
            kept.extend(cleaned)
    return kept


def split_intent_sections(raw_text: str) -> tuple[str, list[tuple[str, str]]]:
    """Split `operator_intent.md` into `(preamble, [(full_section_block, body_signature), ...])`."""
    preamble, parsed = split_operator_intent_document(raw_text)
    return preamble, [(full_block, " ".join(body.split())) for full_block, _, body in parsed]


def strip_duplicate_intent_boilerplate(
    block_text: str,
    *,
    seen_boilerplate_norms: set[str],
) -> list[str]:
    """Drop repeated generic `### Follow-up checks` template tails across sections."""
    raw_lines = [line.rstrip() for line in block_text.splitlines() if line.strip()]
    kept: list[str] = []
    idx = 0
    while idx < len(raw_lines):
        if raw_lines[idx].strip().lower() == _FOLLOW_UP_BOILERPLATE_HEADING:
            cursor = idx + 1
            while cursor < len(raw_lines) and not raw_lines[cursor].lstrip().startswith("### "):
                cursor += 1
            tail = raw_lines[idx + 1 : cursor]
            norm_tail = " ".join(" ".join(item.split()) for item in tail).lower()
            if norm_tail and norm_tail not in seen_boilerplate_norms:
                seen_boilerplate_norms.add(norm_tail)
                kept.extend([raw_lines[idx], *tail])
            idx = cursor
        else:
            kept.append(raw_lines[idx])
            idx += 1
    return kept


def is_charter_block_heading(first_line: str) -> bool:
    """Return whether a `## [...] <source>` heading belongs to the active synthesized task charter."""
    _, _, source_title = first_line.strip().partition("] ")
    return is_task_charter_intent_source(source_title)


def read_operator_intent_block_signatures(raw_text: str) -> tuple[str, ...]:
    """Return normalized body signatures for all `## [...]` entries in `operator_intent.md`."""
    if not raw_text.strip():
        return ()
    preamble, blocks = split_intent_sections(raw_text)
    if blocks:
        return tuple(sig for _, sig in blocks if sig)
    return (norm_p,) if (norm_p := " ".join(preamble.split())) else ()


def read_operator_intent_note_signatures(raw_text: str) -> tuple[str, ...]:
    """Return normalized body signatures for non-charter `## [...]` note blocks in `operator_intent.md`."""
    if not raw_text.strip():
        return ()
    _, blocks = split_intent_sections(raw_text)
    return tuple(
        sig
        for full_sec, sig in blocks
        if full_sec and sig and not is_charter_block_heading(full_sec.splitlines()[0])
    )


# ------------------------------------------------------------------
# Turn-1 compact summary, full context, delta diff, and pointer blocks
# ------------------------------------------------------------------


def format_operator_intent_compact_summary_block(
    session_dir: Path,
    *,
    max_bytes: int = DEFAULT_COMPACT_OPERATOR_INTENT_MAX_BYTES,
    snapshot: OperatorIntentSnapshot | None = None,
) -> tuple[str, str, tuple[str, ...]]:
    """Render a compact (`<= 1.5 KB`) goal & contract summary plus disk pointer for non-Coordinator seats.

    Called by `turn_anchoring.prepare_queued_turn_dispatch` on fresh Turn 1 and boundary handoffs
    of non-Coordinator, non-Checker seats (and as a bounded fallback from
    `format_operator_intent_delta_block`). Returns `(block_text, digest, delivered_blocks)`:
    - Returns the active block verbatim with all signatures when it fits within `max_bytes`.
    - When summarized, reserves tail byte budget upfront for the latest charter heading and recent
      steering/revisions and returns `()` for `delivered_blocks` so undelivered clauses stay unmarked.
    """
    snap = snapshot if snapshot is not None else read_operator_intent_snapshot(session_dir)
    if not snap.is_present:
        return "", "", ()
    current_sigs = read_operator_intent_block_signatures(snap.full_text)
    rev_clause = f"revision={snap.revision}, " if snap.revision > 0 else ""
    full_header = (
        f"{OPERATOR_INTENT_CONTEXT_HEADING}\n"
        f"- Source: `{snap.path}` ({rev_clause}sha256=`{snap.digest}`)"
    )
    active_lines = read_active_operator_intent_lines(snap.path.parent, raw_text=snap.full_text)
    active_body = "\n".join(active_lines).strip() if active_lines else snap.full_text
    inline_candidate = f"{full_header}\n\n{active_body}"
    if len(inline_candidate.encode("utf-8")) <= max_bytes:
        return inline_candidate, snap.digest, current_sigs

    total_bytes = len(snap.full_text.encode("utf-8"))
    header = (
        f"{OPERATOR_INTENT_CONTEXT_HEADING}\n"
        f"- Source: `{snap.path}` ({rev_clause}sha256=`{snap.digest}`) "
        f"[compact summary of {total_bytes:,} bytes; open directly via `read_file` whenever you need exact verbatim clauses]"
    )
    goal_raw, stop_raw, invariant_raw, comments_raw = _extract_compact_task_fields(
        session_dir.expanduser().resolve(), active_lines=active_lines
    )
    headings = extract_operator_intent_headings(snap.full_text)
    latest_heading_raw = f"`{headings[-1]}`" if len(headings) > 1 else ""
    recent_updates_raw = _extract_recent_intent_updates(snap.full_text)

    remaining = max(0, max_bytes - len(header.encode("utf-8")) - 2)
    if remaining < 48:
        return header, snap.digest, ()

    tail_lines: list[str] = []
    if latest_heading_raw:
        remaining = _append_budgeted_line(
            tail_lines,
            "- Latest charter entry: ",
            latest_heading_raw,
            min(160, remaining),
            remaining,
            include_sep=True,
        )
    if recent_updates_raw:
        remaining = _append_budgeted_line(
            tail_lines,
            "- Recent steering & revisions: ",
            recent_updates_raw,
            max(180, min(360, remaining // 2)),
            remaining,
            include_sep=True,
        )

    summary_lines: list[str] = []
    for prefix, content, ratio, floor in (
        ("- Goal summary: ", goal_raw, 0.45, 200),
        ("- Stop conditions: ", stop_raw, 0.40, 140),
        ("- Hard invariants: ", invariant_raw, 0.55, 140),
        ("- Key requirements: ", comments_raw, 1.0, 0),
    ):
        if content:
            cap = remaining if floor == 0 else max(floor, int(remaining * ratio))
            remaining = _append_budgeted_line(
                summary_lines, prefix, content, cap, remaining, include_sep=bool(summary_lines)
            )

    summary_lines.extend(reversed(tail_lines))
    if not summary_lines:
        return header, snap.digest, ()
    return f"{header}\n" + "\n".join(summary_lines), snap.digest, ()


def format_operator_intent_context_block(
    session_dir: Path,
    *,
    snapshot: OperatorIntentSnapshot | None = None,
) -> tuple[str, str]:
    """Render active `shared/operator_intent.md` in full for Coordinator, Checker, and compaction anchors.

    Called by `turn_anchoring`. Returns `(rendered_block, digest)` or `("", "")` when absent.
    """
    snap = snapshot if snapshot is not None else read_operator_intent_snapshot(session_dir)
    if not snap.is_present:
        return "", ""
    rev_clause = f"revision={snap.revision}, " if snap.revision > 0 else ""
    header = (
        f"{OPERATOR_INTENT_CONTEXT_HEADING}\n"
        f"- Source: `{snap.path}` ({rev_clause}sha256=`{snap.digest}`)"
    )
    active_lines = read_active_operator_intent_lines(snap.path.parent, raw_text=snap.full_text)
    body = "\n".join(active_lines).strip() if active_lines else snap.full_text
    return f"{header}\n\n{body}", snap.digest


def format_operator_intent_delta_block(
    session_dir: Path,
    *,
    delivered_blocks: Sequence[str],
    delivered_task_revision: int = 0,
    seen_note_blocks: Sequence[str] = (),
    max_bytes: int = DEFAULT_COMPACT_OPERATOR_INTENT_MAX_BYTES,
    snapshot: OperatorIntentSnapshot | None = None,
) -> tuple[str, str, tuple[str, ...]]:
    """Render concise revision deltas and unseen note blocks without re-dumping full charter text.

    Called by `turn_anchoring.prepare_queued_turn_dispatch` on mid-conversation edits. Protects
    active KV caches by emitting only changed `TaskRevision` fields plus unseen non-charter note
    blocks, falling back to a bounded compact summary pointer on direct manual edits.
    """
    snap = snapshot if snapshot is not None else read_operator_intent_snapshot(session_dir)
    if not snap.is_present:
        return "", "", ()
    current_sigs = read_operator_intent_block_signatures(snap.full_text)
    _, blocks = split_intent_sections(snap.full_text)
    return_blocks = current_sigs if delivered_blocks else ()
    rev_clause = f"revision={snap.revision}, " if snap.revision > 0 else ""
    header = (
        f"{OPERATOR_INTENT_DELTA_HEADING}\n"
        f"- Source: `{snap.path}` ({rev_clause}sha256=`{snap.digest}`; "
        "open directly via `read_file` whenever you need full verbatim clauses)"
    )

    _, rev_delta_lines = _build_task_revision_delta_lines(
        session_dir, previous_revision=delivered_task_revision, max_bytes=max_bytes
    )
    seen_notes_set = set(seen_note_blocks) | set(delivered_blocks)
    new_notes = [
        full_sec
        for full_sec, sig in blocks
        if full_sec
        and sig
        and sig not in seen_notes_set
        and not is_charter_block_heading(full_sec.splitlines()[0])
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
                strip_duplicate_intent_boilerplate(note_sec, seen_boilerplate_norms=set())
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
                    f"- (+{remaining_notes} additional steering note(s) on disk at `{snap.path}`)"
                )
                break
        if trimmed_notes:
            body_sections.append("\n\n".join(trimmed_notes))

    if body_sections:
        return f"{header}\n\n" + "\n\n".join(body_sections).strip(), snap.digest, return_blocks

    compact_block, _, _ = format_operator_intent_compact_summary_block(
        session_dir, max_bytes=max_bytes, snapshot=snap
    )
    if compact_block:
        delta_compact = compact_block.replace(
            OPERATOR_INTENT_CONTEXT_HEADING, OPERATOR_INTENT_DELTA_HEADING, 1
        )
        return delta_compact, snap.digest, return_blocks
    return header, snap.digest, return_blocks


def build_operator_intent_pointer_lines(
    session_dir: Path,
    *,
    snapshot: OperatorIntentSnapshot | None = None,
) -> list[str]:
    """Build single-owner `shared/operator_intent.md` disk pointer lines for ordinary turns.

    Called by `register_projection`, `task_pool_workflow`, and `sidecar-watchdog`. Pure read-only.
    """
    snap = snapshot if snapshot is not None else read_operator_intent_snapshot(session_dir)
    if not snap.is_present:
        return []
    headings = extract_operator_intent_headings(snap.full_text)
    latest_clause = f"; latest entry `{headings[-1]}`" if headings else ""
    rev_clause = f"revision={snap.revision}, " if snap.revision > 0 else ""
    byte_count = len(snap.full_text.encode("utf-8"))
    return [
        f"- Task requirements (`{snap.path}`, {rev_clause}sha256=`{snap.digest}`, "
        f"{byte_count:,} bytes{latest_clause}): "
        "summary delivered on Turn 1 and updates re-injected automatically after any compaction, "
        "rotation, reset, or task edit; open directly via `read_file` anytime you need exact "
        "verbatim wording."
    ]


# ------------------------------------------------------------------
# Internal UTF-8 budgeting and TaskRevision diff helpers
# ------------------------------------------------------------------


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


def _append_budgeted_line(
    target: list[str],
    prefix: str,
    content: str,
    cap: int,
    remaining: int,
    *,
    include_sep: bool,
) -> int:
    """Append one UTF-8-budgeted summary bullet to `target` and return the updated byte budget."""
    prefix_bytes = len(prefix.encode("utf-8"))
    if not content or remaining < prefix_bytes + 16:
        return remaining
    sep = 1 if include_sep else 0
    text_budget = min(cap, remaining - sep) - prefix_bytes
    if text_budget < 16 or not (trimmed := _utf8_trim_boundary(content, text_budget)):
        return remaining
    line = f"{prefix}{trimmed}"
    target.append(line)
    return remaining - sep - len(line.encode("utf-8"))


def _clean_string_list(raw: object) -> list[str]:
    """Extract non-empty stripped strings from an untrusted JSON list field."""
    if not isinstance(raw, list):
        return []
    return [" ".join(str(item).split()) for item in raw if item is not None and str(item).strip()]


def _extract_compact_task_fields(
    resolved_session: Path,
    *,
    active_lines: Sequence[str],
) -> tuple[str, str, str, str]:
    """Extract `(goal, stop_conditions, invariants, comments)` for compact Turn-1 summaries."""
    goal_raw = stop_raw = invariant_raw = comments_raw = ""
    if (loaded := read_latest_task_submission(resolved_session)) is not None:
        _, submission = loaded
        goal_raw = " ".join(str(submission.get("goal") or "").split())
        if isinstance(constraints := submission.get("constraints"), Mapping):
            if clean_stops := _clean_string_list(constraints.get("stop_conditions")):
                stop_raw = format_human_list(clean_stops)
            invariant_parts: list[str] = []
            if clean_public_refs := _clean_string_list(constraints.get("readonly_public_refs")):
                invariant_parts.append(
                    f"readonly_public_refs: {format_human_list(clean_public_refs)}"
                )
            if isinstance(common := constraints.get("common_constraints"), Mapping) and common:
                invariant_parts.append(format_human_kv(common))
            invariant_raw = "; ".join(invariant_parts)
        if clean_comments := _clean_string_list(submission.get("task_comments")):
            comments_raw = "; ".join(clean_comments)

    if not goal_raw:
        body_candidates = [
            line.lstrip("-* ").strip()
            for line in active_lines
            if line.strip() and not line.lstrip().startswith("#")
        ]
        goal_raw = " ".join(body_candidates[:4])
    return goal_raw, stop_raw, invariant_raw, comments_raw


def _extract_recent_intent_updates(full_text: str) -> str:
    """Summarize the two most recent non-root `## [...]` entries for compact Turn-1 tail reservation."""
    _, parsed_sections = split_intent_sections(full_text)
    recent_updates: list[str] = []
    for full_sec, _ in reversed(parsed_sections[1:]):
        sec_lines = [line.strip() for line in full_sec.splitlines() if line.strip()]
        if not sec_lines:
            continue
        sec_head = sec_lines[0].removeprefix("## ").strip()
        sec_body = " ".join(
            line.lstrip("-* ").strip()
            for line in sec_lines[1:]
            if not line.lstrip().startswith("#")
        )
        snippet = f"{sec_head}: {sec_body}" if sec_body else sec_head
        if snippet and snippet not in recent_updates:
            recent_updates.append(snippet)
        if len(recent_updates) >= 2:
            break
    recent_updates.reverse()
    return " | ".join(recent_updates)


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
                    nested = raw.get("task_submission")
                    submission = nested if isinstance(nested, Mapping) else raw
                    if isinstance(submission, Mapping):
                        revisions[int(match.group(1))] = submission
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
    if len(ordered_nums) < 2 or previous_revision >= latest_num:
        return latest_num, []

    earlier = (
        [num for num in ordered_nums if num <= previous_revision] if previous_revision > 0 else []
    )
    base_num = earlier[-1] if earlier else ordered_nums[-2]
    if base_num >= latest_num:
        return latest_num, []

    prev_sub, cur_sub = revs[base_num], revs[latest_num]
    delta_lines: list[str] = []

    prev_goal = str(prev_sub.get("goal") or "").strip()
    cur_goal = str(cur_sub.get("goal") or "").strip()
    if cur_goal != prev_goal:
        prev_lines = [line.strip() for line in prev_goal.splitlines() if line.strip()]
        cur_lines = [line.strip() for line in cur_goal.splitlines() if line.strip()]
        added_goal: list[str] = []
        removed_goal: list[str] = []
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
            a=prev_lines, b=cur_lines, autojunk=False
        ).get_opcodes():
            if tag in ("insert", "replace"):
                added_goal.extend(cur_lines[j1:j2])
            if tag in ("delete", "replace"):
                removed_goal.extend(prev_lines[i1:i2])
        if added_goal:
            joined = _utf8_trim_boundary(" | ".join(added_goal), max(240, max_bytes // 3))
            delta_lines.append(f"- Updated goal (`rev #{base_num} -> #{latest_num}`): {joined}")
        if removed_goal:
            joined = _utf8_trim_boundary(" | ".join(removed_goal), 200)
            delta_lines.append(
                f"- Removed/superseded goal clauses (`rev #{base_num} -> #{latest_num}`): {joined}"
            )

    prev_comments = _clean_string_list(prev_sub.get("task_comments"))
    cur_comments = _clean_string_list(cur_sub.get("task_comments"))
    added_comments = [item for item in cur_comments if item not in set(prev_comments)]
    removed_comments = [item for item in prev_comments if item not in set(cur_comments)]
    for item in added_comments[:6]:
        delta_lines.append(f"- Added requirement: {_utf8_trim_boundary(item, 240)}")
    if len(added_comments) > 6:
        delta_lines.append(f"- (+{len(added_comments) - 6} more added requirement(s) on disk)")
    for item in removed_comments[:4]:
        delta_lines.append(f"- Removed requirement: {_utf8_trim_boundary(item, 180)}")

    prev_cons: Mapping[str, object] = (
        c if isinstance(c := prev_sub.get("constraints"), Mapping) else {}
    )
    cur_cons: Mapping[str, object] = (
        c if isinstance(c := cur_sub.get("constraints"), Mapping) else {}
    )
    prev_stops = _clean_string_list(prev_cons.get("stop_conditions"))
    cur_stops = _clean_string_list(cur_cons.get("stop_conditions"))
    if cur_stops != prev_stops:
        if added_stops := [item for item in cur_stops if item not in set(prev_stops)]:
            delta_lines.append(f"- Added stop condition(s): {format_human_list(added_stops)}")
        if removed_stops := [item for item in prev_stops if item not in set(cur_stops)]:
            delta_lines.append(f"- Removed stop condition(s): {format_human_list(removed_stops)}")

    prev_public_refs = _clean_string_list(prev_cons.get("readonly_public_refs"))
    cur_public_refs = _clean_string_list(cur_cons.get("readonly_public_refs"))
    if cur_public_refs != prev_public_refs:
        if added_refs := [item for item in cur_public_refs if item not in set(prev_public_refs)]:
            delta_lines.append(f"- Added read-only public ref(s): {format_human_list(added_refs)}")
        if removed_refs := [item for item in prev_public_refs if item not in set(cur_public_refs)]:
            delta_lines.append(
                f"- Removed read-only public ref(s): {format_human_list(removed_refs)}"
            )

    prev_cc = dict(m) if isinstance(m := prev_cons.get("common_constraints"), Mapping) else {}
    cur_cc = dict(m) if isinstance(m := cur_cons.get("common_constraints"), Mapping) else {}
    for key in sorted(set(prev_cc) | set(cur_cc)):
        if key not in prev_cc:
            delta_lines.append(f"- Added invariant `{key}` = `{cur_cc[key]}`")
        elif key not in cur_cc:
            delta_lines.append(f"- Removed invariant `{key}`")
        elif prev_cc[key] != cur_cc[key]:
            delta_lines.append(f"- Updated invariant `{key}`: `{prev_cc[key]}` -> `{cur_cc[key]}`")

    budget_changes = [
        f"`{name}`: {prev_cons.get(name)} -> {cur_cons.get(name)}"
        for name in ("time_budget", "token_budget", "cost_budget")
        if prev_cons.get(name) != cur_cons.get(name)
    ]
    if budget_changes:
        delta_lines.append("- Updated budget limits: " + ", ".join(budget_changes))

    return latest_num, delta_lines
