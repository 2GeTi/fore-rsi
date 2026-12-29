# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner disk persistence, digesting, and charter synthesis for `shared/operator_intent.md`.

Owns reading and updating `<session>/shared/operator_intent.md`, its monotonic revision counter
(`<session>/runtime/.operator-intent-revision.json`), content-addressed digests, saved
`global/coordinator*` transcript discovery, and raw operator-text extraction for quota-switch and
model-tier authorization checks.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.config import WorkflowConfig
from forersi.utils.paths import safe_expanduser, write_private_text
from forersi.workflow_runtimes.exploration_pool.task import TaskRevision
from forersi.workflow_runtimes.knowledge.shared_docs import (
    OPERATOR_INTENT_FILENAME,
    split_operator_intent_document,
)
from forersi.workflow_runtimes.monitoring.budget_pacing import read_parent_outer_session_dir
from forersi.workflow_runtimes.runtime.workflow_runner import WorkflowRunner

if TYPE_CHECKING:
    from forersi.workflow_runtimes.exploration_pool.task_pool_workflow import TaskPoolWorkflow

__all__ = [
    "bump_operator_intent_revision",
    "coordinator_transcript_paths",
    "extract_operator_raw_texts",
    "format_operator_steering_directive",
    "is_task_charter_intent_source",
    "operator_intent_digest",
    "operator_intent_file_path",
    "record_operator_intent",
    "record_task_submission_intent",
]

_OPERATOR_INTENT_STATE_FILENAME = ".operator-intent-revision.json"
_TASK_CHARTER_INTENT_SOURCE_PREFIXES: tuple[str, ...] = (
    "Task requirements (revision #",
    "Active task requirements (revision #",
    "Consolidated active task requirements (revisions #",
    "Coordinator expanded task charter (revision #",
    "Task revision #",
)
_SINGLE_SLOT_INTENT_SOURCES: frozenset[str] = frozenset(
    {
        "Coordinator closeout follow-up",
    }
)
_MARKDOWN_DECOR_RE = re.compile(r"[#*`~|]+|(?<![A-Za-z0-9])_{1,2}(?![A-Za-z0-9])")


def operator_intent_file_path(session_directory: Path) -> Path:
    """Return `<session>/shared/operator_intent.md` holding durable user-to-Coordinator directives."""
    return (session_directory / "shared" / OPERATOR_INTENT_FILENAME).resolve()


def operator_intent_digest(*intent_paths: Path) -> str:
    """Return a content-addressed SHA-256 digest across `intent_paths` (immune to `cp -r` `mtime` shifts)."""
    hasher = hashlib.sha256()
    matched = False
    for index, candidate in enumerate(intent_paths):
        if candidate.is_file():
            with suppress(OSError):
                hasher.update(f"{index}:".encode())
                hasher.update(candidate.read_bytes())
                hasher.update(b"\0")
                matched = True
    return hasher.hexdigest()[:16] if matched else ""


def coordinator_transcript_paths(session_directory: Path) -> list[str]:
    """Return saved `global/coordinator*` transcript paths on disk for verbatim operator context."""
    from forersi.agent_runtimes.usage.saved_transcript import (
        discover_saved_members,
        list_saved_member_transcript_files,
    )

    paths: list[str] = []
    with suppress(OSError, ValueError):
        for workgroup_name, agent_name in sorted(discover_saved_members(session_directory)):
            if workgroup_name == WorkflowConfig.GLOBAL_WORKGROUP_NAME and agent_name.startswith(
                "coordinator"
            ):
                paths.extend(
                    str(path_entry.resolve())
                    for path_entry in list_saved_member_transcript_files(
                        session_directory, workgroup_name, agent_name
                    )
                )
    return paths


def bump_operator_intent_revision(session_directory: Path) -> int:
    """Increment and persist `<session>/runtime/.operator-intent-revision.json`."""
    next_revision = _read_operator_intent_revision(session_directory) + 1
    state_path = (
        WorkflowRunner.runtime_directory(session_directory) / _OPERATOR_INTENT_STATE_FILENAME
    )
    state_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_private_text(state_path, json.dumps({"revision": next_revision}) + "\n")
    return next_revision


def is_task_charter_intent_source(source_title: str) -> bool:
    """Return whether `source_title` denotes a synthesized task-charter or revision-update block."""
    return source_title.strip().startswith(_TASK_CHARTER_INTENT_SOURCE_PREFIXES)


def record_operator_intent(
    session_directory: Path,
    *,
    source: str,
    note: str,
    interpreted_intent: str | None = None,
    expanded_checks: Sequence[str] | None = None,
) -> Path | None:
    """Write or update `shared/operator_intent.md` in place without stacking multi-revision essays.

    Called by `Coordinator` submission/direction tools, resident escalation arbitration, and
    `record_task_submission_intent`. Replaces prior synthesized task-charter and single-slot blocks
    in place, deduplicates unchanged bodies, and increments `.operator-intent-revision.json` only
    when content actually changes.
    """
    cleaned = note.strip()
    if not cleaned:
        return None
    target = operator_intent_file_path(session_directory)
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%SZ")
    header = (
        "# Task Requirements & Verification Notes\n\n"
        "Single-truth active task charter and durable user directives across sibling surfaces "
        "(historical `submit_task` revisions are archived under `runtime/task/revision_*.json`). "
        "`Coordinator`, `Supervisor`, `Watchdog`, and blind `Checker` keep every requirement "
        "verified against primary on-disk evidence."
    )
    existing = ""
    if target.is_file():
        with suppress(OSError):
            existing = target.read_text(encoding="utf-8")
    preamble, existing_blocks = split_operator_intent_document(existing)
    if not preamble:
        preamble = header

    clean_source = source.strip()
    clean_intent = (interpreted_intent or "").strip()
    clean_checks = [
        item.strip() for item in (expanded_checks or ()) if isinstance(item, str) and item.strip()
    ]
    sections: list[str] = [f"### User request\n\n{cleaned}"]
    if clean_intent:
        sections.append(f"### Underlying goal & context\n\n{clean_intent}")
    if clean_checks:
        bullets = "\n".join(f"- {chk}" for chk in clean_checks)
        sections.append(f"### Expanded checks\n\n{bullets}")
    if not clean_intent or not clean_checks:
        sections.append(
            "### Follow-up checks\n\n"
            "- Carry this requirement across affected sibling surfaces and lifecycle states, and "
            "verify against primary on-disk evidence."
        )
    joined_sections = "\n\n".join(sections).strip()
    normalized_body = " ".join(joined_sections.split())
    new_block = f"## [{stamp}] {clean_source}\n\n{joined_sections}"

    is_charter_revision = is_task_charter_intent_source(clean_source)
    is_single_slot = clean_source in _SINGLE_SLOT_INTENT_SOURCES
    if not is_charter_revision and any(
        " ".join(prev_body.split()) == normalized_body for _, _, prev_body in existing_blocks
    ):
        return target

    kept_blocks: list[str] = []
    replaced = False
    for full_block, prev_source, prev_body in existing_blocks:
        if is_charter_revision and is_task_charter_intent_source(prev_source):
            if not replaced:
                kept_blocks.append(new_block)
                replaced = True
            continue
        if is_charter_revision and prev_source in (
            "User direction request (`Coordinator`)",
            "Task requirement clarification",
        ):
            prior_req = _extract_block_user_request_text(prev_body)
            if prior_req and prior_req in normalized_body:
                continue
        if is_single_slot and prev_source == clean_source:
            if not replaced:
                kept_blocks.append(new_block)
                replaced = True
            continue
        kept_blocks.append(full_block)
    if not replaced:
        kept_blocks.append(new_block)

    if len(kept_blocks) == len(existing_blocks) and all(
        " ".join(new_blk.split("\n", 1)[-1].split()) == " ".join(old_body.split())
        and new_blk.split("\n", 1)[0].partition("] ")[2].strip() == old_source
        for new_blk, (_, old_source, old_body) in zip(kept_blocks, existing_blocks, strict=False)
    ):
        return target

    rendered = "\n\n".join([preamble, *kept_blocks]).rstrip() + "\n"
    write_private_text(target, rendered)
    bump_operator_intent_revision(session_directory)
    return target


def record_task_submission_intent(
    session_directory: Path,
    previous: TaskRevision | None,
    current: TaskRevision,
    *,
    task_file: Path | None = None,
) -> None:
    """Synthesize one active single-truth task charter in `shared/operator_intent.md`.

    Replaces prior `Task requirements (revision #...)` / `Task revision #...` blocks in place so
    multi-wave revisions (`revision_1..N`, archived in `runtime/task/revision_*.json`) never stack
    duplicate multi-version essays into `shared/operator_intent.md`, while preserving every
    uncovered original `--task` clause across all revisions (`#1..N`) via lossless normalized
    containment plus a single on-disk pointer to the original task archive.
    """
    submission = current.task_submission
    current_comment_items = list(dict.fromkeys(_raw_comment_items(submission.task_comments)))
    if previous is not None:
        prev_sub = previous.task_submission
        prev_comment_items = list(dict.fromkeys(_raw_comment_items(prev_sub.task_comments)))
        if (
            submission.goal.strip() == prev_sub.goal.strip()
            and current_comment_items == prev_comment_items
            and list(submission.constraints.stop_conditions)
            == list(prev_sub.constraints.stop_conditions)
            and dict(submission.constraints.common_constraints)
            == dict(prev_sub.constraints.common_constraints)
        ):
            return

    goal_text = submission.goal.strip()
    norm_goal = _normalize_clause_for_coverage(goal_text)
    deduped_comments = [
        item
        for item in current_comment_items
        if not _is_clause_covered(item, normalized_covered=norm_goal)
    ]
    comments_markdown = _format_task_comments(deduped_comments)
    covered_charter_text = "\n\n".join(part for part in (goal_text, comments_markdown) if part)

    source_candidates: list[tuple[str, Path]] = []
    if task_file is not None:
        expanded_task_file = task_file.expanduser()
        source_candidates.append((expanded_task_file.name, expanded_task_file))
    portable_source = (
        WorkflowRunner.runtime_directory(session_directory) / "task" / "source_task.md"
    )
    source_candidates.append((portable_source.name, portable_source))

    uncovered_source_label = ""
    uncovered_source_text = ""
    resolved_source_archive: Path | None = (
        portable_source.resolve() if portable_source.is_file() else None
    )
    for label, candidate_path in source_candidates:
        if not candidate_path.is_file():
            continue
        if resolved_source_archive is None:
            resolved_source_archive = candidate_path.resolve()
        with suppress(OSError, UnicodeDecodeError):
            raw_task_text = candidate_path.read_text(encoding="utf-8", errors="replace").strip()
            if raw_task_text:
                uncovered_source_label = label
                uncovered_source_text = _uncovered_source_task_clauses(
                    raw_task_text,
                    covered_text=covered_charter_text,
                )
                break

    raw_parts: list[str] = []
    if goal_text:
        raw_parts.append(f"Goal:\n{goal_text}")
    if uncovered_source_text:
        raw_parts.append(
            f"Uncovered original task clauses (`{uncovered_source_label}`):\n{uncovered_source_text}"
        )
    if resolved_source_archive is not None:
        raw_parts.append(f"Original `--task` archive on disk: `{resolved_source_archive}`")

    interpreted_parts: list[str] = []
    if comments_markdown:
        interpreted_parts.append(comments_markdown)
    if submission.constraints.stop_conditions:
        joined_stops = "; ".join(
            str(s).strip() for s in submission.constraints.stop_conditions if str(s).strip()
        )
        if joined_stops:
            interpreted_parts.append(f"Stop conditions: {joined_stops}")
    if submission.constraints.common_constraints:
        joined_common = "; ".join(
            f"{k}={v}"
            for k, v in submission.constraints.common_constraints.items()
            if str(k).strip()
        )
        if joined_common:
            interpreted_parts.append(f"Common invariants: {joined_common}")
    if raw_parts or interpreted_parts:
        record_operator_intent(
            session_directory,
            source=f"Task requirements (revision #{current.revision_number})",
            note="\n\n".join(raw_parts) if raw_parts else (goal_text or comments_markdown),
            interpreted_intent="\n".join(interpreted_parts) if interpreted_parts else None,
        )


def format_operator_steering_directive(
    note: str,
    *,
    interpreted_intent: str | None = None,
    expanded_checks: Sequence[str] | None = None,
) -> str:
    """Combine a verbatim user note with optional interpreted intent and concrete checks."""
    parts = [note.strip()]
    if interpreted_intent and interpreted_intent.strip():
        parts.append(interpreted_intent.strip())
    if expanded_checks:
        checks = [c.strip() for c in expanded_checks if c and c.strip()]
        if checks:
            parts.append("Make sure we cover: " + "; ".join(checks))
    return "\n".join(part for part in parts if part).strip()


def extract_operator_raw_texts(workflow: TaskPoolWorkflow) -> str:
    """Collect raw `--task` file text and operator user turns (excluding Coordinator tool args)."""
    chunks: list[str] = []
    candidate_files: list[Path] = []
    candidate_session_dirs: list[Path] = [workflow.session_directory]
    if workflow.config.task is not None:
        candidate_files.append(workflow.config.task.expanduser())
    if (
        outer_dir := read_parent_outer_session_dir(workflow.session_directory)
    ) is not None and outer_dir.resolve() != workflow.session_directory.resolve():
        candidate_session_dirs.append(outer_dir)
    for sess_dir in candidate_session_dirs:
        candidate_files.append(
            sess_dir / WorkflowConfig.RUNTIME_DIR_NAME / "task" / "source_task.md"
        )
    seen_files: set[Path] = set()
    for task_path in candidate_files:
        resolved_task = task_path.expanduser().resolve()
        if resolved_task in seen_files:
            continue
        seen_files.add(resolved_task)
        if resolved_task.is_file():
            with suppress(OSError, UnicodeDecodeError):
                chunks.append(resolved_task.read_text(encoding="utf-8", errors="replace"))
    seen_txs: set[Path] = set()
    for sess_dir in candidate_session_dirs:
        for tx_raw in coordinator_transcript_paths(sess_dir):
            expanded_tx = safe_expanduser(tx_raw)
            if expanded_tx is None:
                continue
            tx_path = expanded_tx.resolve()
            if tx_path in seen_txs or not tx_path.is_file():
                continue
            seen_txs.add(tx_path)
            with suppress(OSError, UnicodeDecodeError):
                for raw_line in tx_path.read_text(encoding="utf-8", errors="replace").splitlines():
                    stripped = raw_line.strip()
                    if not stripped.startswith("{"):
                        continue
                    with suppress(json.JSONDecodeError):
                        rec = json.loads(stripped)
                        if not isinstance(rec, Mapping):
                            continue
                        rtype = str(rec.get("type") or "")
                        if rtype == "USER_INPUT" and isinstance(rec.get("content"), str):
                            chunks.append(rec["content"])
                        elif (
                            isinstance(msg := rec.get("message"), Mapping)
                            and msg.get("role") == "user"
                        ):
                            content = msg.get("content")
                            if isinstance(content, str):
                                chunks.append(content)
                            elif isinstance(content, list):
                                for blk in content:
                                    if isinstance(blk, Mapping) and blk.get("type") == "text":
                                        chunks.append(str(blk.get("text") or ""))
                        elif (
                            rtype == "event_msg"
                            and isinstance(pl := rec.get("payload"), Mapping)
                            and pl.get("type") == "user_message"
                        ):
                            chunks.append(str(pl.get("message") or ""))
    return "\n".join(chunks).lower()


def _read_operator_intent_revision(session_directory: Path) -> int:
    """Return the persisted monotonic write counter for runtime `record_operator_intent` updates."""
    state_path = (
        WorkflowRunner.runtime_directory(session_directory) / _OPERATOR_INTENT_STATE_FILENAME
    )
    if not state_path.is_file():
        return 0
    with suppress(OSError, UnicodeError, json.JSONDecodeError, ValueError, TypeError):
        payload = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            raw_revision = payload.get("revision")
            if isinstance(raw_revision, int) and not isinstance(raw_revision, bool):
                return max(0, raw_revision)
    return 0


def _extract_block_user_request_text(body_text: str) -> str:
    """Extract normalized `### User request` body text from a persisted `operator_intent.md` block."""
    marker = "### User request"
    if marker not in body_text:
        return " ".join(body_text.split())
    after = body_text.split(marker, 1)[1]
    next_heading = re.search(r"(?m)^###\s+", after)
    core = after[: next_heading.start()] if next_heading is not None else after
    return " ".join(core.split())


def _format_task_comments(raw_comments: Sequence[str] | str | None) -> str:
    """Normalize `TaskSubmission.task_comments` (`list[str]`) into clean Markdown bullet lines."""
    if isinstance(raw_comments, str):
        return raw_comments.strip()
    if not raw_comments:
        return ""
    lines = [
        comment.strip() for comment in raw_comments if isinstance(comment, str) and comment.strip()
    ]
    return "\n".join(f"- {line}" for line in lines)


def _raw_comment_items(raw_comments: Sequence[str] | str | None) -> list[str]:
    """Return non-empty stripped comment items preserving exact verbatim user wording."""
    if isinstance(raw_comments, str):
        cleaned = raw_comments.strip()
        return [cleaned] if cleaned else []
    if not raw_comments:
        return []
    return [
        comment.strip() for comment in raw_comments if isinstance(comment, str) and comment.strip()
    ]


def _normalize_clause_for_coverage(text: str) -> str:
    """Strip decorative Markdown markers and collapse whitespace while keeping all numbers, comparators, and negations."""
    stripped = re.sub(r"^\s*(?:>+\s*)?(?:[-*+•]|\d+[.)])\s+", "", text.strip())
    stripped = _MARKDOWN_DECOR_RE.sub(" ", stripped)
    return " ".join(stripped.lower().split())


def _is_clause_covered(clause_text: str, *, normalized_covered: str) -> bool:
    """Return `True` only when `clause_text` appears verbatim after decorative Markdown normalization."""
    norm_clause = _normalize_clause_for_coverage(clause_text)
    if not norm_clause:
        return True
    return norm_clause in normalized_covered


def _uncovered_source_task_clauses(
    raw_task_text: str,
    *,
    covered_text: str,
) -> str:
    """Return verbatim clauses from `raw_task_text` not covered verbatim by `covered_text`."""
    normalized_covered = _normalize_clause_for_coverage(covered_text)
    uncovered_paragraphs: list[str] = []
    seen_norm: set[str] = set()
    for paragraph in re.split(r"\n\s*\n", raw_task_text.strip()):
        cleaned = paragraph.strip()
        if not cleaned:
            continue
        if _is_clause_covered(cleaned, normalized_covered=normalized_covered):
            continue
        kept_lines: list[str] = []
        pending_heading: str | None = None
        for raw_line in cleaned.splitlines():
            line_clean = raw_line.strip()
            if not line_clean or set(line_clean) <= {"-", "=", "*", "_", "`"}:
                continue
            if line_clean.startswith("#"):
                pending_heading = raw_line.rstrip()
                continue
            norm_line = _normalize_clause_for_coverage(line_clean)
            if not norm_line or norm_line in seen_norm:
                continue
            if _is_clause_covered(line_clean, normalized_covered=normalized_covered):
                continue
            seen_norm.add(norm_line)
            if pending_heading is not None:
                kept_lines.append(pending_heading)
                pending_heading = None
            kept_lines.append(raw_line.rstrip())
        if kept_lines:
            uncovered_paragraphs.append("\n".join(kept_lines))
    return "\n\n".join(uncovered_paragraphs).strip()
