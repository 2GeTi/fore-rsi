# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Deterministic zero-LLM transcript heritage extraction and standard-read tracking across harnesses.

Reuses `saved_transcript` streaming-message coalescing and `antigravity` argument decoding to strip
~90% ephemeral tool outputs, tool argument blobs, and thinking drafts from saved JSONL transcripts
(`agy`, `claude`, `codex`, `pi`) into lossless Turn-1 handoff payloads:
  1. Human-conversational roles (`extract_human_dialogue_heritage`): coalesces rapid-fire consecutive
     human messages into natural turns, returning the chronological verbatim human input spine plus
     recent completed Q&A exchanges and any unanswered trailing user burst right before handoff.
  2. Autonomous state-machine / event roles (`extract_settled_step_heritage`): extracts recent
     settled turns' final visible conclusions, structured MCP step submissions, and peer notices
     (never called for blind `Checker` or directional `kick` respawns).
  3. Principle self-read verification (`inspect_transcript_principle_reads`): counts explicit
     compaction boundaries and tracks which primary standard paths were read since last compaction.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from forersi.agent_runtimes.antigravity.acp import extract_user_request, format_tool_label
from forersi.agent_runtimes.usage.store import parse_member_seat_and_generation
from forersi.utils.paths import write_private_text

__all__ = [
    "TranscriptTurnRecord",
    "extract_human_dialogue_heritage",
    "extract_settled_step_heritage",
    "format_transcript_file_stats",
    "inspect_transcript_principle_reads",
    "is_synthetic_api_error_record",
    "materialize_transcript_text_view",
    "parse_transcript_turn_records",
    "render_transcript_text_view",
    "resolve_full_transcript_path",
    "resolve_heritage_transcript_paths",
    "resolve_logical_seat_identity",
    "strip_injected_prompt_wrappers",
]

SYSTEM_REMINDER_BLOCK_RE = re.compile(
    r"<system-reminder>.*?</system-reminder>",
    flags=re.DOTALL | re.IGNORECASE,
)
CLAUDE_LOCAL_COMMAND_TAG_RE = re.compile(
    r"<(?:local-command-caveat|local-command-stdout|command-name|command-message|command-args)>.*?"
    r"</(?:local-command-caveat|local-command-stdout|command-name|command-message|command-args)>",
    flags=re.DOTALL | re.IGNORECASE,
)
_INJECTED_TURN1_OR_COMPACTION_PREFIXES = (
    "Clean-boundary conversation rotation (",
    "Context overflow reset:",
    "Fresh restart after a mid-turn reset (",
    "Your earlier conversation context was just compacted.",
)
_INJECTED_HANDOFF_END_MARKERS = (
    "Turn-1 mandatory reread (`operator_intent.md` + session reference files on disk):",
    "Re-read `operator_intent.md` and raw primary files directly in full from the paths given in your step prompt before acting.",
    "Turn-1 mandatory reread (`shared/operator_intent.md` + session reference files on disk):",
    "Re-read `shared/operator_intent.md` and raw primary files directly in full from the paths given in your step prompt before acting.",
    "Mandatory post-compaction re-anchor rule:",
    "Session reference files on disk (open as needed):",
)
_INJECTED_PROMPT_TAIL_MARKERS = (
    "\n# Live Working Register",
    "\n# Active Task Requirements",
    "\n# Task Requirements Update",
)
FAST_SKIP_LINE_MARKERS = (
    '"type":"GENERIC"',
    '"type": "GENERIC"',
    '"type":"SYSTEM_MESSAGE"',
    '"type": "SYSTEM_MESSAGE"',
    '"type":"file-history-snapshot"',
    '"type": "file-history-snapshot"',
    '"function_call_output"',
    '"custom_tool_call_output"',
    '"role":"toolResult"',
    '"role": "toolResult"',
)
AUTOMATED_COORDINATOR_STARTUP_PREFIXES = (
    "Read only the task declaration",
    "Using the task declaration you already read",
    "Please read the task file at ",
    "Please read the task declaration at ",
)
AUTOMATED_COORDINATOR_STARTUP_MARKERS = (
    "Please read the task declaration at ",
    "Please read the task file at ",
)
WORKFLOW_NOTICE_HEADER_RE = re.compile(
    r"(?:^[a-z0-9_.-]+/[a-z0-9_.-]+:\s*[^\n]+"
    r"|^coordinator:\s*[^\n]+"
    r"|^workflow:\s*[^\n]+"
    r"|The user sent a new (?:steering )?note:[^\n]*)",
    flags=re.IGNORECASE | re.MULTILINE,
)
STRUCTURED_SUBMISSION_TOOLS = frozenset(
    {
        "submit_task",
        "rotate_coordinator_session",
        "complete_escalation_arbitration",
        "complete_checkpoint_review",
        "complete_closeout_verification",
        "complete_study",
        "enter_study",
        "enter_reflect",
        "complete_reflection",
        "complete_primary_study",
        "submit_primary_study",
        "submit_reference_adoption",
        "adopt_reference_explorations",
        "submit_exploration_item",
        "submit_experiment",
        "submit_for_check",
        "switch_primary_parent",
        "submit_exploration_update",
        "submit_next_action",
        "conclude_exploration",
        "complete_environment_study",
        "submit_environment_study",
        "submit_result",
        "schedule_checkin",
        "return_experiment",
        "claim_experiment",
        "track_experiment",
        "return_queued_experiment",
        "submit_experiment_report",
        "record_baseline_reference_measurements",
        "set_experiment_capacity",
        "release_interrupted_lease",
        "submit_watchdog_audit",
        "submit_scope_and_design_plan",
        "submit_slice_execution",
        "submit_maintenance_turn",
        "submit_supervision_diagnosis",
        "submit_supervision_turn",
        "submit_curation_turn",
        "submit_curation_batch",
        "submit_direction",
        "submit_exploration",
        "submit_conclusion",
        "create_maintenance_candidate",
        "create_workflow_candidate",
        "create_curation_batch",
        "switch_inner_workflow",
        "send_team_message",
        "relay_experiment_result",
        "request_exploration_direction",
        "steer_maintainer",
        "steer_supervisor",
    }
)
HIGH_SIGNAL_SUBMISSION_KEYS = (
    "action",
    "intent",
    "next_step",
    "label",
    "expected_outcome",
    "mode",
    "scope",
    "disposition",
    "evaluation_mode",
    "publish",
    "candidate_id",
    "exploration_id",
    "name",
    "description",
    "parent_exploration_ids",
    "adopted_conditions",
    "reusable_contributions",
    "mechanism_family",
    "external_refs",
    "knowledge_refs",
    "completed_slice_ids",
    "local_verification_passed",
    "unresolved_defects",
    "summary_of_evidence",
    "analysis_summary",
    "causal_notes",
    "probe_command",
    "probe_summary",
    "experiment_spec",
    "experiment_summary",
    "disproof_summary",
    "summary",
    "expected_delta_evidence",
    "target_members",
    "target_bottleneck_summary",
    "target_mechanism",
    "expected_observable_delta",
    "falsification_signal",
    "branch_stop_reason",
    "goal",
    "note",
    "message",
)
READ_TOOL_NAMES = frozenset({"read_file", "Read", "read", "mcp_read_file"})
READ_PATH_KEYS = ("Path", "file_path", "path", "target_file")


_SAFE_VIEW_TOKEN_RE = re.compile(r"[^A-Za-z0-9._-]+")
_SOURCE_LINE_KEY = "_frsi_source_line"


@dataclass(frozen=True, slots=True)
class TranscriptTurnRecord:
    """Coalesced noise-stripped view of one root user-to-assistant exchange from saved JSONL."""

    user_text: str
    assistant_visible_text: str
    structured_submissions: tuple[str, ...] = ()
    peer_notices: tuple[str, ...] = ()
    is_automated_bootstrap: bool = False
    start_line: int = 0
    end_line: int = 0


def strip_injected_prompt_wrappers(raw_text: str) -> str:
    """Remove `<USER_REQUEST>`, `<system-reminder>`, Turn-1 handoff headers, and tail registers."""
    unwrapped = extract_user_request(raw_text)
    without_reminders = SYSTEM_REMINDER_BLOCK_RE.sub("", unwrapped)
    cleaned = CLAUDE_LOCAL_COMMAND_TAG_RE.sub("", without_reminders).strip()
    while cleaned.startswith(_INJECTED_TURN1_OR_COMPACTION_PREFIXES):
        cut_after = -1
        for marker in _INJECTED_HANDOFF_END_MARKERS:
            pos = cleaned.find(marker)
            if pos >= 0:
                line_end = cleaned.find("\n", pos)
                cand_end = len(cleaned) if line_end < 0 else line_end
                cut_after = max(cut_after, cand_end)
        if cut_after >= 0:
            cleaned = cleaned[cut_after:].strip()
            continue
        split_parts = cleaned.split("\n\n", 1)
        if len(split_parts) == 2 and "### " not in split_parts[0]:
            cleaned = split_parts[1].strip()
        break
    for tail_marker in _INJECTED_PROMPT_TAIL_MARKERS:
        if tail_marker in cleaned:
            cleaned = cleaned.split(tail_marker, 1)[0].strip()
        bare_head = tail_marker.lstrip("\n")
        if cleaned.startswith(bare_head):
            return ""
    return cleaned


def resolve_logical_seat_identity(
    workgroup: str,
    agent_name: str,
) -> tuple[str, str, int]:
    """Return `(seat_base_name, workgroup_qualified_seat, generation)` for a member seat.

    Examples:
        `("explorers", "explorer-5-3")` -> `("explorer-5", "explorers/explorer-5", 3)`
        `("watchdog", "watchdog-1-14")` -> `("watchdog-1", "watchdog/watchdog-1", 14)`
        `("global", "coordinator")`     -> `("coordinator", "global/coordinator", 1)`
    """
    clean_wg = workgroup.strip().strip("/")
    clean_agent = agent_name.strip().strip("/")
    if "/" in clean_agent:
        part_wg, _, clean_agent = clean_agent.partition("/")
        if not clean_wg:
            clean_wg = part_wg
    prefix, seat_num, generation = parse_member_seat_and_generation(clean_agent)
    seat_base = f"{prefix}-{seat_num}" if seat_num > 0 else clean_agent
    qualified = f"{clean_wg}/{seat_base}" if clean_wg else seat_base
    return seat_base, qualified, max(1, generation)


def extract_human_dialogue_heritage(
    transcript_paths: Sequence[Path],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Extract 100% uncapped chronological human inputs plus autonomous Coordinator turns at zero tokens.

    Preserves both human user remarks (in the verbatim user input spine and Q&A log) and
    autonomous `Coordinator` turns executed during quiet non-human periods (bootstrap task
    submissions, checkpoint/escalation arbitrations, and direction steers) while stripping injected
    working-register / operator-intent blocks so handoffs never duplicate prompt wrappers.
    """
    turns: list[TranscriptTurnRecord] = []
    for path in resolve_heritage_transcript_paths(transcript_paths):
        turns.extend(parse_transcript_turn_records(path))

    def _clean_human_prompt(raw: str) -> str:
        cleaned = raw.strip()
        for marker in (
            "\n# Live Working Register",
            "\n# Active Task Requirements",
            "\n# Task Requirements Update",
        ):
            if marker in cleaned:
                cleaned = cleaned.split(marker, 1)[0].strip()
        return cleaned

    human_turns = [
        turn
        for turn in turns
        if turn.user_text
        and not turn.is_automated_bootstrap
        and not looks_like_machine_wakeup_payload(turn.user_text)
    ]
    spine_lines = tuple(
        f"User turn {idx}: {_clean_human_prompt(turn.user_text)}"
        for idx, turn in enumerate(human_turns, start=1)
        if _clean_human_prompt(turn.user_text)
    )

    qa_entries: list[str] = []
    trailing_unanswered: list[tuple[int, str]] = []
    turn_counter = 0
    for turn in turns:
        is_auto = (
            not turn.user_text
            or turn.is_automated_bootstrap
            or looks_like_machine_wakeup_payload(turn.user_text)
        )
        has_assistant_work = bool(
            turn.assistant_visible_text.strip() or turn.structured_submissions
        )
        if is_auto and not has_assistant_work:
            continue
        turn_counter += 1
        if is_auto:
            parts = [f"Turn {turn_counter} (Autonomous Coordinator):"]
            if turn.peer_notices:
                parts.extend(f"- Trigger notice: {notice}" for notice in turn.peer_notices)
            if turn.structured_submissions:
                parts.extend(f"- Action: {sub}" for sub in turn.structured_submissions)
            if turn.assistant_visible_text.strip():
                parts.append(
                    f"Turn {turn_counter} (Assistant):\n{turn.assistant_visible_text.strip()}"
                )
            qa_entries.append("\n".join(parts))
            continue

        cleaned_user = _clean_human_prompt(turn.user_text) or turn.user_text.strip()
        if has_assistant_work:
            trailing_unanswered.clear()
            parts = [f"Turn {turn_counter} (User):\n{cleaned_user}"]
            if turn.structured_submissions:
                parts.extend(f"- Action: {sub}" for sub in turn.structured_submissions)
            if turn.assistant_visible_text.strip():
                parts.append(
                    f"Turn {turn_counter} (Assistant):\n{turn.assistant_visible_text.strip()}"
                )
            qa_entries.append("\n".join(parts))
        else:
            trailing_unanswered.append((turn_counter, cleaned_user))

    if trailing_unanswered:
        pending_text = "\n\n".join(
            f"Turn {turn_no} (User):\n{u_text}" for turn_no, u_text in trailing_unanswered
        )
        qa_entries.append(
            f"Latest user message still awaiting a prose reply before handoff:\n{pending_text}"
        )
    if not spine_lines and not qa_entries:
        return (), ()
    return spine_lines, tuple(qa_entries)


def extract_settled_step_heritage(
    transcript_paths: Sequence[Path],
) -> tuple[str, ...]:
    """Extract 100% uncapped settled step conclusions, structured submissions, and peer notices.

    Strips raw tool stdout/stderr payloads and internal thinking blocks at zero tokens.
    """
    turns: list[TranscriptTurnRecord] = []
    for path in resolve_heritage_transcript_paths(transcript_paths):
        turns.extend(parse_transcript_turn_records(path))

    settled: list[str] = []
    for idx, turn in enumerate(turns, start=1):
        if not (turn.assistant_visible_text or turn.structured_submissions or turn.peer_notices):
            continue
        lines = [f"Settled step {idx}:"]
        lines.extend(f"- Incoming notice: {notice}" for notice in turn.peer_notices)
        lines.extend(f"- Submitted: {sub}" for sub in turn.structured_submissions)
        if turn.assistant_visible_text:
            lines.append(f"- Final conclusion: {turn.assistant_visible_text}")
        settled.append("\n".join(lines))
    return tuple(settled)


def inspect_transcript_principle_reads(
    transcript_paths: Sequence[Path],
) -> tuple[int, frozenset[str]]:
    """Return `(compaction_count, normalized_paths_read_since_latest_compaction)` across 4 harnesses."""
    compactions = 0
    reads_since_compaction: set[str] = set()
    codex_compaction_guard = False

    for path in resolve_heritage_transcript_paths(transcript_paths):
        for rec in load_non_tool_output_records(path):
            if is_subagent_record(rec):
                continue
            rtype = rec.get("type")
            payload = rec.get("payload")
            is_codex_compact = rtype in ("compacted", "context_compacted") or (
                rtype == "event_msg"
                and isinstance(payload, Mapping)
                and payload.get("type") in ("compacted", "context_compacted")
            )
            is_compact = (
                is_codex_compact
                or rtype in ("CHECKPOINT", "compaction")
                or (rtype == "system" and rec.get("subtype") == "compact_boundary")
            )
            if is_compact:
                if is_codex_compact:
                    if codex_compaction_guard:
                        continue
                    codex_compaction_guard = True
                compactions += 1
                reads_since_compaction.clear()
                continue
            if rtype in ("response_item", "turn_context"):
                codex_compaction_guard = False
            for name, raw_args in iter_record_tool_calls(rec):
                if format_tool_label(name) not in READ_TOOL_NAMES:
                    continue
                parsed = decode_json_argument_object(raw_args)
                if not isinstance(parsed, Mapping):
                    continue
                for key in READ_PATH_KEYS:
                    if isinstance(val := parsed.get(key), str) and val.strip():
                        reads_since_compaction.add(normalize_path_key(unquote_arg_string(val)))
    return compactions, frozenset(reads_since_compaction)


def _streaming_coalesce_key(entry: Mapping[str, object]) -> str | None:
    """Return the streaming coalesce key matching `coalesce_streaming_message_entries`, if any."""
    rtype = entry.get("type")
    if rtype == "PLANNER_RESPONSE" and entry.get("step_index") is not None:
        return f"agy:step:{entry.get('step_index')}"
    if (
        rtype == "response_item"
        and isinstance(payload := entry.get("payload"), Mapping)
        and payload.get("type") == "message"
        and isinstance(payload_id := payload.get("id"), str)
        and payload_id.strip()
        and isinstance(payload.get("content"), list)
    ):
        return f"codex:msg:{payload_id.strip()}"
    raw_message = entry.get("message")
    if not isinstance(raw_message, Mapping):
        return None
    role = raw_message.get("role") or rtype
    message_id = str(raw_message.get("id") or entry.get("id") or "").strip()
    if role in ("assistant", "agent") and message_id and isinstance(raw_message.get("content"), list):
        return f"msg:{message_id}"
    return None


def parse_transcript_turn_records(path: Path) -> list[TranscriptTurnRecord]:
    """Parse one `agy`, `claude`, `codex`, or `pi` JSONL transcript into coalesced turns."""
    from forersi.agent_runtimes.usage.saved_transcript import coalesce_streaming_message_entries

    loaded_records, total_lines = _load_non_tool_output_records_with_lines(path)
    raw_records = [rec for rec in loaded_records if not is_subagent_record(rec)]
    if not raw_records:
        return []
    first_line_by_key: dict[str, int] = {}
    for rec in raw_records:
        key = _streaming_coalesce_key(rec)
        raw_lineno = rec.get(_SOURCE_LINE_KEY)
        if key is not None and isinstance(raw_lineno, int) and key not in first_line_by_key:
            first_line_by_key[key] = raw_lineno

    entries = [
        rec
        for rec in coalesce_streaming_message_entries(raw_records)
        if not rec.get("isMeta")
        and not rec.get("isCompactSummary")
        and not is_synthetic_api_error_record(rec)
    ]
    if not entries:
        return []
    has_codex_response_messages = any(
        rec.get("type") == "response_item"
        and isinstance(p := rec.get("payload"), Mapping)
        and p.get("type") == "message"
        for rec in entries
    )

    turns: list[TranscriptTurnRecord] = []
    user_parts: list[str] = []
    assistant_parts: list[str] = []
    submissions: list[str] = []
    notices: list[str] = []
    turn_start_line = 0
    turn_last_line = 0

    def _entry_line_span(rec: Mapping[str, object]) -> tuple[int, int]:
        raw_end = rec.get(_SOURCE_LINE_KEY)
        end_ln = raw_end if isinstance(raw_end, int) else 0
        key = _streaming_coalesce_key(rec)
        start_ln = first_line_by_key.get(key, end_ln) if key is not None else end_ln
        if start_ln <= 0:
            start_ln = end_ln
        return start_ln, max(start_ln, end_ln)

    def _touch_lines(start_ln: int, end_ln: int) -> None:
        nonlocal turn_start_line, turn_last_line
        if start_ln > 0:
            turn_start_line = start_ln if turn_start_line == 0 else min(turn_start_line, start_ln)
        if end_ln > 0:
            turn_last_line = max(turn_last_line, end_ln)

    def flush_turn() -> None:
        nonlocal turn_start_line, turn_last_line
        if not (user_parts or assistant_parts or submissions or notices):
            turn_start_line = 0
            turn_last_line = 0
            return
        joined_user = "\n".join(user_parts).strip()
        joined_assistant = "\n\n".join(assistant_parts).strip()
        turns.append(
            TranscriptTurnRecord(
                user_text=joined_user,
                assistant_visible_text=joined_assistant,
                structured_submissions=tuple(dict.fromkeys(submissions)),
                peer_notices=tuple(dict.fromkeys(notices)),
                is_automated_bootstrap=(
                    any(
                        joined_user.lstrip().startswith(p)
                        for p in AUTOMATED_COORDINATOR_STARTUP_PREFIXES
                    )
                    or (
                        "submit_task(submission_file=" in joined_user
                        and any(m in joined_user for m in AUTOMATED_COORDINATOR_STARTUP_MARKERS)
                    )
                ),
                start_line=turn_start_line,
                end_line=max(turn_start_line, turn_last_line),
            )
        )
        user_parts.clear()
        assistant_parts.clear()
        submissions.clear()
        notices.clear()
        turn_start_line = 0
        turn_last_line = 0

    def push_user(raw_user: str, start_ln: int, end_ln: int) -> None:
        cleaned = strip_injected_prompt_wrappers(raw_user)
        if not cleaned:
            return
        if assistant_parts or submissions:
            flush_turn()
        _touch_lines(start_ln, end_ln)
        if not user_parts or user_parts[-1] != cleaned:
            user_parts.append(cleaned)
        for match in WORKFLOW_NOTICE_HEADER_RE.finditer(cleaned):
            if snippet := " ".join(match.group(0).split()):
                notices.append(snippet)

    def push_assistant(raw_reply: str, start_ln: int, end_ln: int) -> None:
        cleaned = raw_reply.strip()
        if not cleaned:
            return
        _touch_lines(start_ln, end_ln)
        if assistant_parts:
            prev = assistant_parts[-1]
            if cleaned == prev or prev.startswith(cleaned):
                return
            if cleaned.startswith(prev):
                assistant_parts[-1] = cleaned
                return
        assistant_parts.append(cleaned)

    for rec in entries:
        rtype = rec.get("type")
        payload = rec.get("payload")
        start_ln, end_ln = _entry_line_span(rec)

        if rtype == "USER_INPUT":
            push_user(str(rec.get("content") or rec.get("user_input") or ""), start_ln, end_ln)
            continue
        if rtype == "PLANNER_RESPONSE":
            reply = rec.get("content") or rec.get("response")
            if isinstance(reply, str) and reply.strip():
                push_assistant(reply, start_ln, end_ln)
            for name, raw_args in iter_record_tool_calls(rec):
                if summary := format_submission_call_if_relevant(name, raw_args):
                    _touch_lines(start_ln, end_ln)
                    submissions.append(summary)
            continue
        if rtype == "response_item" and isinstance(payload, Mapping):
            ptype = payload.get("type")
            if ptype == "message":
                role = payload.get("role")
                text = extract_visible_prose_blocks(payload.get("content"))
                if role == "user" and text:
                    push_user(text, start_ln, end_ln)
                elif role in ("assistant", "agent") and text:
                    push_assistant(text, start_ln, end_ln)
            elif ptype in ("function_call", "custom_tool_call") and (
                summary := format_submission_call_if_relevant(
                    str(payload.get("name") or ""),
                    payload.get("arguments") or payload.get("input"),
                )
            ):
                _touch_lines(start_ln, end_ln)
                submissions.append(summary)
            continue
        if (
            rtype == "event_msg"
            and not has_codex_response_messages
            and isinstance(payload, Mapping)
        ):
            ev_type = payload.get("type")
            ev_msg = payload.get("message")
            if isinstance(ev_msg, str) and ev_msg.strip():
                if ev_type == "user_message":
                    push_user(ev_msg, start_ln, end_ln)
                elif ev_type == "agent_message":
                    push_assistant(ev_msg, start_ln, end_ln)
            continue

        msg = raw_msg if isinstance(raw_msg := rec.get("message"), Mapping) else rec
        role = msg.get("role") or rtype
        if role in (
            "toolResult",
            "system",
            "session",
            "mode",
            "model_change",
            "thinking_level_change",
            "compaction",
            "compacted",
            "context_compacted",
            "CHECKPOINT",
        ):
            continue
        raw_content = msg.get("content") if msg.get("content") is not None else msg.get("text")
        if role == "user":
            if (
                isinstance(raw_content, list)
                and raw_content
                and all(
                    isinstance(b, Mapping)
                    and b.get("type") in ("tool_result", "mcp_tool_result", "toolResult")
                    for b in raw_content
                )
            ):
                continue
            if text := extract_visible_prose_blocks(raw_content):
                push_user(text, start_ln, end_ln)
        elif role in ("assistant", "agent"):
            if text := extract_visible_prose_blocks(raw_content):
                push_assistant(text, start_ln, end_ln)
            for name, raw_args in iter_record_tool_calls(rec):
                if summary := format_submission_call_if_relevant(name, raw_args):
                    _touch_lines(start_ln, end_ln)
                    submissions.append(summary)

    flush_turn()
    if not turns:
        return turns

    # Extend each turn's `end_line` to just before the next turn's `start_line` so raw
    # tool-output lines emitted after the last assistant message stay inside the turn span.
    spanned: list[TranscriptTurnRecord] = []
    for idx, turn in enumerate(turns):
        if turn.start_line <= 0:
            spanned.append(turn)
            continue
        next_start = 0
        for later in turns[idx + 1 :]:
            if later.start_line > turn.start_line:
                next_start = later.start_line
                break
        extended_end = (
            max(turn.end_line, next_start - 1)
            if next_start > 0
            else max(turn.end_line, total_lines)
        )
        spanned.append(
            TranscriptTurnRecord(
                user_text=turn.user_text,
                assistant_visible_text=turn.assistant_visible_text,
                structured_submissions=turn.structured_submissions,
                peer_notices=turn.peer_notices,
                is_automated_bootstrap=turn.is_automated_bootstrap,
                start_line=turn.start_line,
                end_line=max(turn.start_line, extended_end),
            )
        )
    return spanned


def resolve_full_transcript_path(path: Path) -> Path:
    """Return the complete lossless raw JSONL transcript matching `path` across all 4 harnesses."""
    resolved = path.expanduser().resolve()
    if resolved.name == "transcript.jsonl":
        full_sibling = resolved.with_name("transcript_full.jsonl")
        if full_sibling.is_file():
            return full_sibling.resolve()
    return resolved


def format_transcript_file_stats(path: Path) -> str:
    """Return concise `(NL, XKB)` size stats for a transcript or text-view file."""
    size_bytes = 0
    line_count = 0
    with suppress(OSError):
        raw = path.read_bytes()
        size_bytes = len(raw)
        line_count = raw.count(b"\n") + (1 if raw and not raw.endswith(b"\n") else 0)
    size_label = f"{round(size_bytes / 1_024):,}KB" if size_bytes >= 1_024 else f"{size_bytes:,}B"
    return f"({line_count}L, {size_label})"


def render_transcript_text_view(
    transcript_path: Path,
    *,
    full_source_path: Path | None = None,
) -> str:
    """Render a deterministic, zero-LLM text-only Markdown view with raw `[Lstart-Lend]` pointers."""
    parse_source = transcript_path.expanduser().resolve()
    full_target = (
        full_source_path.expanduser().resolve()
        if full_source_path is not None
        else resolve_full_transcript_path(parse_source)
    )
    turns = parse_transcript_turn_records(parse_source)
    full_stats = format_transcript_file_stats(full_target)
    lines: list[str] = [
        "# Filtered Transcript Text View",
        f"- Complete raw transcript: `{full_target}` {full_stats}",
        f"- Filtered turns: `{len(turns)}` (tool outputs and JSON envelopes stripped; `[Lstart-Lend]` maps to exact lines in the complete raw transcript above).",
        (
            "- Reading guide: use `read_file` selectively across the full arc in as many passes "
            "as needed (never read only the tail); then use `read_file` on specific "
            "`[Lstart-Lend]` ranges in the complete raw transcript only for tool calls, outputs, "
            "or state you care about."
        ),
        "",
    ]
    for idx, turn in enumerate(turns, start=1):
        span = (
            f" [L{turn.start_line}-L{turn.end_line}]"
            if turn.start_line > 0 and turn.end_line >= turn.start_line
            else ""
        )
        tag = " (bootstrap)" if turn.is_automated_bootstrap else ""
        lines.append(f"## Turn {idx}{span}{tag}")
        if turn.peer_notices:
            for notice in turn.peer_notices:
                lines.append(f"- Notice: {notice}")
        if turn.user_text:
            lines.append("### User / Step")
            lines.append(turn.user_text)
        if turn.structured_submissions:
            lines.append("### Submissions")
            for sub in turn.structured_submissions:
                lines.append(f"- {sub}")
        if turn.assistant_visible_text:
            lines.append("### Assistant")
            lines.append(turn.assistant_visible_text)
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def materialize_transcript_text_view(
    transcript_path: Path,
    *,
    output_dir: Path,
    stem_hint: str = "",
) -> tuple[Path | None, Path]:
    """Create or refresh a cached filtered text view under `output_dir`, returning `(text_view, full_raw)`."""
    resolved = transcript_path.expanduser().resolve()
    full_target = resolve_full_transcript_path(resolved)
    parse_source = resolved
    if resolved.name == "transcript_full.jsonl":
        compact_sibling = resolved.with_name("transcript.jsonl")
        if compact_sibling.is_file():
            parse_source = compact_sibling.resolve()
    if not parse_source.is_file():
        return None, full_target

    safe_hint = _SAFE_VIEW_TOKEN_RE.sub("--", stem_hint.strip().strip("/")).strip("-")
    if not safe_hint:
        safe_hint = _SAFE_VIEW_TOKEN_RE.sub("--", parse_source.stem).strip("-") or "transcript"
    digest = hashlib.sha1(str(full_target).encode("utf-8")).hexdigest()[:8]
    target_view = output_dir.expanduser().resolve() / f"{safe_hint}_{digest}_text.md"

    with suppress(OSError):
        src_mtime = parse_source.stat().st_mtime_ns
        if full_target.is_file():
            src_mtime = max(src_mtime, full_target.stat().st_mtime_ns)
        if target_view.is_file() and target_view.stat().st_mtime_ns >= src_mtime:
            return target_view, full_target

    try:
        rendered = render_transcript_text_view(parse_source, full_source_path=full_target)
        write_private_text(target_view, rendered)
        return target_view, full_target
    except OSError:
        return None, full_target


def resolve_heritage_transcript_paths(paths: Iterable[Path]) -> list[Path]:
    """Deduplicate existing JSONL paths while preserving compact `transcript.jsonl` over `_full`."""
    result: list[Path] = []
    seen: set[Path] = set()
    for candidate in paths:
        if not candidate.is_file():
            continue
        target = candidate
        if candidate.name == "transcript_full.jsonl":
            compact_sibling = candidate.with_name("transcript.jsonl")
            if compact_sibling.is_file():
                target = compact_sibling
        resolved = target.resolve()
        if resolved not in seen:
            seen.add(resolved)
            result.append(resolved)
    return result


def _load_non_tool_output_records_with_lines(path: Path) -> tuple[list[dict[str, object]], int]:
    """Load JSONL dict rows with 1-indexed source line numbers, skipping tool-output lines."""
    records: list[dict[str, object]] = []
    total_lines = 0
    with suppress(OSError), path.open("r", encoding="utf-8", errors="replace") as handle:
        for lineno, raw_line in enumerate(handle, start=1):
            total_lines = lineno
            stripped = raw_line.strip()
            if not stripped.startswith("{") or any(
                marker in stripped for marker in FAST_SKIP_LINE_MARKERS
            ):
                continue
            with suppress(ValueError):
                parsed = json.loads(stripped)
                if isinstance(parsed, dict):
                    parsed[_SOURCE_LINE_KEY] = lineno
                    records.append(parsed)
    return records, total_lines


def load_non_tool_output_records(path: Path) -> list[dict[str, object]]:
    """Load JSONL dict rows while skipping multi-megabyte tool-output lines before `json.loads`."""
    records, _ = _load_non_tool_output_records_with_lines(path)
    return records


def iter_record_tool_calls(rec: Mapping[str, object]) -> Iterable[tuple[str, object]]:
    """Yield `(tool_name, raw_args)` from any `agy`, `codex`, `claude`, or `pi` assistant record."""
    rtype = rec.get("type")
    if rtype == "PLANNER_RESPONSE" and isinstance(calls := rec.get("tool_calls"), list):
        for call in calls:
            if isinstance(call, Mapping):
                yield str(call.get("name") or ""), call.get("args")
        return
    if rtype == "response_item" and isinstance(payload := rec.get("payload"), Mapping):
        if payload.get("type") in ("function_call", "custom_tool_call"):
            yield (
                str(payload.get("name") or ""),
                payload.get("arguments") or payload.get("input"),
            )
        return
    msg = raw_msg if isinstance(raw_msg := rec.get("message"), Mapping) else rec
    if isinstance(content := msg.get("content"), list):
        for block in content:
            if isinstance(block, Mapping) and block.get("type") in (
                "tool_use",
                "server_tool_use",
                "toolCall",
            ):
                yield (
                    str(block.get("name") or ""),
                    block.get("input") or block.get("arguments"),
                )


def extract_visible_prose_blocks(raw_content: object) -> str:
    """Flatten visible text blocks while dropping tool calls, tool results, and thinking blocks."""
    if isinstance(raw_content, str):
        return raw_content.strip()
    if not isinstance(raw_content, list):
        return ""
    parts: list[str] = []
    for block in raw_content:
        if isinstance(block, str) and block.strip():
            parts.append(block.strip())
        elif (
            isinstance(block, Mapping)
            and block.get("type")
            not in (
                "tool_result",
                "mcp_tool_result",
                "toolResult",
                "thinking",
                "redacted_thinking",
                "tool_use",
                "server_tool_use",
                "toolCall",
                "function_call",
                "function_call_output",
            )
            and isinstance(text := block.get("text"), str)
            and text.strip()
        ):
            parts.append(text.strip())
    return "\n".join(parts).strip()


def format_submission_call_if_relevant(raw_name: str, raw_args: object) -> str:
    """Format high-signal fields when `raw_name` is a workflow state-transition MCP tool."""
    parsed_args = decode_json_argument_object(raw_args)
    clean_name = format_tool_label(raw_name)
    if clean_name == "call_mcp_tool" and isinstance(parsed_args, Mapping):
        nested_name = unquote_arg_string(str(parsed_args.get("ToolName") or ""))
        if nested_name:
            clean_name = format_tool_label(nested_name)
            parsed_args = decode_json_argument_object(parsed_args.get("Arguments"))
    if clean_name not in STRUCTURED_SUBMISSION_TOOLS:
        return ""
    if not isinstance(parsed_args, Mapping):
        return f"`{clean_name}`"
    target_map: Mapping[str, object] = parsed_args
    if len(parsed_args) == 1 and isinstance(sole := next(iter(parsed_args.values())), Mapping):
        target_map = sole
    fields: list[str] = []
    for key in HIGH_SIGNAL_SUBMISSION_KEYS:
        val = target_map.get(key)
        if val in (None, "", [], {}):
            continue
        text = (
            unquote_arg_string(val) if isinstance(val, str) else json.dumps(val, ensure_ascii=False)
        )
        fields.append(f"{key}={' '.join(text.split())}")
    return f"`{clean_name}` ({'; '.join(fields)})" if fields else f"`{clean_name}`"


def unquote_arg_string(value: str) -> str:
    """Reuse `antigravity.transcript_view.decode_transcript_arg` for JSON-quoted argument values."""
    from forersi.agent_runtimes.antigravity.telemetry.transcript_view import decode_transcript_arg

    return decode_transcript_arg(value)


def decode_json_argument_object(raw_args: object) -> Mapping[str, object] | None:
    """Decode a dict or JSON-encoded dict argument payload safely."""
    if isinstance(raw_args, Mapping):
        return raw_args
    if isinstance(raw_args, str):
        unquoted = unquote_arg_string(raw_args)
        if unquoted.startswith("{"):
            with suppress(ValueError):
                loaded = json.loads(unquoted)
                if isinstance(loaded, Mapping):
                    return loaded
    return None


def looks_like_machine_wakeup_payload(user_text: str) -> bool:
    """Filter background daemon wakeup JSON blobs out of the human operator input spine."""
    stripped = user_text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        with suppress(ValueError):
            parsed = json.loads(stripped)
            if isinstance(parsed, Mapping) and (
                "wakeReasons" in parsed
                or "managerContextHealth" in parsed
                or "actionableWorkers" in parsed
            ):
                return True
    return False


def is_subagent_record(rec: Mapping[str, object]) -> bool:
    """Return True when a JSONL record belongs to a nested subagent sidechain."""
    return bool(
        rec.get("isSidechain") or rec.get("parent_tool_use_id") or rec.get("parentToolUseID")
    )


def _extract_record_output_tokens(
    rec: Mapping[str, object],
    msg: Mapping[str, object],
) -> int | None:
    """Return integer output token count reported on `rec` or `msg.usage`, or `None` if absent."""
    raw_top = rec.get("output_tokens")
    if isinstance(raw_top, int) and not isinstance(raw_top, bool):
        return raw_top
    usage = msg.get("usage")
    if isinstance(usage, Mapping):
        for key in ("output_tokens", "output"):
            val = usage.get(key)
            if isinstance(val, int) and not isinstance(val, bool):
                return val
    return None


def is_synthetic_api_error_record(rec: Mapping[str, object]) -> bool:
    """Return `True` when `rec` is a CLI-synthesized API, quota, or auth rejection rather than model work."""
    if rec.get("isApiErrorMessage") or rec.get("is_error") is True:
        return True
    rtype = rec.get("type")
    if rtype in ("error", "ERROR", "ERROR_MESSAGE", "api_error"):
        return True
    has_tools = any(True for _ in iter_record_tool_calls(rec))
    if rtype == "PLANNER_RESPONSE":
        status = str(rec.get("status") or "").strip().upper()
        if (status in ("ERROR", "FAILED") or bool(rec.get("error"))) and not has_tools:
            out_tok = _extract_record_output_tokens(rec, rec)
            if out_tok is None or out_tok <= 0:
                return True
        return False
    if rtype == "response_item" and isinstance(payload := rec.get("payload"), Mapping):
        if payload.get("type") == "message" and payload.get("role") in ("assistant", "agent"):
            p_stop = (
                str(payload.get("stop_reason") or payload.get("stopReason") or "").strip().lower()
            )
            p_out = _extract_record_output_tokens(rec, payload)
            if payload.get("is_error") is True or (
                (p_stop == "error" or bool(payload.get("error"))) and (p_out is None or p_out <= 0)
            ):
                return True
        return False
    msg = raw_msg if isinstance(raw_msg := rec.get("message"), Mapping) else rec
    if str(msg.get("model") or "").strip().lower() == "<synthetic>":
        return True
    role = msg.get("role") or rtype
    if role in ("assistant", "agent") and not has_tools:
        stop_reason = (
            str(
                msg.get("stopReason")
                or msg.get("stop_reason")
                or rec.get("stopReason")
                or rec.get("stop_reason")
                or ""
            )
            .strip()
            .lower()
        )
        if stop_reason == "error" or bool(
            rec.get("error") or msg.get("error") or msg.get("errorMessage")
        ):
            out_tok = _extract_record_output_tokens(rec, msg)
            if out_tok is None or out_tok <= 0:
                return True
    return False


def normalize_path_key(raw_path: str | Path) -> str:
    """Normalize a file path for cross-symlink and case-tolerant standard-read matching."""
    try:
        return str(Path(raw_path).expanduser().resolve()).replace("\\", "/").lower()
    except OSError:
        return str(raw_path).strip().replace("\\", "/").lower()
