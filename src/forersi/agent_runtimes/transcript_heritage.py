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

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from forersi.agent_runtimes.antigravity.acp import extract_user_request, format_tool_label

__all__ = [
    "TranscriptTurnRecord",
    "extract_human_dialogue_heritage",
    "extract_settled_step_heritage",
    "inspect_transcript_principle_reads",
    "parse_transcript_turn_records",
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
    r"(?:Workflow notices:\s*\[.*?\]"
    r"|New notes from your teammates and workflow \(as of [^)]+\):"
    r"|Urgent update from `[^`]+` while you are working:[^\n]*"
    r"|The user sent a new steering note:[^\n]*"
    r"|Team message for [^\n]*"
    r"|Direct note from teammate [^\n]*"
    r"|Heads-up from `[^`]+` about a possible ambiguity in the task charter:[^\n]*"
    r"|\[Message from [^\]]+\][^\n]*"
    r"|\[Operator steering[^\]]*\][^\n]*)",
    flags=re.DOTALL,
)
STRUCTURED_SUBMISSION_TOOLS = frozenset(
    {
        "submit_task",
        "submit_scope_and_design_plan",
        "submit_slice_execution",
        "submit_maintenance_turn",
        "submit_supervision_diagnosis",
        "submit_supervision_turn",
        "submit_curation_turn",
        "submit_direction",
        "submit_exploration",
        "submit_conclusion",
        "submit_experiment_report",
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
    "mode",
    "scope",
    "candidate_id",
    "exploration_id",
    "name",
    "completed_slice_ids",
    "local_verification_passed",
    "unresolved_defects",
    "summary_of_evidence",
    "analysis_summary",
    "experiment_summary",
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


@dataclass(frozen=True, slots=True)
class TranscriptTurnRecord:
    """Coalesced noise-stripped view of one root user-to-assistant exchange from saved JSONL."""

    user_text: str
    assistant_visible_text: str
    structured_submissions: tuple[str, ...] = ()
    peer_notices: tuple[str, ...] = ()
    is_automated_bootstrap: bool = False


def strip_injected_prompt_wrappers(raw_text: str) -> str:
    """Remove `<USER_REQUEST>`, `<system-reminder>`, and local CLI command tags from user prose."""
    unwrapped = extract_user_request(raw_text)
    without_reminders = SYSTEM_REMINDER_BLOCK_RE.sub("", unwrapped)
    without_cli_meta = CLAUDE_LOCAL_COMMAND_TAG_RE.sub("", without_reminders)
    return without_cli_meta.strip()


def extract_human_dialogue_heritage(
    transcript_paths: Sequence[Path],
    *,
    recent_qa_turns: int = 14,
    max_spine_bytes: int = 18_432,
    max_recent_qa_bytes: int = 18_432,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Extract verbatim chronological human inputs and recent complete visible Q&A at zero tokens.

    Rapid-fire consecutive human messages (sent before the assistant emits a visible prose reply)
    are coalesced into one turn so bursty chat never fragments the recent Q&A window or evicts
    prior answered exchanges with empty tool-only placeholders.
    """
    turns: list[TranscriptTurnRecord] = []
    for path in resolve_heritage_transcript_paths(transcript_paths):
        turns.extend(parse_transcript_turn_records(path))

    human_turns = [
        turn
        for turn in turns
        if turn.user_text
        and not turn.is_automated_bootstrap
        and not looks_like_machine_wakeup_payload(turn.user_text)
    ]
    if not human_turns:
        return (), ()

    spine_entries = [
        f"User turn {idx}: {turn.user_text}" for idx, turn in enumerate(human_turns, start=1)
    ]
    spine_lines = fit_complete_entries_with_root_anchor(spine_entries, max_bytes=max_spine_bytes)

    answered_pairs: list[tuple[int, TranscriptTurnRecord]] = []
    trailing_unanswered: list[tuple[int, TranscriptTurnRecord]] = []
    for idx, turn in enumerate(human_turns, start=1):
        if turn.assistant_visible_text.strip():
            answered_pairs.append((idx, turn))
            trailing_unanswered.clear()
        else:
            trailing_unanswered.append((idx, turn))

    selected_answered = answered_pairs[-max(1, recent_qa_turns) :]
    qa_entries = [
        f"Turn {turn_no} (User):\n{turn.user_text}\nTurn {turn_no} (Assistant):\n{turn.assistant_visible_text.strip()}"
        for turn_no, turn in selected_answered
    ]
    if trailing_unanswered:
        pending_text = "\n\n".join(
            f"Turn {turn_no} (User):\n{turn.user_text}" for turn_no, turn in trailing_unanswered
        )
        qa_entries.append(
            f"Latest user message still awaiting a prose reply before handoff:\n{pending_text}"
        )
    return spine_lines, fit_tail_entries(qa_entries, max_bytes=max_recent_qa_bytes)


def extract_settled_step_heritage(
    transcript_paths: Sequence[Path],
    *,
    max_steps: int = 6,
    max_bytes: int = 12_288,
) -> tuple[str, ...]:
    """Extract recent settled step conclusions, structured submissions, and peer notices at 0 tokens."""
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
    if not settled:
        return ()
    return fit_tail_entries(settled[-max(1, max_steps) :], max_bytes=max_bytes)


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
            is_codex_compact = rtype == "compacted" or (
                rtype == "event_msg"
                and isinstance(payload, Mapping)
                and payload.get("type") == "context_compacted"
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


def parse_transcript_turn_records(path: Path) -> list[TranscriptTurnRecord]:
    """Parse one `agy`, `claude`, `codex`, or `pi` JSONL transcript into coalesced turns."""
    from forersi.agent_runtimes.saved_transcript import coalesce_streaming_message_entries

    raw_records = [rec for rec in load_non_tool_output_records(path) if not is_subagent_record(rec)]
    if not raw_records:
        return []
    entries = coalesce_streaming_message_entries(raw_records)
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

    def flush_turn() -> None:
        if not (user_parts or assistant_parts or submissions or notices):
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
            )
        )
        user_parts.clear()
        assistant_parts.clear()
        submissions.clear()
        notices.clear()

    def push_user(raw_user: str) -> None:
        cleaned = strip_injected_prompt_wrappers(raw_user)
        if not cleaned:
            return
        if assistant_parts or submissions:
            flush_turn()
        if not user_parts or user_parts[-1] != cleaned:
            user_parts.append(cleaned)
        for match in WORKFLOW_NOTICE_HEADER_RE.finditer(cleaned):
            if snippet := " ".join(match.group(0).split()):
                notices.append(snippet)

    def push_assistant(raw_reply: str) -> None:
        cleaned = raw_reply.strip()
        if cleaned and (not assistant_parts or assistant_parts[-1] != cleaned):
            assistant_parts.append(cleaned)

    for rec in entries:
        if rec.get("isMeta"):
            continue
        rtype = rec.get("type")
        payload = rec.get("payload")

        if rtype == "USER_INPUT":
            push_user(str(rec.get("content") or rec.get("user_input") or ""))
            continue
        if rtype == "PLANNER_RESPONSE":
            reply = rec.get("content") or rec.get("response")
            if isinstance(reply, str) and reply.strip():
                push_assistant(reply)
            for name, raw_args in iter_record_tool_calls(rec):
                if summary := format_submission_call_if_relevant(name, raw_args):
                    submissions.append(summary)
            continue
        if rtype == "response_item" and isinstance(payload, Mapping):
            ptype = payload.get("type")
            if ptype == "message":
                role = payload.get("role")
                text = extract_visible_prose_blocks(payload.get("content"))
                if role == "user" and text:
                    push_user(text)
                elif role in ("assistant", "agent") and text:
                    push_assistant(text)
            elif ptype in ("function_call", "custom_tool_call") and (
                summary := format_submission_call_if_relevant(
                    str(payload.get("name") or ""),
                    payload.get("arguments") or payload.get("input"),
                )
            ):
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
                    push_user(ev_msg)
                elif ev_type == "agent_message":
                    push_assistant(ev_msg)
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
                push_user(text)
        elif role in ("assistant", "agent"):
            if text := extract_visible_prose_blocks(raw_content):
                push_assistant(text)
            for name, raw_args in iter_record_tool_calls(rec):
                if summary := format_submission_call_if_relevant(name, raw_args):
                    submissions.append(summary)

    flush_turn()
    return turns


def resolve_heritage_transcript_paths(paths: Iterable[Path]) -> list[Path]:
    """Deduplicate existing JSONL paths, upgrading `transcript.jsonl` to `transcript_full.jsonl`."""
    result: list[Path] = []
    seen: set[Path] = set()
    for candidate in paths:
        if not candidate.is_file():
            continue
        target = candidate
        if candidate.name == "transcript.jsonl":
            full_sibling = candidate.with_name("transcript_full.jsonl")
            if full_sibling.is_file():
                target = full_sibling
        resolved = target.resolve()
        if resolved not in seen:
            seen.add(resolved)
            result.append(resolved)
    return result


def load_non_tool_output_records(path: Path) -> list[dict[str, object]]:
    """Load JSONL dict rows while skipping multi-megabyte tool-output lines before `json.loads`."""
    records: list[dict[str, object]] = []
    with suppress(OSError), path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            stripped = raw_line.strip()
            if not stripped.startswith("{") or any(
                marker in stripped for marker in FAST_SKIP_LINE_MARKERS
            ):
                continue
            with suppress(ValueError):
                parsed = json.loads(stripped)
                if isinstance(parsed, dict):
                    records.append(parsed)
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
    from forersi.agent_runtimes.antigravity.transcript_view import decode_transcript_arg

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


def normalize_path_key(raw_path: str | Path) -> str:
    """Normalize a file path for cross-symlink and case-tolerant standard-read matching."""
    try:
        return str(Path(raw_path).expanduser().resolve()).replace("\\", "/").lower()
    except OSError:
        return str(raw_path).strip().replace("\\", "/").lower()


def fit_tail_entries(entries: Sequence[str], *, max_bytes: int) -> tuple[str, ...]:
    """Keep the most recent complete entries fitting within `max_bytes` without mid-entry chopping."""
    kept_reversed: list[str] = []
    used = 0
    for entry in reversed(entries):
        cost = len(entry.encode("utf-8")) + (2 if kept_reversed else 0)
        if used + cost > max_bytes and kept_reversed:
            break
        if used + cost > max_bytes:
            kept_reversed.append(
                entry.encode("utf-8")[: max(64, max_bytes - 4)].decode("utf-8", "ignore")
            )
            break
        kept_reversed.append(entry)
        used += cost
    kept_reversed.reverse()
    return tuple(kept_reversed)


def fit_complete_entries_with_root_anchor(
    entries: Sequence[str],
    *,
    max_bytes: int,
) -> tuple[str, ...]:
    """Keep all complete entries when <= `max_bytes`, else pin entry 0 plus newest complete tail."""
    if not entries:
        return ()
    if sum(len(item.encode("utf-8")) + 2 for item in entries) <= max_bytes:
        return tuple(entries)
    first = entries[0]
    first_bytes = len(first.encode("utf-8"))
    if len(entries) == 1 or first_bytes >= max_bytes - 128:
        return fit_tail_entries(entries, max_bytes=max_bytes)
    marker = "... earlier settled user turns preserved in archived transcript on disk ..."
    tail_budget = max(256, max_bytes - first_bytes - len(marker.encode("utf-8")) - 8)
    tail = fit_tail_entries(entries[1:], max_bytes=tail_budget)
    if len(tail) == len(entries) - 1:
        return tuple(entries)
    return (first, marker, *tail)
