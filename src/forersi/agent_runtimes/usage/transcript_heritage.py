# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Deterministic zero-LLM transcript heritage extraction and standard-read tracking across harnesses.

Reuses `saved_transcript` streaming-message coalescing and `antigravity` argument decoding to strip
~90% ephemeral tool outputs, tool argument blobs, and thinking drafts from saved JSONL transcripts
(`agy`, `claude`, `codex`, `pi`) into lossless Turn-1 handoff payloads:
  1. Human-conversational roles (`extract_human_dialogue_heritage`): coalesces rapid-fire consecutive
     human messages into natural turns, returning the chronological verbatim human input spine plus
     recent completed Q&A exchanges and any unanswered trailing user burst right before handoff.
  2. Autonomous state-machine / event roles (`extract_settled_step_heritage`): extracts settled
     turns' terminal conclusions, structured MCP step submissions, and peer notices while
     dropping intermediate tool-turn play-by-play narration (never called for blind `Checker` or
     directional `kick` respawns).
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
from forersi.agent_runtimes.usage.store import parse_member_seat_and_generation
from forersi.utils.paths import safe_expanduser

__all__ = [
    "TranscriptTurnRecord",
    "extract_human_dialogue_heritage",
    "extract_settled_step_heritage",
    "inspect_transcript_principle_reads",
    "is_synthetic_api_error_record",
    "parse_transcript_turn_records",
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
        "complete_primary_study",
        "submit_primary_study",
        "submit_reference_adoption",
        "adopt_reference_explorations",
        "submit_exploration_item",
        "switch_primary_parent",
        "submit_exploration_update",
        "submit_next_action",
        "conclude_exploration",
        "complete_environment_study",
        "submit_environment_study",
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


@dataclass(frozen=True, slots=True)
class TranscriptTurnRecord:
    """Coalesced noise-stripped view of one root user-to-assistant exchange from saved JSONL."""

    user_text: str
    assistant_visible_text: str
    final_assistant_text: str = ""
    structured_submissions: tuple[str, ...] = ()
    peer_notices: tuple[str, ...] = ()
    is_automated_bootstrap: bool = False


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
    """Extract settled step terminal conclusions, structured submissions, and peer notices.

    Strips raw tool stdout/stderr payloads, internal thinking blocks, and intermediate
    tool-calling narration prose at zero tokens so shift archives stay concise.
    """
    turns: list[TranscriptTurnRecord] = []
    for path in resolve_heritage_transcript_paths(transcript_paths):
        turns.extend(parse_transcript_turn_records(path))

    settled: list[str] = []
    for idx, turn in enumerate(turns, start=1):
        conclusion = (turn.final_assistant_text or turn.assistant_visible_text).strip()
        if not (conclusion or turn.structured_submissions or turn.peer_notices):
            continue
        lines = [f"Settled step {idx}:"]
        lines.extend(f"- Incoming notice: {notice}" for notice in turn.peer_notices)
        lines.extend(f"- Submitted: {sub}" for sub in turn.structured_submissions)
        if conclusion:
            lines.append(f"- Final conclusion: {conclusion}")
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


def parse_transcript_turn_records(path: Path) -> list[TranscriptTurnRecord]:
    """Parse one `agy`, `claude`, `codex`, or `pi` JSONL transcript into coalesced turns."""
    from forersi.agent_runtimes.usage.saved_transcript import coalesce_streaming_message_entries

    raw_records = [rec for rec in load_non_tool_output_records(path) if not is_subagent_record(rec)]
    if not raw_records:
        return []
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
    terminal_assistant_parts: list[str] = []
    submissions: list[str] = []
    notices: list[str] = []

    def append_coalesced(bucket: list[str], cleaned: str) -> None:
        if bucket:
            prev = bucket[-1]
            if cleaned == prev or prev.startswith(cleaned):
                return
            if cleaned.startswith(prev):
                bucket[-1] = cleaned
                return
        bucket.append(cleaned)

    def flush_turn() -> None:
        if not (user_parts or assistant_parts or submissions or notices):
            return
        joined_user = "\n".join(user_parts).strip()
        joined_assistant = "\n\n".join(assistant_parts).strip()
        final_assistant = (
            "\n\n".join(terminal_assistant_parts).strip()
            if terminal_assistant_parts
            else (assistant_parts[-1] if assistant_parts else "")
        )
        turns.append(
            TranscriptTurnRecord(
                user_text=joined_user,
                assistant_visible_text=joined_assistant,
                final_assistant_text=final_assistant,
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
        terminal_assistant_parts.clear()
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

    def push_assistant(
        raw_reply: str,
        *,
        has_tool_calls: bool = False,
        replace_terminal: bool = False,
    ) -> None:
        cleaned = raw_reply.strip()
        if not cleaned:
            return
        append_coalesced(assistant_parts, cleaned)
        if has_tool_calls:
            terminal_assistant_parts.clear()
        elif replace_terminal:
            terminal_assistant_parts[:] = [cleaned]
        else:
            append_coalesced(terminal_assistant_parts, cleaned)

    for rec in entries:
        rtype = rec.get("type")
        payload = rec.get("payload")

        if rtype == "USER_INPUT":
            push_user(str(rec.get("content") or rec.get("user_input") or ""))
            continue
        if rtype == "PLANNER_RESPONSE":
            tool_calls = list(iter_record_tool_calls(rec))
            reply = rec.get("content") or rec.get("response")
            if isinstance(reply, str) and reply.strip():
                push_assistant(reply, has_tool_calls=bool(tool_calls))
            elif tool_calls:
                terminal_assistant_parts.clear()
            for name, raw_args in tool_calls:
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
            elif ptype in ("function_call", "custom_tool_call", "web_search_call"):
                terminal_assistant_parts.clear()
                if ptype != "web_search_call" and (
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
                    push_assistant(ev_msg, replace_terminal=True)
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
                push_user(text)
        elif role in ("assistant", "agent"):
            tool_calls = list(iter_record_tool_calls(rec))
            if text := extract_visible_prose_blocks(raw_content):
                push_assistant(text, has_tool_calls=bool(tool_calls))
            elif tool_calls:
                terminal_assistant_parts.clear()
            for name, raw_args in tool_calls:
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
                (p_stop == "error" or bool(payload.get("error")))
                and (p_out is None or p_out <= 0)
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
    expanded = safe_expanduser(raw_path)
    if expanded is not None:
        with suppress(OSError):
            return str(expanded.resolve()).replace("\\", "/").lower()
    return str(raw_path).strip().replace("\\", "/").lower()
