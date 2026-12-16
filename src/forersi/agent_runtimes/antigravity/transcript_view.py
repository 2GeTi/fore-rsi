# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""ANSI transcript view reconstruction for saved Antigravity (`agy`) conversations."""

from __future__ import annotations

import json
from contextlib import suppress
from pathlib import Path

from forersi.agent_runtimes.saved_transcript import (
    encode_dormant_fold_marker,
    format_prose_block,
    read_tail_lines,
)
from forersi.utils.math_text import clean_inline_latex

from .acp import extract_user_request, format_tool_label
from .usage import find_agy_transcript

__all__ = [
    "DORMANT_TRANSCRIPT_TAIL_BYTES",
    "compact_transcript_path",
    "decode_transcript_arg",
    "encode_dormant_fold_marker",
    "extract_thinking_headline",
    "format_native_transcript",
    "format_tool_call_detail_lines",
    "format_transcript_tool_call",
    "read_tail_lines",
    "strip_generic_timestamps",
    "summarize_mcp_arguments",
]


DORMANT_TRANSCRIPT_TAIL_BYTES = 4_194_304


def strip_generic_timestamps(raw_output: str) -> list[str]:
    """Strip `agy` internal `Created At:` / `Completed At:` headers from `GENERIC` tool outputs."""
    lines = raw_output.replace("\r\n", "\n").splitlines()
    idx = 0
    while idx < len(lines) and (
        lines[idx].startswith("Created At: ")
        or lines[idx].startswith("Completed At: ")
        or not lines[idx].strip()
    ):
        idx += 1
    body = lines[idx:]
    while body and not body[-1].strip():
        body.pop()
    return body


def format_native_transcript(
    conversation_id: str,
    *,
    server_name: str = "",
    agy_dir: Path | None = None,
    member_stem: str | None = None,
    max_bytes: int | None = DORMANT_TRANSCRIPT_TAIL_BYTES,
    fold_id_start: int = 1,
) -> str:
    """Reconstruct chronological user prompts, expandable thoughts, tool calls/outputs, and responses."""
    tp = find_agy_transcript(conversation_id, agy_dir=agy_dir, member_stem=member_stem)
    candidates: list[Path] = []
    if tp is not None:
        full_tp = tp.with_name("transcript_full.jsonl")
        if full_tp.is_file() and (
            max_bytes is None or max_bytes <= 0 or full_tp.stat().st_size <= max_bytes
        ):
            candidates.append(full_tp)
        candidates.append(tp)
    fold_id = max(1, fold_id_start)
    for transcript_path in candidates:
        if not transcript_path.is_file():
            continue
        try:
            raw_lines, truncated = read_tail_lines(transcript_path, max_bytes)
        except OSError:
            continue
        entries: list[dict[str, object]] = []
        for raw_line in raw_lines:
            stripped_line = raw_line.strip()
            if not stripped_line:
                continue
            try:
                parsed = json.loads(stripped_line)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                entries.append(parsed)

        blocks: list[str] = []
        if truncated:
            blocks.append("\x1b[2m… (earlier conversation turns omitted)\x1b[0m")
        tool_group: list[str] = []
        idx = 0
        total_entries = len(entries)
        while idx < total_entries:
            entry = entries[idx]
            idx += 1
            entry_type = entry.get("type")
            if entry_type == "USER_INPUT":
                raw_content = entry.get("content")
                if isinstance(raw_content, str) and (prompt := extract_user_request(raw_content)):
                    if tool_group:
                        blocks.append("\n".join(tool_group))
                        tool_group.clear()
                    full_lines = [ln.rstrip() for ln in prompt.splitlines()]
                    prompt_lines = [ln.strip() for ln in full_lines if ln.strip()]
                    if prompt_lines:
                        head_line = next(
                            (
                                ln.lstrip("# ").strip()
                                for ln in prompt_lines
                                if not ln.startswith("Read only the primary files")
                                and not ln.startswith("Read only the task declaration")
                            ),
                            prompt_lines[0],
                        )
                        head = head_line[:140]
                        extra = (
                            f" \x1b[2m(+{len(prompt_lines) - 1} lines)\x1b[0m"
                            if len(prompt_lines) > 1
                            else ""
                        )
                        marker = ""
                        if len(prompt_lines) > 1 or len(head_line) > 140:
                            marker = encode_dormant_fold_marker(fold_id, full_lines)
                            if marker:
                                fold_id += 1
                        blocks.append(f"{marker}\x1b[1;36m❯ {head}\x1b[0m{extra}")
            elif entry_type == "PLANNER_RESPONSE":
                raw_thinking = entry.get("thinking")
                raw_content = entry.get("content")
                has_content = isinstance(raw_content, str) and bool(raw_content.strip())
                if isinstance(raw_thinking, str) and (
                    thought := extract_thinking_headline(raw_thinking)
                ):
                    thought_lines = [
                        clean_inline_latex(ln.rstrip()) for ln in raw_thinking.strip().splitlines()
                    ]
                    non_empty_thoughts = [ln for ln in thought_lines if ln.strip()]
                    marker = ""
                    if len(non_empty_thoughts) > 1 or len(raw_thinking.strip()) > 120:
                        marker = encode_dormant_fold_marker(fold_id, thought_lines)
                        if marker:
                            fold_id += 1
                    tool_group.append(f"{marker}  \x1b[2;3m· {thought}\x1b[0m")

                tool_calls = entry.get("tool_calls")
                valid_calls = (
                    [c for c in tool_calls if isinstance(c, dict)]
                    if isinstance(tool_calls, list)
                    else []
                )
                generic_outputs: list[str] = []
                while idx < total_entries and entries[idx].get("type") == "GENERIC":
                    gen_content = entries[idx].get("content")
                    generic_outputs.append(gen_content if isinstance(gen_content, str) else "")
                    idx += 1

                for call_idx, call in enumerate(valid_calls):
                    bullet = format_transcript_tool_call(call, server_name=server_name)
                    if not bullet:
                        continue
                    raw_out = generic_outputs[call_idx] if call_idx < len(generic_outputs) else ""
                    detail_lines = format_tool_call_detail_lines(call, raw_out)
                    marker = ""
                    if detail_lines:
                        marker = encode_dormant_fold_marker(fold_id, detail_lines)
                        if marker:
                            fold_id += 1
                    tool_group.append(f"{marker}{bullet}")

                if has_content:
                    if tool_group:
                        blocks.append("\n".join(tool_group))
                        tool_group.clear()
                    assert isinstance(raw_content, str)
                    blocks.append(format_prose_block(raw_content))
        if tool_group:
            blocks.append("\n".join(tool_group))
            tool_group.clear()
        if blocks:
            return "\n\n".join(blocks)
    return ""


def extract_thinking_headline(raw_thinking: str) -> str:
    """Return a concise single-line progress thought from an `agy` `thinking` block."""
    candidates = [
        line.strip(" -*#\t>") for line in raw_thinking.splitlines() if line.strip(" -*#\t>")
    ]
    if not candidates:
        return ""
    chosen = clean_inline_latex(candidates[-1].replace("`", ""))
    return chosen if len(chosen) <= 120 else chosen[:119].rstrip() + "…"


def format_transcript_tool_call(call: dict[str, object], *, server_name: str = "") -> str:
    """Render one `transcript.jsonl` tool call as a single-line ANSI bullet with target context."""
    raw_name = str(call.get("name") or "").strip()
    args = call.get("args") if isinstance(call.get("args"), dict) else {}
    assert isinstance(args, dict)

    if raw_name == "update_focus":
        focus = decode_transcript_arg(str(args.get("focus") or ""))
        if focus:
            return f"  \x1b[36m◆ {focus}\x1b[0m"
    if raw_name == "update_steps":
        return ""
    if raw_name == "call_mcp_tool":
        mcp_tool = decode_transcript_arg(str(args.get("ToolName") or ""))
        label = mcp_tool or format_tool_label(raw_name, mcp_server_name=server_name)
        detail = summarize_mcp_arguments(args.get("Arguments"))
        suffix = f" \x1b[2m{detail}\x1b[0m" if detail else ""
        return f"  \x1b[35m• {label}\x1b[0m{suffix}"
    if raw_name in ("read_file", "edit_file", "write_file", "view_file_outline"):
        target = compact_transcript_path(decode_transcript_arg(str(args.get("Path") or "")))
        start = args.get("StartLine")
        end = args.get("EndLine")
        span = ""
        if start is not None and end is not None:
            span = f":{decode_transcript_arg(str(start))}-{decode_transcript_arg(str(end))}"
        elif start is not None:
            span = f":{decode_transcript_arg(str(start))}"
        verb_color = "33" if raw_name in ("edit_file", "write_file") else "32"
        detail = f" \x1b[2m{target}{span}\x1b[0m" if target else ""
        return f"  \x1b[{verb_color}m• {raw_name}\x1b[0m{detail}"
    if raw_name == "run_command":
        summary = decode_transcript_arg(str(args.get("toolSummary") or ""))
        raw_cmd = decode_transcript_arg(str(args.get("CommandLine") or ""))
        cmd_lines = [ln.strip() for ln in raw_cmd.splitlines() if ln.strip()]
        first_cmd = " ".join(cmd_lines[0].split()) if cmd_lines else ""
        if summary:
            cmd_tokens = first_cmd.split()
            if len(cmd_tokens) >= 2 and cmd_tokens[0] == "ssh":
                short_cmd = f"ssh {cmd_tokens[1]}"
            elif first_cmd:
                short_cmd = first_cmd if len(first_cmd) <= 38 else first_cmd[:37].rstrip() + "…"
            else:
                short_cmd = ""
            cmd_hint = f" \x1b[2m· {short_cmd}\x1b[0m" if short_cmd else ""
            return f"  \x1b[34m• {summary}\x1b[0m{cmd_hint}"
        if len(cmd_lines) > 1:
            first_cmd = f"{first_cmd} …"
        if len(first_cmd) > 68:
            first_cmd = first_cmd[:67].rstrip() + "…"
        cmd_hint = f" \x1b[2m$ {first_cmd}\x1b[0m" if first_cmd else ""
        return f"  \x1b[34m• run_command\x1b[0m{cmd_hint}"
    if raw_name in ("grep_search", "find_by_name", "list_dir"):
        query = decode_transcript_arg(str(args.get("Query") or "")) or decode_transcript_arg(
            str(args.get("Pattern") or "")
        )
        scope = compact_transcript_path(
            decode_transcript_arg(
                str(
                    args.get("SearchPath")
                    or args.get("SearchDirectory")
                    or args.get("DirectoryPath")
                    or ""
                )
            )
        )
        parts = [part for part in (f"{query!r}" if query else "", scope) if part]
        detail = f" \x1b[2m{' in '.join(parts)}\x1b[0m" if parts else ""
        return f"  \x1b[32m• {raw_name}\x1b[0m{detail}"
    if raw_name == "invoke_subagent":
        role = decode_transcript_arg(str(args.get("Role") or args.get("TypeName") or "subagent"))
        brief = " ".join(decode_transcript_arg(str(args.get("Prompt") or "")).split())[:72]
        suffix = f" \x1b[2m{brief}…\x1b[0m" if brief else ""
        return f"  \x1b[35m• subagent [{role}]\x1b[0m{suffix}"

    raw_summary = args.get("toolSummary")
    summary = decode_transcript_arg(raw_summary) if isinstance(raw_summary, str) else ""
    if not summary and raw_name:
        summary = format_tool_label(raw_name, mcp_server_name=server_name)
    return f"  • {summary}" if summary else ""


def format_tool_call_detail_lines(call: dict[str, object], raw_output: str) -> list[str]:
    """Build expandable detail lines containing full tool arguments and stripped execution output."""
    raw_name = str(call.get("name") or "").strip()
    if raw_name in ("update_focus", "update_steps"):
        return []
    args = call.get("args") if isinstance(call.get("args"), dict) else {}
    assert isinstance(args, dict)
    lines: list[str] = []
    if raw_name == "run_command":
        cmd = decode_transcript_arg(str(args.get("CommandLine") or ""))
        if cmd:
            for idx, ln in enumerate(cmd.splitlines()):
                prefix = "$ " if idx == 0 else "  "
                lines.append(f"\x1b[36m{prefix}{ln}\x1b[0m")
    elif raw_name == "call_mcp_tool":
        mcp_name = decode_transcript_arg(str(args.get("ToolName") or raw_name))
        raw_mcp_args = args.get("Arguments")
        decoded_args = (
            decode_transcript_arg(raw_mcp_args)
            if isinstance(raw_mcp_args, str)
            else json.dumps(raw_mcp_args, ensure_ascii=False, indent=2)
        )
        lines.append(f"\x1b[35m{mcp_name}\x1b[0m")
        if decoded_args and decoded_args != "null":
            lines.extend(decoded_args.splitlines())
    elif args:
        for key, val in args.items():
            decoded = decode_transcript_arg(str(val)) if isinstance(val, str) else str(val)
            if decoded:
                for idx, ln in enumerate(decoded.splitlines()):
                    lines.append(f"\x1b[2m{key}=\x1b[0m{ln}" if idx == 0 else f"  {ln}")
    out_lines = strip_generic_timestamps(raw_output) if raw_output else []
    if out_lines:
        if lines:
            lines.append("\x1b[2m── output ──\x1b[0m")
        lines.extend(out_lines)
    return lines


def compact_transcript_path(raw_path: str) -> str:
    """Shorten absolute workspace paths to readable relative or last-3-segment labels."""
    cleaned = raw_path.strip()
    if not cleaned:
        return ""
    try:
        path = Path(cleaned)
        cwd = Path.cwd()
        if path.is_absolute() and path.is_relative_to(cwd):
            rel = path.relative_to(cwd).as_posix()
            return rel if len(rel) <= 72 else "…/" + "/".join(path.parts[-3:])
        if len(path.parts) > 3:
            return "…/" + "/".join(path.parts[-3:])
    except OSError:
        pass
    return cleaned if len(cleaned) <= 72 else "…" + cleaned[-71:]


def summarize_nested_argument_value(raw_value: object) -> str:
    """Format one MCP argument value compactly without raw Python dict/list `repr` syntax."""
    if isinstance(raw_value, dict):
        scalar_pairs: list[str] = []
        for sub_key, sub_val in raw_value.items():
            if sub_val in (None, "", [], {}):
                continue
            if isinstance(sub_val, str | int | float | bool):
                clean_sub = " ".join(str(sub_val).split())
                if len(clean_sub) > 20:
                    clean_sub = clean_sub[:19] + "…"
                scalar_pairs.append(f"{sub_key}={clean_sub}")
            else:
                scalar_pairs.append(str(sub_key))
            if len(scalar_pairs) >= 3:
                break
        return ", ".join(scalar_pairs)
    if isinstance(raw_value, list):
        if not raw_value:
            return ""
        if all(isinstance(item, str | int | float) for item in raw_value[:3]):
            preview = ", ".join(" ".join(str(item).split())[:18] for item in raw_value[:3])
            return f"[{preview}{', …' if len(raw_value) > 3 else ''}]"
        return f"{len(raw_value)} items"
    return " ".join(str(raw_value).split())


def summarize_mcp_arguments(raw_args: object) -> str:
    """Format up to four compact non-empty top-level argument pairs from an MCP call."""
    parsed: object = raw_args
    if isinstance(raw_args, str):
        unwrapped = decode_transcript_arg(raw_args)
        if unwrapped.startswith("{"):
            with suppress(json.JSONDecodeError):
                parsed = json.loads(unwrapped)
    if not isinstance(parsed, dict):
        return ""
    if len(parsed) == 1:
        sole_val = next(iter(parsed.values()))
        if isinstance(sole_val, dict):
            parsed = sole_val
    highlights: list[str] = []
    for key, raw_val in parsed.items():
        if raw_val in (None, "", [], {}):
            continue
        val = summarize_nested_argument_value(raw_val)
        if not val:
            continue
        if len(val) > 36:
            val = val[:35] + "…"
        highlights.append(f"{key}={val}")
        if len(highlights) >= 4:
            break
    return ", ".join(highlights)


def has_unescaped_closing_quote(text: str) -> bool:
    """Return True when `text` has length `>= 2` and ends with an unescaped `"`."""
    if len(text) < 2 or text[-1] != '"':
        return False
    backslashes = 0
    idx = len(text) - 2
    while idx >= 1 and text[idx] == "\\":
        backslashes += 1
        idx -= 1
    return backslashes % 2 == 0


def decode_transcript_arg(value: str) -> str:
    """Unwrap a JSON-encoded (or truncated JSON-quoted) string argument from `tool_calls[].args`."""
    stripped = value.strip()
    closed = stripped.startswith('"') and has_unescaped_closing_quote(stripped)
    if closed:
        try:
            decoded = json.loads(stripped)
            if isinstance(decoded, str):
                return decoded.strip()
        except json.JSONDecodeError:
            pass
    if stripped.startswith('"'):
        inner = stripped[1:-1] if closed else stripped[1:]
        inner = (
            inner.replace("\\r\\n", "\n")
            .replace("\\n", "\n")
            .replace("\\t", " ")
            .replace('\\"', '"')
            .replace("\\\\", "\\")
        )
        return inner.strip()
    return stripped
