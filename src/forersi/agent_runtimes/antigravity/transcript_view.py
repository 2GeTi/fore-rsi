# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""ANSI transcript view reconstruction for saved Antigravity (`agy`) conversations."""

from __future__ import annotations

import json
from contextlib import suppress
from pathlib import Path

from forersi.ui.tui.work_progress.detail_widgets import clean_inline_latex

from .acp import extract_user_request, format_tool_label
from .usage import find_agy_transcript

__all__ = [
    "DORMANT_TRANSCRIPT_TAIL_BYTES",
    "compact_transcript_path",
    "decode_transcript_arg",
    "extract_thinking_headline",
    "format_native_transcript",
    "format_transcript_tool_call",
    "read_tail_lines",
    "summarize_mcp_arguments",
]


DORMANT_TRANSCRIPT_TAIL_BYTES = 131_072


def read_tail_lines(path: Path, max_bytes: int | None) -> tuple[list[str], bool]:
    """Read UTF-8 lines from `path`, seeking to the last `max_bytes` when larger."""
    if max_bytes is None or max_bytes <= 0:
        return path.read_text(encoding="utf-8", errors="replace").splitlines(), False
    with path.open("rb") as handle:
        handle.seek(0, 2)
        size = handle.tell()
        if size <= max_bytes:
            handle.seek(0)
            return handle.read().decode("utf-8", errors="replace").splitlines(), False
        handle.seek(size - max_bytes)
        chunk = handle.read()
    newline_idx = chunk.find(b"\n")
    if newline_idx != -1:
        chunk = chunk[newline_idx + 1 :]
    return chunk.decode("utf-8", errors="replace").splitlines(), True


def format_native_transcript(
    conversation_id: str,
    *,
    server_name: str = "",
    agy_dir: Path | None = None,
    member_stem: str | None = None,
    max_bytes: int | None = DORMANT_TRANSCRIPT_TAIL_BYTES,
) -> str:
    """Reconstruct chronological user prompts, thoughts, detailed tool steps, and responses."""
    tp = find_agy_transcript(conversation_id, agy_dir=agy_dir, member_stem=member_stem)
    candidates = [tp] if tp is not None else []
    for transcript_path in candidates:
        if transcript_path is None or not transcript_path.is_file():
            continue
        try:
            raw_lines, truncated = read_tail_lines(transcript_path, max_bytes)
        except OSError:
            continue
        blocks: list[str] = []
        if truncated:
            blocks.append("\x1b[2m… (earlier conversation turns omitted)\x1b[0m")
        tool_group: list[str] = []
        for raw_line in raw_lines:
            stripped_line = raw_line.strip()
            if not stripped_line:
                continue
            try:
                entry = json.loads(stripped_line)
            except json.JSONDecodeError:
                continue
            if not isinstance(entry, dict):
                continue
            entry_type = entry.get("type")
            if entry_type == "USER_INPUT":
                raw_content = entry.get("content")
                if isinstance(raw_content, str) and (prompt := extract_user_request(raw_content)):
                    if tool_group:
                        blocks.append("\n".join(tool_group))
                        tool_group.clear()
                    prompt_lines = [ln.strip() for ln in prompt.splitlines() if ln.strip()]
                    if prompt_lines:
                        head_line = next(
                            (
                                ln.lstrip("# ").strip()
                                for ln in prompt_lines
                                if not ln.startswith("Read only the primary files")
                            ),
                            prompt_lines[0],
                        )
                        head = head_line[:140]
                        extra = (
                            f" \x1b[2m(+{len(prompt_lines) - 1} lines)\x1b[0m"
                            if len(prompt_lines) > 1
                            else ""
                        )
                        blocks.append(f"\x1b[1;36m❯ {head}\x1b[0m{extra}")
            elif entry_type == "PLANNER_RESPONSE":
                raw_thinking = entry.get("thinking")
                raw_content = entry.get("content")
                has_content = isinstance(raw_content, str) and bool(raw_content.strip())
                if (
                    isinstance(raw_thinking, str)
                    and not has_content
                    and (thought := extract_thinking_headline(raw_thinking))
                ):
                    tool_group.append(f"  \x1b[2;3m· {thought}\x1b[0m")
                tool_calls = entry.get("tool_calls")
                if isinstance(tool_calls, list):
                    for call in tool_calls:
                        if isinstance(call, dict) and (
                            bullet := format_transcript_tool_call(call, server_name=server_name)
                        ):
                            tool_group.append(bullet)
                if has_content:
                    if tool_group:
                        blocks.append("\n".join(tool_group))
                        tool_group.clear()
                    assert isinstance(raw_content, str)
                    blocks.append(clean_inline_latex(raw_content.strip()))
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
        if not cmd_lines:
            cmd = ""
        elif len(cmd_lines) > 1:
            cmd = f"{' '.join(cmd_lines[0].split())} …"
        else:
            cmd = " ".join(cmd_lines[0].split())
        if len(cmd) > 76:
            cmd = cmd[:75].rstrip() + "…"
        title = summary or "run_command"
        cmd_hint = f" \x1b[2m$ {cmd}\x1b[0m" if cmd else ""
        return f"  \x1b[34m• {title}\x1b[0m{cmd_hint}"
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
    highlights: list[str] = []
    for key, raw_val in parsed.items():
        if raw_val in (None, "", [], {}):
            continue
        val = " ".join(str(raw_val).split())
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
