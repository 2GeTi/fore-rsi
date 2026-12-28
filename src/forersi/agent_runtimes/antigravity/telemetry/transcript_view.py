# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""ANSI transcript view reconstruction for saved Antigravity (`agy`) conversations."""

from __future__ import annotations

import json
from contextlib import suppress
from pathlib import Path

from forersi.agent_runtimes.antigravity.acp import (
    decode_transcript_arg,
    extract_user_request,
    format_tool_label,
)
from forersi.agent_runtimes.antigravity.telemetry.usage import find_agy_transcript
from forersi.agent_runtimes.usage.saved_transcript import (
    clip_fold_tool_output,
    encode_dormant_fold_marker,
    format_cached_transcript_segment,
    format_transcript_markdown_ansi,
    format_transcript_user_turn,
    format_transient_continuation_notice,
    is_transient_continuation_prompt,
)
from forersi.agent_runtimes.usage.transcript_heritage import is_synthetic_api_error_record
from forersi.agent_runtimes.usage.turn_attribution import TurnAttributionIndex
from forersi.config import read_ui_language, ui_language_path
from forersi.utils.math_text import clean_inline_latex

__all__ = [
    "compact_transcript_path",
    "decode_transcript_arg",
    "encode_dormant_fold_marker",
    "extract_thinking_headline",
    "format_native_transcript",
    "format_tool_call_detail_lines",
    "format_transcript_tool_call",
    "strip_generic_timestamps",
    "summarize_mcp_arguments",
]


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


def _flush_transient_retries(
    count: int,
    blocks: list[str],
    tool_group: list[str],
    *,
    is_zh: bool,
) -> int:
    """Flush accumulated transient disconnect retries into `blocks` and return `0`."""
    if count > 0:
        if tool_group:
            blocks.append("\n".join(tool_group))
            tool_group.clear()
        blocks.append(format_transient_continuation_notice(count, is_zh=is_zh))
    return 0


def format_native_transcript(
    conversation_id: str,
    *,
    server_name: str = "",
    agy_dir: Path | None = None,
    member_stem: str | None = None,
    fold_id_start: int = 1,
    attribution: TurnAttributionIndex | None = None,
    is_zh: bool | None = None,
) -> str:
    """Reconstruct chronological user prompts, expandable thoughts, tool calls/outputs, and responses."""
    resolved_zh = read_ui_language(ui_language_path()) == "zh" if is_zh is None else is_zh
    tp = find_agy_transcript(conversation_id, agy_dir=agy_dir, member_stem=member_stem)
    if tp is None:
        return ""
    full_tp = tp.with_name("transcript_full.jsonl")
    candidates = [full_tp, tp] if full_tp.is_file() else [tp]
    base_fold_id = max(1, fold_id_start)
    attr_sig = attribution.cache_signature() if attribution is not None else ()

    for transcript_path in candidates:
        if not transcript_path.is_file():
            continue
        rendered = format_cached_transcript_segment(
            transcript_path,
            fold_id_start=base_fold_id,
            is_zh=resolved_zh,
            extra_key=(server_name, attr_sig),
            render_fn=lambda resolved: _render_native_transcript_file(
                resolved,
                fold_id_start=base_fold_id,
                server_name=server_name,
                attribution=attribution,
                is_zh=resolved_zh,
            ),
        )
        if rendered:
            return rendered
    return ""


def _render_native_transcript_file(
    transcript_path: Path,
    *,
    fold_id_start: int,
    server_name: str,
    attribution: TurnAttributionIndex | None,
    is_zh: bool,
) -> str:
    """Stream `transcript_path` from Turn 1 and render visible blocks with bounded fold details."""
    entries: list[dict[str, object]] = []
    try:
        with transcript_path.open("rb") as handle:
            for raw_bytes in handle:
                stripped = raw_bytes.strip()
                if not stripped:
                    continue
                with suppress(json.JSONDecodeError):
                    parsed = json.loads(stripped.decode("utf-8", errors="replace"))
                    if isinstance(parsed, dict):
                        if parsed.get("type") == "GENERIC" and isinstance(
                            gen := parsed.get("content"), str
                        ):
                            clipped = clip_fold_tool_output(gen)
                            if clipped is not gen:
                                parsed = {**parsed, "content": clipped}
                        entries.append(parsed)
    except OSError:
        return ""

    fold_id = max(1, fold_id_start)

    def next_fold(detail_lines: list[str]) -> str:
        nonlocal fold_id
        marker = encode_dormant_fold_marker(fold_id, detail_lines)
        if marker:
            fold_id += 1
        return marker

    blocks: list[str] = []
    tool_group: list[str] = []
    pending_transient_retries = 0
    idx = 0
    total_entries = len(entries)
    while idx < total_entries:
        entry = entries[idx]
        idx += 1
        if is_synthetic_api_error_record(entry):
            continue
        entry_type = entry.get("type")
        if entry_type == "USER_INPUT":
            raw_content = entry.get("content")
            if isinstance(raw_content, str) and (prompt := extract_user_request(raw_content)):
                if tool_group:
                    blocks.append("\n".join(tool_group))
                    tool_group.clear()
                if is_transient_continuation_prompt(prompt):
                    pending_transient_retries += 1
                    continue
                pending_transient_retries = _flush_transient_retries(
                    pending_transient_retries, blocks, tool_group, is_zh=is_zh
                )
                if rendered_user := format_transcript_user_turn(
                    prompt, attribution=attribution, make_fold=next_fold, is_zh=is_zh
                ):
                    blocks.append(rendered_user)
        elif entry_type == "PLANNER_RESPONSE":
            raw_thinking = entry.get("thinking")
            raw_content = entry.get("content")
            has_content = isinstance(raw_content, str) and bool(raw_content.strip())
            if isinstance(raw_thinking, str) and (
                thought := extract_thinking_headline(raw_thinking)
            ):
                pending_transient_retries = _flush_transient_retries(
                    pending_transient_retries, blocks, tool_group, is_zh=is_zh
                )
                thought_lines = [
                    clean_inline_latex(ln.rstrip()) for ln in raw_thinking.strip().splitlines()
                ]
                marker = (
                    next_fold(thought_lines)
                    if sum(1 for ln in thought_lines if ln.strip()) > 1
                    or len(raw_thinking.strip()) > 120
                    else ""
                )
                tool_group.append(f"{marker}{'  ' if marker else ''}\x1b[2;3m· {thought}\x1b[0m")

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
                pending_transient_retries = _flush_transient_retries(
                    pending_transient_retries, blocks, tool_group, is_zh=is_zh
                )
                raw_out = generic_outputs[call_idx] if call_idx < len(generic_outputs) else ""
                detail_lines = format_tool_call_detail_lines(call, raw_out)
                marker = next_fold(detail_lines) if detail_lines else ""
                tool_group.append(f"{marker}{bullet if marker else bullet.removeprefix('  ')}")

            if has_content:
                pending_transient_retries = _flush_transient_retries(
                    pending_transient_retries, blocks, tool_group, is_zh=is_zh
                )
                if tool_group:
                    blocks.append("\n".join(tool_group))
                    tool_group.clear()
                assert isinstance(raw_content, str)
                blocks.append(format_transcript_markdown_ansi(raw_content))
    if tool_group:
        blocks.append("\n".join(tool_group))
        tool_group.clear()
    _flush_transient_retries(pending_transient_retries, blocks, tool_group, is_zh=is_zh)
    return "\n\n".join(blocks) if blocks else ""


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
