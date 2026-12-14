# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Read-only terminal panes and transcript formatting for paused or archived workflow members."""

from __future__ import annotations

import asyncio
import json
import re
import tempfile
from collections.abc import Collection, Mapping
from collections.abc import Set as AbstractSet
from pathlib import Path

from forersi.agent_runtimes import (
    HARNESS_STORAGE_DIRS,
    find_saved_member_harnesses,
    get_agent_runtime_class,
)
from forersi.agent_runtimes.base_runtime import (
    AGENT_STATE_METADATA_KEY,
    member_pane_key,
)
from forersi.agent_runtimes.usage_store import (
    AGENT_NUMBER_SUFFIX_RE,
    BUILTIN_ROLE_NAMES,
    decode_member_entry,
    infer_role_name,
    workgroup_rank,
)
from forersi.config import (
    AgentConfig,
    WorkflowConfig,
    read_ui_language,
    ui_language_path,
)
from forersi.utils.terminal import ensure_terminal_pane

__all__ = [
    "discover_saved_members",
    "format_dormant_member_transcript",
    "infer_member_role_name",
    "list_saved_member_transcript_files",
    "mount_saved_member_panes",
    "normalize_model_and_effort",
    "normalize_transcript_model_label",
    "render_saved_member_transcript",
    "workgroup_order",
]


async def mount_saved_member_panes(
    terminal_session_name: str,
    session_directory: Path,
    workspace_id: str,
    *,
    paused_members: AbstractSet[tuple[str, str]] | None = None,
    default_state: str = "retired",
    role_configs: Mapping[str, AgentConfig] | None = None,
    skip_members: Collection[tuple[str, str]] = (),
) -> None:
    """Mount zero-PTY transcript panes on canonical `member_pane_key`s for saved workflow members.

    Called during `standby`, `resume`, offline archived viewing, and post-run shutdown. Because
    every pane uses the exact same `member_pane_key(workgroup, agent)` as `AgentRuntime.pane_key`,
    any member that later wakes up during `resume` or standby promotion updates its existing
    sidebar entry in place without creating duplicate tabs.

    Mount flow:
        scan `<session>/runtime/harnesses/*` for saved `(workgroup, agent)` pairs
            --> sort by `(int(workgroup_order), workgroup, agent)` and skip `skip_members`
            --> `ensure_terminal_pane(key=member_pane_key(wg, ag), dormant=True, tokens={group, order, member, state})`
    """
    skipped = set(skip_members)
    members = discover_saved_members(session_directory) - skipped
    if not members:
        return
    ordered = sorted(
        members,
        key=lambda pair: (int(workgroup_order(pair[0])), pair[0], agent_sort_key(pair[1])),
    )
    configs_by_role = dict(role_configs) if role_configs else {}
    role_lookup = {name.lower(): name for name in configs_by_role}
    cwd = Path(tempfile.gettempdir())

    async def mount_member(workgroup_name: str, agent_name: str) -> None:
        is_paused = paused_members is not None and (workgroup_name, agent_name) in paused_members
        state = "paused" if is_paused else default_state
        tokens = {
            "forersi_group": workgroup_name,
            "forersi_group_order": workgroup_order(workgroup_name),
            "forersi_member": agent_name,
            AGENT_STATE_METADATA_KEY: state,
        }
        role_cfg = configs_by_role.get(
            infer_member_role_name(workgroup_name, agent_name, role_lookup)
        )
        model_label = ""
        if role_cfg is not None:
            model_label = normalize_transcript_model_label(role_cfg.model, role_cfg.effort)
        rendered = await asyncio.to_thread(
            format_dormant_member_transcript,
            session_directory,
            workgroup_name,
            agent_name,
            model_label=model_label,
        )
        await ensure_terminal_pane(
            terminal_session_name,
            key=member_pane_key(workgroup_name, agent_name),
            working_directory=cwd,
            workspace_id=workspace_id,
            label=f"{workgroup_name}/{agent_name}",
            tokens=tokens,
            dormant=True,
            dormant_text=rendered,
        )

    await asyncio.gather(*(mount_member(wg, ag) for wg, ag in ordered))


def infer_member_role_name(
    workgroup_name: str,
    agent_name: str,
    role_lookup: Mapping[str, str] | None = None,
) -> str:
    """Map `(workgroup_name, agent_name)` to its canonical workflow role name."""
    extra = role_lookup or {}
    known = {**BUILTIN_ROLE_NAMES, **{k.lower(): v for k, v in extra.items()}}
    stem = AGENT_NUMBER_SUFFIX_RE.sub("", agent_name.strip()).lower()
    if stem in known:
        return known[stem]
    group_stem = "coordinator" if workgroup_name == "global" else workgroup_name.rstrip("s").lower()
    if group_stem in known:
        return known[group_stem]
    return infer_role_name(agent_name, extra)


EFFORT_TOKEN_SET = frozenset({"low", "medium", "high", "xhigh", "max"})
EMBEDDED_EFFORT_PAREN_RE = re.compile(
    r"\s*\((low|medium|high|xhigh|max)\)\s*$",
    flags=re.IGNORECASE,
)
EMBEDDED_EFFORT_SUFFIX_RE = re.compile(
    r"^(gemini-[0-9a-z.-]+?)-(low|medium|high|xhigh|max)$",
    flags=re.IGNORECASE,
)


def normalize_model_and_effort(
    raw_model: str | None,
    raw_effort: str | None = None,
) -> tuple[str, str]:
    """Return `(canonical_model, effort)` without duplicate embedded effort suffixes."""
    effort = (raw_effort or "").strip().lower()
    text = (raw_model or "").strip()
    if not text:
        return ("", effort)
    if not effort:
        if " · " in text:
            head, _, tail = text.rpartition(" · ")
            if tail.strip().lower() in EFFORT_TOKEN_SET:
                text, effort = head.strip(), tail.strip().lower()
        else:
            head, sep, tail = text.rpartition(" ")
            if sep and tail.strip().lower() in EFFORT_TOKEN_SET:
                text, effort = head.strip(), tail.strip().lower()
    if match := EMBEDDED_EFFORT_PAREN_RE.search(text):
        if not effort:
            effort = match.group(1).lower()
        text = EMBEDDED_EFFORT_PAREN_RE.sub("", text).strip()
    lower = text.lower()
    if lower in ("gemini 4 neon", "gemini-4-neon"):
        text = "gemini-4-neon"
    elif lower in ("gemini 4 hydrogen", "gemini-4-hydrogen"):
        text = "gemini-4-hydrogen"
    elif lower in ("gemini 4 carbon", "gemini-4-carbon"):
        text = "gemini-4-carbon"
    elif suffix_match := EMBEDDED_EFFORT_SUFFIX_RE.match(text):
        if not effort:
            effort = suffix_match.group(2).lower()
        text = suffix_match.group(1).lower()
    return (text, effort)


def normalize_transcript_model_label(
    raw_model: str | None,
    raw_effort: str | None = None,
) -> str:
    """Format a clean `model · effort` header tag without duplicated effort suffixes."""
    model, effort = normalize_model_and_effort(raw_model, raw_effort)
    if not model:
        return effort
    return f"{model} · {effort}" if effort else model


DORMANT_RENDER_CHAR_CAP = 32_768
DORMANT_JSONL_TAIL_BYTES = 131_072
TRANSCRIPT_FILE_LINK_RE = re.compile(r"\[([^\[\]\n]+)\]\(file://[^()\s]+\)")


def clean_transcript_links(text: str) -> str:
    """Replace verbose `[label](file:///long/abs/path)` links with clean underlined ANSI labels."""
    return TRANSCRIPT_FILE_LINK_RE.sub(lambda m: f"\x1b[4;36m{m.group(1).strip()}\x1b[0m", text)


def format_dormant_member_transcript(
    session_directory: Path,
    workgroup_name: str,
    agent_name: str,
    *,
    model_label: str = "",
    live_headless: bool = False,
) -> str:
    """Build the ANSI-styled header, saved transcript body, and optional live footer."""
    from forersi.ui.tui.work_progress.detail_widgets import render_markdown_math

    clean_model = normalize_transcript_model_label(model_label)
    badge = f" \x1b[2m· {clean_model}\x1b[0m" if clean_model else ""
    header = f"\x1b[1;36m{workgroup_name}/{agent_name}\x1b[0m{badge}"
    raw_body = render_saved_member_transcript(session_directory, workgroup_name, agent_name).strip()
    if len(raw_body) > DORMANT_RENDER_CHAR_CAP:
        tail = raw_body[-DORMANT_RENDER_CHAR_CAP:]
        split_at = tail.find("\n\n")
        if split_at != -1:
            tail = tail[split_at + 2 :]
        raw_body = "\x1b[2m… (earlier conversation turns omitted)\x1b[0m\n\n" + tail
    body = clean_transcript_links(render_markdown_math(raw_body)) if raw_body else ""
    is_zh = read_ui_language(ui_language_path()) == "zh"
    if live_headless:
        live_notice = (
            "\x1b[36m● 后台执行中\x1b[0m" if is_zh else "\x1b[36m● Running in background\x1b[0m"
        )
        if body:
            return f"{header}\n\n{body}\n\n{live_notice}\n"
        starting = "正在启动本轮推理…" if is_zh else "Starting turn…"
        return f"{header}\n\n\x1b[2m({starting})\x1b[0m\n\n{live_notice}\n"
    if body:
        return f"{header}\n\n{body}\n"
    empty_label = "暂无历史记录" if is_zh else "No saved transcript"
    return f"{header}\n\n\x1b[2m({empty_label})\x1b[0m\n"


def render_saved_member_transcript(
    session_directory: Path,
    workgroup_name: str,
    agent_name: str,
) -> str:
    """Format the most recent saved conversation transcript for `(workgroup_name, agent_name)`."""
    harnesses = list(find_saved_member_harnesses(session_directory, workgroup_name, agent_name))
    harnesses_root = (
        session_directory / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.HARNESSES_DIR_NAME
    )
    if harnesses_root.is_dir():
        for harness_key, storage_dir in HARNESS_STORAGE_DIRS.items():
            if harness_key not in harnesses and (harnesses_root / storage_dir).is_dir():
                harnesses.append(harness_key)

    for harness in harnesses:
        runtime_cls = get_agent_runtime_class(harness)
        if runtime_cls.harness_name == "agy":
            from forersi.agent_runtimes.antigravity.record_file import (
                agy_member_conversations_dir,
            )
            from forersi.agent_runtimes.antigravity.transcript_view import (
                format_native_transcript,
            )

            id_path = runtime_cls.member_file_path(
                session_directory, workgroup_name, agent_name, ".id"
            )
            candidate_ids: list[str] = []
            if id_path.is_file():
                cid = id_path.read_text(encoding="utf-8").strip()
                if cid:
                    candidate_ids.append(cid)
            if id_path.parent.is_dir():
                scope_ids = sorted(
                    id_path.parent.glob(f"{id_path.stem}.scope-*.id"),
                    key=lambda p: p.stat().st_mtime if p.is_file() else 0.0,
                    reverse=True,
                )
                for scope_path in scope_ids:
                    cid = scope_path.read_text(encoding="utf-8").strip()
                    if cid and cid not in candidate_ids:
                        candidate_ids.append(cid)
            history_path = runtime_cls.member_file_path(
                session_directory, workgroup_name, agent_name, ".history-ids"
            )
            if history_path.is_file():
                for line in reversed(history_path.read_text(encoding="utf-8").splitlines()):
                    if line.strip() and line.strip() not in candidate_ids:
                        candidate_ids.append(line.strip())
            conv_dir = agy_member_conversations_dir(id_path)
            if conv_dir.is_dir():
                owned_dirs = sorted(
                    (d for d in conv_dir.iterdir() if d.is_dir()),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
                for owned_dir in owned_dirs:
                    if owned_dir.name not in candidate_ids:
                        candidate_ids.append(owned_dir.name)
            for conversation_id in candidate_ids:
                if text := format_native_transcript(
                    conversation_id,
                    agy_dir=id_path.parent,
                    member_stem=id_path.stem,
                ):
                    return text
        elif runtime_cls.harness_name == "pi":
            member_dir = runtime_cls.member_file_path(session_directory, workgroup_name, agent_name)
            record = member_dir / "session.jsonl"
            if record.is_file() and (text := format_jsonl_messages(record)):
                return text
            if member_dir.is_dir():
                archives = sorted(
                    [
                        *member_dir.glob("scope-*.jsonl"),
                        *member_dir.glob("archive-*.jsonl"),
                    ],
                    key=lambda p: p.stat().st_mtime if p.is_file() else 0.0,
                    reverse=True,
                )
                for archive_file in archives:
                    if text := format_jsonl_messages(archive_file):
                        return text
        elif runtime_cls.harness_name == "claude":
            session_file = runtime_cls.member_file_path(
                session_directory, workgroup_name, agent_name, ".session"
            )
            conv_ids: list[str] = []
            if session_file.is_file():
                try:
                    conv_id = json.loads(session_file.read_text(encoding="utf-8")).get("id")
                    if isinstance(conv_id, str) and conv_id:
                        conv_ids.append(conv_id)
                except (OSError, ValueError):
                    pass
            if session_file.parent.is_dir():
                scope_files = sorted(
                    session_file.parent.glob(f"{session_file.stem}.scope-*.session"),
                    key=lambda p: p.stat().st_mtime if p.is_file() else 0.0,
                    reverse=True,
                )
                for scope_file in scope_files:
                    try:
                        scope_id = json.loads(scope_file.read_text(encoding="utf-8")).get("id")
                        if isinstance(scope_id, str) and scope_id and scope_id not in conv_ids:
                            conv_ids.append(scope_id)
                    except (OSError, ValueError):
                        continue
            history_file = runtime_cls.member_file_path(
                session_directory, workgroup_name, agent_name, ".history-sessions"
            )
            if history_file.is_file():
                for raw_line in reversed(history_file.read_text(encoding="utf-8").splitlines()):
                    try:
                        hist_id = json.loads(raw_line).get("id")
                        if isinstance(hist_id, str) and hist_id:
                            conv_ids.append(hist_id)
                    except (OSError, ValueError):
                        continue
            for conv_id in conv_ids:
                for candidate in session_file.parent.rglob(f"{conv_id}.jsonl"):
                    if text := format_jsonl_messages(candidate):
                        return text
        elif runtime_cls.harness_name == "codex":
            from forersi.agent_runtimes.codex.threads import member_record_files

            id_path = runtime_cls.member_file_path(
                session_directory, workgroup_name, agent_name, ".id"
            )
            for rollout in reversed(member_record_files(session_directory, id_path)):
                if text := format_jsonl_messages(rollout):
                    return text

    checkpoint_path = (
        session_directory
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / "checkpoint.json"
    )
    if checkpoint_path.is_file():
        try:
            retired = json.loads(checkpoint_path.read_text(encoding="utf-8")).get(
                "retired_records", {}
            )
            for raw in retired.get(f"{workgroup_name}/{agent_name}", ()):
                candidate = Path(raw)
                if not candidate.is_file():
                    continue
                if candidate.name == "transcript.jsonl" and ".system_generated" in candidate.parts:
                    from forersi.agent_runtimes.antigravity.transcript_view import (
                        format_native_transcript,
                    )

                    sys_idx = candidate.parts.index(".system_generated")
                    if sys_idx >= 1:
                        agy_root = (
                            session_directory
                            / WorkflowConfig.RUNTIME_DIR_NAME
                            / WorkflowConfig.HARNESSES_DIR_NAME
                            / "agy"
                        )
                        if text := format_native_transcript(
                            candidate.parts[sys_idx - 1],
                            agy_dir=agy_root if agy_root.is_dir() else None,
                        ):
                            return text
                if text := format_jsonl_messages(candidate):
                    return text
        except (OSError, ValueError):
            pass
    return ""


def workgroup_order(workgroup_name: str) -> str:
    """Return a zero-free numeric sort token ordering `global`, `watchdogs`, `explorers`, `checkers`, and `experimenters`."""
    return str(workgroup_rank(workgroup_name))


def discover_saved_members(session_directory: Path) -> set[tuple[str, str]]:
    """Return all `(workgroup_name, agent_name)` pairs that own saved harness conversations."""
    harnesses_root = (
        session_directory / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.HARNESSES_DIR_NAME
    )
    if not harnesses_root.is_dir():
        return set()
    candidates: set[tuple[str, str]] = set()
    for subdir in harnesses_root.iterdir():
        if not subdir.is_dir():
            continue
        scan_dirs = [subdir, subdir / "conversations", subdir / "projects" / "agents"]
        for scan_dir in scan_dirs:
            if not scan_dir.is_dir():
                continue
            for entry in scan_dir.iterdir():
                parsed = decode_member_entry(entry.name)
                if parsed is not None:
                    candidates.add((parsed[0], parsed[1]))
    if (harnesses_root / "codex").is_dir():
        from forersi.agent_runtimes.codex.usage import discover_codex_history_members

        for hist_member in discover_codex_history_members(session_directory):
            parsed = decode_member_entry(hist_member)
            if parsed is not None:
                candidates.add((parsed[0], parsed[1]))
    return {
        pair
        for pair in candidates
        if find_saved_member_harnesses(session_directory, pair[0], pair[1])
        or list_saved_member_transcript_files(session_directory, pair[0], pair[1])
    }


def list_saved_member_transcript_files(
    session_directory: Path,
    workgroup_name: str,
    agent_name: str,
) -> list[Path]:
    """Return chronological saved conversation JSONL files for `(workgroup_name, agent_name)` across all harnesses."""
    harnesses = list(find_saved_member_harnesses(session_directory, workgroup_name, agent_name))
    harnesses_root = (
        session_directory / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.HARNESSES_DIR_NAME
    )
    if harnesses_root.is_dir():
        for harness_key, storage_dir in HARNESS_STORAGE_DIRS.items():
            if harness_key not in harnesses and (harnesses_root / storage_dir).is_dir():
                harnesses.append(harness_key)

    discovered: list[Path] = []
    seen: set[Path] = set()

    def add_path(candidate: Path) -> None:
        if not candidate.is_file():
            return
        resolved = candidate.resolve()
        if resolved not in seen:
            seen.add(resolved)
            discovered.append(resolved)

    for harness in harnesses:
        runtime_cls = get_agent_runtime_class(harness)
        if runtime_cls.harness_name == "agy":
            from forersi.agent_runtimes.antigravity.record_file import (
                agy_member_conversations_dir,
            )
            from forersi.agent_runtimes.antigravity.usage import find_agy_transcript

            id_path = runtime_cls.member_file_path(
                session_directory, workgroup_name, agent_name, ".id"
            )
            conv_dir = agy_member_conversations_dir(id_path)
            if conv_dir.is_dir():
                for match in conv_dir.rglob("transcript.jsonl"):
                    add_path(match)
            for meta in (
                id_path,
                *(
                    id_path.parent.glob(f"{id_path.stem}.scope-*.id")
                    if id_path.parent.is_dir()
                    else ()
                ),
            ):
                if meta.is_file():
                    cid = meta.read_text(encoding="utf-8", errors="replace").strip()
                    if cid and (
                        tp := find_agy_transcript(
                            cid, agy_dir=id_path.parent, member_stem=id_path.stem
                        )
                    ):
                        add_path(tp)
            history_path = runtime_cls.member_file_path(
                session_directory, workgroup_name, agent_name, ".history-ids"
            )
            if history_path.is_file():
                for line in history_path.read_text(encoding="utf-8", errors="replace").splitlines():
                    cid = line.strip()
                    if cid and (
                        tp := find_agy_transcript(
                            cid, agy_dir=id_path.parent, member_stem=id_path.stem
                        )
                    ):
                        add_path(tp)
        elif runtime_cls.harness_name == "pi":
            member_dir = runtime_cls.member_file_path(session_directory, workgroup_name, agent_name)
            if member_dir.is_dir():
                for path in member_dir.glob("*.jsonl"):
                    add_path(path)
        elif runtime_cls.harness_name == "claude":
            session_file = runtime_cls.member_file_path(
                session_directory, workgroup_name, agent_name, ".session"
            )
            proj_dir = session_file.parent / "projects" / "agents" / session_file.stem
            if proj_dir.is_dir():
                for path in proj_dir.glob("*.jsonl"):
                    add_path(path)
            for meta_file in (
                session_file,
                *(
                    session_file.parent.glob(f"{session_file.stem}.scope-*.session")
                    if session_file.parent.is_dir()
                    else ()
                ),
            ):
                if meta_file.is_file():
                    try:
                        payload = json.loads(meta_file.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        continue
                    if isinstance(payload, dict):
                        if isinstance(link := payload.get("transcript_link"), str) and link:
                            add_path(Path(link))
                        if (
                            isinstance(cid := payload.get("id"), str)
                            and cid
                            and session_file.parent.is_dir()
                        ):
                            for match in session_file.parent.rglob(f"{cid}.jsonl"):
                                if "subagents" not in match.parts:
                                    add_path(match)
            history_file = runtime_cls.member_file_path(
                session_directory, workgroup_name, agent_name, ".history-sessions"
            )
            if history_file.is_file():
                for raw_line in history_file.read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines():
                    try:
                        payload = json.loads(raw_line)
                    except ValueError:
                        continue
                    if isinstance(payload, dict):
                        if isinstance(link := payload.get("transcript_link"), str) and link:
                            add_path(Path(link))
                        if (
                            isinstance(cid := payload.get("id"), str)
                            and cid
                            and session_file.parent.is_dir()
                        ):
                            for match in session_file.parent.rglob(f"{cid}.jsonl"):
                                if "subagents" not in match.parts:
                                    add_path(match)
        elif runtime_cls.harness_name == "codex":
            from forersi.agent_runtimes.codex.threads import member_record_files

            id_path = runtime_cls.member_file_path(
                session_directory, workgroup_name, agent_name, ".id"
            )
            rollouts = [
                r for r in member_record_files(session_directory, id_path) if r.suffix == ".jsonl"
            ]
            for rollout in rollouts:
                add_path(rollout)
            if not rollouts and id_path.is_file() and (id_path.parent / "sessions").is_dir():
                tid = id_path.read_text(encoding="utf-8", errors="replace").strip()
                if tid:
                    for match in (id_path.parent / "sessions").rglob(f"rollout-*{tid}*.jsonl"):
                        add_path(match)

    checkpoint_path = (
        session_directory
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / "checkpoint.json"
    )
    if checkpoint_path.is_file():
        try:
            retired = json.loads(checkpoint_path.read_text(encoding="utf-8")).get(
                "retired_records", {}
            )
            for raw in retired.get(f"{workgroup_name}/{agent_name}", ()):
                add_path(Path(raw))
        except (OSError, ValueError):
            pass

    discovered.sort(key=lambda p: p.stat().st_mtime if p.is_file() else 0.0)
    return discovered


def agent_sort_key(agent_name: str) -> tuple[int, str, int]:
    """Order `explorer` before `checker` within a workgroup and sort numbered suffixes numerically."""
    role_rank = {
        "coordinator": 0,
        "supervisor": 1,
        "watchdog": 1,
        "explorer": 2,
        "checker": 3,
        "experimenter": 4,
    }
    if match := re.fullmatch(r"([a-z0-9_]+)-(\d+)", agent_name):
        prefix, number = match[1], int(match[2])
        return (role_rank.get(prefix, 9), prefix, number)
    return (role_rank.get(agent_name, 9), agent_name, 0)


def format_jsonl_messages(path: Path, *, max_bytes: int | None = DORMANT_JSONL_TAIL_BYTES) -> str:
    """Extract readable user prompts, assistant turns, reasoning hints, and tool calls from JSONL."""
    from forersi.agent_runtimes.antigravity.transcript_view import read_tail_lines

    chunks: list[str] = []
    codex_event_fallback: list[str] = []
    has_codex_response_items = False
    try:
        lines, truncated = read_tail_lines(path, max_bytes)
        if truncated:
            chunks.append("\x1b[2m… (earlier conversation turns omitted)\x1b[0m")
        for raw in lines:
            raw = raw.strip()
            if not raw:
                continue
            try:
                entry = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(entry, dict):
                continue
            rec_type = entry.get("type")
            payload = entry.get("payload")
            if rec_type == "response_item" and isinstance(payload, dict):
                ptype = payload.get("type")
                if ptype == "message":
                    role = payload.get("role")
                    text = extract_content_text(payload.get("content"))
                    if not text:
                        continue
                    if role == "user":
                        has_codex_response_items = True
                        chunks.append(
                            "\n".join(f"\x1b[1;36m> {ln}\x1b[0m" for ln in text.splitlines())
                        )
                    elif role in ("assistant", "agent"):
                        has_codex_response_items = True
                        chunks.append(text)
                elif ptype in ("function_call", "custom_tool_call") and isinstance(
                    tname := payload.get("name"), str
                ):
                    has_codex_response_items = True
                    raw_args = payload.get("arguments") or payload.get("input")
                    parsed_args: object = raw_args
                    if isinstance(raw_args, str) and raw_args.lstrip().startswith("{"):
                        try:
                            parsed_args = json.loads(raw_args)
                        except ValueError:
                            parsed_args = None
                    hint = format_tool_input_hint(parsed_args)
                    chunks.append(f"  \x1b[32m• {tname}\x1b[0m{hint}")
                elif ptype == "reasoning":
                    summary_txt = extract_content_text(payload.get("summary"))
                    if summary_txt:
                        summary_lines = [
                            ln.strip() for ln in summary_txt.splitlines() if ln.strip()
                        ]
                        if summary_lines:
                            has_codex_response_items = True
                            chunks.append(f"  \x1b[2;3m· {summary_lines[-1][:120]}\x1b[0m")
                continue
            if rec_type == "event_msg" and isinstance(payload, dict):
                ev_type = payload.get("type")
                ev_msg = payload.get("message")
                if isinstance(ev_msg, str) and ev_msg.strip():
                    if ev_type == "user_message":
                        codex_event_fallback.append(
                            "\n".join(
                                f"\x1b[1;36m> {ln}\x1b[0m" for ln in ev_msg.strip().splitlines()
                            )
                        )
                    elif ev_type == "agent_message":
                        codex_event_fallback.append(ev_msg.strip())
                continue

            msg = entry.get("message") if isinstance(entry.get("message"), dict) else entry
            role = msg.get("role") or entry.get("type")
            raw_content = msg.get("content") if msg.get("content") is not None else msg.get("text")
            text = extract_content_text(raw_content)
            if not text:
                continue
            if role == "user":
                quoted = "\n".join(f"\x1b[1;36m> {line}\x1b[0m" for line in text.splitlines())
                chunks.append(quoted)
            elif role in ("assistant", "agent"):
                chunks.append(text)
    except OSError:
        return ""
    if not has_codex_response_items and codex_event_fallback:
        chunks.extend(codex_event_fallback)
    return "\n\n".join(chunks)


def format_tool_input_hint(raw_in: object) -> str:
    """Format a compact one-field argument preview for a tool call block."""
    if isinstance(raw_in, dict):
        for key in ("file_path", "path", "command", "pattern", "description", "session_name"):
            if isinstance(val := raw_in.get(key), str) and val.strip():
                return f" \x1b[2m{val.strip()[:72]}\x1b[0m"
    return ""


def extract_content_text(content: object) -> str:
    """Flatten string or structured content-block arrays into plain trimmed text."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str) and item.strip():
                parts.append(item.strip())
            elif isinstance(item, dict):
                block_type = item.get("type")
                if block_type == "thinking" and isinstance(thought := item.get("thinking"), str):
                    lines = [ln.strip() for ln in thought.splitlines() if ln.strip()]
                    if lines:
                        parts.append(f"  \x1b[2;3m· {lines[-1][:120]}\x1b[0m")
                elif block_type in ("tool_use", "toolCall") and isinstance(
                    tool_name := item.get("name"), str
                ):
                    raw_in = item.get("input") or item.get("arguments")
                    hint = format_tool_input_hint(raw_in)
                    parts.append(f"  \x1b[32m• {tool_name}\x1b[0m{hint}")
                else:
                    text = item.get("text")
                    if isinstance(text, str) and text.strip():
                        parts.append(text.strip())
        return "\n".join(parts)
    return ""
