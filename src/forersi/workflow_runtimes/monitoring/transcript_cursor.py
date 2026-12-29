# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Incremental cross-platform JSONL transcript tailing and four-harness event parsing.

Owns byte-offset `TranscriptIncrementalCursor` state and `TranscriptCursorStore` so upstream
monitors (`activity_pulse`, `member_tool_counts`, `telemetry_snapshot`) read Pi, Claude Code,
Codex, and Antigravity transcript streams in `O(delta)` without full-file rescans, partial-line
tears, or cross-platform inode/truncation races.

Stream advancement flow:
    os.stat(resolved) fast path (device, inode, mtime_ns, size)
      +-- unchanged --> return cached cursor
      +-> open("rb") + os.fstat(fd) --> reset on rotation/truncation else clone cursor
          --> seek(offset) + read() --> commit complete lines up to rfind(b"\\n")
          --> record read-end size (zero lost-append race) + monotonic LRU commit
"""

from __future__ import annotations

import json
import os
import re
import threading
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass, field, replace
from pathlib import Path

from forersi.config import WorkflowConfig

__all__ = [
    "READ_TOOL_TOKENS",
    "TranscriptCursorStore",
    "TranscriptIncrementalCursor",
]

READ_TOOL_TOKENS = frozenset(
    {
        "read",
        "read_file",
        "grep",
        "rg",
        "glob",
        "find",
        "find_by_name",
        "grep_search",
        "ls",
        "list_dir",
        "search",
        "view",
        "view_file",
        "inspect",
    }
)
_EXTERNAL_RESEARCH_TOOL_TOKENS = frozenset(
    {"websearch", "webfetch", "search_web", "web_search", "web_fetch", "fetch_url"}
)
_WRITE_TOOL_TOKENS = frozenset(
    {
        "write",
        "write_file",
        "edit",
        "edit_file",
        "multiedit",
        "apply_patch",
        "notebookedit",
        "create_file",
        "replace",
    }
)
_EXEC_TOOL_TOKENS = frozenset(
    {"bash", "shell", "run_command", "exec_command", "terminal", "execute"}
)
_SLICE_READ_TOOL_TOKENS = frozenset({"read", "read_file", "view", "view_file"})
_DIR_PROBE_TOOL_TOKENS = frozenset({"ls", "list_dir", "find", "find_by_name", "glob", "tree"})

_SHELL_SEGMENT_SPLIT_RE = re.compile(r"(?:&&|\|\||[;|\n])")
_SHELL_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_SHELL_WRAPPER_VERBS = frozenset({"env", "nice", "nohup", "command", "sudo", "time"})
_SHELL_NON_READ_VERBS = frozenset(
    {
        "ls",
        "ll",
        "la",
        "dir",
        "find",
        "tree",
        "stat",
        "du",
        "wc",
        "file",
        "test",
        "[",
        "mkdir",
        "rmdir",
        "rm",
        "mv",
        "cp",
        "touch",
        "chmod",
        "chown",
        "ln",
        "readlink",
        "realpath",
        "basename",
        "dirname",
        "echo",
        "printf",
        "pwd",
        "cd",
    }
)
_STEP_IMPLEMENT_RE = re.compile(
    r"^\s*Implement and probe item\s+`?#([A-Za-z0-9._-]+)`?",
    re.IGNORECASE | re.MULTILINE,
)
_STEP_CONCLUDE_RE = re.compile(
    r"^\s*(?:Conclude|Reconcile)\b[^.\n]{0,80}`?#([A-Za-z0-9._-]+)`?",
    re.IGNORECASE | re.MULTILINE,
)
_STEP_SLOT_REGISTER_RE = re.compile(
    r"^-\s+Slot #\d+:\s*step=`([^`]+)`,\s*active_node=`([^`]+)`",
    re.IGNORECASE | re.MULTILINE,
)
_STEP_SELECT_RE = re.compile(r"^\s*Select our next exploration direction\b", re.MULTILINE)
_STEP_STUDY_RE = re.compile(r"^\s*Primary study round\s+(\d+)\b", re.MULTILINE)
_STEP_PREPARE_BASE_RE = re.compile(
    r"^\s*(?:Set up unmodified baseline checkout|Attached `--reference` session\(s\) are available"
    r"|Feedback to address on `#0` setup:|Prepare baseline|Adopt verified `--reference`"
    r"|Register `#0` baseline)(?!\w)",
    re.IGNORECASE | re.MULTILINE,
)
_STEP_EXP_ENV_RE = re.compile(
    r"^\s*(?:Initial environment bring-up for|Bounded `AWAIT_QUEUE` idle window"
    r"|The 0-token deterministic evaluation runner paused"
    r"|Handle host, dependency, or shared-harness requests)",
    re.MULTILINE,
)
_STEP_EXP_MEASURE_ONE_RE = re.compile(
    r"^\s*Measure assigned item\s+`?#([A-Za-z0-9._-]+)`?",
    re.IGNORECASE | re.MULTILINE,
)
_STEP_EXP_ASSIGNED_ITEM_RE = re.compile(
    r"^###\s+Assigned Item\s+`?#([A-Za-z0-9._-]+)`?",
    re.IGNORECASE | re.MULTILINE,
)
_STEP_EXP_TRIAGE_RE = re.compile(
    r"^\s*(?:Triage, claim, and launch from the pending queue|Measure \d+ assigned item(?:\(s\)|s)"
    r"|Claim queued|Run experiment)(?!\w)",
    re.IGNORECASE | re.MULTILINE,
)
_STEP_EXP_CHECK_RE = re.compile(
    r"^\s*(?:Check due background experiment\(s\)|Monitor detached|Check active experiment)(?!\w)",
    re.IGNORECASE | re.MULTILINE,
)
_STEP_EXP_ITEM_ELAPSED_RE = re.compile(
    r"^-\s+Item\s+`?#([A-Za-z0-9._-]+)`?[^\n]*?\belapsed\s+(\d+)s\b",
    re.IGNORECASE | re.MULTILINE,
)
_STEP_WATCHDOG_RE = re.compile(r"^-\s+Check-in `#\d+`", re.MULTILINE)
_REPO_ROOT_SUBDIRS = frozenset(
    {
        "src",
        "lib",
        "tests",
        "test",
        "docs",
        "doc",
        "scripts",
        "examples",
        "benchmarks",
        "python",
        "csrc",
        "include",
        "pkg",
        "cmd",
        "app",
        "config",
        "configs",
        "data",
        "tools",
        "utils",
        "core",
        "eval",
        "models",
        "modules",
        "packages",
        "crates",
        "internal",
        "third_party",
        "bench",
        "kernels",
        "assets",
    }
)
_EXTERNAL_FETCH_CMD_RE = re.compile(
    r"(?:git\s+clone\b|curl\s+|wget\s+|gh\s+repo\b|gh\s+search\b|arxiv\.org|huggingface\.co|api\.openalex\.org)",
    re.IGNORECASE,
)
_PRINCIPLE_REANCHOR_TOKENS = (
    "workflow_runtimes/standards/",
    "operator_intent.md",
    "code-style.md",
    "code-review.md",
    "eval_and_velocity.md",
    "oversight_and_hygiene.md",
    "blind_review.md",
)
_EXIT_CODE_RE = re.compile(r"(?:exit[ _-]?code|returncode)\s*[:=]\s*(-?\d+)", re.IGNORECASE)
_CACHE_PATH_RE = re.compile(
    r"(?:^|[/\\'\s\"=])cache/(literature|repos)/([A-Za-z0-9_.-]+)(?:/([^\s'\"`;&|><)]+))?",
)
_SKILL_PATH_RE = re.compile(
    r"(?:^|[/\\'\s\"=])skills/(?:skills/)?([A-Za-z0-9_.-]+)(?:/([^\s'\"`;&|><)]+))?",
)
_SHARED_PATH_RE = re.compile(
    r"(?:^|[/\\'\s\"=])shared/([A-Za-z0-9_./-]+\.[A-Za-z0-9_]+)",
)
_KNOWLEDGE_PATH_RE = re.compile(
    r"(?:^|([A-Za-z0-9_.-]+/))knowledge/([a-z0-9][a-z0-9_-]*)/([a-z0-9][a-z0-9_.-]*)(?:/([A-Za-z0-9_./-]+))?",
)
_KNOWLEDGE_SKIP_PREFIXES = frozenset(
    {"sidecar/", "workflows/", "templates/", "ui/", "tests/", "forersi/"}
)
_KNOWLEDGE_SKIP_FILENAMES = frozenset({"index.md", "readme.md", "readme_zh.md"})
_KNOWLEDGE_SHELL_SKIP_RE = re.compile(
    r"\b(?:ls|find|tree|mkdir|rm\s+-rf?\b|rm\b|mv\b|cp\b)\b",
    re.IGNORECASE,
)
_CACHE_DOWNLOAD_WRITE_RE = re.compile(
    r"\b(?:git\s+clone|curl\b.*?\s-(?:o|O)|wget\b|mkdir\b|rm\s+-rf?\b|mv\b|cp\b)",
    re.IGNORECASE,
)
_ARXIV_ID_RE = re.compile(r"\b(\d{4}\.\d{4,5})(?:v\d+)?\b")
_GITHUB_REPO_URL_RE = re.compile(
    r"github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)",
    re.IGNORECASE,
)
_IGNORED_SHARED_READ_RELS = frozenset({"operator_intent.md"})
_NON_PROSE_BLOCK_TYPES = frozenset(
    {
        "thinking",
        "redacted_thinking",
        "tool_use",
        "server_tool_use",
        "toolCall",
        "tool_result",
        "mcp_tool_result",
        "toolResult",
        "function_call",
        "function_call_output",
    }
)
_MAX_TRACKED_EVIDENCE_ITEMS = 32
_MAX_SEEN_TOOL_CALL_IDS = 512
_MAX_OPEN_TOOLS = 256


@dataclass(slots=True)
class TranscriptIncrementalCursor:
    """Per-file byte-offset cursor with decoupled current-turn and cumulative event counters."""

    device: int = 0
    inode: int = 0
    generation: int = 0
    mtime_ns: int = 0
    offset: int = 0
    file_size: int = 0
    in_turn_preamble: bool = False
    has_seen_step_prompt: bool = False
    active_step_signature: str = ""
    turn_tool_calls: int = 0
    turn_read_calls: int = 0
    turn_write_calls: int = 0
    turn_exec_calls: int = 0
    turn_file_slice_reads: int = 0
    turn_micro_slice_reads: int = 0
    tool_calls_total: int = 0
    write_calls: int = 0
    exec_calls: int = 0
    mcp_calls: int = 0
    external_research_calls: int = 0
    external_fetch_commands: int = 0
    silent_tool_step_streak: int = 0
    step_had_visible_prose: bool = False
    step_had_tool_call: bool = False
    cache_sources_read: tuple[str, ...] = ()
    knowledge_articles_read: tuple[str, ...] = ()
    shared_artifacts_read: tuple[str, ...] = ()
    mounted_skills_read: tuple[str, ...] = ()
    diagnostic_commands_run: tuple[str, ...] = ()
    fetched_external_tokens: tuple[str, ...] = ()
    last_principle_read_compaction: int = -1
    consecutive_tool_error_streak: int = 0
    repeated_error_signature_streak: int = 0
    last_error_signature: str = ""
    writes_since_last_exec: int = 0
    open_tools: dict[str, str] = field(default_factory=dict)
    seen_tool_call_ids: OrderedDict[str, None] = field(default_factory=OrderedDict)

    @property
    def has_open_exec_tool(self) -> bool:
        """Return `True` when an in-flight foreground shell/command call is awaiting its result."""
        return bool(
            self.open_tools
            and any(_tool_leaf_name(name) in _EXEC_TOOL_TOKENS for name in self.open_tools.values())
        )


class TranscriptCursorStore:
    """Thread-safe bounded-LRU incremental tailing store over live and archived JSONL transcripts."""

    MAX_CACHED_CURSORS = 2048

    def __init__(self, *, max_cached_cursors: int = MAX_CACHED_CURSORS) -> None:
        """Initialize an empty cursor cache with its private synchronization lock."""
        self._max_cached_cursors = max(1, int(max_cached_cursors))
        self._lock = threading.Lock()
        self._generation_seq = 0
        self._cursors: OrderedDict[Path, TranscriptIncrementalCursor] = OrderedDict()

    def advance(
        self,
        transcript_path: Path,
        *,
        current_compactions: int = 0,
        pre_resolved: bool = False,
    ) -> TranscriptIncrementalCursor:
        """Seek to the last committed newline offset of `transcript_path` and parse new rows only.

        Called by `InFlightPulseMonitor`, `MemberToolCounter`, and `telemetry_snapshot` on worker
        threads. Returns a `TranscriptIncrementalCursor` reflecting all newline-terminated JSONL
        rows parsed so far without mutating disk. On `FileNotFoundError`, evicts any stale cached
        cursor for `resolved` (preventing stale prefix skips if POSIX reuses the unlinked inode)
        and returns an empty cursor; on transient `OSError` (e.g., Windows file sharing
        contention), returns the last cached cursor if present so callers never see zero resets.

        Concurrency & race invariants:
            - Fast-path `os.stat` matches `(st_dev, st_ino, st_mtime_ns, st_size)` before opening.
            - File identity is re-verified via `os.fstat(fd)` after opening to prevent path-swap TOCTOU.
            - Every cold start, truncation reset, or inode replacement mints a strictly higher
              `generation`, while incremental continuations keep `cached.generation`.
            - `file_size` records `start_offset + len(chunk)` when bytes append between `read()` and
              `end_stat`, guaranteeing the next poll picks up the newly appended tail immediately.
            - Commit under `self._lock` orders same-file updates by `(generation, offset, file_size)`
              and cross-inode replacements by `cursor.generation > existing.generation`, preventing
              stale pre-truncation or pre-rotation readers from overwriting newer cursors.
        """
        if pre_resolved:
            resolved = transcript_path
        else:
            try:
                resolved = transcript_path.resolve()
            except OSError:
                resolved = transcript_path

        try:
            quick_stat = os.stat(resolved)
        except FileNotFoundError:
            return self._evict_and_empty(resolved)
        except OSError:
            return self._cached_or_empty(resolved)

        with self._lock:
            cached_fast = self._cursors.get(resolved)
            if cached_fast is not None and _stat_matches_cursor(cached_fast, quick_stat):
                self._cursors.move_to_end(resolved)
                return cached_fast

        try:
            with resolved.open("rb") as stream:
                before_stat = os.fstat(stream.fileno())
                with self._lock:
                    cached = self._cursors.get(resolved)
                    if cached is not None and _stat_matches_cursor(cached, before_stat):
                        self._cursors.move_to_end(resolved)
                        return cached
                    if cached is None or _cursor_needs_reset(cached, before_stat):
                        self._generation_seq += 1
                        cursor = TranscriptIncrementalCursor(
                            device=before_stat.st_dev,
                            inode=before_stat.st_ino,
                            generation=self._generation_seq,
                        )
                    else:
                        cursor = replace(
                            cached,
                            open_tools=dict(cached.open_tools),
                            seen_tool_call_ids=OrderedDict(cached.seen_tool_call_ids),
                        )

                start_offset = cursor.offset
                if start_offset > 0:
                    stream.seek(start_offset)
                chunk = stream.read()
                end_stat = os.fstat(stream.fileno())
        except FileNotFoundError:
            return self._evict_and_empty(resolved)
        except OSError:
            return self._cached_or_empty(resolved)

        read_end_size = start_offset + len(chunk)
        if chunk and (last_nl := chunk.rfind(b"\n")) >= 0:
            complete = chunk[: last_nl + 1]
            cursor.offset += len(complete)
            for raw_line in complete.decode("utf-8", errors="replace").splitlines():
                stripped = raw_line.strip()
                if stripped.startswith("{"):
                    with suppress(ValueError):
                        if isinstance(parsed := json.loads(stripped), dict):
                            _apply_jsonl_record(
                                cursor,
                                parsed,
                                current_compactions=current_compactions,
                            )

        cursor.device = end_stat.st_dev
        cursor.inode = end_stat.st_ino
        # Guard against writes landing between `stream.read()` and `end_stat`: never stamp a
        # larger `file_size` than the bytes actually read, or the next stat fast-path would skip them.
        if end_stat.st_size == read_end_size:
            cursor.mtime_ns = end_stat.st_mtime_ns
            cursor.file_size = end_stat.st_size
        else:
            cursor.mtime_ns = before_stat.st_mtime_ns
            cursor.file_size = read_end_size

        with self._lock:
            existing = self._cursors.get(resolved)
            should_commit = existing is None or (
                (cursor.generation, cursor.offset, cursor.file_size)
                >= (existing.generation, existing.offset, existing.file_size)
                if _same_file_identity(existing, cursor)
                else cursor.generation > existing.generation
            )
            if should_commit:
                self._cursors[resolved] = cursor
                self._cursors.move_to_end(resolved)
                while len(self._cursors) > self._max_cached_cursors:
                    self._cursors.popitem(last=False)
                return cursor
            self._cursors.move_to_end(resolved)
            return existing

    def _evict_and_empty(self, resolved: Path) -> TranscriptIncrementalCursor:
        with self._lock:
            self._cursors.pop(resolved, None)
        return TranscriptIncrementalCursor()

    def _cached_or_empty(self, resolved: Path) -> TranscriptIncrementalCursor:
        with self._lock:
            cached = self._cursors.get(resolved)
            return cached if cached is not None else TranscriptIncrementalCursor()


# ------------------------------------------------------------------
# Cross-platform stat identity helpers
# ------------------------------------------------------------------


def _stat_matches_cursor(cursor: TranscriptIncrementalCursor, st: os.stat_result) -> bool:
    """Return `True` when `(st_dev, st_ino, st_mtime_ns, st_size)` matches `cursor`."""
    return (
        cursor.device == st.st_dev
        and cursor.inode == st.st_ino
        and cursor.mtime_ns == st.st_mtime_ns
        and cursor.file_size == st.st_size
    )


def _cursor_needs_reset(cursor: TranscriptIncrementalCursor, st: os.stat_result) -> bool:
    """Return `True` when `st` indicates file replacement or truncation relative to `cursor`."""
    if st.st_ino != 0 and (cursor.inode != st.st_ino or cursor.device != st.st_dev):
        return True
    return st.st_size < cursor.offset


def _same_file_identity(
    left: TranscriptIncrementalCursor,
    right: TranscriptIncrementalCursor,
) -> bool:
    """Return `True` when two cursors point to the same underlying inode/file index."""
    if right.inode == 0:
        return True
    return left.inode == right.inode and left.device == right.device


# ------------------------------------------------------------------
# Four-harness JSONL event classifiers & genuine-read extractors
# ------------------------------------------------------------------


def _apply_jsonl_record(
    cursor: TranscriptIncrementalCursor,
    record: Mapping[str, object],
    *,
    current_compactions: int = 0,
) -> None:
    """Update `cursor` counters from one Pi, Claude Code, Codex, or Antigravity JSONL record."""
    row_type = str(record.get("type") or "")
    is_sidechain = bool(
        record.get("isSidechain")
        or record.get("parent_tool_use_id")
        or record.get("parentToolUseID")
        or record.get("isMeta")
    )

    if isinstance(msg := record.get("message"), Mapping):
        _apply_message_record(
            cursor,
            msg,
            row_type=row_type,
            current_compactions=current_compactions,
            is_sidechain=is_sidechain,
        )
        return

    if row_type == "response_item" and isinstance(payload := record.get("payload"), Mapping):
        _apply_codex_response_item(
            cursor,
            payload,
            current_compactions=current_compactions,
            is_sidechain=is_sidechain,
        )
        return

    if row_type == "event_msg" and isinstance(ev_payload := record.get("payload"), Mapping):
        ev_type = str(ev_payload.get("type") or "")
        if ev_type == "user_message" and not is_sidechain:
            _reset_turn_counters(
                cursor,
                user_text=_extract_user_prompt_text(
                    ev_payload.get("message") or ev_payload.get("text")
                ),
            )
        elif ev_type == "agent_message" and not is_sidechain:
            cursor.in_turn_preamble = False
            _note_visible_assistant_prose(cursor, ev_payload.get("message"))
        return

    if row_type == "USER_INPUT":
        if not is_sidechain:
            _reset_turn_counters(
                cursor,
                user_text=_extract_user_prompt_text(
                    record.get("content") or record.get("text") or record.get("input")
                ),
            )
        return
    if row_type == "PLANNER_RESPONSE":
        if not is_sidechain:
            _close_assistant_step(cursor)
            cursor.in_turn_preamble = False
            _note_visible_assistant_prose(cursor, record.get("content") or record.get("response"))
        if isinstance(raw_calls := record.get("tool_calls"), list):
            for idx, call in enumerate(raw_calls):
                if isinstance(call, Mapping):
                    _record_tool_invocation(
                        cursor,
                        str(call.get("name") or call.get("tool_name") or "").strip(),
                        str(
                            call.get("id") or f"agy-{cursor.offset}-{cursor.tool_calls_total}-{idx}"
                        ),
                        tool_input=call.get("args") or call.get("arguments"),
                        current_compactions=current_compactions,
                        is_sidechain=is_sidechain,
                    )
        return
    if row_type == "GENERIC" and isinstance(gen_text := record.get("content"), str):
        if cursor.open_tools:
            is_agy_err = (
                "Command exited with code " in gen_text
                and "Command exited with code 0" not in gen_text
            ) or gen_text.lstrip().startswith("Encountered error in tool execution:")
            _settle_tool_result(
                cursor,
                call_id=next(iter(cursor.open_tools)),
                is_error=is_agy_err,
                detail=gen_text,
                check_exit_code=True,
                is_sidechain=is_sidechain,
            )
        return

    if isinstance(tool_call := (record.get("tool_call") or record.get("toolCall")), Mapping):
        _record_tool_invocation(
            cursor,
            str(tool_call.get("name") or tool_call.get("tool_name") or "").strip(),
            str(tool_call.get("id") or "").strip(),
            tool_input=tool_call.get("arguments") or tool_call.get("input"),
            current_compactions=current_compactions,
            is_sidechain=is_sidechain,
        )
    if isinstance(
        tool_resp := (record.get("tool_response") or record.get("toolResponse")), Mapping
    ):
        _settle_tool_result(
            cursor,
            call_id=str(tool_resp.get("id") or "").strip(),
            explicit_tool_name=str(tool_resp.get("name") or "").strip(),
            is_error=bool(tool_resp.get("error") or tool_resp.get("is_error")),
            detail=_extract_text_preview(tool_resp.get("error") or tool_resp.get("output")),
            is_sidechain=is_sidechain,
        )


def _apply_message_record(
    cursor: TranscriptIncrementalCursor,
    msg: Mapping[str, object],
    *,
    row_type: str,
    current_compactions: int,
    is_sidechain: bool,
) -> None:
    """Decode one Pi or Claude Code `message` envelope."""
    role = str(msg.get("role") or row_type)
    content = msg.get("content")
    if role == "assistant":
        if not is_sidechain:
            cursor.in_turn_preamble = False
            _note_visible_assistant_prose(cursor, content)
        if isinstance(content, list):
            for block in content:
                if isinstance(block, Mapping) and str(block.get("type") or "") in (
                    "tool_use",
                    "server_tool_use",
                    "toolCall",
                ):
                    _record_tool_invocation(
                        cursor,
                        str(block.get("name") or "").strip(),
                        str(block.get("id") or "").strip(),
                        tool_input=block.get("input") or block.get("arguments"),
                        current_compactions=current_compactions,
                        is_sidechain=is_sidechain,
                    )
    elif role == "toolResult":
        _settle_tool_result(
            cursor,
            call_id=str(msg.get("toolCallId") or "").strip(),
            explicit_tool_name=str(msg.get("toolName") or "").strip(),
            is_error=bool(msg.get("isError")),
            detail=_extract_text_preview(content),
            is_sidechain=is_sidechain,
        )
    elif role == "user":
        if isinstance(content, str):
            if not is_sidechain and content.strip():
                _reset_turn_counters(cursor, user_text=_extract_user_prompt_text(content))
        elif isinstance(content, list):
            has_tool_result = False
            has_user_prompt = False
            for block in content:
                if isinstance(block, str) and block.strip():
                    has_user_prompt = True
                elif isinstance(block, Mapping):
                    btype = str(block.get("type") or "")
                    if btype in ("tool_result", "mcp_tool_result", "toolResult"):
                        has_tool_result = True
                        if btype in ("tool_result", "mcp_tool_result"):
                            _settle_tool_result(
                                cursor,
                                call_id=str(block.get("tool_use_id") or "").strip(),
                                is_error=bool(block.get("is_error")),
                                detail=_extract_text_preview(block.get("content")),
                                is_sidechain=is_sidechain,
                            )
                        elif not is_sidechain:
                            _close_assistant_step(cursor)
                    elif str(block.get("text") or "").strip():
                        has_user_prompt = True
            if not is_sidechain and has_user_prompt and not has_tool_result:
                _reset_turn_counters(cursor, user_text=_extract_user_prompt_text(content))


def _apply_codex_response_item(
    cursor: TranscriptIncrementalCursor,
    payload: Mapping[str, object],
    *,
    current_compactions: int,
    is_sidechain: bool,
) -> None:
    """Decode one Codex `response_item` payload."""
    ptype = str(payload.get("type") or "")
    if ptype == "message":
        prole = str(payload.get("role") or "")
        if prole == "user" and not is_sidechain:
            _reset_turn_counters(
                cursor,
                user_text=_extract_user_prompt_text(payload.get("content")),
            )
        elif prole in ("assistant", "agent") and not is_sidechain:
            cursor.in_turn_preamble = False
            _note_visible_assistant_prose(cursor, payload.get("content"))
    elif ptype in ("function_call", "custom_tool_call"):
        _record_tool_invocation(
            cursor,
            str(payload.get("name") or "").strip(),
            str(payload.get("call_id") or payload.get("id") or "").strip(),
            tool_input=payload.get("arguments") or payload.get("input"),
            current_compactions=current_compactions,
            is_sidechain=is_sidechain,
        )
    elif ptype == "web_search_call":
        ws_call_id = str(payload.get("call_id") or payload.get("id") or "").strip()
        _record_tool_invocation(
            cursor,
            "web_search",
            ws_call_id,
            tool_input=payload.get("action") or payload.get("query") or payload,
            current_compactions=current_compactions,
            is_sidechain=is_sidechain,
        )
        if ws_call_id and str(payload.get("status") or "").strip().lower() in (
            "completed",
            "failed",
        ):
            cursor.open_tools.pop(ws_call_id, None)
    elif ptype in ("function_call_output", "custom_tool_call_output"):
        _settle_tool_result(
            cursor,
            call_id=str(payload.get("call_id") or "").strip(),
            is_error=bool(payload.get("is_error")),
            detail=_extract_text_preview(payload.get("output")),
            check_exit_code=True,
            is_sidechain=is_sidechain,
        )


def _close_assistant_step(cursor: TranscriptIncrementalCursor) -> None:
    """Settle visible-prose vs silent tool-calling streak at an assistant step boundary."""
    if cursor.step_had_tool_call:
        cursor.silent_tool_step_streak = (
            0 if cursor.step_had_visible_prose else cursor.silent_tool_step_streak + 1
        )
    cursor.step_had_visible_prose = False
    cursor.step_had_tool_call = False


def _note_visible_assistant_prose(cursor: TranscriptIncrementalCursor, raw_content: object) -> None:
    """Record non-empty visible assistant prose while ignoring thinking and tool blocks."""
    if isinstance(raw_content, str):
        if raw_content.strip():
            cursor.step_had_visible_prose = True
            cursor.silent_tool_step_streak = 0
        return
    if isinstance(raw_content, list):
        for block in raw_content:
            has_text = (isinstance(block, str) and bool(block.strip())) or (
                isinstance(block, Mapping)
                and str(block.get("type") or "") not in _NON_PROSE_BLOCK_TYPES
                and isinstance(txt := block.get("text"), str)
                and bool(txt.strip())
            )
            if has_text:
                cursor.step_had_visible_prose = True
                cursor.silent_tool_step_streak = 0
                return


def _append_bounded_evidence(existing: tuple[str, ...], item: str) -> tuple[str, ...]:
    """Append `item` if non-empty and new, capping tracked items at `_MAX_TRACKED_EVIDENCE_ITEMS`."""
    cleaned = item.strip()
    if not cleaned or cleaned in existing or len(existing) >= _MAX_TRACKED_EVIDENCE_ITEMS:
        return existing
    return (*existing, cleaned)


def _extract_knowledge_article_path(
    prefix: str,
    seg1: str,
    seg2: str,
    tail: str,
) -> str | None:
    """Normalize a genuine `<category>/<slug>.md` or `<pkg>/<category>/<slug>.md` read path."""
    if prefix.lower() in _KNOWLEDGE_SKIP_PREFIXES or seg1 in (
        "prompts",
        "live",
        "distill",
        "survey",
    ):
        return None
    clean_tail = tail.split("/", 1)[0].strip(".") if tail else ""
    if seg2.endswith(".md"):
        return None if seg2.lower() in _KNOWLEDGE_SKIP_FILENAMES else f"{seg1}/{seg2}"
    if clean_tail.endswith(".md"):
        return (
            None
            if clean_tail.lower() in _KNOWLEDGE_SKIP_FILENAMES
            else f"{seg1}/{seg2}/{clean_tail}"
        )
    if tail and "/" in tail.strip("/"):
        return f"{seg1}/{seg2}/{clean_tail}"
    if clean_tail and "." in clean_tail:
        return f"{seg1}/{seg2}"
    return None


def _extract_shell_read_segments(command: str) -> list[str]:
    """Return shell segments excluding directory probes (`ls`/`find`/`tree`/`stat`/`du`) and FS mutations."""
    kept: list[str] = []
    for raw_segment in _SHELL_SEGMENT_SPLIT_RE.split(command):
        seg = raw_segment.strip()
        if not seg:
            continue
        tokens = seg.split()
        idx = 0
        while idx < len(tokens):
            tok = tokens[idx].lstrip("({")
            if _SHELL_ENV_ASSIGN_RE.match(tok):
                idx += 1
                continue
            verb = Path(tok).name.lower()
            if verb == "timeout":
                idx += 1
                while idx < len(tokens) and tokens[idx].startswith("-"):
                    idx += 1
                if idx < len(tokens):
                    idx += 1
                continue
            if verb in _SHELL_WRAPPER_VERBS:
                idx += 1
                continue
            if verb in _SHELL_NON_READ_VERBS:
                seg = ""
            break
        if seg:
            kept.append(seg)
    return kept


def _record_genuine_read_paths(
    cursor: TranscriptIncrementalCursor,
    raw_text: str,
    *,
    is_shell_command: bool = False,
) -> None:
    """Extract primary `cache/`, `knowledge/`, `shared/`, and mounted `skills/` reads from tool arguments."""
    if not raw_text:
        return
    norm = raw_text.replace("\\", "/")
    segments = _extract_shell_read_segments(norm) if is_shell_command else [norm]
    if not segments:
        return
    for seg in segments:
        if not (is_shell_command and _CACHE_DOWNLOAD_WRITE_RE.search(seg)):
            for match in _CACHE_PATH_RE.finditer(seg):
                kind, entry, subpath = (
                    match.group(1),
                    match.group(2).strip("."),
                    (match.group(3) or "").strip("/"),
                )
                if (
                    entry
                    and entry not in ("literature", "repos")
                    and not (is_shell_command and kind == "repos" and not subpath)
                ):
                    if kind == "literature" and subpath:
                        first_sub = subpath.split("/", 1)[0].strip(".,;:")
                        cache_label = (
                            f"{kind}/{entry}/{first_sub}" if first_sub else f"{kind}/{entry}"
                        )
                    elif kind == "repos" and "/" in subpath:
                        first_sub = subpath.split("/", 1)[0].strip(".,;:")
                        if (
                            first_sub
                            and "." not in first_sub
                            and first_sub.lower() not in _REPO_ROOT_SUBDIRS
                        ):
                            cache_label = f"{kind}/{entry}/{first_sub}"
                        else:
                            cache_label = f"{kind}/{entry}"
                    else:
                        cache_label = f"{kind}/{entry}"
                    cursor.cache_sources_read = _append_bounded_evidence(
                        cursor.cache_sources_read, cache_label
                    )
        if not (is_shell_command and _KNOWLEDGE_SHELL_SKIP_RE.search(seg)):
            for km in _KNOWLEDGE_PATH_RE.finditer(seg):
                article_ref = _extract_knowledge_article_path(
                    km.group(1) or "",
                    km.group(2),
                    km.group(3),
                    km.group(4) or "",
                )
                if article_ref:
                    cursor.knowledge_articles_read = _append_bounded_evidence(
                        cursor.knowledge_articles_read, article_ref
                    )
        for match in _SKILL_PATH_RE.finditer(seg):
            if (slug := match.group(1).strip(".")) and slug != "skills":
                cursor.mounted_skills_read = _append_bounded_evidence(
                    cursor.mounted_skills_read, slug
                )
        for match in _SHARED_PATH_RE.finditer(seg):
            rel = match.group(1).strip("/")
            if (
                rel
                and rel not in _IGNORED_SHARED_READ_RELS
                and not rel.startswith(("messages/", "workgroups/"))
            ):
                cursor.shared_artifacts_read = _append_bounded_evidence(
                    cursor.shared_artifacts_read, rel
                )


def _record_external_fetch_tokens(cursor: TranscriptIncrementalCursor, raw_text: str) -> None:
    """Extract arXiv IDs, GitHub `owner/repo` slugs, and cached repo stems from search/fetch args."""
    if not raw_text:
        return
    norm = raw_text.replace("\\", "/")
    for match in _ARXIV_ID_RE.finditer(norm):
        cursor.fetched_external_tokens = _append_bounded_evidence(
            cursor.fetched_external_tokens, match.group(1).lower()
        )
    for match in _GITHUB_REPO_URL_RE.finditer(norm):
        if repo_slug := match.group(1).removesuffix(".git").strip("/").lower():
            cursor.fetched_external_tokens = _append_bounded_evidence(
                cursor.fetched_external_tokens, repo_slug
            )
    for match in _CACHE_PATH_RE.finditer(norm):
        if entry := match.group(2).strip(".").lower():
            cursor.fetched_external_tokens = _append_bounded_evidence(
                cursor.fetched_external_tokens, entry
            )


def _extract_user_prompt_text(raw_content: object) -> str:
    """Extract head + tail text from a user message payload for workflow step classification."""
    if isinstance(raw_content, str):
        text = raw_content.strip()
    elif isinstance(raw_content, list):
        parts: list[str] = []
        for block in raw_content:
            if isinstance(block, str) and block.strip():
                parts.append(block.strip())
            elif isinstance(block, Mapping):
                btype = str(block.get("type") or "")
                if btype in ("tool_result", "mcp_tool_result", "toolResult"):
                    continue
                if isinstance(txt := block.get("text"), str) and txt.strip():
                    parts.append(txt.strip())
        text = "\n".join(parts)
    else:
        return ""
    if len(text) <= 5120:
        return text
    return f"{text[:3072]}\n{text[-2048:]}"


def _classify_user_prompt_step_signature(user_text: str) -> tuple[bool, str]:
    """Classify whether `user_text` is a workflow step dispatch (`(True, sig)`) vs peer notice/steer."""
    if not user_text:
        return False, ""
    if slot_m := _STEP_SLOT_REGISTER_RE.search(user_text):
        step_tok = slot_m.group(1).strip().lower()
        node_tok = slot_m.group(2).strip().lstrip("#")
        if step_tok == "study_primary" and (study_m := _STEP_STUDY_RE.search(user_text[:3072])):
            return True, f"study_primary:r{study_m.group(1)}"
        return True, (f"{step_tok}:#{node_tok}" if node_tok and node_tok != "none" else step_tok)
    head = user_text[:3072]
    if impl_m := _STEP_IMPLEMENT_RE.search(head):
        return True, f"implement_and_probe:#{impl_m.group(1)}"
    if concl_m := _STEP_CONCLUDE_RE.search(head):
        return True, f"conclude_exploration:#{concl_m.group(1)}"
    if _STEP_SELECT_RE.search(head):
        return True, "select_direction"
    if study_m := _STEP_STUDY_RE.search(head):
        return True, f"study_primary:r{study_m.group(1)}"
    if _STEP_PREPARE_BASE_RE.search(head):
        return True, "prepare_baseline"
    if _STEP_EXP_ENV_RE.search(head):
        return True, "study_environment"
    if meas_m := _STEP_EXP_MEASURE_ONE_RE.search(head):
        return True, f"experimenter_run:#{meas_m.group(1)}"
    if _STEP_EXP_CHECK_RE.search(head):
        items_sig = ",".join(
            f"#{m.group(1)}@{m.group(2)}s" for m in _STEP_EXP_ITEM_ELAPSED_RE.finditer(head)
        )
        return True, (f"check_experiments:{items_sig}" if items_sig else "check_experiments")
    if first_match := _STEP_EXP_TRIAGE_RE.search(head):
        assigned_ids = [
            f"#{m.group(1)}" for m in _STEP_EXP_ASSIGNED_ITEM_RE.finditer(user_text[:4096])
        ]
        if assigned_ids:
            return True, f"experimenter_run_batch:{','.join(assigned_ids)}"
        line_end = head.find("\n", first_match.start())
        line_txt = head[first_match.start() : (line_end if line_end >= 0 else None)].strip()[:96]
        return True, (f"experimenter_triage:{line_txt}" if line_txt else "experimenter_triage")
    if wd_m := _STEP_WATCHDOG_RE.search(user_text):
        return True, f"watchdog:{wd_m.group(0)}"
    if WorkflowConfig.WORKING_REGISTER_HEADING in user_text:
        first_line = next((ln.strip() for ln in user_text.splitlines() if ln.strip()), "")
        return True, f"register:{first_line[:96]}"
    return False, ""


def _reset_turn_counters(
    cursor: TranscriptIncrementalCursor,
    *,
    user_text: str = "",
) -> None:
    """Start a fresh turn window only on genuine new workflow steps (never on peer notices or same-node restarts)."""
    _close_assistant_step(cursor)
    if cursor.in_turn_preamble:
        return
    is_step_prompt, step_sig = _classify_user_prompt_step_signature(user_text)
    if cursor.has_seen_step_prompt:
        if not is_step_prompt:
            return
        if step_sig and step_sig == cursor.active_step_signature:
            return
        cursor.active_step_signature = step_sig
    elif is_step_prompt:
        cursor.has_seen_step_prompt = True
        cursor.active_step_signature = step_sig
    cursor.in_turn_preamble = True
    cursor.turn_tool_calls = cursor.turn_read_calls = cursor.turn_write_calls = 0
    cursor.turn_exec_calls = cursor.turn_file_slice_reads = cursor.turn_micro_slice_reads = 0


def _settle_tool_result(
    cursor: TranscriptIncrementalCursor,
    *,
    call_id: str = "",
    explicit_tool_name: str = "",
    is_error: bool = False,
    detail: str = "",
    check_exit_code: bool = False,
    is_sidechain: bool = False,
) -> None:
    """Close the open assistant tool step and update error-streak counters uniformly."""
    if not is_sidechain:
        _close_assistant_step(cursor)
    popped = cursor.open_tools.pop(call_id, "") if call_id else ""
    tool_name = (explicit_tool_name or popped or "tool").strip()
    if check_exit_code and not is_error and (exit_match := _EXIT_CODE_RE.search(detail)) is not None:
        is_error = int(exit_match.group(1)) != 0
    _record_tool_outcome(cursor, tool_name=tool_name, is_error=is_error, detail=detail)


def _unwrap_tool_arg_str(raw: object) -> str:
    """Decode a plain or JSON-quoted string tool argument (as persisted in `agy` transcripts)."""
    if raw is None:
        return ""
    if not isinstance(raw, str):
        return str(raw).strip()
    stripped = raw.strip()
    if len(stripped) >= 2 and stripped[0] == '"' and stripped[-1] == '"':
        with suppress(json.JSONDecodeError):
            if isinstance(decoded := json.loads(stripped), str):
                return decoded.strip()
    return stripped


def _coerce_tool_args(raw: object) -> dict[str, object]:
    """Decode JSON-string or mapping tool arguments into a normalized dict."""
    if isinstance(raw, Mapping):
        return {str(k): v for k, v in raw.items()}
    if isinstance(raw, str):
        stripped = _unwrap_tool_arg_str(raw)
        if stripped.startswith("{"):
            with suppress(json.JSONDecodeError):
                if isinstance(loaded := json.loads(stripped), dict):
                    return {str(k): v for k, v in loaded.items()}
    return {}


def _coerce_int_arg(args: Mapping[str, object], *keys: str) -> int | None:
    """Return the first integer-convertible argument among candidate keys."""
    for key in keys:
        val = args.get(key)
        if isinstance(val, bool):
            continue
        if isinstance(val, int):
            return val
        if isinstance(val, str) and (u := _unwrap_tool_arg_str(val)).lstrip("-").isdigit():
            return int(u)
    return None


def _tool_leaf_name(raw_name: str) -> str:
    """Strip MCP/server namespace prefixes down to the normalized leaf tool identifier."""
    return raw_name.split("__")[-1].rsplit(".", 1)[-1].rsplit(":", 1)[-1]


def _record_tool_invocation(
    cursor: TranscriptIncrementalCursor,
    tool_name: str,
    call_id: str,
    *,
    tool_input: object = None,
    current_compactions: int = 0,
    is_sidechain: bool = False,
) -> None:
    """Classify one tool call into MCP, external-research, read, slice, write, or exec."""
    normalized = tool_name.strip().lower()
    if not normalized:
        return
    if call_id:
        if call_id in cursor.seen_tool_call_ids:
            cursor.seen_tool_call_ids.move_to_end(call_id)
            return
        cursor.seen_tool_call_ids[call_id] = None
        if len(cursor.seen_tool_call_ids) > _MAX_SEEN_TOOL_CALL_IDS:
            cursor.seen_tool_call_ids.popitem(last=False)
    cursor.in_turn_preamble = False
    if not is_sidechain and normalized not in ("update_focus", "update_steps", "todowrite"):
        cursor.step_had_tool_call = True
    args = _coerce_tool_args(tool_input)
    is_mcp_wrapper = normalized in ("call_mcp_tool", "mcp_tool")
    inner_leaf = (
        _tool_leaf_name(_unwrap_tool_arg_str(args.get("ToolName") or args.get("tool_name")).lower())
        if is_mcp_wrapper
        else _tool_leaf_name(normalized)
    )
    if call_id:
        cursor.open_tools[call_id] = (
            f"{normalized}:{inner_leaf}" if (is_mcp_wrapper and inner_leaf) else normalized
        )
        if len(cursor.open_tools) > _MAX_OPEN_TOOLS:
            cursor.open_tools.pop(next(iter(cursor.open_tools)), None)

    cursor.tool_calls_total += 1
    cursor.turn_tool_calls += 1

    if is_mcp_wrapper or normalized.startswith(
        ("mcp__", "mcp_", "forersi:", "forersi/", "submit_")
    ):
        cursor.mcp_calls += 1
        if inner_leaf in _EXTERNAL_RESEARCH_TOOL_TOKENS:
            mcp_args = (
                _coerce_tool_args(
                    args.get("Arguments") if "Arguments" in args else args.get("arguments")
                )
                if is_mcp_wrapper
                else args
            )
            cursor.external_research_calls += 1
            _record_external_fetch_tokens(cursor, json.dumps(mcp_args, ensure_ascii=False))
        return

    if inner_leaf in _EXTERNAL_RESEARCH_TOOL_TOKENS:
        cursor.external_research_calls += 1
        _record_external_fetch_tokens(cursor, json.dumps(args, ensure_ascii=False))
    elif inner_leaf in _EXEC_TOOL_TOKENS:
        cursor.exec_calls += 1
        cursor.turn_exec_calls += 1
        cursor.writes_since_last_exec = 0
        cmd = " ".join(
            _unwrap_tool_arg_str(args.get(k))
            for k in ("command", "cmd", "CommandLine", "script")
            if args.get(k)
        )
        if not cmd:
            return
        if _EXTERNAL_FETCH_CMD_RE.search(cmd):
            cursor.external_fetch_commands += 1
            _record_external_fetch_tokens(cursor, cmd)
        _record_genuine_read_paths(cursor, cmd, is_shell_command=True)
        norm_cmd = cmd.replace("\\", "/")
        for sm in _SHARED_PATH_RE.finditer(norm_cmd):
            if (s_rel := sm.group(1).strip("/")).endswith((".py", ".sh", ".mjs", ".js", ".rs")):
                cursor.diagnostic_commands_run = _append_bounded_evidence(
                    cursor.diagnostic_commands_run, f"shared/{s_rel}"
                )
        for skm in _SKILL_PATH_RE.finditer(norm_cmd):
            sk_slug, sk_sub = skm.group(1).strip("."), (skm.group(2) or "").strip("/")
            if sk_slug and sk_sub.endswith((".py", ".sh", ".mjs", ".js")):
                cursor.diagnostic_commands_run = _append_bounded_evidence(
                    cursor.diagnostic_commands_run, f"skills/{sk_slug}/{sk_sub}"
                )
    elif inner_leaf in _WRITE_TOOL_TOKENS:
        cursor.write_calls += 1
        cursor.turn_write_calls += 1
        cursor.writes_since_last_exec += 1
    elif inner_leaf in READ_TOOL_TOKENS:
        cursor.turn_read_calls += 1
        if inner_leaf in _DIR_PROBE_TOOL_TOKENS:
            return
        target_path = _unwrap_tool_arg_str(
            args.get("Path")
            or args.get("path")
            or args.get("file_path")
            or args.get("AbsolutePath")
            or args.get("SearchPath")
            or args.get("DirectoryPath")
            or ""
        )
        if target_path:
            _record_genuine_read_paths(cursor, target_path, is_shell_command=False)
        lower_path = target_path.replace("\\", "/").lower()
        if lower_path and any(tok in lower_path for tok in _PRINCIPLE_REANCHOR_TOKENS):
            cursor.last_principle_read_compaction = max(0, int(current_compactions))
        if inner_leaf in _SLICE_READ_TOOL_TOKENS and args:
            start_line = _coerce_int_arg(args, "StartLine", "start_line", "offset", "StartOffset")
            end_line = _coerce_int_arg(args, "EndLine", "end_line")
            limit = _coerce_int_arg(args, "limit", "lines")
            span = (
                end_line - start_line + 1
                if (start_line is not None and end_line is not None and end_line >= start_line)
                else (limit if limit is not None and limit > 0 else None)
            )
            if span is not None:
                cursor.turn_file_slice_reads += 1
                if span <= 120:
                    cursor.turn_micro_slice_reads += 1


def _record_tool_outcome(
    cursor: TranscriptIncrementalCursor,
    *,
    tool_name: str,
    is_error: bool,
    detail: str,
) -> None:
    """Update consecutive and repeated-signature error streaks from one tool result."""
    if not is_error:
        cursor.consecutive_tool_error_streak = 0
        cursor.repeated_error_signature_streak = 0
        cursor.last_error_signature = ""
        return
    cursor.consecutive_tool_error_streak += 1
    signature = f"{tool_name.lower()}:{' '.join(detail.split())[:64]}"
    if signature == cursor.last_error_signature:
        cursor.repeated_error_signature_streak += 1
    else:
        cursor.last_error_signature = signature
        cursor.repeated_error_signature_streak = 1


def _extract_text_preview(raw: object) -> str:
    """Extract a short diagnostic prefix from string, list, or dict tool-result payloads."""
    if isinstance(raw, str):
        return raw[:240]
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, Mapping) and isinstance(txt := item.get("text"), str):
                return txt[:240]
            if isinstance(item, str):
                return item[:240]
    elif isinstance(raw, Mapping):
        for key in ("error", "stderr", "text", "output", "message"):
            if isinstance(val := raw.get(key), str) and val:
                return val[:240]
    return ""
