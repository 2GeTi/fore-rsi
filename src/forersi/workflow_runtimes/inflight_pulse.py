# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Zero-LLM incremental in-flight transcript pulse and `mtime`-gated workspace diff telemetry.

Reuses `usage_store.stat_sig` and incremental JSONL `seek()` offsets so supervising workflows
(`sidecar-watchdog`, `rsi-default`) observe live mid-turn tool velocity, error streaks, intra-turn
compactions, token/USD spend, and `git diff --numstat` changes without waiting for turn settlement
and without hardcoding runtime kill rules.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from forersi.agent_runtimes.saved_transcript import list_saved_member_transcript_files
from forersi.agent_runtimes.usage import collect_session_usage
from forersi.agent_runtimes.usage_store import MemberUsage, stat_sig
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS
from forersi.workflow_runtimes.exploration_pool import (
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
    ExplorationItem,
    ExplorationPool,
)

__all__ = [
    "InFlightPulseMonitor",
    "InFlightWakeCriteria",
    "MemberInFlightPulse",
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
        "websearch",
        "webfetch",
        "search_web",
    }
)
WRITE_TOOL_TOKENS = frozenset(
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
EXEC_TOOL_TOKENS = frozenset(
    {
        "bash",
        "shell",
        "run_command",
        "exec_command",
        "terminal",
        "execute",
    }
)
EXIT_CODE_RE = re.compile(r"(?:exit[ _-]?code|returncode)\s*[:=]\s*(-?\d+)", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class MemberInFlightPulse:
    """Objective physical telemetry snapshot for one active or queued workflow member."""

    member: str
    role: str | None = None
    state: str = "unknown"
    step: str | None = None
    item_ids: tuple[str, ...] = ()
    transcript_path: str | None = None
    transcript_bytes: int = 0
    active_tokens: int = 0
    active_cost_usd: float = 0.0
    latest_prompt_tokens: int = 0
    compaction_events: int = 0
    call_count: int = 0
    tool_calls_total: int = 0
    read_calls: int = 0
    write_calls: int = 0
    exec_calls: int = 0
    mcp_calls: int = 0
    tool_error_count: int = 0
    consecutive_tool_error_streak: int = 0
    repeated_error_signature_streak: int = 0
    writes_since_last_exec: int = 0
    workspace_path: str | None = None
    workspace_files_changed: int = 0
    workspace_added_lines: int = 0
    workspace_deleted_lines: int = 0
    workspace_untracked_files: int = 0

    def to_dict(self) -> dict[str, object]:
        """Serialize this pulse snapshot for `target_context` JSON artifacts."""
        data = asdict(self)
        data["item_ids"] = list(self.item_ids)
        data["active_cost_usd"] = round(self.active_cost_usd, 6)
        return data


@dataclass(frozen=True, slots=True)
class InFlightWakeCriteria:
    """Configurable progression watermarks emitting event-driven supervisor wakeups (never hard kills)."""

    min_error_streak: int = 3
    min_unprobed_writes: int = 6
    min_unprobed_added_lines: int = 240


@dataclass(slots=True)
class TranscriptIncrementalCursor:
    """Per-file incremental `seek()` cursor and accumulated tool/error counters."""

    inode: int = 0
    mtime_ns: int = 0
    offset: int = 0
    file_size: int = 0
    tool_calls_total: int = 0
    read_calls: int = 0
    write_calls: int = 0
    exec_calls: int = 0
    mcp_calls: int = 0
    tool_error_count: int = 0
    consecutive_tool_error_streak: int = 0
    repeated_error_signature_streak: int = 0
    last_error_signature: str = ""
    writes_since_last_exec: int = 0
    open_tools: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class MemberWakeWatermark:
    """Per-member wakeup progression watermarks preventing repeated wakeups on unchanged state."""

    transcript_path: str = ""
    compaction_events: int = 0
    degraded_compaction_alerted: bool = False
    error_streak_watermark: int = 0
    unprobed_writes_watermark: int = 0
    unprobed_lines_watermark: int = 0


class InFlightPulseMonitor:
    """Incremental zero-LLM pulse sampler over live harness JSONL streams and Git worktrees."""

    MAX_CACHED_CURSORS = 2048
    MAX_CACHED_DIFFS = 512

    def __init__(self, criteria: InFlightWakeCriteria | None = None) -> None:
        """Initialize empty byte-offset transcript cursors, workspace diff cache, and watermarks."""
        self.criteria = criteria or InFlightWakeCriteria()
        self.lock = threading.Lock()
        self.transcript_cursors: OrderedDict[Path, TranscriptIncrementalCursor] = OrderedDict()
        self.workspace_diff_cache: OrderedDict[
            Path,
            tuple[tuple[object, ...], tuple[int, int, int, int]],
        ] = OrderedDict()
        self.wake_watermarks: dict[tuple[str, str], MemberWakeWatermark] = {}

    def sample_session(
        self,
        session_dir: Path,
        *,
        live_agents: Sequence[Mapping[str, object]] | None = None,
        items: Sequence[ExplorationItem] | None = None,
    ) -> tuple[MemberInFlightPulse, ...]:
        """Incrementally sample `MemberInFlightPulse` snapshots for running/queued session members."""
        resolved_session = session_dir.expanduser().resolve()
        if not resolved_session.is_dir():
            return ()

        agent_rows = (
            list(live_agents)
            if live_agents is not None
            else read_agent_state_rows(resolved_session)
        )
        active_rows = [
            row for row in agent_rows if str(row.get("state") or "") in ("running", "queued")
        ]
        if not active_rows:
            return ()

        resolved_items = (
            list(items) if items is not None else read_pool_items_safe(resolved_session)
        )
        items_by_id = {item.exploration_id: item for item in resolved_items if item.exploration_id}
        usage_summary = collect_session_usage(resolved_session, items=resolved_items)
        members_by_name: dict[str, MemberUsage] = {
            f"{m.workgroup}/{m.agent}": m for m in usage_summary.members
        }

        pulses: list[MemberInFlightPulse] = []
        for row in active_rows:
            member_name = str(row.get("member") or "").strip()
            if not member_name:
                continue
            raw_ids = row.get("item_ids")
            item_ids = (
                tuple(str(cid) for cid in raw_ids if str(cid).strip())
                if isinstance(raw_ids, (list, tuple))
                else ()
            )
            tx_path = resolve_live_transcript_path(
                resolved_session, member_name, row.get("transcript_path")
            )
            cursor = self.advance_transcript_cursor(tx_path) if tx_path is not None else None

            member_usage = members_by_name.get(member_name)
            prompt_trace = member_usage.active_prompt_trace if member_usage is not None else None

            ws_path = resolve_bound_workspace_path(item_ids, items_by_id)
            files_changed, added_lines, deleted_lines, untracked_files = (
                self.sample_workspace_diff(
                    ws_path,
                    write_calls=cursor.write_calls if cursor is not None else 0,
                    exec_calls=cursor.exec_calls if cursor is not None else 0,
                )
                if ws_path is not None
                else (0, 0, 0, 0)
            )

            pulses.append(
                MemberInFlightPulse(
                    member=member_name,
                    role=str(row["role"]) if row.get("role") else None,
                    state=str(row.get("state") or "running"),
                    step=str(row["step"]) if row.get("step") else None,
                    item_ids=item_ids,
                    transcript_path=str(tx_path) if tx_path is not None else None,
                    transcript_bytes=cursor.file_size if cursor is not None else 0,
                    active_tokens=(
                        member_usage.usage.total_tokens if member_usage is not None else 0
                    ),
                    active_cost_usd=(
                        member_usage.usage.cost_usd if member_usage is not None else 0.0
                    ),
                    latest_prompt_tokens=(
                        prompt_trace.latest_prompt_tokens if prompt_trace is not None else 0
                    ),
                    compaction_events=(
                        prompt_trace.compaction_events if prompt_trace is not None else 0
                    ),
                    call_count=prompt_trace.call_count if prompt_trace is not None else 0,
                    tool_calls_total=cursor.tool_calls_total if cursor is not None else 0,
                    read_calls=cursor.read_calls if cursor is not None else 0,
                    write_calls=cursor.write_calls if cursor is not None else 0,
                    exec_calls=cursor.exec_calls if cursor is not None else 0,
                    mcp_calls=cursor.mcp_calls if cursor is not None else 0,
                    tool_error_count=cursor.tool_error_count if cursor is not None else 0,
                    consecutive_tool_error_streak=(
                        cursor.consecutive_tool_error_streak if cursor is not None else 0
                    ),
                    repeated_error_signature_streak=(
                        cursor.repeated_error_signature_streak if cursor is not None else 0
                    ),
                    writes_since_last_exec=(
                        cursor.writes_since_last_exec if cursor is not None else 0
                    ),
                    workspace_path=str(ws_path) if ws_path is not None else None,
                    workspace_files_changed=files_changed,
                    workspace_added_lines=added_lines,
                    workspace_deleted_lines=deleted_lines,
                    workspace_untracked_files=untracked_files,
                )
            )
        return tuple(pulses)

    def seed_baseline(
        self,
        session_key: str,
        pulses: Sequence[MemberInFlightPulse],
    ) -> None:
        """Record initial per-member watermarks at the start of a `wait_for_wakeup` window."""
        with self.lock:
            for pulse in pulses:
                self.wake_watermarks[(session_key, pulse.member)] = MemberWakeWatermark(
                    transcript_path=pulse.transcript_path or "",
                    compaction_events=pulse.compaction_events,
                    error_streak_watermark=max(
                        pulse.consecutive_tool_error_streak,
                        pulse.repeated_error_signature_streak,
                    ),
                    unprobed_writes_watermark=pulse.writes_since_last_exec,
                    unprobed_lines_watermark=(
                        pulse.workspace_added_lines if pulse.writes_since_last_exec > 0 else 0
                    ),
                )

    def evaluate_wakeup_signals(
        self,
        session_key: str,
        pulses: Sequence[MemberInFlightPulse],
    ) -> list[str]:
        """Return watermark-debounced mid-turn supervisor wakeup reasons for `pulses`."""
        signals: list[str] = []
        criteria = self.criteria
        with self.lock:
            for pulse in pulses:
                key = (session_key, pulse.member)
                wm = self.wake_watermarks.get(key)
                tx = pulse.transcript_path or ""
                if wm is None or wm.transcript_path != tx:
                    wm = MemberWakeWatermark(transcript_path=tx)
                    self.wake_watermarks[key] = wm

                if pulse.compaction_events > wm.compaction_events:
                    wm.compaction_events = pulse.compaction_events
                    signals.append(
                        f"inflight_compaction_detected({pulse.member},compactions={pulse.compaction_events})"
                    )
                if (
                    not wm.degraded_compaction_alerted
                    and pulse.compaction_events >= 2
                    and (
                        pulse.active_tokens >= 80_000
                        or pulse.call_count >= 120
                        or pulse.writes_since_last_exec >= 3
                        or pulse.tool_error_count >= 2
                    )
                ):
                    wm.degraded_compaction_alerted = True
                    signals.append(
                        f"inflight_multi_compaction_degradation({pulse.member},"
                        f"compactions={pulse.compaction_events},calls={pulse.call_count},"
                        f"tokens={pulse.active_tokens})"
                    )

                streak = max(
                    pulse.consecutive_tool_error_streak,
                    pulse.repeated_error_signature_streak,
                )
                if streak == 0:
                    wm.error_streak_watermark = 0
                else:
                    next_err_target = max(
                        criteria.min_error_streak,
                        wm.error_streak_watermark * 2,
                    )
                    if streak >= next_err_target:
                        wm.error_streak_watermark = streak
                        signals.append(
                            f"inflight_tool_error_streak({pulse.member},streak={streak})"
                        )

                if pulse.writes_since_last_exec == 0:
                    wm.unprobed_writes_watermark = 0
                    wm.unprobed_lines_watermark = 0
                else:
                    writes_target = max(
                        criteria.min_unprobed_writes,
                        wm.unprobed_writes_watermark * 2,
                    )
                    lines_target = max(
                        criteria.min_unprobed_added_lines,
                        wm.unprobed_lines_watermark * 2,
                    )
                    if (
                        pulse.writes_since_last_exec >= writes_target
                        and pulse.workspace_added_lines >= lines_target
                    ):
                        wm.unprobed_writes_watermark = pulse.writes_since_last_exec
                        wm.unprobed_lines_watermark = pulse.workspace_added_lines
                        signals.append(
                            f"inflight_unprobed_edits({pulse.member},"
                            f"writes={pulse.writes_since_last_exec},"
                            f"added_lines={pulse.workspace_added_lines})"
                        )
        return signals

    def advance_transcript_cursor(self, transcript_path: Path) -> TranscriptIncrementalCursor:
        """Seek to the last committed newline offset of `transcript_path` and parse new rows only."""
        try:
            resolved = transcript_path.resolve()
        except OSError:
            resolved = transcript_path

        try:
            with resolved.open("rb") as stream:
                file_stat = os.fstat(stream.fileno())
                with self.lock:
                    cached = self.transcript_cursors.get(resolved)
                    if (
                        cached is not None
                        and cached.inode == file_stat.st_ino
                        and cached.mtime_ns == file_stat.st_mtime_ns
                        and cached.file_size == file_stat.st_size
                    ):
                        self.transcript_cursors.move_to_end(resolved)
                        return cached
                    if (
                        cached is None
                        or (file_stat.st_ino != 0 and cached.inode != file_stat.st_ino)
                        or file_stat.st_size < cached.offset
                    ):
                        cursor = TranscriptIncrementalCursor(inode=file_stat.st_ino)
                    else:
                        cursor = replace(cached, open_tools=dict(cached.open_tools))

                if cursor.offset > 0:
                    stream.seek(cursor.offset)
                chunk = stream.read()
                end_stat = os.fstat(stream.fileno())
        except OSError:
            return TranscriptIncrementalCursor()

        if chunk:
            last_nl = chunk.rfind(b"\n")
            if last_nl >= 0:
                complete = chunk[: last_nl + 1]
                cursor.offset += len(complete)
                for raw_line in complete.decode("utf-8", errors="replace").splitlines():
                    stripped = raw_line.strip()
                    if not stripped or not stripped.startswith("{"):
                        continue
                    try:
                        parsed = json.loads(stripped)
                    except ValueError:
                        continue
                    if isinstance(parsed, dict):
                        apply_pulse_jsonl_record(cursor, parsed)

        cursor.inode = end_stat.st_ino
        cursor.mtime_ns = end_stat.st_mtime_ns
        cursor.file_size = end_stat.st_size
        with self.lock:
            existing = self.transcript_cursors.get(resolved)
            if (
                existing is None
                or (cursor.inode != 0 and existing.inode != cursor.inode)
                or cursor.offset >= existing.offset
            ):
                self.transcript_cursors[resolved] = cursor
                self.transcript_cursors.move_to_end(resolved)
                while len(self.transcript_cursors) > self.MAX_CACHED_CURSORS:
                    self.transcript_cursors.popitem(last=False)
                return cursor
            self.transcript_cursors.move_to_end(resolved)
            return existing

    def sample_workspace_diff(
        self,
        workspace_path: Path,
        *,
        write_calls: int,
        exec_calls: int,
    ) -> tuple[int, int, int, int]:
        """Return `(files_changed, added_lines, deleted_lines, untracked_files)` gated on `mtime`."""
        resolved = workspace_path.expanduser().resolve()
        if not resolved.is_dir() or not (resolved / ".git").exists():
            return (0, 0, 0, 0)

        git_entry = resolved / ".git"
        git_index = git_entry / "index" if git_entry.is_dir() else git_entry
        stamp = (
            stat_sig(resolved),
            stat_sig(git_index),
            write_calls,
            exec_calls,
        )
        with self.lock:
            cached = self.workspace_diff_cache.get(resolved)
            if cached is not None and cached[0] == stamp:
                self.workspace_diff_cache.move_to_end(resolved)
                return cached[1]

        files_changed = 0
        added_lines = 0
        deleted_lines = 0
        untracked_files = 0
        with suppress(OSError, subprocess.TimeoutExpired):
            numstat = subprocess.run(
                ["git", "-C", str(resolved), "diff", "--numstat", "HEAD"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
            if numstat.returncode == 0:
                for line in numstat.stdout.splitlines():
                    parts = line.split("\t")
                    if len(parts) >= 3:
                        files_changed += 1
                        if parts[0].isdigit():
                            added_lines += int(parts[0])
                        if parts[1].isdigit():
                            deleted_lines += int(parts[1])
            untracked = subprocess.run(
                ["git", "-C", str(resolved), "ls-files", "--others", "--exclude-standard", "-z"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=2.0,
                check=False,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
            if untracked.returncode == 0 and untracked.stdout:
                entries = [item for item in untracked.stdout.split(b"\0") if item]
                untracked_files = len(entries)
                files_changed += untracked_files
                for rel_raw in entries[:32]:
                    candidate = resolved / rel_raw.decode("utf-8", errors="surrogateescape")
                    with suppress(OSError):
                        if candidate.is_file() and candidate.stat().st_size <= 512_000:
                            added_lines += candidate.read_bytes().count(b"\n")

        result = (files_changed, added_lines, deleted_lines, untracked_files)
        with self.lock:
            self.workspace_diff_cache[resolved] = (stamp, result)
            self.workspace_diff_cache.move_to_end(resolved)
            while len(self.workspace_diff_cache) > self.MAX_CACHED_DIFFS:
                self.workspace_diff_cache.popitem(last=False)
        return result


def apply_pulse_jsonl_record(
    cursor: TranscriptIncrementalCursor,
    record: Mapping[str, object],
) -> None:
    """Update `cursor` tool-call and error counters from one Pi, Claude, Codex, or AGY JSONL row."""
    row_type = str(record.get("type") or "")

    # 1. Claude Code & Pi `message` records (`tool_use` / `toolCall` and `tool_result` / `toolResult`).
    msg = record.get("message")
    if isinstance(msg, Mapping):
        role = str(msg.get("role") or row_type)
        content = msg.get("content")
        if role == "assistant" and isinstance(content, list):
            for block in content:
                if not isinstance(block, Mapping):
                    continue
                btype = str(block.get("type") or "")
                if btype in ("tool_use", "server_tool_use", "toolCall"):
                    tool_name = str(block.get("name") or "").strip()
                    call_id = str(block.get("id") or "").strip()
                    record_tool_invocation(cursor, tool_name, call_id)
        elif role == "toolResult":
            call_id = str(msg.get("toolCallId") or "").strip()
            tool_name = str(msg.get("toolName") or cursor.open_tools.pop(call_id, "")).strip()
            is_err = bool(msg.get("isError"))
            record_tool_outcome(
                cursor,
                tool_name=tool_name,
                is_error=is_err,
                detail=extract_text_preview(content),
            )
        elif role == "user" and isinstance(content, list):
            for block in content:
                if not isinstance(block, Mapping):
                    continue
                if str(block.get("type") or "") in ("tool_result", "mcp_tool_result"):
                    call_id = str(block.get("tool_use_id") or "").strip()
                    tool_name = cursor.open_tools.pop(call_id, "tool")
                    is_err = bool(block.get("is_error"))
                    record_tool_outcome(
                        cursor,
                        tool_name=tool_name,
                        is_error=is_err,
                        detail=extract_text_preview(block.get("content")),
                    )
        return

    # 2. Codex rollout `response_item` records (`function_call` / `function_call_output`).
    if row_type == "response_item" and isinstance(payload := record.get("payload"), Mapping):
        ptype = str(payload.get("type") or "")
        if ptype in ("function_call", "custom_tool_call"):
            tool_name = str(payload.get("name") or "").strip()
            call_id = str(payload.get("call_id") or payload.get("id") or "").strip()
            record_tool_invocation(cursor, tool_name, call_id)
        elif ptype in ("function_call_output", "custom_tool_call_output"):
            call_id = str(payload.get("call_id") or "").strip()
            tool_name = cursor.open_tools.pop(call_id, "tool")
            output_text = extract_text_preview(payload.get("output"))
            exit_match = EXIT_CODE_RE.search(output_text)
            is_err = bool(payload.get("is_error")) or (
                exit_match is not None and int(exit_match.group(1)) != 0
            )
            record_tool_outcome(
                cursor,
                tool_name=tool_name,
                is_error=is_err,
                detail=output_text,
            )
        return

    # 3. Antigravity `transcript.jsonl` (`PLANNER_RESPONSE.tool_calls` + `GENERIC` tool outputs).
    if row_type == "PLANNER_RESPONSE":
        raw_calls = record.get("tool_calls")
        if isinstance(raw_calls, list):
            for idx, call in enumerate(raw_calls):
                if isinstance(call, Mapping):
                    t_name = str(call.get("name") or call.get("tool_name") or "").strip()
                    c_id = str(call.get("id") or f"agy-{cursor.tool_calls_total}-{idx}")
                    record_tool_invocation(cursor, t_name, c_id)
        return
    if row_type == "GENERIC" and isinstance(gen_text := record.get("content"), str):
        if cursor.open_tools:
            first_id = next(iter(cursor.open_tools))
            t_name = cursor.open_tools.pop(first_id, "tool")
            exit_match = EXIT_CODE_RE.search(gen_text)
            is_err = (
                (
                    "Command exited with code " in gen_text
                    and "Command exited with code 0" not in gen_text
                )
                or (exit_match is not None and int(exit_match.group(1)) != 0)
                or gen_text.lstrip().startswith("Encountered error in tool execution:")
            )
            record_tool_outcome(
                cursor,
                tool_name=t_name,
                is_error=is_err,
                detail=gen_text,
            )
        return

    tool_call = record.get("tool_call") or record.get("toolCall")
    if isinstance(tool_call, Mapping):
        tool_name = str(tool_call.get("name") or tool_call.get("tool_name") or "").strip()
        call_id = str(tool_call.get("id") or "").strip()
        record_tool_invocation(cursor, tool_name, call_id)
    tool_resp = record.get("tool_response") or record.get("toolResponse")
    if isinstance(tool_resp, Mapping):
        call_id = str(tool_resp.get("id") or "").strip()
        tool_name = str(tool_resp.get("name") or cursor.open_tools.pop(call_id, "tool")).strip()
        is_err = bool(tool_resp.get("error") or tool_resp.get("is_error"))
        record_tool_outcome(
            cursor,
            tool_name=tool_name,
            is_error=is_err,
            detail=extract_text_preview(tool_resp.get("error") or tool_resp.get("output")),
        )


def record_tool_invocation(
    cursor: TranscriptIncrementalCursor,
    tool_name: str,
    call_id: str,
) -> None:
    """Classify one tool call into MCP, read, write, or exec counters."""
    normalized = tool_name.strip().lower()
    if not normalized:
        return
    if call_id:
        cursor.open_tools[call_id] = normalized
        if len(cursor.open_tools) > 256:
            oldest = next(iter(cursor.open_tools))
            cursor.open_tools.pop(oldest, None)
    cursor.tool_calls_total += 1
    if normalized.startswith(("mcp__", "mcp_", "forersi:", "forersi/", "submit_")):
        cursor.mcp_calls += 1
        return
    leaf = normalized.rsplit(".", 1)[-1].rsplit(":", 1)[-1]
    if leaf in EXEC_TOOL_TOKENS:
        cursor.exec_calls += 1
        cursor.writes_since_last_exec = 0
    elif leaf in WRITE_TOOL_TOKENS:
        cursor.write_calls += 1
        cursor.writes_since_last_exec += 1
    elif leaf in READ_TOOL_TOKENS:
        cursor.read_calls += 1


def record_tool_outcome(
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
    cursor.tool_error_count += 1
    cursor.consecutive_tool_error_streak += 1
    head = " ".join(detail.split())[:64]
    signature = f"{tool_name.lower()}:{head}"
    if signature == cursor.last_error_signature:
        cursor.repeated_error_signature_streak += 1
    else:
        cursor.last_error_signature = signature
        cursor.repeated_error_signature_streak = 1


def extract_text_preview(raw: object) -> str:
    """Extract a short diagnostic prefix from string, list, or dict tool-result payloads."""
    if isinstance(raw, str):
        return raw[:240]
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, Mapping) and isinstance(txt := item.get("text"), str):
                return txt[:240]
            if isinstance(item, str):
                return item[:240]
    if isinstance(raw, Mapping):
        for key in ("error", "stderr", "text", "output", "message"):
            if isinstance(val := raw.get(key), str) and val:
                return val[:240]
    return ""


def read_agent_state_rows(session_dir: Path) -> list[dict[str, object]]:
    """Read `runtime/agent_states.json` member entries without mutating disk."""
    states_file = session_dir / "runtime" / "agent_states.json"
    if not states_file.is_file():
        return []
    rows: list[dict[str, object]] = []
    with suppress(OSError, UnicodeError, json.JSONDecodeError):
        payload = json.loads(states_file.read_text(encoding="utf-8"))
        members = payload.get("members") if isinstance(payload, dict) else None
        if isinstance(members, list):
            for entry in members:
                if not isinstance(entry, dict):
                    continue
                wg = str(entry.get("workgroup") or "").strip()
                ag = str(entry.get("agent") or "").strip()
                if wg and ag:
                    rows.append(
                        {
                            "member": f"{wg}/{ag}",
                            "role": entry.get("role"),
                            "state": entry.get("state"),
                            "step": entry.get("step"),
                            "item_ids": entry.get("item_ids") or [],
                            "transcript_path": entry.get("transcript_path"),
                        }
                    )
    return rows


def read_pool_items_safe(session_dir: Path) -> list[ExplorationItem]:
    """Read `ExplorationPool` items read-only when `lineage.sqlite3` exists."""
    db_path = session_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME
    if not db_path.is_file():
        return []
    with suppress(Exception):
        return ExplorationPool(session_dir, read_only=True).list()
    return []


def resolve_live_transcript_path(
    session_dir: Path,
    member_name: str,
    reported_path: object,
) -> Path | None:
    """Resolve the active on-disk JSONL transcript file for `member_name`."""
    if isinstance(reported_path, str) and reported_path.strip():
        candidate = Path(reported_path.strip())
        if candidate.is_file():
            return candidate
    if "/" in member_name:
        workgroup_name, agent_name = member_name.split("/", 1)
        files = list_saved_member_transcript_files(session_dir, workgroup_name, agent_name)
        if files:
            return files[-1]
    return None


def resolve_bound_workspace_path(
    item_ids: Sequence[str],
    items_by_id: Mapping[str, ExplorationItem],
) -> Path | None:
    """Resolve the first existing Git workspace directory bound to `item_ids`."""
    for item_id in item_ids:
        item = items_by_id.get(item_id)
        if item is not None and item.code_workspace_path:
            candidate = Path(item.code_workspace_path)
            if candidate.is_dir():
                return candidate
    return None
