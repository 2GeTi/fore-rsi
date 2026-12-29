# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Post-submission quiescence detection and 4-harness transcript tail settling."""

from __future__ import annotations

import asyncio
import json
import subprocess
import time
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import Protocol

from loguru import logger

_POST_REPLY_QUIESCENT_SECONDS = 4.0
_NO_REPLY_WEDGED_SECONDS = 30.0
_TRANSCRIPT_FALLBACK_DELAY_SECONDS = 4.0
_LINGERING_SETTLE_POLL_SECONDS = 0.5
_LINGERING_SETTLE_RETRY_SECONDS = 3.0

__all__ = [
    "TurnSettlingHost",
    "needs_transcript_activity_fallback",
    "read_transcript_stream_activity",
    "settle_lingering_completed_turn",
    "tail_has_closing_assistant_reply",
]


class TurnSettlingHost(Protocol):
    """Minimal read/control interface required to settle a lingering post-submission turn."""

    closed: bool
    session_display_name: str
    step_completed: bool
    step_completed_at: float | None
    last_stream_activity_at: float
    last_assistant_activity_at: float
    step_completed_event: asyncio.Event

    def conversation_files(self) -> tuple[Path, ...]:
        """Return resolved on-disk transcript files owned by this member."""
        ...

    async def refresh_foreground_work_state(self) -> None:
        """Refresh cached foreground tool, subagent, or compaction flags."""
        ...

    def has_active_foreground_work(self) -> bool:
        """Return whether a foreground tool, subagent, reasoning, or compaction is active."""
        ...

    async def interrupt_completed_turn(self) -> None:
        """Settle a quiescent post-submission native turn in place."""
        ...


async def settle_lingering_completed_turn(host: TurnSettlingHost) -> None:
    """Interrupt an orphaned native turn in place once post-submission output goes quiescent.

    Called by `AgentRuntime.settle_lingering_completed_turn` (spawned as a companion task by
    `BaseAgent.wait_for_settle`). Normal turns finish naturally on their own (`wait_for_settle`
    wins first and cancels this task). Once the required MCP deliverable succeeded and all
    foreground tool calls, active subagents, reasoning, and compaction finished, settles a truly
    lingering turn after post-reply quiescence (`4.0s`) or silent no-reply fallback (`30.0s`),
    checking transcript fallback off the event loop and re-validating live runtime state after
    every suspension point.

    Settling flow:
        await `step_completed_event`
          --> poll every 0.5s: `refresh_foreground_work_state()` --> active work? continue
          --> [if post-submission silence >= 4s] `to_thread(read_transcript_stream_activity)`
              --> re-validate `step_completed` & foreground work
          --> [post_reply_quiescent (>=4s) or no_reply_wedged (>=30s)]
              --> `interrupt_completed_turn()` --> retry after 3.0s until turn settles or closes
    """
    started_wall = time.time()
    started_mono = time.monotonic()
    await host.step_completed_event.wait()
    while not host.closed:
        await asyncio.sleep(_LINGERING_SETTLE_POLL_SECONDS)
        completed_at = host.step_completed_at
        if not host.step_completed or completed_at is None:
            await host.step_completed_event.wait()
            continue
        await host.refresh_foreground_work_state()
        if (
            host.closed
            or not host.step_completed
            or host.step_completed_at != completed_at
            or host.has_active_foreground_work()
        ):
            continue
        latest_any = host.last_stream_activity_at
        latest_output = host.last_assistant_activity_at
        if needs_transcript_activity_fallback(
            step_completed=host.step_completed,
            step_completed_at=completed_at,
            latest_any=latest_any,
            latest_output=latest_output,
        ):
            disk_any, disk_output = await asyncio.to_thread(
                read_transcript_stream_activity,
                host.conversation_files(),
                started_wall=started_wall,
                started_mono=started_mono,
                latest_any=latest_any,
                latest_output=latest_output,
            )
            if (
                host.closed
                or not host.step_completed
                or host.step_completed_at != completed_at
                or host.has_active_foreground_work()
            ):
                continue
            latest_any = max(disk_any, host.last_stream_activity_at)
            latest_output = max(disk_output, host.last_assistant_activity_at)
        now = time.monotonic()
        post_reply_quiescent = (
            latest_output > completed_at + 0.25
            and (now - latest_any) >= _POST_REPLY_QUIESCENT_SECONDS
        )
        no_reply_wedged = (now - max(completed_at, latest_any)) >= _NO_REPLY_WEDGED_SECONDS
        if post_reply_quiescent or no_reply_wedged:
            logger.info(
                "{} settling lingering native turn in place after completed step",
                host.session_display_name,
            )
            with suppress(OSError, subprocess.CalledProcessError, RuntimeError, ValueError):
                await host.interrupt_completed_turn()
            if host.closed or not host.step_completed or host.step_completed_at != completed_at:
                continue
            await asyncio.sleep(_LINGERING_SETTLE_RETRY_SECONDS)


def needs_transcript_activity_fallback(
    *,
    step_completed: bool,
    step_completed_at: float | None,
    latest_any: float,
    latest_output: float,
) -> bool:
    """Return whether post-submission silence merits inspecting on-disk transcripts off-loop."""
    return latest_any <= 0.0 or (
        step_completed
        and step_completed_at is not None
        and latest_output <= step_completed_at + 0.25
        and (time.monotonic() - max(step_completed_at, latest_any))
        >= _TRANSCRIPT_FALLBACK_DELAY_SECONDS
    )


def read_transcript_stream_activity(
    conversation_files: Sequence[Path],
    *,
    started_wall: float,
    started_mono: float,
    latest_any: float,
    latest_output: float,
) -> tuple[float, float]:
    """Inspect on-disk transcripts off the event loop for recent writes or a closing assistant reply."""
    with suppress(OSError, RuntimeError, ValueError):
        for path in conversation_files:
            mtime = path.stat().st_mtime
            if mtime >= started_wall - 1.0:
                mapped = started_mono + max(0.0, mtime - started_wall)
                latest_any = max(latest_any, mapped)
                if tail_has_closing_assistant_reply(path):
                    latest_output = max(latest_output, mapped)
    return latest_any, latest_output


def tail_has_closing_assistant_reply(path: Path, *, max_bytes: int = 32768) -> bool:
    """Return `True` when the latest JSONL entry in `path` is a tool-free closing assistant reply."""
    with path.open("rb") as handle:
        size = handle.seek(0, 2)
        offset = max(0, size - max_bytes)
        handle.seek(offset)
        chunk = handle.read().decode("utf-8", errors="ignore")
    lines = chunk.splitlines()
    if offset > 0 and lines:
        lines = lines[1:]
    for raw in reversed(lines):
        raw = raw.strip()
        if not raw:
            continue
        try:
            entry = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(entry, dict):
            continue
        msg = entry.get("message") if isinstance(entry.get("message"), dict) else entry
        entry_type = entry.get("type")
        if entry_type in ("USER_INPUT", "GENERIC", "SYSTEM_MESSAGE"):
            return False
        if entry_type == "PLANNER_RESPONSE":
            if str(entry.get("status") or "").upper() != "DONE":
                return False
            tool_calls = entry.get("tool_calls")
            if isinstance(tool_calls, list) and tool_calls:
                return False
            content = entry.get("content")
            return isinstance(content, str) and bool(content.strip())
        role = msg.get("role") or entry_type
        if role in ("user", "toolResult"):
            return False
        if role not in ("assistant", "agent"):
            continue
        content = msg.get("content")
        if isinstance(content, str):
            return bool(content.strip())
        if isinstance(content, list):
            if any(
                isinstance(block, dict)
                and block.get("type") in ("tool_use", "toolCall", "server_tool_use")
                for block in content
            ):
                return False
            return any(
                (isinstance(block, str) and block.strip())
                or (isinstance(block, dict) and str(block.get("text") or "").strip())
                for block in content
            )
        return False
    return False
