# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Bundled native terminal binary discovery and persistent asynchronous RPC helpers."""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
from collections import deque
from collections.abc import AsyncIterator, Mapping, Sequence
from functools import cache
from importlib.metadata import distribution
from itertools import count
from pathlib import Path
from typing import Literal, NotRequired, TypedDict, cast
from weakref import WeakKeyDictionary

from forersi.config import Config, read_ui_language, ui_language_path, user_state_dir
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS, read_stream_line

__all__ = [
    "ARGV_DORMANT_TEXT_CHAR_CAP",
    "DORMANT_JSON_WIRE_BYTE_CAP",
    "MAX_RPC_REQUEST_BYTES",
    "PANE_FOCUS_EVENTS",
    "PANE_FOCUS_SUBSCRIPTIONS",
    "PaneLocation",
    "call_terminal_rpc",
    "can_subscribe_terminal_events",
    "clamp_dormant_text_to_json_budget",
    "ensure_terminal_pane",
    "json_wire_byte_len",
    "list_terminal_panes",
    "remove_terminal_pane",
    "report_terminal_metadata",
    "run_terminal",
    "subscribe_terminal_events",
    "terminal_attached_clients",
    "terminal_command",
    "terminal_executable",
    "terminal_session_snapshot",
    "terminal_socket_path",
]

PANE_FOCUS_SUBSCRIPTIONS: tuple[dict[str, str], ...] = (
    {"type": "pane.focused"},
    {"type": "tab.focused"},
    {"type": "workspace.focused"},
    {"type": "pane.closed"},
)
PANE_FOCUS_EVENTS: frozenset[str] = frozenset(
    {"pane_focused", "tab_focused", "workspace_focused", "pane_closed"}
)

MAX_IDLE_RPC_CONNECTIONS = 8
RPC_STREAM_READ_LIMIT_BYTES = 16 * 1024 * 1024
MAX_RPC_REQUEST_BYTES = 64 * 1024 * 1024
DORMANT_JSON_WIRE_BYTE_CAP = 48 * 1024 * 1024
ARGV_DORMANT_TEXT_CHAR_CAP = 16_384
_OSC_777_FOLD_PREFIX = "\x1b]777;fold;"
_OSC_777_FOLD_RE = re.compile(r"\x1b\]777;fold;\d+;[A-Za-z0-9+/=]*\x07")
_TRAILING_PARTIAL_CSI_RE = re.compile(r"\x1b(?:\[[0-9;:?]*)?$")
_LEADING_PARTIAL_CSI_RE = re.compile(r"^\[[0-9;:?]*[A-Za-z]")
REQUEST_SEQUENCE = count(1)


class PaneLocation(TypedDict):
    """Pane, workspace, and terminal identifiers returned by `pane.ensure` JSON responses."""

    pane_id: str
    workspace_id: str
    terminal_id: str
    created: NotRequired[bool]


class TerminalRpcConnection:
    """One persistent newline-delimited JSON-RPC connection to a session's `herdr.sock`."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        """Bind `reader` and `writer` streams for newline-delimited JSON-RPC framing."""
        self.reader = reader
        self.writer = writer

    def is_usable(self) -> bool:
        """Return `True` while neither peer EOF nor local writer closure has occurred."""
        return not self.reader.at_eof() and not self.writer.is_closing()

    async def request(
        self,
        method: str,
        params: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        """Send one JSON-RPC request line and return its `result` dictionary."""
        req_id = f"r{next(REQUEST_SEQUENCE)}"
        payload = json.dumps(
            {"id": req_id, "method": method, "params": dict(params or {})},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        self.writer.write(payload.encode("utf-8") + b"\n")
        await self.writer.drain()
        raw_line = await read_stream_line(self.reader)
        if not raw_line:
            raise ConnectionResetError("Terminal control socket closed before replying.")
        parsed = json.loads(raw_line)
        if "error" in parsed:
            err = parsed["error"]
            message = err.get("message", "") if isinstance(err, dict) else str(err)
            raise subprocess.CalledProcessError(
                1,
                [Config.TERMINAL_EXECUTABLE_NAME, method],
                output=raw_line.decode("utf-8", errors="replace"),
                stderr=str(message),
            )
        result = parsed.get("result")
        return result if isinstance(result, dict) else {}

    def close(self) -> None:
        """Schedule immediate closure of the local Unix control socket without suspending."""
        if not self.writer.is_closing():
            self.writer.close()


RPC_POOLS: WeakKeyDictionary[asyncio.AbstractEventLoop, dict[str, deque[TerminalRpcConnection]]] = (
    WeakKeyDictionary()
)


async def call_terminal_rpc(
    session: str,
    method: str,
    params: Mapping[str, object] | None = None,
) -> dict[str, object] | None:
    """Invoke `method` over a pooled persistent Unix-domain socket, or return `None` if unavailable.

    Eliminates per-call `forersi-terminal` subprocess forks on POSIX hosts across high-frequency
    `pane.ensure`, `pane.report_metadata`, `agent.get`, `agent.start`, `agent.wait`, and
    `session.snapshot` operations while preserving CLI fallback on Windows or unstarted sockets.

    RPC flow:
        pop idle `TerminalRpcConnection` (or open `herdr.sock` + `ping(keepalive=True)`)
            --> send JSON line --> parse response (`CalledProcessError` on application error)
            --> return healthy connection to pool (up to `MAX_IDLE_RPC_CONNECTIONS`)
    """
    if os.name == "nt":
        return None
    socket_path = terminal_socket_path(session)
    if not socket_path_fits_unix_limit(socket_path) or not socket_path.exists():
        return None

    loop = asyncio.get_running_loop()
    loop_pools = RPC_POOLS.setdefault(loop, {})
    pool = loop_pools.setdefault(session, deque())
    for _ in range(2):
        conn: TerminalRpcConnection | None = None
        while pool:
            candidate = pool.popleft()
            if candidate.is_usable():
                conn = candidate
                break
            candidate.close()
        reused = conn is not None
        if conn is None:
            try:
                conn = await open_keepalive_rpc_connection(socket_path)
            except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError):
                return None
        try:
            result = await conn.request(method, params)
        except subprocess.CalledProcessError:
            if len(pool) < MAX_IDLE_RPC_CONNECTIONS and conn.is_usable():
                pool.append(conn)
            else:
                conn.close()
            raise
        except (OSError, ValueError, RuntimeError):
            conn.close()
            if reused:
                continue
            return None
        except BaseException:
            conn.close()
            raise
        if len(pool) < MAX_IDLE_RPC_CONNECTIONS and conn.is_usable():
            pool.append(conn)
        else:
            conn.close()
        return result
    return None


def can_subscribe_terminal_events(session: str) -> bool:
    """Return whether `session` supports real-time Unix-socket `events.subscribe` streaming."""
    if os.name == "nt":
        return False
    socket_path = terminal_socket_path(session)
    return socket_path_fits_unix_limit(socket_path) and socket_path.exists()


async def subscribe_terminal_events(
    session: str,
    subscriptions: Sequence[Mapping[str, object]],
) -> AsyncIterator[dict[str, object]]:
    """Stream real-time `SubscriptionEventEnvelope` dicts from `herdr.sock` `events.subscribe`."""
    if sys.platform == "win32" or not can_subscribe_terminal_events(session):
        return
    socket_path = terminal_socket_path(session)
    reader, writer = await asyncio.open_unix_connection(
        str(socket_path), limit=RPC_STREAM_READ_LIMIT_BYTES
    )
    conn = TerminalRpcConnection(reader, writer)
    try:
        await conn.request(
            "events.subscribe",
            {"subscriptions": [dict(entry) for entry in subscriptions]},
        )
        while True:
            raw_line = await read_stream_line(reader)
            if not raw_line:
                break
            parsed = json.loads(raw_line)
            if isinstance(parsed, dict) and "event" in parsed:
                yield parsed
    finally:
        conn.close()


async def list_terminal_panes(session: str) -> list[dict[str, object]] | None:
    """Return `pane.list` entries across POSIX socket RPC and Windows CLI fallback, or `None` if stopped."""
    result = await call_terminal_rpc(session, "pane.list", {})
    if result is None:
        try:
            proc = await run_terminal(["pane", "list"], session, capture_output=True)
            parsed = json.loads(proc.stdout)
            raw_result = parsed.get("result") if isinstance(parsed, dict) else None
            result = raw_result if isinstance(raw_result, dict) else None
        except (OSError, subprocess.CalledProcessError, ValueError):
            return None
    raw_panes = result.get("panes") if isinstance(result, dict) else None
    if not isinstance(raw_panes, list):
        return None
    return [entry for entry in raw_panes if isinstance(entry, dict)]


async def terminal_session_snapshot(session: str) -> dict[str, object] | None:
    """Return `session.snapshot` (`attached_clients`, `viewed_pane_ids`, ...) or `None` if stopped."""
    result = await call_terminal_rpc(session, "session.snapshot")
    if result is None:
        try:
            proc = await run_terminal(["api", "snapshot"], session, capture_output=True)
            parsed = json.loads(proc.stdout)
            raw_result = parsed.get("result") if isinstance(parsed, dict) else None
            result = raw_result if isinstance(raw_result, dict) else None
        except (OSError, subprocess.CalledProcessError, ValueError):
            return None
    snapshot = result.get("snapshot") if isinstance(result, dict) else None
    return snapshot if isinstance(snapshot, dict) else None


async def terminal_attached_clients(session: str) -> int | None:
    """Return the live attached client count for `session`, or `None` if its server is stopped."""
    snapshot = await terminal_session_snapshot(session)
    if snapshot is None:
        return None
    raw_count = snapshot.get("attached_clients")
    return int(raw_count) if isinstance(raw_count, int) else 0


async def run_terminal(
    arguments: list[str],
    session: str | None = None,
    *,
    capture_output: bool = False,
    env: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Execute a non-interactive ForeRSI terminal control command and verify exit status `0`.

    Called across `sessions`, `workflow_runtimes`, `agent_runtimes`, and `ui.tui` to manage
    sessions, workspaces, panes, and agents without opening a transient console window on Windows
    (interactive client attachment runs separately via `TuiRunner.run`). Kills and drains the child
    on cancellation and raises `subprocess.CalledProcessError` on non-zero exit codes.
    """
    if session is not None and arguments[:2] in (["session", "stop"], ["session", "delete"]):
        await close_terminal_rpc_session(session)
    elif len(arguments) == 4 and arguments[:3] in (
        ["session", "stop", "--"],
        ["session", "delete", "--"],
    ):
        await close_terminal_rpc_session(arguments[3])
    elif (
        session is None
        and len(arguments) >= 3
        and arguments[:2]
        in (
            ["session", "stop"],
            ["session", "delete"],
        )
    ):
        await close_terminal_rpc_session(arguments[-1])

    command = terminal_command(arguments, session)
    stdout_stream = asyncio.subprocess.PIPE if capture_output else asyncio.subprocess.DEVNULL
    stderr_stream = asyncio.subprocess.PIPE if capture_output else asyncio.subprocess.DEVNULL
    process = await asyncio.create_subprocess_exec(
        *command,
        env=env,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=stdout_stream,
        stderr=stderr_stream,
        creationflags=BACKGROUND_PROCESS_FLAGS,
    )
    try:
        stdout, stderr = await process.communicate()
    except (Exception, asyncio.CancelledError):
        # Control subcommands never own interactive TTY state; kill and drain pipes before propagating.
        if process.returncode is None:
            process.kill()
        await process.communicate()
        raise
    finally:
        if process.returncode is None:
            process.kill()

    result = subprocess.CompletedProcess(
        command,
        await process.wait(),
        stdout.decode("utf-8", errors="replace") if stdout is not None else None,
        stderr.decode("utf-8", errors="replace") if stderr is not None else None,
    )
    result.check_returncode()
    return result


async def ensure_terminal_pane(
    terminal_session_name: str,
    *,
    key: str,
    working_directory: Path,
    label: str,
    workspace_id: str | None = None,
    command: Sequence[str] = (),
    tokens: Mapping[str, str] | None = None,
    environment: Mapping[str, str | None] | None = None,
    dormant: bool = False,
    dormant_text: str | None = None,
) -> PaneLocation:
    """Create, reuse, activate, or suspend the terminal pane identified by `key`.

    Called by `AgentRuntime`, `saved_transcript.mount_saved_member_panes`, and
    `work_progress_runner.ensure_work_progress_pane`. Uses persistent Unix-socket JSON-RPC on POSIX
    when `herdr.sock` is live (including large `dormant_text` payloads without OS `ARG_MAX` limits)
    and falls back to CLI invocation otherwise.
    """
    rpc_params: dict[str, object] = {
        "key": key,
        "cwd": str(working_directory),
        "label": label,
    }
    if workspace_id is not None:
        rpc_params["workspace_id"] = workspace_id
    set_env = (
        {name: value for name, value in sorted(environment.items()) if value is not None}
        if environment
        else {}
    )
    unset_env = (
        sorted(name for name, value in environment.items() if value is None) if environment else []
    )
    if set_env:
        rpc_params["env"] = set_env
    if unset_env:
        rpc_params["unset_env"] = unset_env
    if command:
        rpc_params["argv"] = list(command)
    if dormant:
        rpc_params["dormant"] = True
    if dormant_text is not None:
        dormant_text = clamp_dormant_text_to_json_budget(
            dormant_text,
            DORMANT_JSON_WIRE_BYTE_CAP,
            preserve_header=True,
        )
        rpc_params["dormant_text"] = dormant_text

    rpc_result = await call_terminal_rpc(terminal_session_name, "pane.ensure", rpc_params)
    if rpc_result is not None:
        pane = cast(PaneLocation, rpc_result["pane"])
    else:
        arguments = [
            "pane",
            "ensure",
            "--key",
            key,
            "--cwd",
            str(working_directory),
            "--label",
            label,
        ]
        if workspace_id is not None:
            arguments.extend(["--workspace", workspace_id])
        if dormant:
            arguments.append("--dormant")
        if dormant_text is not None:
            # Clamp CLI argv fallback below Windows CreateProcess 32 KiB cap on whole-line boundaries.
            clipped = clip_dormant_text_for_argv(dormant_text, ARGV_DORMANT_TEXT_CHAR_CAP)
            arguments.extend(["--dormant-text", clipped])
        for name, value in set_env.items():
            arguments.extend(["--env", f"{name}={value}"])
        for name in unset_env:
            arguments.extend(["--unset-env", name])
        if command:
            arguments.extend(["--", *command])
        result = await run_terminal(arguments, terminal_session_name, capture_output=True)
        pane = json.loads(result.stdout)["result"]["pane"]
    if tokens:
        await report_terminal_metadata(terminal_session_name, "pane", pane["pane_id"], tokens)
    return pane


async def report_terminal_metadata(
    session: str,
    resource: Literal["pane", "workspace"],
    resource_id: str,
    tokens: Mapping[str, str],
) -> None:
    """Attach `forersi`-scoped `key=value` metadata tokens to a terminal `pane` or `workspace`."""
    id_field = "pane_id" if resource == "pane" else "workspace_id"
    rpc_result = await call_terminal_rpc(
        session,
        f"{resource}.report_metadata",
        {
            id_field: resource_id,
            "source": "forersi",
            "tokens": dict(tokens),
        },
    )
    if rpc_result is not None:
        return
    arguments = [resource, "report-metadata", resource_id, "--source", "forersi"]
    for key, value in tokens.items():
        arguments.extend(["--token", f"{key}={value}"])
    await run_terminal(arguments, session, capture_output=True)


async def remove_terminal_pane(
    session: str,
    *,
    key: str,
    terminal_id: str,
) -> None:
    """Remove managed pane `key` (`terminal_id`) from `session` via Unix RPC or CLI fallback.

    Called by `AgentRuntime`, `workflow_runtimes.sidebar_panes`, `InnerSessionPaneRegistry`, and
    `RemoteSessionMirror` when evicting failed, over-quota placeholder, or unmounted panes.
    """
    if not key or not terminal_id:
        return
    rpc_removed = await call_terminal_rpc(
        session,
        "pane.remove",
        {"key": key, "terminal_id": terminal_id},
    )
    if rpc_removed is not None:
        return
    await run_terminal(
        ["pane", "remove", "--key", key, "--terminal-id", terminal_id],
        session,
        capture_output=True,
    )


def terminal_command(arguments: list[str], session: str | None = None) -> list[str]:
    """Build the full argv list invoking `terminal_executable()` (optionally scoped to `session`).

    Called by `run_terminal()` and `TuiRunner.run()`.
    """
    command = [str(terminal_executable())]
    if session is not None:
        command.extend(["--session", session])
    command.extend(arguments)
    return command


@cache
def terminal_executable() -> Path:
    """Locate the bundled `libexec/forersi/<terminal>` binary inside the installed distribution.

    Also used by `AgentRuntime.tool_stdio_server()` and `PiAgentRuntime.build_launch_command()` to
    locate companion scripts (`tool_stdio.py`, `herdr-agent-state.ts`) installed in `libexec/forersi/`.
    """
    package = distribution("forersi")
    for record in package.files or ():
        if record.parts[-3:] == ("libexec", "forersi", Config.TERMINAL_EXECUTABLE_NAME):
            installed = Path(str(package.locate_file(record)))
            return installed.parent.resolve() / installed.name
    raise FileNotFoundError(
        "The ForeRSI installation does not include its terminal executable. Reinstall ForeRSI."
    )


def terminal_socket_path(session: str) -> Path:
    """Return the local JSON control socket path (`herdr.sock`) for `session`."""
    return user_state_dir() / "sessions" / session / "herdr.sock"


async def close_terminal_rpc_session(session: str) -> None:
    """Close and evict any pooled persistent RPC sockets cached for `session`."""
    loop = asyncio.get_running_loop()
    loop_pools = RPC_POOLS.get(loop)
    pool = loop_pools.pop(session, None) if loop_pools is not None else None
    if pool:
        for conn in pool:
            conn.close()


def socket_path_fits_unix_limit(socket_path: Path) -> bool:
    """Return True when `socket_path`'s UTF-8 byte length fits POSIX `sun_path` limits."""
    return len(os.fsencode(socket_path)) < 100


def json_wire_byte_len(text: str) -> int:
    """Return exact UTF-8 byte length of `text` inside a JSON string literal (`ensure_ascii=False`)."""
    if not text:
        return 0
    return len(json.dumps(text, ensure_ascii=False).encode("utf-8", errors="replace")) - 2


def _clip_single_line_to_json_bytes(
    line: str,
    budget: int,
    *,
    keep_tail: bool,
) -> str:
    """Clip one oversized line to `<= budget` JSON wire bytes without leaving torn ANSI CSI sequences."""
    if budget <= 0 or not line:
        return ""
    cleaned = _OSC_777_FOLD_RE.sub("", line) if _OSC_777_FOLD_PREFIX in line else line
    if json_wire_byte_len(cleaned) <= budget:
        return cleaned
    has_ansi = "\x1b" in cleaned
    marker_cost = 21 if has_ansi else 3
    if budget <= marker_cost + 4:
        lo, hi = 0, min(len(cleaned), budget)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            piece = cleaned[len(cleaned) - mid :] if keep_tail else cleaned[:mid]
            if json_wire_byte_len(piece) <= budget:
                lo = mid
            else:
                hi = mid - 1
        return (cleaned[len(cleaned) - lo :] if keep_tail else cleaned[:lo]) if lo > 0 else ""

    inner_budget = budget - marker_cost
    lo, hi = 0, len(cleaned)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        piece = cleaned[len(cleaned) - mid :] if keep_tail else cleaned[:mid]
        if json_wire_byte_len(piece) <= inner_budget:
            lo = mid
        else:
            hi = mid - 1
    piece = cleaned[len(cleaned) - lo :] if keep_tail else cleaned[:lo]
    if has_ansi:
        if keep_tail:
            piece = _LEADING_PARTIAL_CSI_RE.sub("", piece)
            return f"\x1b[0m…{piece}\x1b[0m"
        piece = _TRAILING_PARTIAL_CSI_RE.sub("", piece)
        return f"{piece}…\x1b[0m"
    return f"…{piece}" if keep_tail else f"{piece}…"


def clamp_dormant_text_to_json_budget(
    dormant_text: str,
    max_json_bytes: int = DORMANT_JSON_WIRE_BYTE_CAP,
    *,
    is_zh: bool | None = None,
    preserve_header: bool = False,
) -> str:
    """Bound `dormant_text` to `<= max_json_bytes` of JSON-escaped UTF-8 wire bytes.

    Accounts for 6x `\\u001b` / `\\u0007` JSON control-character expansion so `pane.ensure` requests
    stay safely below `forersi-terminal`'s 64 MiB socket frame cap without ever disconnecting and
    falling back to the 16 KB CLI argv path:
      1. Fast path: `len(dormant_text) * 6 <= max_json_bytes` returns immediately in O(1).
      2. Tier 1 (zero visible loss): strip oldest hidden `OSC-777` Base64 fold blocks first.
      3. Tier 2 (visible ANSI text alone exceeds `max_json_bytes`): retain the Turn-1 opening
         block plus the newest ~92% tail within `max_json_bytes`, resetting ANSI SGR cleanly.
    """
    if max_json_bytes <= 0 or not dormant_text:
        return ""
    if len(dormant_text) * 6 <= max_json_bytes:
        return dormant_text
    total_wire = json_wire_byte_len(dormant_text)
    if total_wire <= max_json_bytes:
        return dormant_text

    lines = dormant_text.split("\n")
    header_count = (
        (2 if len(lines) >= 2 and not lines[1] else (1 if lines else 0)) if preserve_header else 0
    )

    # Stage 1: Reclaim hidden OSC-777 fold payloads from oldest turns forward before touching text.
    excess = total_wire - max_json_bytes
    reclaimed = 0
    for idx in range(header_count, len(lines)):
        if reclaimed >= excess:
            break
        line = lines[idx]
        if _OSC_777_FOLD_PREFIX in line:
            stripped = _OSC_777_FOLD_RE.sub("", line)
            if stripped != line:
                reclaimed += json_wire_byte_len(line) - json_wire_byte_len(stripped)
                lines[idx] = stripped
    if reclaimed >= excess:
        return "\n".join(lines)

    # Stage 2: Visible ANSI text itself exceeds `max_json_bytes`; preserve header, Turn-1 head, and recent tail.
    header_lines = lines[:header_count]
    body_lines = lines[header_count:]
    header_wire = (
        sum(json_wire_byte_len(ln) for ln in header_lines) + 2 * len(header_lines)
        if header_lines
        else 0
    )
    if header_wire >= max_json_bytes or not body_lines:
        lead = header_lines[0] if header_lines else dormant_text
        return _clip_single_line_to_json_bytes(lead, max_json_bytes, keep_tail=False)

    body_budget = max_json_bytes - header_wire
    trailing_newline = len(body_lines) > 1 and body_lines[-1] == ""
    if trailing_newline and body_budget > 4:
        body_lines = body_lines[:-1]
        body_budget -= 2
    else:
        trailing_newline = False

    notice_reserve = 512
    if body_budget <= notice_reserve * 2:
        clipped_tail = _clip_single_line_to_json_bytes(
            body_lines[-1],
            body_budget,
            keep_tail=True,
        )
        out_lines = [*header_lines, clipped_tail]
        if trailing_newline:
            out_lines.append("")
        return "\n".join(out_lines)

    head_cap = min(body_budget // 12, 4 * 1024 * 1024)
    head_end = 0
    head_used = 0
    while head_end < len(body_lines):
        sep = 2 if head_end > 0 else 0
        cost = json_wire_byte_len(body_lines[head_end]) + sep
        if head_used + cost > head_cap:
            break
        head_used += cost
        head_end += 1

    tail_cap = body_budget - head_used - (2 if head_end > 0 else 0) - notice_reserve
    tail_start = len(body_lines)
    tail_used = 0
    clipped_single_tail: str | None = None
    while tail_start > head_end:
        candidate = body_lines[tail_start - 1]
        sep = 2 if tail_start < len(body_lines) else 0
        cost = json_wire_byte_len(candidate) + sep
        if tail_used + cost > tail_cap:
            if tail_start == len(body_lines) and tail_cap > 0:
                clipped_single_tail = _clip_single_line_to_json_bytes(
                    candidate,
                    tail_cap,
                    keep_tail=True,
                )
                tail_start -= 1
            break
        tail_used += cost
        tail_start -= 1

    selected_tail = (
        [clipped_single_tail] if clipped_single_tail is not None else body_lines[tail_start:]
    )
    omitted_lines = max(1, tail_start - head_end)
    resolved_zh = read_ui_language(ui_language_path()) == "zh" if is_zh is None else is_zh
    notice = (
        f"\x1b[0;2m… (已省略中间 {omitted_lines:,} 行超长输出以适配终端帧上限)\x1b[0m"
        if resolved_zh
        else f"\x1b[0;2m… ({omitted_lines:,} middle lines omitted to fit terminal frame cap)\x1b[0m"
    )
    assembled = [*header_lines, *body_lines[:head_end], notice, *selected_tail]
    if trailing_newline:
        assembled.append("")
    return "\n".join(assembled)


def clip_dormant_text_for_argv(
    dormant_text: str,
    max_chars: int = ARGV_DORMANT_TEXT_CHAR_CAP,
) -> str:
    """Clip `dormant_text` to `max_chars` preserving line-0 header, Turn-1 head, and latest tail."""
    if len(dormant_text) <= max_chars:
        return dormant_text
    lines = dormant_text.splitlines()
    if not lines:
        return ""
    header_count = 2 if len(lines) >= 2 and not lines[1] else 1
    header_lines = lines[:header_count]
    body_lines = lines[header_count:]
    header_block = "\n".join(header_lines)
    remaining_budget = max_chars - len(header_block) - 2
    if remaining_budget <= 0 or not body_lines:
        return header_lines[0][:max_chars]

    notice = "\x1b[0;2m…\x1b[0m"
    head_cap = remaining_budget // 5 if remaining_budget >= 240 else 0
    selected_head: list[str] = []
    head_chars = 0
    head_end = 0
    while head_end < len(body_lines) and head_cap > 0:
        addition = len(body_lines[head_end]) + 1
        if head_chars + addition > head_cap:
            break
        selected_head.append(body_lines[head_end])
        head_chars += addition
        head_end += 1

    tail_budget = remaining_budget - head_chars - (len(notice) + 1 if selected_head else 0)
    selected_tail: list[str] = []
    used_chars = 0
    for idx in range(len(body_lines) - 1, head_end - 1, -1):
        line = body_lines[idx]
        addition = len(line) + 1
        if used_chars + addition > tail_budget:
            if not selected_tail and tail_budget > 0 and not line.startswith("\x1b]777;fold;"):
                selected_tail.append(line[-tail_budget:])
            break
        selected_tail.append(line)
        used_chars += addition
    selected_tail.reverse()

    if selected_head and (len(selected_head) + len(selected_tail)) < len(body_lines):
        return "\n".join([*header_lines, *selected_head, notice, *selected_tail]) + "\n"
    return "\n".join([*header_lines, *selected_head, *selected_tail]) + "\n"


async def open_keepalive_rpc_connection(socket_path: Path) -> TerminalRpcConnection:
    """Open `socket_path` and negotiate persistent multi-request keepalive framing via `ping`."""
    if sys.platform == "win32":
        raise OSError("Unix domain socket RPC is not available on Windows.")
    reader, writer = await asyncio.open_unix_connection(
        str(socket_path), limit=RPC_STREAM_READ_LIMIT_BYTES
    )
    conn = TerminalRpcConnection(reader, writer)
    try:
        pong = await conn.request("ping", {"keepalive": True})
        if pong.get("type") != "pong":
            raise ValueError(f"Unexpected terminal ping response: {pong!r}")
    except BaseException:
        conn.close()
        raise
    return conn
