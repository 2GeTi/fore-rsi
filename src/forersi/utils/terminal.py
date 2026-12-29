# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Bundled native terminal binary discovery and persistent asynchronous RPC helpers."""

from __future__ import annotations

import asyncio
import hashlib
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
    "DORMANT_JSON_WIRE_BYTE_CAP",
    "MAX_RPC_REQUEST_BYTES",
    "PANE_FOCUS_EVENTS",
    "PANE_FOCUS_SUBSCRIPTIONS",
    "PaneLocation",
    "call_terminal_rpc",
    "call_terminal_rpc_or_stdin",
    "can_subscribe_terminal_events",
    "clamp_dormant_text_to_json_budget",
    "ensure_terminal_pane",
    "focus_terminal_agent",
    "get_terminal_agent",
    "get_terminal_pane",
    "is_forersi_socket_path",
    "json_wire_byte_len",
    "list_terminal_panes",
    "read_terminal_agent",
    "remove_terminal_pane",
    "report_terminal_metadata",
    "run_terminal",
    "send_terminal_agent_keys",
    "start_terminal_agent",
    "submit_terminal_agent_prompt",
    "subscribe_terminal_events",
    "terminal_attached_clients",
    "terminal_command",
    "terminal_executable",
    "terminal_session_snapshot",
    "terminal_socket_path",
    "wait_terminal_agent",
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

_MAX_IDLE_RPC_CONNECTIONS = 8
_MAX_UNIX_SOCKET_PATH_BYTES = 96
_SHORT_CLIENT_SOCKET_FILENAME_LEN = 28  # "<16hex>-client.sock"
_RPC_STREAM_READ_LIMIT_BYTES = 16 * 1024 * 1024
MAX_RPC_REQUEST_BYTES = 64 * 1024 * 1024
DORMANT_JSON_WIRE_BYTE_CAP = 48 * 1024 * 1024
_OSC_777_FOLD_PREFIX = "\x1b]777;fold;"
_OSC_777_FOLD_RE = re.compile(r"\x1b\]777;fold;\d+;[A-Za-z0-9+/=]*\x07")
_TRAILING_PARTIAL_CSI_RE = re.compile(r"\x1b(?:\[[0-9;:?]*)?$")
_LEADING_PARTIAL_CSI_RE = re.compile(r"^\[[0-9;:?]*[A-Za-z]")
_REQUEST_SEQUENCE = count(1)


class PaneLocation(TypedDict):
    """Pane, workspace, and terminal identifiers returned by `pane.ensure` JSON responses."""

    pane_id: str
    workspace_id: str
    terminal_id: str
    created: NotRequired[bool]


def _format_rpc_error(err: object) -> str:
    """Format a JSON-RPC `error` payload preserving both error code and human message."""
    if isinstance(err, dict):
        code = str(err.get("code") or "").strip()
        msg = str(err.get("message") or "").strip()
        return f"{code}: {msg}" if (code and msg and code not in msg) else (msg or code)
    return str(err)


class _TerminalRpcConnection:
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
        req_id = f"r{next(_REQUEST_SEQUENCE)}"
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
            raise subprocess.CalledProcessError(
                1,
                [Config.TERMINAL_EXECUTABLE_NAME, method],
                output=raw_line.decode("utf-8", errors="replace"),
                stderr=_format_rpc_error(parsed["error"]),
            )
        result = parsed.get("result")
        return result if isinstance(result, dict) else {}

    def close(self) -> None:
        """Schedule immediate closure of the local Unix control socket without suspending."""
        if not self.writer.is_closing():
            self.writer.close()


_RPC_POOLS: WeakKeyDictionary[
    asyncio.AbstractEventLoop, dict[str, deque[_TerminalRpcConnection]]
] = WeakKeyDictionary()


async def call_terminal_rpc(
    session: str,
    method: str,
    params: Mapping[str, object] | None = None,
) -> dict[str, object] | None:
    """Invoke `method` over a pooled persistent Unix-domain socket, or return `None` if unavailable.

    Eliminates per-call `forersi-terminal` subprocess forks on POSIX hosts across high-frequency
    `pane.ensure`, `pane.report_metadata`, `agent.get`, `agent.start`, `agent.prompt`,
    `agent.send_keys`, `agent.read`, `agent.wait`, and `session.snapshot` operations while
    preserving CLI or `stdin` RPC fallback on Windows or unstarted sockets.

    RPC flow:
        pop idle `_TerminalRpcConnection` (or open `herdr.sock` + `ping(keepalive=True)`)
            --> send JSON line --> parse response (`CalledProcessError` on application error)
            --> return healthy connection to pool (up to `_MAX_IDLE_RPC_CONNECTIONS`)
    """
    if os.name == "nt":
        return None
    socket_path = terminal_socket_path(session)
    if not _socket_path_fits_unix_limit(socket_path) or not socket_path.exists():
        return None

    loop = asyncio.get_running_loop()
    loop_pools = _RPC_POOLS.setdefault(loop, {})
    pool = loop_pools.setdefault(session, deque())
    for _ in range(2):
        conn: _TerminalRpcConnection | None = None
        while pool:
            candidate = pool.popleft()
            if candidate.is_usable():
                conn = candidate
                break
            candidate.close()
        reused = conn is not None
        if conn is None:
            try:
                conn = await _open_keepalive_rpc_connection(socket_path)
            except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError):
                return None
        try:
            result = await conn.request(method, params)
        except subprocess.CalledProcessError:
            if len(pool) < _MAX_IDLE_RPC_CONNECTIONS and conn.is_usable():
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
        if len(pool) < _MAX_IDLE_RPC_CONNECTIONS and conn.is_usable():
            pool.append(conn)
        else:
            conn.close()
        return result
    return None


async def call_terminal_rpc_or_stdin(
    session: str,
    method: str,
    params: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Invoke `method` over `herdr.sock`, falling back to `herdr api call` over `stdin` (zero `argv` bloat)."""
    rpc_result = await call_terminal_rpc(session, method, params)
    if rpc_result is not None:
        return rpc_result
    req_id = f"stdin-r{next(_REQUEST_SEQUENCE)}"
    payload = json.dumps(
        {"id": req_id, "method": method, "params": dict(params or {})},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    try:
        proc = await run_terminal(
            ["api", "call"],
            session,
            capture_output=True,
            stdin_text=payload + "\n",
        )
    except subprocess.CalledProcessError as error:
        combined = f"{error.stdout or ''}\n{error.stderr or ''}"
        if error.returncode == 2 and "herdr api call" not in combined:
            raise RuntimeError(
                "The installed ForeRSI terminal executable is outdated and lacks `api call` "
                f"stdin JSON-RPC support. Reinstall ForeRSI (`{_reinstall_forersi_command()}`)."
            ) from error
        raise
    parsed = json.loads(proc.stdout or "{}")
    if isinstance(parsed, dict) and "error" in parsed:
        raise subprocess.CalledProcessError(
            1,
            [Config.TERMINAL_EXECUTABLE_NAME, method],
            output=proc.stdout,
            stderr=_format_rpc_error(parsed["error"]),
        )
    result = parsed.get("result") if isinstance(parsed, dict) else None
    return result if isinstance(result, dict) else {}


async def submit_terminal_agent_prompt(
    session: str,
    *,
    target: str,
    text: str,
    require_idle: bool = False,
) -> dict[str, object]:
    """Deliver `text` to interactive terminal agent `target` without OS `argv` length limits.

    Called by interactive pane runtimes (`AntigravityAgentRuntime.submit_idle_prompt` and
    `dispatch_prompts`). Prefers the pooled persistent Unix-domain socket (`call_terminal_rpc`,
    64 MiB frame cap, zero subprocess forks) and falls back to `forersi-terminal api call` over
    `stdin` on Windows Named Pipes or custom/long socket paths so `text` never enters `execve` or
    `CreateProcess` `argv`.
    """
    params: dict[str, object] = {"target": target, "text": text}
    if require_idle:
        params["require_idle"] = True
    payload_bytes = len(
        json.dumps(
            {"id": "r0", "method": "agent.prompt", "params": params},
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    if payload_bytes >= MAX_RPC_REQUEST_BYTES:
        raise ValueError(
            f"Terminal agent.prompt payload ({payload_bytes:,} bytes) exceeds "
            f"{MAX_RPC_REQUEST_BYTES:,}-byte frame limit."
        )
    return await call_terminal_rpc_or_stdin(session, "agent.prompt", params)


async def send_terminal_agent_keys(
    session: str,
    *,
    target: str,
    keys: Sequence[str],
) -> None:
    """Send key sequence `keys` to interactive terminal agent `target` via RPC or CLI fallback."""
    key_list = [str(key) for key in keys]
    if not key_list:
        return
    rpc_result = await call_terminal_rpc(
        session,
        "agent.send_keys",
        {"target": target, "keys": key_list},
    )
    if rpc_result is not None:
        return
    await run_terminal(
        ["agent", "send-keys", target, *key_list],
        session,
        capture_output=True,
    )


async def read_terminal_agent(
    session: str,
    *,
    target: str,
    source: Literal["recent", "recent_unwrapped", "visible"] = "recent",
    lines: int | None = None,
    ansi: bool = False,
) -> str:
    """Read terminal output from `target` via pooled socket RPC or CLI fallback."""
    params: dict[str, object] = {
        "target": target,
        "source": source,
        "format": "ansi" if ansi else "text",
        "strip_ansi": not ansi,
    }
    if lines is not None:
        params["lines"] = int(lines)
    rpc_result = await call_terminal_rpc(session, "agent.read", params)
    if rpc_result is not None:
        read_obj = rpc_result.get("read")
        if isinstance(read_obj, Mapping):
            raw_text = read_obj.get("text")
            if isinstance(raw_text, str):
                return raw_text
        return ""
    arguments = ["agent", "read", target, "--source", source]
    if lines is not None:
        arguments.extend(["--lines", str(int(lines))])
    if ansi:
        arguments.append("--ansi")
    proc = await run_terminal(arguments, session, capture_output=True)
    return proc.stdout or ""


async def focus_terminal_agent(session: str, *, target: str) -> None:
    """Focus interactive terminal agent `target` via pooled socket RPC or CLI fallback."""
    rpc_focused = await call_terminal_rpc(
        session,
        "agent.focus",
        {"target": target},
    )
    if rpc_focused is None:
        await run_terminal(
            ["agent", "focus", target],
            session,
            capture_output=True,
        )


async def start_terminal_agent(
    session: str,
    *,
    name: str,
    kind: str,
    pane_id: str,
    command: Sequence[str],
) -> None:
    """Start managed CLI `command` inside `pane_id` via pooled socket RPC or CLI fallback."""
    rpc_started = await call_terminal_rpc(
        session,
        "agent.start",
        {
            "name": name,
            "kind": kind,
            "pane_id": pane_id,
            "managed_executable": command[0],
            "args": list(command[1:]),
        },
    )
    if rpc_started is None:
        await run_terminal(
            [
                "agent",
                "start",
                name,
                "--kind",
                kind,
                "--pane",
                pane_id,
                "--managed-executable",
                command[0],
                "--no-wait",
                "--",
                *command[1:],
            ],
            session,
            capture_output=True,
        )


async def get_terminal_agent(session: str, *, target: str) -> dict[str, object] | None:
    """Return the `agent.get` descriptor for `target`, or `None` when stopped or absent."""
    try:
        rpc_res = await call_terminal_rpc(
            session,
            "agent.get",
            {"target": target},
        )
    except subprocess.CalledProcessError:
        return None
    if rpc_res is not None:
        agent = rpc_res.get("agent")
    else:
        try:
            result = await run_terminal(
                ["agent", "get", target],
                session,
                capture_output=True,
            )
        except subprocess.CalledProcessError:
            return None
        parsed = json.loads(result.stdout) if result.stdout else {}
        raw_result = parsed.get("result") if isinstance(parsed, Mapping) else None
        agent = raw_result.get("agent") if isinstance(raw_result, Mapping) else None
    return dict(agent) if isinstance(agent, Mapping) else None


async def get_terminal_pane(session: str, *, pane_id: str) -> dict[str, object] | None:
    """Return the `pane.get` descriptor for `pane_id` over Unix RPC, or `None` if unavailable."""
    payload = await call_terminal_rpc(
        session,
        "pane.get",
        {"pane_id": pane_id},
    )
    pane = payload.get("pane") if isinstance(payload, Mapping) else None
    return dict(pane) if isinstance(pane, Mapping) else None


async def wait_terminal_agent(
    session: str,
    *,
    target: str,
    until_ready: bool = False,
    until_stopped: bool = False,
    timeout_ms: int | None = None,
) -> dict[str, object]:
    """Wait for terminal agent `target` state transition via pooled socket RPC or CLI fallback."""
    params: dict[str, object] = {"target": target}
    if until_ready:
        params["until_ready"] = True
    if until_stopped:
        params["until_stopped"] = True
    if timeout_ms is not None:
        params["timeout_ms"] = int(timeout_ms)
    rpc_result = await call_terminal_rpc(session, "agent.wait", params)
    if rpc_result is not None:
        return rpc_result
    arguments = ["agent", "wait", target]
    if until_ready:
        arguments.append("--until-ready")
    if until_stopped:
        arguments.append("--until-stopped")
    if timeout_ms is not None:
        arguments.extend(["--timeout", str(int(timeout_ms))])
    proc = await run_terminal(arguments, session, capture_output=True)
    parsed = json.loads(proc.stdout) if proc.stdout else {}
    result = parsed.get("result") if isinstance(parsed, Mapping) else None
    return dict(result) if isinstance(result, Mapping) else {}


def can_subscribe_terminal_events(session: str) -> bool:
    """Return whether `session` supports real-time Unix-socket `events.subscribe` streaming."""
    if os.name == "nt":
        return False
    socket_path = terminal_socket_path(session)
    return _socket_path_fits_unix_limit(socket_path) and socket_path.exists()


async def subscribe_terminal_events(
    session: str,
    subscriptions: Sequence[Mapping[str, object]],
) -> AsyncIterator[dict[str, object]]:
    """Stream real-time `SubscriptionEventEnvelope` dicts from `herdr.sock` `events.subscribe`."""
    if sys.platform == "win32" or not can_subscribe_terminal_events(session):
        return
    socket_path = terminal_socket_path(session)
    reader, writer = await asyncio.open_unix_connection(
        str(socket_path), limit=_RPC_STREAM_READ_LIMIT_BYTES
    )
    conn = _TerminalRpcConnection(reader, writer)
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
    stdin_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Execute a non-interactive ForeRSI terminal control command and verify exit status `0`.

    Called across `sessions`, `workflow_runtimes`, `agent_runtimes`, and `ui.tui` to manage
    sessions, workspaces, panes, and agents without opening a transient console window on Windows
    (interactive client attachment runs separately via `TuiRunner.run`). Kills and drains the child
    on cancellation and raises `subprocess.CalledProcessError` on non-zero exit codes.
    """
    if session is not None and arguments[:2] in (["session", "stop"], ["session", "delete"]):
        await _close_terminal_rpc_session(session)
    elif len(arguments) == 4 and arguments[:3] in (
        ["session", "stop", "--"],
        ["session", "delete", "--"],
    ):
        await _close_terminal_rpc_session(arguments[3])
    elif (
        session is None
        and len(arguments) >= 3
        and arguments[:2]
        in (
            ["session", "stop"],
            ["session", "delete"],
        )
    ):
        await _close_terminal_rpc_session(arguments[-1])

    command = terminal_command(arguments, session)
    stdin_bytes = stdin_text.encode("utf-8") if stdin_text is not None else None
    stdin_stream = (
        asyncio.subprocess.PIPE if stdin_bytes is not None else asyncio.subprocess.DEVNULL
    )
    stdout_stream = asyncio.subprocess.PIPE if capture_output else asyncio.subprocess.DEVNULL
    stderr_stream = asyncio.subprocess.PIPE if capture_output else asyncio.subprocess.DEVNULL
    process = await asyncio.create_subprocess_exec(
        *command,
        env=env,
        stdin=stdin_stream,
        stdout=stdout_stream,
        stderr=stderr_stream,
        creationflags=BACKGROUND_PROCESS_FLAGS,
    )
    try:
        stdout, stderr = await process.communicate(stdin_bytes)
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
    `work_progress.runner.ensure_work_progress_pane`. Uses persistent Unix-socket JSON-RPC on POSIX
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

    rpc_result = await call_terminal_rpc_or_stdin(terminal_session_name, "pane.ensure", rpc_params)
    pane = cast(PaneLocation, rpc_result["pane"])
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
    await call_terminal_rpc_or_stdin(
        session,
        f"{resource}.report_metadata",
        {
            id_field: resource_id,
            "source": "forersi",
            "tokens": dict(tokens),
        },
    )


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
def _reinstall_forersi_command() -> str:
    """Return an install-mode-accurate ForeRSI reinstall command based on PEP 610 `direct_url.json`."""
    try:
        raw = distribution("forersi").read_text("direct_url.json")
        if raw:
            parsed = json.loads(raw)
            dir_info = parsed.get("dir_info") if isinstance(parsed, dict) else None
            if isinstance(dir_info, dict) and dir_info.get("editable") is True:
                return "uv tool install --python 3.13 --reinstall -e ."
    except Exception:
        pass
    return "uv tool install --reinstall forersi"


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


def _unix_socket_tag(natural_dir: Path) -> str:
    """Return the deterministic 16-hex SHA-256 tag matching `terminal/src/session.rs`."""
    raw = os.fsencode(natural_dir)
    if len(raw) > 1:
        raw = raw.rstrip(b"/") or b"/"
    return hashlib.sha256(raw).hexdigest()[:16]


def _short_unix_socket_root(sample_filename_len: int = _SHORT_CLIENT_SOCKET_FILENAME_LEN) -> Path:
    """Return the per-user short Unix socket root matching `terminal/src/session.rs`."""
    euid = os.geteuid() if hasattr(os, "geteuid") else 0
    xdg_runtime = os.environ.get("XDG_RUNTIME_DIR", "").strip().rstrip("/")
    if xdg_runtime.startswith("/"):
        base = Path(xdg_runtime)
        try:
            st = base.stat()
        except OSError:
            st = None
        if st is not None and base.is_dir() and st.st_uid == euid:
            candidate_root = base / "frsi"
            if (
                len(os.fsencode(candidate_root)) + 1 + sample_filename_len
                <= _MAX_UNIX_SOCKET_PATH_BYTES
            ):
                return candidate_root
    return Path(f"/tmp/frsi-{euid}")


def is_forersi_socket_path(socket_path: Path) -> bool:
    """Return `True` when `socket_path` resides under ForeRSI's state dir or short Unix socket root."""
    try:
        resolved = socket_path.resolve()
        if resolved.is_relative_to(user_state_dir().resolve()):
            return True
        if os.name != "nt":
            short_root = _short_unix_socket_root()
            if socket_path.parent == short_root or resolved.is_relative_to(short_root.resolve()):
                return True
    except OSError:
        return False
    return False


def terminal_socket_path(session: str) -> Path:
    """Return the local JSON control socket path (`herdr.sock`) for `session`.

    Matches `terminal/src/session.rs::api_socket_path_for`: keeps `<state_dir>/sessions/<session>/herdr.sock`
    on Windows and whenever the sibling `herdr-client.sock` fits within POSIX `sun_path` (`<= 96`
    bytes), and falls back deterministically to `<short_root>/<sha256(natural_dir)[:16]>.sock` when
    deep `$HOME` / `$XDG_STATE_HOME` prefixes or long session names would exceed `sockaddr_un.sun_path`.
    """
    natural_dir = user_state_dir() / "sessions" / session
    if os.name == "nt":
        return natural_dir / "herdr.sock"
    natural_client = natural_dir / "herdr-client.sock"
    if len(os.fsencode(natural_client)) <= _MAX_UNIX_SOCKET_PATH_BYTES:
        return natural_dir / "herdr.sock"
    tag = _unix_socket_tag(natural_dir)
    filename = f"{tag}.sock"
    return _short_unix_socket_root(max(len(filename), _SHORT_CLIENT_SOCKET_FILENAME_LEN)) / filename


async def _close_terminal_rpc_session(session: str) -> None:
    """Close and evict any pooled persistent RPC sockets cached for `session`."""
    loop = asyncio.get_running_loop()
    loop_pools = _RPC_POOLS.get(loop)
    pool = loop_pools.pop(session, None) if loop_pools is not None else None
    if pool:
        for conn in pool:
            conn.close()


def _socket_path_fits_unix_limit(socket_path: Path) -> bool:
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


async def _open_keepalive_rpc_connection(socket_path: Path) -> _TerminalRpcConnection:
    """Open `socket_path` and negotiate persistent multi-request keepalive framing via `ping`."""
    if sys.platform == "win32":
        raise OSError("Unix domain socket RPC is not available on Windows.")
    reader, writer = await asyncio.open_unix_connection(
        str(socket_path), limit=_RPC_STREAM_READ_LIMIT_BYTES
    )
    conn = _TerminalRpcConnection(reader, writer)
    try:
        pong = await conn.request("ping", {"keepalive": True})
        if pong.get("type") != "pong":
            raise ValueError(f"Unexpected terminal ping response: {pong!r}")
    except BaseException:
        conn.close()
        raise
    return conn
