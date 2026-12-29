# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""SSH stdio transport, remote Python 3.8+ discovery, and `FORERSI_SYNC:` frame I/O.

Leaf module of the `remote_mirror` package (zero imports from sibling mirror modules). Owns
OpenSSH invocation, compressed `remote_responder` stdin bootstrap encoding, locale-independent
POSIX/Windows Python discovery with PowerShell quoted-path fallback, bounded monotonic-deadline
frame reads and command drains, one-shot remote queries, and subprocess teardown.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import shlex
import time
import zlib
from collections.abc import Mapping, Sequence
from contextlib import suppress
from typing import Literal

from forersi.sessions.remote_responder import (
    REMOTE_PROTOCOL_PREFIX,
    build_remote_responder_bundle,
)
from forersi.utils.process import read_stream_line

__all__ = [
    "REMOTE_HANDSHAKE_TIMEOUT_SECONDS",
    "REMOTE_STREAM_IDLE_TIMEOUT_SECONDS",
    "close_responder_process",
    "open_remote_responder_handshake",
    "read_next_protocol_frame",
    "run_oneshot_remote_query",
    "send_protocol_command",
]

_MAX_PROTOCOL_FRAME_BYTES = 134_217_728
REMOTE_HANDSHAKE_TIMEOUT_SECONDS = 60.0
REMOTE_STREAM_IDLE_TIMEOUT_SECONDS = 60.0
_REMOTE_COMMAND_DRAIN_TIMEOUT_SECONDS = 10.0

_REMOTE_PYTHON_MISSING_MARKER = "FORERSI_REMOTE_PYTHON_MISSING:"
_OPENSSH_TRANSPORT_ERROR_EXIT_CODE = 255
_POSIX_COMMAND_NOT_FOUND_EXIT_CODE = 127
# Windows `cmd.exe` and the Microsoft Store app-execution alias exit with 9009 when a
# command is missing; POSIX `ssh` clients expose only the low 8 bits (`9009 & 0xFF == 49`).
_WINDOWS_MISSING_PYTHON_EXIT_CODES: frozenset[int] = frozenset({9009, 9009 & 0xFF})
_SSH_FATAL_ERROR_PATTERNS: tuple[str, ...] = (
    "permission denied",
    "connection refused",
    "could not resolve hostname",
    "name or service not known",
    "nodename nor servname",
    "host key verification failed",
    "remote host identification has changed",
    "operation timed out",
    "connection timed out",
    "no route to host",
    "network is unreachable",
    "connection reset by peer",
    "kex_exchange_identification",
    "timed out after",
    "broken pipe",
)
_WINDOWS_MISSING_PYTHON_PATTERNS: tuple[str, ...] = (
    "is not recognized as an internal or external command",
    "the term 'python3' is not recognized",
    "the term 'python' is not recognized",
    "the term 'py' is not recognized",
    "the term 'sh' is not recognized",
    "commandnotfoundexception",
    "cmdlet",
    "applet de commande",
    "python was not found",
    "microsoft store",
    "windowsapps",
)
_POSIX_MISSING_OR_OLD_PYTHON_PATTERNS: tuple[str, ...] = (
    "command not found",
    "unknown command",
    ": not found",
    "no such file or directory",
    "syntaxerror",
    "future feature annotations is not defined",
)
_POWERSHELL_QUOTED_CALL_ERROR_PATTERNS: tuple[str, ...] = (
    "unexpected token",
    "parsererror",
    "at line:1 char:",
    "in expression or statement",
    "you must provide a value expression",
)


class _RemoteConnectionClosedError(RuntimeError):
    """Raised when an SSH responder process closes stdout before sending a protocol frame."""

    def __init__(
        self,
        message: str,
        *,
        returncode: int | None = None,
        stderr_text: str = "",
    ) -> None:
        super().__init__(message)
        self.returncode = returncode
        self.stderr_text = stderr_text


async def open_remote_responder_handshake(
    ssh_target: str,
    payload: Mapping[str, object],
    *,
    close_stdin: bool,
    prefer_posix_discovery: bool = False,
) -> tuple[asyncio.subprocess.Process, dict[str, object], bool]:
    """Open `remote_responder` over SSH with POSIX user-dir and Windows Python 3.8+ discovery.

    Called by `RemoteSessionMirror.start` and `run_oneshot_remote_query`. Returns
    `(process, first_frame, used_posix_discovery)` so reconnects can skip the initial `python3`
    probe once POSIX discovery was needed.

    Discovery flow:
        FORERSI_SSH_PYTHON set --> direct attempt (+ PowerShell `& ` retry on quoted-path parse error)
        default:
            prefer_posix_discovery?
              +-- True  --> POSIX `sh -c` discovery --> [windows_missing] Windows fallbacks
              +-- False --> try `python3`
                              +-- fatal transport / non-SyntaxError traceback --> raise immediately
                              +-- windows_missing --> `python` -> `py -3`
                              +-- posix_missing / empty_close --> POSIX `sh -c` discovery
                                    +-- windows_missing --> `python` -> `py -3`
        [any failed attempt or cancellation] --> terminate & reap subprocess before raising
    """
    responder_line = _encode_remote_responder_stdin_line()
    if configured := os.environ.get("FORERSI_SSH_PYTHON", "").strip():
        needs_quote = any(char.isspace() for char in configured) or configured.startswith('"')
        try:
            process, frame = await _spawn_and_handshake_remote_command(
                ssh_target,
                _remote_python_shell_command(payload, python_executable=configured),
                responder_line=responder_line,
                close_stdin=close_stdin,
            )
            return process, frame, False
        except (RuntimeError, ValueError) as configured_error:
            if not needs_quote or not _is_windows_powershell_quoted_command_error(configured_error):
                raise
            process, frame = await _spawn_and_handshake_remote_command(
                ssh_target,
                _remote_python_shell_command(
                    payload,
                    python_executable=configured,
                    use_powershell_call=True,
                ),
                responder_line=responder_line,
                close_stdin=close_stdin,
            )
            return process, frame, False

    if not prefer_posix_discovery:
        try:
            process, frame = await _spawn_and_handshake_remote_command(
                ssh_target,
                _remote_python_shell_command(payload, python_executable="python3"),
                responder_line=responder_line,
                close_stdin=close_stdin,
            )
            return process, frame, False
        except (RuntimeError, TimeoutError, ValueError) as primary_error:
            primary_kind = _classify_remote_launch_failure(primary_error)
            if primary_kind == "fatal":
                raise
            if primary_kind == "windows_missing":
                return await _try_windows_fallbacks(
                    ssh_target,
                    payload,
                    responder_line=responder_line,
                    close_stdin=close_stdin,
                    initial_error=primary_error,
                )

    try:
        process, frame = await _spawn_and_handshake_remote_command(
            ssh_target,
            _remote_posix_discovery_shell_command(payload),
            responder_line=responder_line,
            close_stdin=close_stdin,
        )
        return process, frame, True
    except (RuntimeError, TimeoutError, ValueError) as posix_error:
        posix_kind = _classify_remote_launch_failure(posix_error)
        if posix_kind == "posix_exhausted":
            raise _missing_remote_python_error(ssh_target, detail=str(posix_error)) from posix_error
        if posix_kind == "windows_missing":
            return await _try_windows_fallbacks(
                ssh_target,
                payload,
                responder_line=responder_line,
                close_stdin=close_stdin,
                initial_error=posix_error,
            )
        raise


async def run_oneshot_remote_query(
    ssh_target: str,
    payload: Mapping[str, object],
) -> dict[str, object]:
    """Run one non-streaming remote SSH query and return its parsed `FORERSI_SYNC:` JSON frame.

    Called by `forersi.sessions.remote_ssh` for `forersi list --ssh`, `forersi stop --ssh`, and
    `forersi resume --detach --ssh`. Always terminates and reaps the SSH subprocess on timeout,
    error, or cancellation.

    Query flow:
        open_remote_responder_handshake(close_stdin=True)
            --> await process exit (2s grace, else terminate/kill)
            --> raise RuntimeError on `type == "error"` frame --> return frame
    """
    process, frame, _ = await open_remote_responder_handshake(
        ssh_target,
        payload,
        close_stdin=True,
    )
    try:
        try:
            async with asyncio.timeout(2.0):
                await process.wait()
        except TimeoutError:
            await _terminate_subprocess_cleanly(process)
    except BaseException:
        await _terminate_subprocess_cleanly(process)
        raise
    if frame.get("type") == "error":
        raise RuntimeError(str(frame.get("message") or f"Remote query to {ssh_target} failed."))
    return frame


async def read_next_protocol_frame(
    process: asyncio.subprocess.Process,
    *,
    ssh_target: str,
    timeout_seconds: float | None = None,
    phase: str = "handshake",
) -> dict[str, object]:
    """Read stdout lines skipping login banners until the next `FORERSI_SYNC:` JSON dict frame.

    Called by `open_remote_responder_handshake`, `RemoteSessionMirror.start`, and
    `RemoteSessionMirror.run_sync_loop`. Bounds total elapsed wait across skipped banner lines by
    one monotonic deadline and preserves subprocess `returncode` + `stderr` on unexpected EOF.
    """
    assert process.stdout is not None
    prefix_bytes = REMOTE_PROTOCOL_PREFIX.encode("utf-8")
    deadline = time.monotonic() + timeout_seconds if timeout_seconds is not None else None
    while True:
        read_coro = read_stream_line(process.stdout, max_line_bytes=_MAX_PROTOCOL_FRAME_BYTES)
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"SSH {phase} with {ssh_target} timed out after {timeout_seconds:.0f}s."
                )
            try:
                async with asyncio.timeout(remaining):
                    raw_line = await read_coro
            except TimeoutError:
                raise TimeoutError(
                    f"SSH {phase} with {ssh_target} timed out after {timeout_seconds:.0f}s."
                ) from None
        else:
            raw_line = await read_coro
        if not raw_line or not raw_line.endswith(b"\n"):
            stderr_text = ""
            if process.stderr is not None:
                with suppress(OSError, TimeoutError):
                    async with asyncio.timeout(1.0):
                        stderr_bytes = await process.stderr.read()
                    stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
            returncode = process.returncode
            if returncode is None:
                with suppress(OSError, TimeoutError):
                    async with asyncio.timeout(1.0):
                        returncode = await process.wait()
            detail = f": {stderr_text}" if stderr_text else ""
            raise _RemoteConnectionClosedError(
                f"SSH connection to {ssh_target} closed unexpectedly{detail}",
                returncode=returncode,
                stderr_text=stderr_text,
            )
        prefix_offset = raw_line.find(prefix_bytes)
        if prefix_offset == -1:
            continue
        json_slice = (
            raw_line[prefix_offset + len(prefix_bytes) :].decode("utf-8", errors="replace").strip()
        )
        parsed = json.loads(json_slice)
        if isinstance(parsed, dict):
            return parsed


async def send_protocol_command(
    process: asyncio.subprocess.Process | None,
    payload: Mapping[str, object],
    *,
    ssh_target: str,
) -> bool:
    """Write and drain one newline-delimited JSON control command over an active SSH stdin pipe.

    Called by `RemoteSessionMirror._send_command`. Returns `False` when no live stdin pipe is
    available and raises `TimeoutError` if the pipe backpressures past
    `_REMOTE_COMMAND_DRAIN_TIMEOUT_SECONDS`.
    """
    if process is None or process.stdin is None or process.returncode is not None:
        return False
    encoded = (json.dumps(dict(payload), separators=(",", ":")) + "\n").encode("utf-8")
    try:
        process.stdin.write(encoded)
        async with asyncio.timeout(_REMOTE_COMMAND_DRAIN_TIMEOUT_SECONDS):
            await process.stdin.drain()
    except TimeoutError:
        raise TimeoutError(f"Timed out sending SSH control command to {ssh_target}.") from None
    return True


async def close_responder_process(
    process: asyncio.subprocess.Process,
    *,
    send_quit: bool = True,
) -> None:
    """Optionally send `quit` over stdin and cleanly terminate/reap an SSH responder subprocess.

    Called by `RemoteSessionMirror` during reconnect resets, failed handshakes, and shutdown, and
    by `_spawn_and_handshake_remote_command` (`send_quit=False`) when a startup handshake fails.
    """
    if process.returncode is not None:
        return
    try:
        if process.stdin is not None:
            if send_quit:
                with suppress(OSError, RuntimeError, TimeoutError):
                    process.stdin.write(b'{"cmd":"quit"}\n')
                    async with asyncio.timeout(1.0):
                        await process.stdin.drain()
            with suppress(OSError, RuntimeError):
                process.stdin.close()
        try:
            async with asyncio.timeout(1.0):
                await process.wait()
        except TimeoutError:
            await _terminate_subprocess_cleanly(process)
    except asyncio.CancelledError:
        if process.stdin is not None:
            with suppress(OSError, RuntimeError):
                process.stdin.close()
        await _terminate_subprocess_cleanly(process)
        raise


async def _terminate_subprocess_cleanly(process: asyncio.subprocess.Process) -> None:
    """Escalate `terminate()` -> `kill()` and reap so a lingering SSH subprocess never leaks."""
    if process.returncode is not None:
        return
    with suppress(ProcessLookupError, OSError):
        process.terminate()
    try:
        with suppress(TimeoutError, ProcessLookupError, OSError):
            async with asyncio.timeout(2.0):
                await process.wait()
    except asyncio.CancelledError:
        if process.returncode is None:
            with suppress(ProcessLookupError, OSError):
                process.kill()
            with suppress(TimeoutError, ProcessLookupError, OSError):
                async with asyncio.timeout(1.0):
                    await process.wait()
        raise
    if process.returncode is None:
        with suppress(ProcessLookupError, OSError):
            process.kill()
        with suppress(ProcessLookupError, OSError):
            await process.wait()


def _build_ssh_invocation(ssh_target: str) -> list[str]:
    """Build the OpenSSH command prefix (or `FORERSI_SSH_COMMAND` test transport override)."""
    if override := os.environ.get("FORERSI_SSH_COMMAND", "").strip():
        parts = [
            token.strip('"') if os.name == "nt" else token
            for token in shlex.split(override, posix=(os.name != "nt"))
        ]
        return [*parts, ssh_target]
    return ["ssh", "-T", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3", ssh_target]


def _encode_remote_responder_stdin_line() -> bytes:
    """Compress the self-contained remote responder bundle as a Base64 stdin bootstrap line."""
    return base64.b64encode(zlib.compress(build_remote_responder_bundle(), level=6)) + b"\n"


def _remote_python_shell_command(
    payload: Mapping[str, object],
    *,
    python_executable: str = "python3",
    python_args: Sequence[str] = (),
    use_powershell_call: bool = False,
) -> str:
    """Build a compact `<250`-char SSH command reading compressed `remote_responder` from stdin."""
    config_b64 = _encode_remote_payload(payload)
    bootstrap = (
        "import base64,sys,zlib;"
        "exec(compile(zlib.decompress(base64.b64decode(sys.stdin.buffer.readline())),"
        "'remote_responder.py','exec'),{'__name__':'__main__'})"
    )
    quoted_python = (
        f'"{python_executable}"'
        if (
            any(char.isspace() for char in python_executable)
            and not python_executable.startswith('"')
        )
        else python_executable
    )
    prefix_tokens = " ".join((quoted_python, *python_args))
    if use_powershell_call and quoted_python.startswith('"'):
        prefix_tokens = f"& {prefix_tokens}"
    return f'{prefix_tokens} -u -c "{bootstrap}" {config_b64}'


async def _try_windows_fallbacks(
    ssh_target: str,
    payload: Mapping[str, object],
    *,
    responder_line: bytes,
    close_stdin: bool,
    initial_error: Exception,
) -> tuple[asyncio.subprocess.Process, dict[str, object], bool]:
    """Retry `python` and `py -3` on Windows hosts where `python3` is missing or a Store stub."""
    last_win_error: Exception = initial_error
    for executable, extra_args in (("python", ()), ("py", ("-3",))):
        try:
            proc, first = await _spawn_and_handshake_remote_command(
                ssh_target,
                _remote_python_shell_command(
                    payload,
                    python_executable=executable,
                    python_args=extra_args,
                ),
                responder_line=responder_line,
                close_stdin=close_stdin,
            )
            return proc, first, False
        except (RuntimeError, TimeoutError, ValueError) as win_error:
            if _classify_remote_launch_failure(win_error) == "fatal":
                raise
            last_win_error = win_error
    raise _missing_remote_python_error(ssh_target, detail=str(last_win_error)) from last_win_error


async def _spawn_and_handshake_remote_command(
    ssh_target: str,
    remote_command: str,
    *,
    responder_line: bytes,
    close_stdin: bool,
) -> tuple[asyncio.subprocess.Process, dict[str, object]]:
    """Spawn one SSH transport running `remote_command` and await its first `FORERSI_SYNC:` frame."""
    process = await asyncio.create_subprocess_exec(
        *_build_ssh_invocation(ssh_target),
        remote_command,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        deadline = time.monotonic() + REMOTE_HANDSHAKE_TIMEOUT_SECONDS
        assert process.stdin is not None
        try:
            process.stdin.write(responder_line)
            async with asyncio.timeout(max(0.1, deadline - time.monotonic())):
                await process.stdin.drain()
        except TimeoutError:
            raise TimeoutError(
                f"SSH handshake write to {ssh_target} timed out after "
                f"{REMOTE_HANDSHAKE_TIMEOUT_SECONDS:.0f}s."
            ) from None
        except OSError:
            pass
        if close_stdin:
            with suppress(OSError):
                process.stdin.close()
        remaining = max(0.1, deadline - time.monotonic())
        frame = await read_next_protocol_frame(
            process,
            ssh_target=ssh_target,
            timeout_seconds=remaining,
        )
        return process, frame
    except BaseException:
        await close_responder_process(process, send_quit=False)
        raise


def _encode_remote_payload(payload: Mapping[str, object]) -> str:
    """Serialize `payload` into a shell-metacharacter-free Base64 JSON token."""
    return base64.b64encode(
        json.dumps(dict(payload), separators=(",", ":")).encode("utf-8")
    ).decode("ascii")


def _is_windows_powershell_quoted_command_error(error: Exception) -> bool:
    """Return `True` when a remote PowerShell rejected a quoted executable path lacking `& `."""
    lowered = str(error).lower()
    return any(pattern in lowered for pattern in _POWERSHELL_QUOTED_CALL_ERROR_PATTERNS)


def _remote_posix_discovery_shell_command(payload: Mapping[str, object]) -> str:
    """Build a login-shell-agnostic `sh -c '...'` probe locating Python 3.8+ across user dirs.

    Contains zero single quotes and zero `!` characters so POSIX (`sh`/`bash`/`zsh`/`dash`),
    `fish`, and `csh`/`tcsh` login shells pass the probe verbatim to `/bin/sh`. Every probe
    redirects `</dev/null` so the compressed `remote_responder` payload stays intact on stdin.
    """
    config_b64 = _encode_remote_payload(payload)
    bootstrap_escaped = (
        "import base64,sys,zlib;"
        "exec(compile(zlib.decompress(base64.b64decode(sys.stdin.buffer.readline())),"
        '\\"remote_responder.py\\",\\"exec\\"),{\\"__name__\\":\\"__main__\\"})'
    )
    script = (
        'PATH="$HOME/.local/bin:$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"; '
        'fp=""; '
        "f=$(command -v forersi 2>/dev/null || true); "
        'if [ -n "$f" ] && [ -r "$f" ]; then '
        'IFS= read -r h <"$f" 2>/dev/null || h=""; '
        'case "$h" in "#"*"python"*) '
        "h=${h#??}; set -- $h; "
        'if [ "$1" = "/usr/bin/env" ] || [ "$1" = "env" ]; then '
        "shift; "
        'while [ "$#" -gt 0 ]; do '
        'case "$1" in -*|*=*) shift ;; *) fp="$1"; break ;; esac; '
        "done; "
        'else fp="$1"; fi ;; esac; fi; '
        'p=""; '
        'for c in "$fp" '
        '"${UV_TOOL_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/uv/tools}/forersi/bin/python" '
        '"${UV_TOOL_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/uv/tools}/forersi/bin/python3" '
        '"$HOME/.local/bin/python3" '
        '"$HOME/.pyenv/shims/python3" '
        '"$HOME/miniconda3/bin/python3" '
        '"$HOME/miniforge3/bin/python3" '
        '"$HOME/mambaforge/bin/python3" '
        '"$HOME/anaconda3/bin/python3" '
        '"/opt/miniconda3/bin/python3" '
        '"/opt/conda/bin/python3" '
        '"/opt/homebrew/bin/python3" '
        '"/usr/local/bin/python3" '
        '"${UV_PYTHON_INSTALL_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/uv/python}"/*/bin/python3 '
        "python3 python; do "
        'if [ -n "$c" ] && command -v "$c" >/dev/null 2>&1 '
        '&& "$c" -c "import sys;sys.exit(0 if sys.version_info>=(3,8) else 1)" '
        "</dev/null >/dev/null 2>&1; then "
        'p="$c"; break; fi; done; '
        'if [ -z "$p" ] && command -v uv >/dev/null 2>&1; then '
        'c=$(uv python find ">=3.8" </dev/null 2>/dev/null || true); '
        'if [ -n "$c" ] && [ -x "$c" ]; then p="$c"; fi; fi; '
        'if [ -z "$p" ]; then '
        f'echo "{_REMOTE_PYTHON_MISSING_MARKER}PATH=$PATH" >&2; exit 127; fi; '
        f'exec "$p" -u -c "{bootstrap_escaped}" {config_b64}'
    )
    return f"sh -c '{script}'"


def _classify_remote_launch_failure(
    error: Exception,
) -> Literal["fatal", "posix_missing", "windows_missing", "posix_exhausted", "empty_close"]:
    """Classify a remote handshake failure using exit code and stderr without swallowing real errors."""
    message = str(error)
    if _REMOTE_PYTHON_MISSING_MARKER in message:
        return "posix_exhausted"
    returncode = error.returncode if isinstance(error, _RemoteConnectionClosedError) else None
    stderr_text = error.stderr_text if isinstance(error, _RemoteConnectionClosedError) else message
    lowered = message.lower()
    if "traceback (most recent call last):" in lowered and "syntaxerror" not in lowered:
        return "fatal"
    if returncode == _OPENSSH_TRANSPORT_ERROR_EXIT_CODE:
        return "fatal"
    if any(pattern in lowered for pattern in _SSH_FATAL_ERROR_PATTERNS):
        return "fatal"
    if returncode in _WINDOWS_MISSING_PYTHON_EXIT_CODES or any(
        pattern in lowered for pattern in _WINDOWS_MISSING_PYTHON_PATTERNS
    ):
        return "windows_missing"
    if returncode == _POSIX_COMMAND_NOT_FOUND_EXIT_CODE or any(
        pattern in lowered for pattern in _POSIX_MISSING_OR_OLD_PYTHON_PATTERNS
    ):
        return "posix_missing"
    if not stderr_text.strip() and message.rstrip().endswith("closed unexpectedly"):
        return "empty_close"
    return "fatal"


def _missing_remote_python_error(ssh_target: str, *, detail: str) -> RuntimeError:
    """Build an actionable diagnostic when no Python 3.8+ interpreter is reachable over SSH."""
    cleaned_detail = detail.strip()
    suffix = f" ({cleaned_detail})" if cleaned_detail else ""
    return RuntimeError(
        f"Could not find Python 3.8+ on remote host {ssh_target} via non-interactive SSH "
        f"(checked default PATH, ~/.local/bin, uv tool/python directories, conda, pyenv, and "
        f"Homebrew){suffix}. Set FORERSI_SSH_PYTHON=/path/to/python3 locally or install Python "
        f"3.8+ on {ssh_target}."
    )
