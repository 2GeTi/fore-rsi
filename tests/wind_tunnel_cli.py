# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Zero-network local CLI executables (`pi` and `claude`) for full-workflow wind-tunnel simulation.

Provides real OS subprocess wire-protocol implementations at ForeRSI's outermost CLI adapter
boundary (`PiAgentRuntime` and `ClaudeCodeAgentRuntime`) without monkey-patching or subclassing any
production workflow or runtime class:
- Honors directory-isolated multi-account profile variables (`PI_CODING_AGENT_DIR`,
  `CLAUDE_CONFIG_DIR`) and verifies ambient API-key stripping on non-default profiles.
- Speaks headless (`pi --mode rpc`, `claude -p --output-format stream-json`) and live
  `forersi-terminal` PTY pane (`ipc.sock` + cross-platform `pane.report_agent_session`) protocols.
- Writes native Pi and Claude JSONL session transcripts with realistic token usage and programmable
  prompt-token watermarks so `collect_session_usage` and clean context-handoff rotation execute
  unmodified.
"""

from __future__ import annotations

import asyncio
import ctypes
import io
import json
import os
import random
import shutil
import socket
import stat
import subprocess
import sys
import time
import traceback
import zipfile
from contextlib import suppress
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

from forersi.utils.terminal import terminal_executable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.wind_tunnel_playbook import (  # noqa: E402
    SCENARIO_ENV,
    TurnOutcome,
    execute_wind_tunnel_turn,
)

__all__ = [
    "SCENARIO_ENV",
    "main",
    "provision_wind_tunnel_harnesses",
    "write_cli_launcher",
]

PI_AMBIENT_KEYS = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
)


def provision_wind_tunnel_harnesses(
    sandbox_root: Path,
    home_dir: Path,
    state_dir: Path,
    scenario_path: Path,
) -> dict[str, str]:
    """Install local `pi` and `claude` executables and stage `default` + `acct-backup01` profiles."""
    script_path = Path(__file__).resolve()
    bin_dir = sandbox_root / "bin"
    claude_home_bin = home_dir / ".local" / "bin"
    pi_home_bin = home_dir / ".pi" / "agent" / "bin"
    for directory in (bin_dir, claude_home_bin, pi_home_bin):
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)

    for harness, extra_dir in (("pi", pi_home_bin), ("claude", claude_home_bin)):
        for target_dir in (bin_dir, extra_dir):
            write_cli_launcher(target_dir / harness, script_path, harness)

    # Stage `default` and isolated `acct-backup01` profiles (`#226`) for both `pi` and `claude`.
    pi_default = home_dir / ".pi" / "agent"
    pi_default.mkdir(mode=0o700, parents=True, exist_ok=True)
    (pi_default / "auth.json").write_text(
        json.dumps({"openai": "sk-wind-pi-default"}) + "\n", encoding="utf-8"
    )
    pi_backup = state_dir / "account_profiles" / "pi" / "profiles" / "acct-backup01"
    pi_backup.mkdir(mode=0o700, parents=True, exist_ok=True)
    (pi_backup / "auth.json").write_text(
        json.dumps({"openai": "sk-wind-pi-backup"}) + "\n", encoding="utf-8"
    )
    (pi_backup / ".forersi-profile.json").write_text(
        json.dumps({"label": "pi-backup@wind.test", "saved_at": 1_750_000_000.0}) + "\n",
        encoding="utf-8",
    )

    claude_default = home_dir / ".claude"
    claude_default.mkdir(mode=0o700, parents=True, exist_ok=True)
    (claude_default / "settings.json").write_text("{}\n", encoding="utf-8")
    (home_dir / ".claude.json").write_text(
        json.dumps(
            {
                "oauthAccount": {
                    "accountUuid": "acct-claude-default",
                    "emailAddress": "claude-default@wind.test",
                    "organizationUuid": "org-wind",
                }
            }
        )
        + "\n",
        encoding="utf-8",
    )
    claude_backup = state_dir / "account_profiles" / "claude" / "profiles" / "acct-backup01"
    claude_backup.mkdir(mode=0o700, parents=True, exist_ok=True)
    (claude_backup / "settings.json").write_text("{}\n", encoding="utf-8")
    (claude_backup / ".claude.json").write_text(
        json.dumps(
            {
                "oauthAccount": {
                    "accountUuid": "acct-claude-backup",
                    "emailAddress": "claude-backup@wind.test",
                    "organizationUuid": "org-wind",
                }
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (claude_backup / ".forersi-profile.json").write_text(
        json.dumps({"label": "claude-backup@wind.test", "saved_at": 1_750_000_000.0}) + "\n",
        encoding="utf-8",
    )

    existing_path = os.environ.get("PATH", "")
    return {
        "PATH": f"{bin_dir}{os.pathsep}{existing_path}",
        SCENARIO_ENV: str(scenario_path.resolve()),
        # Seed ambient keys on host so non-default isolated profiles prove ambient-key stripping.
        "OPENAI_API_KEY": "sk-ambient-host-leak-check",
    }


def write_cli_launcher(
    target: Path,
    script_path: Path,
    subcommand: str | None = None,
) -> Path:
    """Create a direct `#!` script (POSIX) or native `.exe` wrapper (Windows) named `pi` or `claude`."""
    argv_prefix = (
        f"[{json.dumps(str(script_path))}, {json.dumps(subcommand)}, *sys.argv[1:]]"
        if subcommand is not None
        else f"[{json.dumps(str(script_path))}, *sys.argv[1:]]"
    )
    entry_source = (
        "import runpy, sys\n"
        f"sys.path.insert(0, {json.dumps(str(script_path.parents[1]))})\n"
        f"sys.argv = {argv_prefix}\n"
        f"runpy.run_path({json.dumps(str(script_path))}, run_name='__main__')\n"
    )
    if sys.platform == "win32":
        exe_target = target.with_suffix(".exe")
        if write_windows_cli_exe(exe_target, entry_source):
            return exe_target
        cmd_target = target.with_suffix(".cmd")
        sub_arg = f"{subcommand} " if subcommand is not None else ""
        cmd_target.write_text(
            f'@echo off\r\n"{sys.executable}" -u "{script_path}" {sub_arg}%*\r\n',
            encoding="utf-8",
        )
        return cmd_target
    # A direct `#!<python>` shebang gives `/proc/<pid>/cmdline` = `[python, "<dir>/pi", ...]`
    # without intermediate `sh`/`python -c` hops, so `forersi-terminal`'s `script_arg_agent_name`
    # identifies `Agent::Pi` / `Agent::Claude` on Linux, macOS, and BSD immediately.
    target.write_text(f"#!{sys.executable}\n{entry_source}", encoding="utf-8")
    target.chmod(target.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return target


def write_windows_cli_exe(exe_target: Path, entry_source: str) -> bool:
    """Materialize a native Win32 console `.exe` launcher avoiding `cmd.exe` `%*` newline splitting."""
    if sys.platform != "win32":
        return False
    scripts_dir = Path(sys.executable).parent
    stub_exe = next(
        (
            candidate
            for name in ("forersi.exe", "pytest.exe", "fore-rsi.exe")
            if (candidate := scripts_dir / name).is_file()
        ),
        None,
    )
    if stub_exe is None:
        return False

    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, mode="w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("__main__.py", entry_source.encode("utf-8"))
    zip_payload = zip_buffer.getvalue()
    python_path_bytes = str(Path(sys.executable).resolve()).encode("utf-8")

    from ctypes import wintypes

    kernel32: Any = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.LoadLibraryExW.argtypes = (wintypes.LPCWSTR, wintypes.HANDLE, wintypes.DWORD)
    kernel32.LoadLibraryExW.restype = wintypes.HMODULE
    kernel32.FindResourceW.argtypes = (wintypes.HMODULE, wintypes.LPCWSTR, ctypes.c_void_p)
    kernel32.FindResourceW.restype = wintypes.HRSRC
    kernel32.FreeLibrary.argtypes = (wintypes.HMODULE,)
    kernel32.FreeLibrary.restype = wintypes.BOOL
    kernel32.BeginUpdateResourceW.argtypes = (wintypes.LPCWSTR, wintypes.BOOL)
    kernel32.BeginUpdateResourceW.restype = wintypes.HANDLE
    kernel32.UpdateResourceW.argtypes = (
        wintypes.HANDLE,
        ctypes.c_void_p,
        wintypes.LPCWSTR,
        wintypes.WORD,
        ctypes.c_void_p,
        wintypes.DWORD,
    )
    kernel32.UpdateResourceW.restype = wintypes.BOOL
    kernel32.EndUpdateResourceW.argtypes = (wintypes.HANDLE, wintypes.BOOL)
    kernel32.EndUpdateResourceW.restype = wintypes.BOOL

    rt_rcdata = ctypes.c_void_p(10)
    shutil.copyfile(stub_exe, exe_target)
    module = kernel32.LoadLibraryExW(str(exe_target), None, 0x00000002)
    is_uv_trampoline = False
    if module:
        try:
            is_uv_trampoline = bool(
                kernel32.FindResourceW(module, "UV_TRAMPOLINE_KIND", rt_rcdata)
            )
        finally:
            kernel32.FreeLibrary(module)

    if is_uv_trampoline:
        update = kernel32.BeginUpdateResourceW(str(exe_target), False)
        if not update:
            exe_target.unlink(missing_ok=True)
            return False
        kind_buf = ctypes.create_string_buffer(b"\x01", 1)
        py_buf = ctypes.create_string_buffer(python_path_bytes, len(python_path_bytes))
        empty_buf = ctypes.create_string_buffer(b"\x00", 1)
        ok = bool(
            kernel32.UpdateResourceW(update, rt_rcdata, "UV_TRAMPOLINE_KIND", 0, kind_buf, 1)
            and kernel32.UpdateResourceW(
                update, rt_rcdata, "UV_PYTHON_PATH", 0, py_buf, len(python_path_bytes)
            )
            and kernel32.UpdateResourceW(update, rt_rcdata, "UV_SCRIPT_DATA", 0, empty_buf, 1)
        )
        if not kernel32.EndUpdateResourceW(update, not ok) or not ok:
            exe_target.unlink(missing_ok=True)
            return False
        with exe_target.open("ab") as handle:
            handle.write(zip_payload)
        return True

    raw = stub_exe.read_bytes()
    pk_idx = raw.find(b"PK\x03\x04")
    shebang_idx = raw.rfind(b"#!", 0, pk_idx) if pk_idx != -1 else -1
    pe_stub = raw[:shebang_idx].rstrip(b"\r\n") if shebang_idx != -1 else raw
    shebang = f'\r\n#!"{Path(sys.executable).resolve()}"\r\n'.encode()
    exe_target.write_bytes(pe_stub + shebang + zip_payload)
    return True


def main(argv: list[str] | None = None) -> int:
    """Dispatch `pi` or `claude` subcommands from CLI invocations."""
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        return 2
    kind, rest = args[0], args[1:]
    if kind == "pi":
        return run_pi_cli(rest)
    if kind == "claude":
        return run_claude_cli(rest)
    return 2


def parse_flag(args: list[str], name: str) -> str | None:
    """Extract `--flag value` or `--flag=value` from `args`."""
    prefix = f"{name}="
    for index, token in enumerate(args):
        if token == name and index + 1 < len(args):
            return args[index + 1]
        if token.startswith(prefix):
            return token[len(prefix) :]
    return None


def send_herdr_unix_rpc(method: str, params: dict[str, object]) -> None:
    """Send one JSON-RPC line to `HERDR_SOCKET_PATH` on POSIX `forersi-terminal` hosts."""
    socket_path = os.environ.get("HERDR_SOCKET_PATH", "").strip()
    if not socket_path or not hasattr(socket, "AF_UNIX"):
        return
    payload = {
        "id": f"herdr:{int(time.time() * 1000)}:{random.randrange(1_000_000):06d}",
        "method": method,
        "params": params,
    }
    with suppress(OSError):
        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        client.settimeout(1.0)
        client.connect(socket_path)
        client.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        with suppress(OSError):
            client.recv(4096)
        client.close()


def run_herdr_cli_report(cli_args: list[str]) -> None:
    """Report `pane` agent session/state via `forersi-terminal` CLI over Windows named pipes."""
    herdr_bin = os.environ.get("HERDR_BIN_PATH", "").strip()
    if not herdr_bin:
        with suppress(Exception):
            herdr_bin = str(terminal_executable())
    if not herdr_bin:
        return
    with suppress(OSError, subprocess.SubprocessError):
        subprocess.run(
            [herdr_bin, "pane", *cli_args],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5.0,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
        )


def report_herdr_pi_session(*, session_path: Path) -> None:
    """Report `herdr:pi` session identity and interactive readiness across POSIX and Windows."""
    if os.environ.get("HERDR_ENV") != "1":
        return
    pane_id = os.environ.get("HERDR_PANE_ID", "").strip()
    if not pane_id:
        return
    base_seq = int(time.time() * 1_000_000)
    resolved_session = str(session_path.resolve())
    if os.name == "nt":
        run_herdr_cli_report(
            [
                "report-agent-session",
                pane_id,
                "--source",
                "herdr:pi",
                "--agent",
                "pi",
                "--seq",
                str(base_seq),
                "--session-start-source",
                "startup",
                "--agent-session-path",
                resolved_session,
            ]
        )
    else:
        send_herdr_unix_rpc(
            "pane.report_agent_session",
            {
                "pane_id": pane_id,
                "source": "herdr:pi",
                "agent": "pi",
                "seq": base_seq,
                "session_start_source": "startup",
                "agent_session_path": resolved_session,
            },
        )
    report_herdr_pi_state("idle", session_path=session_path, seq=base_seq + 1)


def report_herdr_pi_state(
    state: str,
    *,
    session_path: Path,
    seq: int | None = None,
) -> None:
    """Publish live `working` or `idle` `herdr:pi` transitions across POSIX and Windows."""
    if os.environ.get("HERDR_ENV") != "1":
        return
    pane_id = os.environ.get("HERDR_PANE_ID", "").strip()
    if not pane_id:
        return
    effective_seq = seq if seq is not None else int(time.time() * 1_000_000)
    resolved_session = str(session_path.resolve())
    if os.name == "nt":
        run_herdr_cli_report(
            [
                "report-agent",
                pane_id,
                "--source",
                "herdr:pi",
                "--agent",
                "pi",
                "--state",
                state,
                "--seq",
                str(effective_seq),
                "--agent-session-path",
                resolved_session,
            ]
        )
        return
    send_herdr_unix_rpc(
        "pane.report_agent",
        {
            "pane_id": pane_id,
            "source": "herdr:pi",
            "agent": "pi",
            "state": state,
            "seq": effective_seq,
            "agent_session_path": resolved_session,
        },
    )


# ------------------------------------------------------------------
# Pi CLI wire-protocol implementation (`auth`, `-p`, and `ipc.ts` server)
# ------------------------------------------------------------------


def run_pi_cli(args: list[str]) -> int:
    """Emulate `pi` authentication probes, ephemeral `-p` turns, and `ipc.ts` RPC/TUI sessions."""
    if "--version" in args:
        print("pi 0.1.0-windtunnel")
        return 0
    profile_dir = Path(
        os.environ.get("PI_CODING_AGENT_DIR") or (Path.home() / ".pi" / "agent")
    ).expanduser()
    auth_file = profile_dir / "auth.json"
    has_creds = False
    if auth_file.is_file():
        with suppress(OSError, ValueError):
            parsed = json.loads(auth_file.read_text(encoding="utf-8"))
            has_creds = isinstance(parsed, dict) and any(bool(v) for v in parsed.values())
    if not has_creds and any(os.environ.get(k, "").strip() for k in PI_AMBIENT_KEYS):
        has_creds = True

    if len(args) >= 2 and args[0] == "auth" and args[1] == "check":
        if has_creds:
            print(json.dumps({"status": "ready"}))
        else:
            print(
                json.dumps(
                    {
                        "status": "not_ready",
                        "reason": "credentials_not_configured",
                        "provider": "openai",
                    }
                )
            )
        return 0
    if "--list-models" in args:
        if has_creds:
            print("openai/gpt-5.4")
        else:
            print("No models available.")
        return 0
    if "-p" in args:
        model = parse_flag(args, "--model") or "gpt-5.4"
        row = {
            "type": "message",
            "id": f"ephem-{uuid4().hex[:8]}",
            "message": {
                "role": "assistant",
                "provider": "openai",
                "model": model,
                "content": [{"type": "text", "text": "Verified clean diagnostic probe."}],
                "usage": {
                    "input": 320,
                    "cacheRead": 0,
                    "cacheWrite": 0,
                    "output": 64,
                    "cost": {"total": 0.0018},
                },
            },
        }
        print(json.dumps(row))
        return 0
    return asyncio.run(serve_pi_ipc_daemon(args, profile_dir))


async def serve_pi_ipc_daemon(args: list[str], profile_dir: Path) -> int:
    """Serve `ipc.ts` `/state`, `/message`, `/settled`, and `/complete-step` over socket or TCP."""
    token_file_raw = parse_flag(args, "--forersi-ipc-token-file")
    socket_path_raw = parse_flag(args, "--forersi-ipc-socket")
    port_raw = parse_flag(args, "--forersi-ipc-port")
    record_raw = parse_flag(args, "--session")
    mcp_file_raw = parse_flag(args, "--forersi-mcp-file")
    model = parse_flag(args, "--model") or "gpt-5.4"
    display_name = parse_flag(args, "--name") or "pi-member"
    if not token_file_raw or not record_raw or (not socket_path_raw and not port_raw):
        return 2

    token = Path(token_file_raw).read_text(encoding="utf-8").strip()
    record_file = Path(record_raw).resolve()
    record_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    session_id = ensure_pi_session_header(record_file)
    report_herdr_pi_session(session_path=record_file)

    settled_seq = 0
    running_turn = False
    last_error: str | None = None
    active_turn_task: asyncio.Task[None] | None = None
    preempted_tasks: set[asyncio.Task[None]] = set()
    condition = asyncio.Condition()
    stop_event = asyncio.Event()
    background_tasks: set[asyncio.Task[None]] = set()

    async def run_turn(prompt_text: str) -> None:
        nonlocal settled_seq, running_turn, last_error, active_turn_task
        current_task = asyncio.current_task()
        err: str | None = None
        was_preempted = False
        report_herdr_pi_state("working", session_path=record_file)
        try:
            turn_outcome = await execute_wind_tunnel_turn(
                harness="pi",
                profile_dir=profile_dir,
                member_label=display_name,
                model=model,
                prompt=prompt_text,
                mcp_address_file=Path(mcp_file_raw) if mcp_file_raw else None,
            )
            append_pi_usage_row(record_file, model=model, prompt_tokens=turn_outcome.prompt_tokens)
            err = turn_outcome.error
        except asyncio.CancelledError:
            was_preempted = current_task in preempted_tasks
            if current_task is not None:
                preempted_tasks.discard(current_task)
            if not was_preempted:
                err = "Wind-tunnel Pi turn cancelled."
        except Exception as exc:
            err = f"Wind-tunnel Pi turn error: {exc}\n{traceback.format_exc()}"
        finally:
            if not was_preempted:
                report_herdr_pi_state("idle", session_path=record_file)
                async with condition:
                    if active_turn_task is current_task:
                        active_turn_task = None
                    running_turn = False
                    last_error = err
                    settled_seq += 1
                    condition.notify_all()

    async def handle_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal running_turn, last_error
        try:
            request_line = await reader.readline()
            if not request_line:
                return
            parts = request_line.decode("utf-8", errors="replace").strip().split(" ")
            if len(parts) < 2:
                return
            method, target = parts[0], parts[1]
            headers: dict[str, str] = {}
            while True:
                hline = await reader.readline()
                if hline in (b"\r\n", b"\n", b""):
                    break
                decoded = hline.decode("utf-8", errors="replace").strip()
                if ":" in decoded:
                    hk, hv = decoded.split(":", 1)
                    headers[hk.strip().lower()] = hv.strip()
            content_len = int(headers.get("content-length") or "0")
            body = await reader.readexactly(content_len) if content_len > 0 else b""
            if headers.get("authorization") != f"Bearer {token}":
                await send_http_json(writer, 403, {"error": "forbidden"})
                return
            if method == "GET" and target == "/state":
                await send_http_json(
                    writer, 200, {"record_file": str(record_file), "session_id": session_id}
                )
                return
            if method == "POST" and target == "/complete-step":
                await send_http_json(writer, 200, {"aborted_in_place": False, "active_tools": 0})
                return
            if method == "POST" and target == "/preempt":
                nonlocal active_turn_task
                payload = json.loads(body.decode("utf-8"))
                async with condition:
                    after = settled_seq
                    prior_task = active_turn_task
                    was_running = prior_task is not None and not prior_task.done()
                    if was_running and prior_task is not None:
                        preempted_tasks.add(prior_task)
                        prior_task.cancel()
                    running_turn = True
                    last_error = None
                if was_running and prior_task is not None:
                    with suppress(BaseException):
                        await prior_task
                turn_task = asyncio.create_task(run_turn(str(payload.get("message") or "")))
                active_turn_task = turn_task
                background_tasks.add(turn_task)
                turn_task.add_done_callback(background_tasks.discard)
                await send_http_json(writer, 202, {"after": after, "preempted": was_running})
                return
            if method == "POST" and target == "/message":
                payload = json.loads(body.decode("utf-8"))
                async with condition:
                    after = settled_seq + (1 if running_turn else 0)
                    running_turn = True
                    last_error = None
                turn_task = asyncio.create_task(run_turn(str(payload.get("message") or "")))
                active_turn_task = turn_task
                background_tasks.add(turn_task)
                turn_task.add_done_callback(background_tasks.discard)
                await send_http_json(writer, 202, {"after": after})
                return
            if method == "GET" and target.startswith("/settled"):
                query = parse_qs(urlsplit(target).query)
                after = int((query.get("after") or ["0"])[0])
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json; charset=utf-8\r\n"
                    b"Connection: close\r\n\r\n"
                )
                await writer.drain()
                async with condition:
                    await condition.wait_for(lambda: settled_seq > after)
                    resp: dict[str, object] = {"settled_seq": settled_seq, "aborted": False}
                    if last_error:
                        resp["error"] = last_error
                writer.write(json.dumps(resp).encode("utf-8"))
                await writer.drain()
                return
            await send_http_json(writer, 404, {"error": "not_found"})
        finally:
            writer.close()
            with suppress(OSError):
                await writer.wait_closed()

    if socket_path_raw and hasattr(asyncio, "start_unix_server"):
        sock_file = Path(socket_path_raw)
        sock_file.unlink(missing_ok=True)
        server = await asyncio.start_unix_server(handle_client, path=str(sock_file))
        sock_file.chmod(0o600)
    else:
        server = await asyncio.start_server(
            handle_client, host="127.0.0.1", port=int(port_raw or "0")
        )

    async def watch_parent_stdin() -> None:
        loop = asyncio.get_running_loop()
        if "--mode" in args and not sys.stdin.isatty():
            await loop.run_in_executor(None, sys.stdin.read)
            stop_event.set()

    stdin_task = asyncio.create_task(watch_parent_stdin())
    background_tasks.add(stdin_task)
    stdin_task.add_done_callback(background_tasks.discard)
    async with server:
        await stop_event.wait()
    return 0


def ensure_pi_session_header(record_file: Path) -> str:
    """Ensure `record_file` begins with a valid Pi `session` header and return its `session_id`."""
    if record_file.is_file():
        with suppress(OSError, ValueError):
            first = record_file.read_text(encoding="utf-8").splitlines()[0]
            parsed = json.loads(first)
            if isinstance(parsed, dict) and isinstance(sid := parsed.get("id"), str) and sid:
                return sid
    session_id = str(uuid4())
    record_file.write_text(
        json.dumps({"type": "session", "id": session_id}) + "\n", encoding="utf-8"
    )
    return session_id


def append_pi_usage_row(record_file: Path, *, model: str, prompt_tokens: int) -> None:
    """Append one native Pi assistant usage row to `record_file`."""
    row = {
        "type": "message",
        "id": f"msg-{uuid4().hex[:10]}",
        "message": {
            "role": "assistant",
            "provider": "openai",
            "model": model,
            "content": [{"type": "text", "text": "Completed step."}],
            "usage": {
                "input": prompt_tokens,
                "cacheRead": 1_000,
                "cacheWrite": 0,
                "output": 450,
                "cost": {"total": round(prompt_tokens * 0.0000025 + 0.0045, 6)},
            },
        },
    }
    with record_file.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")


async def send_http_json(
    writer: asyncio.StreamWriter, status: int, payload: dict[str, object]
) -> None:
    """Write a minimal HTTP/1.1 JSON response and flush `writer`."""
    raw = json.dumps(payload).encode("utf-8")
    reason = {200: "OK", 202: "Accepted", 403: "Forbidden", 404: "Not Found"}.get(status, "OK")
    header = (
        f"HTTP/1.1 {status} {reason}\r\n"
        f"Content-Type: application/json; charset=utf-8\r\n"
        f"Content-Length: {len(raw)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("ascii")
    writer.write(header + raw)
    await writer.drain()


# ------------------------------------------------------------------
# Claude Code CLI wire-protocol implementation (`auth`, `-p`, and `/inputs`)
# ------------------------------------------------------------------


def run_claude_cli(args: list[str]) -> int:
    """Emulate `claude --version`, `claude auth status`, and headless `-p --output-format stream-json`."""
    if "--version" in args:
        print("claude 1.0.0-windtunnel")
        return 0
    config_dir = Path(os.environ.get("CLAUDE_CONFIG_DIR") or (Path.home() / ".claude")).expanduser()
    is_default = config_dir.resolve() == (Path.home() / ".claude").resolve()
    acct_file = (
        config_dir / ".claude.json"
        if (not is_default or (config_dir / ".claude.json").is_file())
        else Path.home() / ".claude.json"
    )
    email = ""
    if acct_file.is_file():
        with suppress(OSError, ValueError):
            raw = json.loads(acct_file.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(oauth := raw.get("oauthAccount"), dict):
                email = str(oauth.get("emailAddress") or oauth.get("accountUuid") or "").strip()
    logged_in = bool(email) or (
        is_default and bool(os.environ.get("ANTHROPIC_API_KEY", "").strip())
    )

    if len(args) >= 2 and args[0] == "auth" and args[1] == "status":
        print(json.dumps({"loggedIn": logged_in, "authMethod": "claude.ai", "email": email}))
        return 0 if logged_in else 1

    conv_id = parse_flag(args, "--session-id") or parse_flag(args, "--resume") or str(uuid4())
    model = parse_flag(args, "--model") or "claude-sonnet-4-6"
    display_name = parse_flag(args, "--name") or "claude-member"
    addr_raw = os.environ.get("FORERSI_MCP_ADDRESS_FILE", "").strip()
    if not addr_raw and (mcp_cfg_raw := parse_flag(args, "--mcp-config")):
        with suppress(ValueError, KeyError, TypeError):
            cfg = json.loads(mcp_cfg_raw)
            addr_raw = str(cfg["mcpServers"]["forersi"]["env"]["FORERSI_MCP_ADDRESS_FILE"])
    addr_file = Path(addr_raw) if addr_raw else None
    transcript = config_dir / "projects" / "wind-tunnel" / f"{conv_id}.jsonl"
    transcript.parent.mkdir(mode=0o700, parents=True, exist_ok=True)

    if "-p" in args:
        output_fmt = parse_flag(args, "--output-format") or "stream-json"
        prompt_text = sys.stdin.read()
        if output_fmt == "json":
            print(json.dumps({"type": "result", "result": "Verified probe.", "is_error": False}))
            return 0
        print(json.dumps({"type": "system", "subtype": "init", "model": model}), flush=True)
        try:
            outcome = asyncio.run(
                execute_wind_tunnel_turn(
                    harness="claude",
                    profile_dir=config_dir,
                    member_label=display_name,
                    model=model,
                    prompt=prompt_text,
                    mcp_address_file=addr_file,
                )
            )
        except Exception as exc:
            outcome = TurnOutcome(
                error=f"Wind-tunnel Claude turn error: {exc}\n{traceback.format_exc()}"
            )
        append_claude_usage_row(transcript, model=model, prompt_tokens=outcome.prompt_tokens)
        print(
            json.dumps(
                {
                    "type": "assistant",
                    "message": {
                        "model": model,
                        "content": [{"type": "text", "text": outcome.error or "Done."}],
                    },
                }
            ),
            flush=True,
        )
        print(
            json.dumps(
                {
                    "type": "result",
                    "is_error": outcome.error is not None,
                    "result": outcome.error or "Done.",
                }
            ),
            flush=True,
        )
        return 0

    return 2


def append_claude_usage_row(transcript: Path, *, model: str, prompt_tokens: int) -> None:
    """Append one native Claude Code assistant JSONL row with token usage to `transcript`."""
    row = {
        "uuid": str(uuid4()),
        "type": "assistant",
        "message": {
            "id": f"msg_{uuid4().hex[:12]}",
            "role": "assistant",
            "model": model,
            "content": [{"type": "text", "text": "Completed step."}],
            "usage": {
                "input_tokens": prompt_tokens,
                "cache_read_input_tokens": 800,
                "cache_creation_input_tokens": 0,
                "output_tokens": 420,
            },
        },
    }
    with transcript.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
