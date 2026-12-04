# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Stdlib-only `agy` status-line hook reporting live state and preserving user status bars."""

import json
import os
import socket
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

FORK_FOOTER_ENV = "FORE_RSI_AGY_FORK_FOOTER"
ID_FILE_ENV = "FORE_RSI_AGY_ID_FILE"
STATUS_FILE_ENV = "FORE_RSI_AGY_STATUS_FILE"
MCP_ADDRESS_FILE_ENV = "FORE_RSI_MCP_ADDRESS_FILE"
USER_STATUSLINE_ENV = "FORE_RSI_AGY_USER_STATUSLINE"
RUNNER_DIR_ENV = "FORE_RSI_AGY_RUNNER_DIR"
WINDOWS_RUNNER_NAME = "run_agy_python.cmd"

__all__ = [
    "FORK_FOOTER_ENV",
    "ID_FILE_ENV",
    "MCP_ADDRESS_FILE_ENV",
    "RUNNER_DIR_ENV",
    "STATUS_FILE_ENV",
    "USER_STATUSLINE_ENV",
    "agy_python_command",
    "report_status",
    "stage_agy_script",
    "stage_windows_runner",
    "status_line_environment",
    "status_line_settings",
]


def status_line_settings(*, stack_with_default: bool = False) -> dict[str, object]:
    """Return `--settings` JSON configuring `agy` to run this module as its status-line command.

    Called by `AntigravityAgentRuntime` and `native_fork.fork_conversation()`. Expands interpreter
    and script paths from environment variables rather than interpolating raw paths into the shell
    string so directories with spaces or shell metacharacters stay safe.
    """
    return {
        "statusLine": {
            "type": "command",
            "command": agy_python_command("FORE_RSI_AGY_STATUSLINE"),
            "enabled": True,
            "stack_with_default": stack_with_default,
        }
    }


def agy_python_command(script_env_var: str) -> str:
    """Return a shell command invoking `FORE_RSI_AGY_PYTHON` on the path in `script_env_var`.

    Called by `status_line_settings()` and `AntigravityAgentRuntime.prepare_member_customizations()`.
    On Windows, `agy` dispatches hook and status-line commands through Go's
    `exec.Command("cmd", "/c", command)`, which escapes embedded double quotes into `\\"` that
    `cmd.exe` rejects. Resolving `@run_agy_python.cmd` from `PATH` (prepended by `agy_launch.py`
    via `FORE_RSI_AGY_RUNNER_DIR`) keeps the command string completely quote-free while preserving
    spaces, parentheses, and special characters in user profile and interpreter paths.
    """
    if os.name == "nt":
        return f"@{WINDOWS_RUNNER_NAME} {script_env_var}"
    return f'exec "$FORE_RSI_AGY_PYTHON" -I -S "${script_env_var}"'


def status_line_environment(
    path: Path,
    *,
    id_file: Path | None = None,
    mcp_address_file: Path | None = None,
    user_statusline: str | None = None,
) -> dict[str, str]:
    """Return environment variables binding `status_line_settings()` to member files and routes."""
    staged_statusline = stage_agy_script("native_status.py")
    environment = {
        "FORE_RSI_AGY_PYTHON": sys.executable,
        "FORE_RSI_AGY_STATUSLINE": str(staged_statusline),
        STATUS_FILE_ENV: str(path.resolve()),
    }
    if os.name == "nt":
        runner_path = stage_windows_runner(staged_statusline.parent)
        environment[RUNNER_DIR_ENV] = str(runner_path.parent)
    if id_file is not None:
        environment[ID_FILE_ENV] = str(id_file.resolve())
    if mcp_address_file is not None:
        environment[MCP_ADDRESS_FILE_ENV] = str(mcp_address_file.resolve())
    if user_statusline:
        environment[USER_STATUSLINE_ENV] = user_statusline
    return environment


def report_status() -> None:
    """Read `agy` status JSON on `stdin`, report member telemetry, and render any user status bar.

    Executed via `python -I -S native_status.py` whenever `agy` refreshes its status bar:
      - In `/fork` PTY mode (`FORE_RSI_AGY_FORK_FOOTER` set), waits for a bound `conversation_id`,
        writes `status.json`, and prints `<nonce>:<conversation_id>`.
      - In live member pane mode, records `status.json` (including pre-turn `idle` frames where
        `conversation_id` is still empty), persists `<member>.id` once allocated, reports session
        identity to `fore-rsi-terminal`, posts live state to `/status`, and pipes `raw` `stdin`
        through `FORE_RSI_AGY_USER_STATUSLINE` when the user configured a custom status-line script.
    """
    raw = sys.stdin.buffer.read()
    if not raw.strip():
        return
    state = json.loads(raw)
    if not isinstance(state, dict):
        return

    conversation_id = str(state.get("conversation_id") or "")
    footer = os.environ.get(FORK_FOOTER_ENV)
    if footer and not conversation_id:
        return

    cost_obj = state.get("cost")
    total_usd = (
        float(cost_obj["total_usd"])
        if isinstance(cost_obj, dict) and isinstance(cost_obj.get("total_usd"), int | float)
        else None
    )
    snapshot: dict[str, object] = {
        "conversation_id": conversation_id,
        "transcript_path": str(state.get("transcript_path") or ""),
        "agent_state": str(state.get("agent_state") or ""),
        "tool_confirmation_pending": bool(state.get("tool_confirmation_pending", False)),
        "pending_input_count": int(state.get("pending_input_count", 0) or 0),
    }
    model = state.get("model")
    if isinstance(model, dict):
        snapshot["model"] = model.get("id")
        snapshot["effort"] = model.get("effort")
    if total_usd is not None:
        snapshot["cost_usd"] = total_usd

    status_path = Path(raw_status) if (raw_status := os.environ.get(STATUS_FILE_ENV)) else None
    previous_snapshot = read_existing_json(status_path) if status_path is not None else None
    snapshot_changed = snapshot != previous_snapshot

    if status_path is not None and snapshot_changed:
        atomic_write_json(status_path, snapshot)

    if conversation_id:
        if id_file := os.environ.get(ID_FILE_ENV):
            persist_id_file(Path(id_file), conversation_id)
        report_herdr_session_if_changed(
            conversation_id,
            str(snapshot["transcript_path"]),
            marker_base=status_path,
        )

    if (address_file := os.environ.get(MCP_ADDRESS_FILE_ENV)) and should_post_status(
        status_path, snapshot_changed
    ):
        post_status_snapshot(Path(address_file), snapshot)

    if footer:
        print(f"{footer}:{conversation_id}")
        return

    if user_command := os.environ.get(USER_STATUSLINE_ENV, "").strip():
        expanded = os.path.expanduser(user_command)
        try:
            completed = subprocess.run(
                expanded,
                shell=True,
                input=raw,
                capture_output=True,
                timeout=4.0,
                check=False,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            if completed.returncode == 0 and completed.stdout:
                sys.stdout.buffer.write(completed.stdout)
                sys.stdout.buffer.flush()
        except (OSError, subprocess.SubprocessError):
            pass


def stage_agy_script(filename: str) -> Path:
    """Copy stdlib helper `filename` into `user_state_dir()/runtime-assets/antigravity/`."""
    source = Path(__file__).resolve().with_name(filename)
    try:
        from fore_rsi.utils.paths import stage_runtime_asset

        return stage_runtime_asset(source, "antigravity")
    except ImportError:
        return source


def stage_windows_runner(directory: Path) -> Path:
    """Atomically ensure the Windows batch launcher `run_agy_python.cmd` exists in `directory`."""
    runner_path = directory / WINDOWS_RUNNER_NAME
    content = (
        "@echo off\r\n"
        '"%FORE_RSI_AGY_PYTHON%" -I -S -c '
        '"import os, runpy, sys; script = os.environ[sys.argv[1]]; '
        "sys.argv = [script]; runpy.run_path(script, run_name='__main__')\" %~1\r\n"
    ).encode("ascii")
    try:
        if runner_path.is_file() and runner_path.read_bytes() == content:
            return runner_path
    except OSError:
        pass
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with NamedTemporaryFile(
            dir=directory, mode="wb", delete_on_close=False
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(content)
            temporary.close()
            with suppress(PermissionError):
                os.replace(temporary_path, runner_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return runner_path


STATUS_HEARTBEAT_INTERVAL_SECONDS = 1.5
SETTLED_SILENCE_AFTER_SECONDS = 3.5


def read_existing_json(path: Path) -> dict[str, object] | None:
    """Read `path` as a JSON object when present, returning `None` on missing or corrupt files."""
    if not path.is_file():
        return None
    try:
        parsed = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def should_post_status(status_path: Path | None, snapshot_changed: bool) -> bool:
    """Post immediately on transitions and once after settling, then go silent while unchanged."""
    if status_path is None:
        return True
    stamp_path = status_path.with_name(f"{status_path.name}.post")
    now = time.time()
    if not snapshot_changed:
        try:
            last_post = stamp_path.stat().st_mtime
            last_change = status_path.stat().st_mtime
            if (now - last_post) < STATUS_HEARTBEAT_INTERVAL_SECONDS:
                return False
            if (last_post - last_change) >= SETTLED_SILENCE_AFTER_SECONDS:
                return False
        except OSError:
            pass
    with suppress(OSError):
        stamp_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        stamp_path.touch(mode=0o600, exist_ok=True)
        os.utime(stamp_path, (now, now))
    return True


def report_herdr_session_if_changed(
    conversation_id: str,
    transcript_path: str,
    *,
    marker_base: Path | None,
) -> None:
    """Report `(pane_id, conversation_id, transcript_path)` to `fore-rsi-terminal` only when changed."""
    pane_id = os.environ.get("HERDR_PANE_ID", "").strip()
    desired = f"{pane_id}\t{conversation_id}\t{transcript_path}\n"
    marker = marker_base.with_name(f"{marker_base.name}.herdr") if marker_base is not None else None
    if marker is not None:
        try:
            if marker.is_file() and marker.read_text(encoding="utf-8") == desired:
                return
        except OSError:
            pass
    if report_herdr_session(conversation_id, transcript_path) and marker is not None:
        with suppress(OSError):
            persist_id_file(marker, desired.rstrip("\n"))


def atomic_write_json(path: Path, payload: dict[str, object]) -> None:
    """Atomically write `payload` to `path` via a sibling temporary file."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=path.parent, mode="w", encoding="utf-8", delete_on_close=False
    ) as output:
        json.dump(payload, output)
        output.close()
        os.chmod(output.name, 0o600)
        os.replace(output.name, path)


def persist_id_file(path: Path, conversation_id: str) -> None:
    """Write `conversation_id` to `path` only when absent or changed."""
    desired = conversation_id + "\n"
    try:
        if path.is_file() and path.read_text(encoding="utf-8") == desired:
            return
    except OSError:
        pass
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=path.parent, mode="w", encoding="utf-8", delete_on_close=False
    ) as output:
        output.write(desired)
        output.close()
        os.chmod(output.name, 0o600)
        os.replace(output.name, path)


def report_herdr_session(conversation_id: str, transcript_path: str) -> bool:
    """Report the active Antigravity conversation ID to `fore-rsi-terminal` on POSIX sockets."""
    if os.environ.get("HERDR_ENV") != "1" or not hasattr(socket, "AF_UNIX"):
        return False
    socket_path = os.environ.get("HERDR_SOCKET_PATH", "").strip()
    pane_id = os.environ.get("HERDR_PANE_ID", "").strip()
    if not socket_path or not pane_id:
        return False
    seq = time.time_ns()
    params: dict[str, object] = {
        "pane_id": pane_id,
        "source": "herdr:antigravity_cli",
        "agent": "agy",
        "seq": seq,
        "agent_session_id": conversation_id,
    }
    if transcript_path:
        params["agent_session_path"] = transcript_path
    request = json.dumps(
        {
            "id": f"herdr:antigravity_cli:{seq}",
            "method": "pane.report_agent_session",
            "params": params,
        }
    )
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.settimeout(0.3)
            client.connect(socket_path)
            client.sendall((request + "\n").encode("utf-8"))
            client.recv(4096)
            return True
    except OSError:
        return False


def post_status_snapshot(address_file: Path, snapshot: dict[str, object]) -> None:
    """Best-effort POST of `snapshot` to the workflow member's loopback `/status` endpoint."""
    with suppress(OSError, ValueError):
        address = urlsplit(address_file.read_text(encoding="utf-8").strip())
        if address.scheme != "http" or address.hostname != "127.0.0.1" or address.port is None:
            return
        capability_root = address.path.rsplit("/", 1)[0]
        url = f"http://127.0.0.1:{address.port}{capability_root}/status"
        request = Request(
            url,
            data=json.dumps(snapshot).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with build_opener(ProxyHandler({})).open(request, timeout=0.4) as reply:
            reply.read()


if __name__ == "__main__":
    report_status()
