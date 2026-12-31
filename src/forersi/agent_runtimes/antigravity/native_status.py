# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Stdlib-only `agy` status-line hook reporting live state and preserving user status bars."""

import json
import os
import socket
import stat
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

ID_FILE_ENV = "FORERSI_AGY_ID_FILE"
STATUS_FILE_ENV = "FORERSI_AGY_STATUS_FILE"
MCP_ADDRESS_FILE_ENV = "FORERSI_MCP_ADDRESS_FILE"
USER_STATUSLINE_ENV = "FORERSI_AGY_USER_STATUSLINE"
RUNNER_DIR_ENV = "FORERSI_AGY_RUNNER_DIR"
WINDOWS_RUNNER_NAME = "run_agy_python.cmd"
# Standalone hook script (`python -I -S`) cannot import `forersi.utils.paths`.
WINDOWS_TRANSIENT_REPLACE_WINERRORS = frozenset({5, 32})
WINDOWS_REPLACE_RETRY_DELAYS_SECONDS = (0.01, 0.02, 0.04, 0.08, 0.1, 0.15, 0.2, 0.25, 0.3)

__all__ = [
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

    Called by `AntigravityAgentRuntime`. Expands interpreter and script paths from environment
    variables rather than interpolating raw paths into the shell string so directories with spaces
    or shell metacharacters stay safe.
    """
    return {
        "statusLine": {
            "type": "command",
            "command": agy_python_command("FORERSI_AGY_STATUSLINE"),
            "enabled": True,
            "stack_with_default": stack_with_default,
        }
    }


def agy_python_command(script_env_var: str) -> str:
    """Return a shell command invoking `FORERSI_AGY_PYTHON` on the path in `script_env_var`.

    Called by `status_line_settings()` and `AntigravityAgentRuntime.prepare_member_customizations()`.
    On Windows, `agy` dispatches hook and status-line commands through Go's
    `exec.Command("cmd", "/c", command)`, which escapes embedded double quotes into `\\"` that
    `cmd.exe` rejects. Resolving `@run_agy_python.cmd` from `PATH` (prepended by `agy_launch.py`
    via `FORERSI_AGY_RUNNER_DIR`) keeps the command string completely quote-free while preserving
    spaces, parentheses, and special characters in user profile and interpreter paths.
    """
    if os.name == "nt":
        return f"@{WINDOWS_RUNNER_NAME} {script_env_var}"
    return f'exec "$FORERSI_AGY_PYTHON" -I -S -B "${script_env_var}"'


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
        "FORERSI_AGY_PYTHON": sys.executable,
        "FORERSI_AGY_STATUSLINE": str(staged_statusline),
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
    records `status.json` (including pre-turn `idle` frames where `conversation_id` is still
    empty), persists `<member>.id` once allocated, reports session identity to
    `forersi-terminal`, posts live state to `/status`, and pipes `raw` `stdin` through
    `FORERSI_AGY_USER_STATUSLINE` when the user configured a custom status-line script.
    """
    raw = sys.stdin.buffer.read()
    if not raw.strip():
        return
    state = json.loads(raw)
    if not isinstance(state, dict):
        return

    conversation_id = str(state.get("conversation_id") or "")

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
    raw_subagents = state.get("subagents")
    if isinstance(raw_subagents, list):
        terminal_sub_states = {"completed", "done", "failed", "cancelled", "canceled", "errored"}
        snapshot["active_subagents"] = sum(
            1
            for sub in raw_subagents
            if isinstance(sub, dict)
            and str(sub.get("status") or "").strip().lower() not in terminal_sub_states
        )

    status_path = Path(raw_status) if (raw_status := os.environ.get(STATUS_FILE_ENV)) else None
    previous_snapshot = _read_json_file(status_path) if status_path is not None else None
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
        from forersi.utils.paths import stage_runtime_asset

        return stage_runtime_asset(source, "antigravity")
    except ImportError:
        return source


def stage_windows_runner(directory: Path) -> Path:
    """Atomically ensure the Windows batch launcher `run_agy_python.cmd` exists in `directory`."""
    runner_path = directory / WINDOWS_RUNNER_NAME
    content = (
        "@echo off\r\n"
        '"%FORERSI_AGY_PYTHON%" -I -S -B -c '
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
        with NamedTemporaryFile(dir=directory, mode="wb", delete=False) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(content)
        with suppress(PermissionError):
            _replace_path(temporary_path, runner_path)
    finally:
        if temporary_path is not None:
            with suppress(OSError):
                temporary_path.unlink(missing_ok=True)
    return runner_path


STATUS_HEARTBEAT_INTERVAL_SECONDS = 1.5
SETTLED_SILENCE_AFTER_SECONDS = 3.5


def _read_json_file(path: Path) -> dict[str, object] | None:
    """Read `path` as a JSON object when present (stdlib-only for standalone `-I -S` hook)."""
    try:
        parsed = json.loads(path.read_bytes())
    except (FileNotFoundError, OSError, ValueError):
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
            if 0.0 <= (now - last_post) < STATUS_HEARTBEAT_INTERVAL_SECONDS:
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
    """Report `(pane_id, conversation_id, transcript_path)` to `forersi-terminal` only when changed."""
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
    write_atomic_text(path, json.dumps(payload))


def persist_id_file(path: Path, conversation_id: str) -> None:
    """Write `conversation_id` to `path` only when absent or changed."""
    desired = conversation_id + "\n"
    try:
        if path.is_file() and path.read_text(encoding="utf-8") == desired:
            return
    except OSError:
        pass
    write_atomic_text(path, desired)


def write_atomic_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 `text` to `path` with `0700`/`0600` permissions."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with NamedTemporaryFile(
            dir=path.parent, mode="w", encoding="utf-8", delete=False
        ) as output:
            temporary_path = Path(output.name)
            output.write(text)
        os.chmod(temporary_path, 0o600)
        _replace_path(temporary_path, path)
    finally:
        if temporary_path is not None:
            with suppress(OSError):
                temporary_path.unlink(missing_ok=True)


def _replace_path(source: Path, destination: Path) -> None:
    """Atomically replace `destination` with `source` (stdlib-only retry for standalone `-I -S` hook)."""
    for retry_delay in (*WINDOWS_REPLACE_RETRY_DELAYS_SECONDS, None):
        try:
            source.replace(destination)
            return
        except OSError as error:
            if (
                os.name != "nt"
                or getattr(error, "winerror", None) not in WINDOWS_TRANSIENT_REPLACE_WINERRORS
                or retry_delay is None
            ):
                raise
            try:
                is_type_mismatch = stat.S_ISDIR(source.stat().st_mode) != stat.S_ISDIR(
                    destination.stat().st_mode
                )
            except OSError:
                is_type_mismatch = False
            if is_type_mismatch:
                raise
            time.sleep(retry_delay)


def report_herdr_session(conversation_id: str, transcript_path: str) -> bool:
    """Report the active Antigravity conversation ID to `forersi-terminal` on POSIX sockets."""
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
