# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Lifecycle coordinator for the native terminal server, workspace pane, and foreground client."""

from __future__ import annotations

import asyncio
import os
import signal
import stat
import subprocess
import tomllib
from collections.abc import Mapping
from pathlib import Path

from forersi.config import Config, user_config_dir, user_state_dir
from forersi.ui.tui.work_progress.runner import ensure_work_progress_pane
from forersi.ui.tui.work_progress.runtime import prepare_progress_runtime
from forersi.utils.terminal import (
    call_terminal_rpc,
    is_forersi_socket_path,
    run_terminal,
    terminal_command,
    terminal_executable,
    terminal_session_snapshot,
    terminal_socket_path,
)

__all__ = [
    "TuiRunner",
    "active_terminal_session_name",
    "inside_forersi_pane",
    "nested_forersi_blocked",
    "sanitized_terminal_env",
]

OUTER_MULTIPLEXER_ENV_VARS = (
    "HERDR_ENV",
    "HERDR_AGENT",
    "HERDR_SESSION",
    "HERDR_SOCKET_PATH",
    "HERDR_BIN_PATH",
    "HERDR_WORKSPACE_ID",
    "HERDR_TAB_ID",
    "HERDR_PANE_ID",
)
OUTER_AGENT_HOST_ENV_PREFIX = "ANTIGRAVITY_"


class TuiRunner:
    """Start the native terminal server, mount `Work progress`, and attach the foreground client."""

    def __init__(self, session_name: str) -> None:
        self.session_name = session_name
        self.progress_archive: Path | None = None

    async def start_server(self, *, saved: bool = False) -> None:
        socket_path = terminal_socket_path(self.session_name)
        if await call_terminal_rpc(self.session_name, "ping") is not None:
            if not await _should_bounce_idle_stale_server(self.session_name, socket_path):
                self.progress_archive = await prepare_progress_runtime(
                    self.session_name,
                    known_session_dir=user_state_dir() / "sessions" / self.session_name,
                    server_running=True,
                )
                return
            await run_terminal(
                ["session", "stop"],
                self.session_name,
                env=sanitized_terminal_env(strip_forersi_pane=True),
            )

        self.progress_archive, _ = await asyncio.gather(
            prepare_progress_runtime(self.session_name),
            run_terminal(
                ["server", "start"],
                self.session_name,
                env=sanitized_terminal_env(
                    extra=({"FORERSI_SAVED_SESSION": self.session_name} if saved else None),
                    strip_forersi_pane=True,
                ),
            ),
        )

    async def prepare(self) -> str:
        return await ensure_work_progress_pane(self.session_name, self.progress_archive)

    async def run(self, *, progress: bool = False, live: bool = True) -> bool:
        args = [
            "client",
            "--forersi",
            *(["--progress"] if progress else []),
            *(["--archived"] if not live else []),
        ]
        cmd = terminal_command(args, self.session_name)
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        client = await asyncio.create_subprocess_exec(
            *cmd, env=sanitized_terminal_env(), creationflags=flags
        )
        try:
            rc = await client.wait()
            if rc not in (0, 130):
                raise subprocess.CalledProcessError(rc, cmd)
            return rc == 130
        finally:
            if client.returncode is None:
                if os.name == "nt":
                    client.send_signal(signal.CTRL_BREAK_EVENT)
                else:
                    client.terminate()
            await client.wait()


def inside_forersi_pane() -> bool:
    sock = os.environ.get("HERDR_SOCKET_PATH")
    return os.environ.get("HERDR_ENV") == "1" and bool(sock) and is_forersi_socket_path(Path(sock))


def active_terminal_session_name(fallback_session_name: str) -> str:
    if explicit := (os.environ.get("HERDR_SESSION") or "").strip():
        return explicit
    if sock_raw := (os.environ.get("HERDR_SOCKET_PATH") or "").strip():
        sock, root = Path(sock_raw), user_state_dir() / "sessions"
        if sock.parent.parent == root and sock.parent.name:
            return sock.parent.name
        try:
            rsock = sock.resolve()
            if rsock.parent.parent == root.resolve() and rsock.parent.name:
                return rsock.parent.name
        except OSError:
            pass
    return fallback_session_name


def nested_forersi_blocked() -> bool:
    if not inside_forersi_pane():
        return False
    cfg = user_config_dir() / "config.toml"
    if cfg.is_file():
        try:
            exp = tomllib.loads(cfg.read_text(encoding="utf-8")).get("experimental")
            if isinstance(exp, dict) and exp.get("allow_nested") is True:
                return False
        except (OSError, tomllib.TOMLDecodeError):
            pass
    return True


def sanitized_terminal_env(
    *, extra: Mapping[str, str] | None = None, strip_forersi_pane: bool = False
) -> dict[str, str] | None:
    inside = inside_forersi_pane()
    strip_herdr = (strip_forersi_pane or not inside) and any(
        k in os.environ for k in OUTER_MULTIPLEXER_ENV_VARS
    )
    strip_agent = any(k.startswith(OUTER_AGENT_HOST_ENV_PREFIX) for k in os.environ)
    dumb_term = os.environ.get("TERM") in (None, "", "dumb")
    if not strip_herdr and not strip_agent and not dumb_term and not extra:
        return None
    env = {
        k: v
        for k, v in os.environ.items()
        if ((inside and not strip_forersi_pane) or k not in OUTER_MULTIPLEXER_ENV_VARS)
        and not k.startswith(OUTER_AGENT_HOST_ENV_PREFIX)
    }
    if dumb_term:
        env["TERM"] = "xterm-256color"
    if extra:
        env.update(extra)
    return env


async def _should_bounce_idle_stale_server(session_name: str, socket_path: Path) -> bool:
    if os.name == "nt":
        return False
    try:
        sock_stat = socket_path.stat()
        if not stat.S_ISSOCK(sock_stat.st_mode):
            return False
        exe_stat = terminal_executable().stat()
        if max(exe_stat.st_mtime_ns, exe_stat.st_ctime_ns) <= sock_stat.st_mtime_ns:
            return False
    except OSError:
        return False
    snap = await terminal_session_snapshot(session_name)
    if not isinstance(snap, Mapping):
        return False
    clients = snap.get("attached_clients")
    if isinstance(clients, int) and not isinstance(clients, bool) and clients > 0:
        return False
    panes = snap.get("panes")
    if not isinstance(panes, list):
        return False
    return all(
        str(e.get("managed_key") or e.get("key") or "").strip() == Config.WORK_PROGRESS_PANE_KEY
        for e in panes
        if isinstance(e, Mapping) and not bool(e.get("dormant"))
    )
