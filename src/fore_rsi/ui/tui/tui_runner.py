# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Lifecycle coordinator for the native terminal server, workspace pane, and foreground client."""

import asyncio
import os
import signal
import subprocess
import tomllib
from collections.abc import Mapping
from pathlib import Path

from fore_rsi.config import user_config_dir, user_state_dir
from fore_rsi.ui.tui.work_progress.work_progress_runner import ensure_work_progress_pane
from fore_rsi.ui.tui.work_progress.work_progress_runtime import prepare_progress_runtime
from fore_rsi.utils.terminal import run_terminal, terminal_command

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
    """Start the native terminal server, mount `Work progress`, and attach the foreground client.

    Instantiated by `fore_rsi.main.main` for both newly launched workflows (`saved=False`) and
    reopened historical sessions (`saved=True`).

    Terminal startup & client attachment flow:
        start_server(saved)
            --> prepare_progress_runtime(session_name) (stages macOS `.pyz` archive when needed)
            --> `server start` (sets `FORE_RSI_SAVED_SESSION` when `saved=True` to skip CLI replay)
        prepare()
            --> ensure_work_progress_pane() --> returns shared `workspace_id` for workflow agents
        run(progress)
            --> spawn foreground `client --fore-rsi [--progress]`
                +-- exit 0   (operator detached via Ctrl+B, q) --> return False (keep session running)
                +-- exit 130 (operator pressed Ctrl+C)         --> return True  (caller stops session)
    """

    def __init__(self, session_name: str) -> None:
        """Bind `session_name` without starting a terminal server or foreground client."""
        self.session_name = session_name
        self.progress_archive: Path | None = None

    async def start_server(self, *, saved: bool = False) -> None:
        """Prepare the progress runtime archive and ensure the session's terminal server is running.

        Called by `sessions.host.resume_existing_workflow` (`saved=True` for read-only attach) and
        `sessions.host.run_new_workflow` (`saved=False`). Passing `FORE_RSI_SAVED_SESSION`
        suppresses automatic command replay when opening an archived session only to browse
        `Work progress`.
        """
        progress_archive, _ = await asyncio.gather(
            prepare_progress_runtime(self.session_name),
            run_terminal(
                ["server", "start"],
                self.session_name,
                # A detached Windows server can inherit pipe handles; startup only needs its exit code.
                env=sanitized_terminal_env(
                    extra={"FORE_RSI_SAVED_SESSION": self.session_name} if saved else None
                ),
            ),
        )
        self.progress_archive = progress_archive

    async def prepare(self) -> str:
        """Ensure the `Work progress` pane exists and return its `workspace_id`.

        Called before launching the detached workflow host or attaching to a saved session so all
        agent panes join the same workspace as `Work progress`.
        """
        return await ensure_work_progress_pane(self.session_name, self.progress_archive)

    async def run(self, *, progress: bool = False, live: bool = True) -> bool:
        """Attach the interactive terminal client; return `True` on `Ctrl+C` stop, `False` on detach.

        Called by `fore_rsi.main.main`. Passes `--archived` when reopening a finished session so
        `Ctrl+C` exits immediately without requiring a second `Ctrl+C` press. On cancellation,
        signals the native client so it restores raw TTY modes cleanly.
        """
        arguments = ["client", "--fore-rsi"]
        if progress:
            arguments.append("--progress")
        if not live:
            arguments.append("--archived")
        command = terminal_command(arguments, self.session_name)
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        client = await asyncio.create_subprocess_exec(
            *command,
            env=sanitized_terminal_env(),
            creationflags=creationflags,
        )
        try:
            returncode = await client.wait()
            if returncode not in (0, 130):
                raise subprocess.CalledProcessError(returncode, command)
            return returncode == 130
        finally:
            if client.returncode is None:
                if os.name == "nt":
                    client.send_signal(signal.CTRL_BREAK_EVENT)
                else:
                    client.terminate()
            await client.wait()


def inside_fore_rsi_pane() -> bool:
    """Return `True` when the current process runs inside a `fore-rsi-terminal` pane.

    Called by `nested_fore_rsi_blocked` and `sanitized_terminal_env` so standalone `herdr`
    multiplexer shells are distinguished from nested `fore-rsi` workspace panes.
    """
    if os.environ.get("HERDR_ENV") != "1":
        return False
    socket_path = os.environ.get("HERDR_SOCKET_PATH")
    if not socket_path:
        return False
    try:
        return Path(socket_path).resolve().is_relative_to(user_state_dir().resolve())
    except OSError:
        return False


def nested_fore_rsi_blocked() -> bool:
    """Return `True` when opening an interactive workspace inside an existing ForeRSI pane is disallowed.

    Called by `fore_rsi.main.main` before starting terminal servers or detached workflow hosts so
    accidental nested launches fail cleanly without leaving orphan background processes.
    """
    if not inside_fore_rsi_pane():
        return False
    config_file = user_config_dir() / "config.toml"
    if config_file.is_file():
        try:
            parsed = tomllib.loads(config_file.read_text(encoding="utf-8"))
            experimental = parsed.get("experimental")
            if isinstance(experimental, dict) and experimental.get("allow_nested") is True:
                return False
        except (OSError, tomllib.TOMLDecodeError):
            pass
    return True


def sanitized_terminal_env(*, extra: Mapping[str, str] | None = None) -> dict[str, str] | None:
    """Strip outer standalone `herdr` and host-agent markers while preserving `SSH_AUTH_SOCK` and ForeRSI state.

    Called by `TuiRunner.start_server`, `TuiRunner.run`, and `sessions.host.start_interactive_host`
    so launching `fore-rsi` from an outer `herdr` terminal or Antigravity shell neither triggers
    false nested-session errors nor leaks outer session IDs or `TERM=dumb` into child panes.
    """
    inside = inside_fore_rsi_pane()
    strip_outer_herdr = not inside and any(key in os.environ for key in OUTER_MULTIPLEXER_ENV_VARS)
    strip_outer_agent = any(key.startswith(OUTER_AGENT_HOST_ENV_PREFIX) for key in os.environ)
    dumb_term = os.environ.get("TERM") in (None, "", "dumb")
    if not strip_outer_herdr and not strip_outer_agent and not dumb_term and not extra:
        return None
    env = {
        key: value
        for key, value in os.environ.items()
        if (inside or key not in OUTER_MULTIPLEXER_ENV_VARS)
        and not key.startswith(OUTER_AGENT_HOST_ENV_PREFIX)
    }
    if dumb_term:
        env["TERM"] = "xterm-256color"
    if extra:
        env.update(extra)
    return env
