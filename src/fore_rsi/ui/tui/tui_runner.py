# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Lifecycle coordinator for the native terminal server, workspace pane, and foreground client."""

import asyncio
import os
import signal
import subprocess
from pathlib import Path

from fore_rsi.ui.tui.work_progress.work_progress_runner import ensure_work_progress_pane
from fore_rsi.ui.tui.work_progress.work_progress_runtime import prepare_progress_runtime
from fore_rsi.utils.terminal import run_terminal, terminal_command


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
        self.progress_archive = await prepare_progress_runtime(self.session_name)
        await run_terminal(
            ["server", "start"],
            self.session_name,
            capture_output=True,
            env={**os.environ, "FORE_RSI_SAVED_SESSION": self.session_name} if saved else None,
        )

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
        client = await asyncio.create_subprocess_exec(*command, creationflags=creationflags)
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
