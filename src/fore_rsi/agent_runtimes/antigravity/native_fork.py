# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Headless PTY driver executing Antigravity's native `/fork` command on an unlocked seed."""

import asyncio
import json
import os
import selectors
import signal
import sys
import time
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory

import psutil
import pyte

from .native_status import (
    FORK_FOOTER_ENV,
    stage_agy_script,
    status_line_environment,
    status_line_settings,
)

if os.name == "nt":
    from winpty import PtyProcess
else:
    from ptyprocess import PtyProcessUnicode as PtyProcess

AUTH_SETTLE_TIMEOUT_SECONDS = 15.0


async def fork_conversation(
    executable: Path,
    parent_id: str,
    *,
    working_directory: Path,
    environment: dict[str, str],
) -> str:
    """Open `parent_id` in a private PTY, execute `/fork`, close `agy`, and return the child UUID.

    Called by `AntigravityAgentRuntime.fork_from()` on an immutable snapshot or closed seed.

    Safe `/fork` PTY handshake (90s deadline):
        spawn `agy --conversation <parent_id> --dangerously-skip-permissions` with status reporter
            --> `wait_for_parent`: confirm status == idle, `conversation_id == parent_id`, active `>` composer
            --> write `"/fork"` (without Enter so modal trust/permission dialogs cannot be accepted)
            --> `wait_for_draft`: verify rendered composer contains exact `"/fork"`
            --> write `"\\r"` --> `wait_for_child`: wait for new idle `conversation_id != parent_id`
            --> write `"\\x04\\x04"` (double Ctrl+D) --> drain until exit status 0 --> return `child_id`
    """
    with (
        TemporaryDirectory(prefix="fore-rsi-agy-fork-") as directory,
        selectors.DefaultSelector() as reader,
    ):
        report = Path(directory) / "status.json"
        settings = status_line_settings(stack_with_default=False) | {
            "editorMode": "default",
            "colorScheme": "dark",
            "artifactReviewPolicy": "always-proceed",
        }
        if (
            environment.get("GEMINI_API_KEY")
            and environment.get("AGY_ADC_AUTH", "").lower() != "true"
        ):
            settings["modelProvider"] = "gemini"
        command = [
            sys.executable,
            "-I",
            "-S",
            str(stage_agy_script("agy_launch.py")),
            "",
            str(executable),
            "--dangerously-skip-permissions",
            "--conversation",
            parent_id,
            "--settings",
            json.dumps(settings),
        ]
        footer = report.parent.name
        clean_environment = {
            key: value
            for key, value in environment.items()
            if not key.startswith("ANTIGRAVITY_")
        }
        # Force `TERM=vt100` for this private PTY even when the detached host runs with `TERM=dumb`.
        terminal_environment = (
            clean_environment
            | status_line_environment(report)
            | {FORK_FOOTER_ENV: footer, "TERM": "vt100"}
        )
        process = PtyProcess.spawn(
            command,
            cwd=str(working_directory),
            env=terminal_environment,
            dimensions=(40, 120),
        )
        try:
            reader.register(process.fileno(), selectors.EVENT_READ)
            terminal = ForkTerminal(process, report, footer, reader)
            async with asyncio.timeout(90):
                await terminal.wait_for_parent(parent_id)
                # Pressing Enter blindly could accept a permission or workspace-trust dialog;
                # type `/fork` first and verify it landed in the composer before sending `\r`.
                process.write("/fork")
                await terminal.wait_for_draft(parent_id)
                process.write("\r")
                child_id = await terminal.wait_for_child(parent_id)
                # Double Ctrl+D exits `agy` cleanly from an idle composer without starting a turn.
                process.write("\x04\x04")
                while process.isalive():
                    terminal.drain_output()
                    await asyncio.sleep(0.05)
                if process.exitstatus != 0:
                    raise RuntimeError(
                        f"Antigravity did not exit cleanly after forking {child_id}."
                    )
                return child_id
        except TimeoutError as error:
            raise RuntimeError(
                "Antigravity did not complete its native /fork. "
                "Check CLI authentication and workspace trust."
            ) from error
        finally:
            close_fork_pty(process)


class ForkTerminal:
    """Virtual VT100 screen (`pyte`) paired with `native_status.py` JSON snapshots for `/fork`."""

    def __init__(
        self,
        process: PtyProcess,
        report: Path,
        footer: str,
        reader: selectors.BaseSelector,
    ) -> None:
        """Attach a `pyte.Screen` matching `process` dimensions and bind status `report`."""
        self.process = process
        self.report = report
        self.footer = footer
        self.reader = reader
        rows, columns = process.getwinsize()
        self.screen = pyte.Screen(columns, rows)
        self.screen.write_process_input = process.write
        self.stream = pyte.Stream(self.screen)
        self.auth_started_at: float | None = None

    async def wait_for_parent(self, parent_id: str) -> None:
        """Wait until `parent_id` is open, idle, and showing an active `>` composer box."""
        while True:
            state = await self.next_status()
            if state.get("agent_state") == "idle" and state.get("conversation_id"):
                if state["conversation_id"] != parent_id:
                    raise RuntimeError(
                        "Antigravity resumed a different conversation instead of the requested fork source."
                    )
                if self.active_draft(parent_id) is not None:
                    return

    async def wait_for_draft(self, parent_id: str) -> None:
        """Wait until `parent_id`'s composer box renders the exact draft `"/fork"`."""
        while True:
            state = await self.next_status()
            if state.get("conversation_id") != parent_id:
                raise RuntimeError(
                    "Antigravity switched away from the fork source before /fork was submitted."
                )
            if state.get("agent_state") == "idle" and self.active_draft(parent_id) == "/fork":
                return

    async def wait_for_child(self, parent_id: str) -> str:
        """Wait until `/fork` switches the TUI to a new idle conversation with an active composer."""
        while True:
            state = await self.next_status()
            active = state.get("conversation_id")
            if (
                state.get("agent_state") == "idle"
                and isinstance(active, str)
                and active
                and active != parent_id
                and self.active_draft(active) is not None
            ):
                return active

    async def next_status(self) -> dict[str, object]:
        """Advance the PTY screen and read the latest `status.json` snapshot from `native_status`."""
        await asyncio.sleep(0.05)
        self.drain_output()
        if not self.process.isalive():
            raise RuntimeError(
                f"Antigravity exited before completing /fork (status {self.process.exitstatus})."
            )
        rows = [row.strip() for row in self.screen.display]
        if "Do you trust the contents of this project?" in rows or (
            "Welcome to Antigravity CLI!" in rows
            and any(row.startswith("Choose your color scheme:") for row in rows)
        ):
            raise RuntimeError(
                "Antigravity needs first-run or workspace-trust setup for this directory. "
                "Run 'agy' once in the working directory and approve workspace trust."
            )
        try:
            state = json.loads(self.report.read_bytes())
        except (FileNotFoundError, json.JSONDecodeError):
            return {}
        if state["tool_confirmation_pending"] or state["pending_input_count"]:
            raise RuntimeError(
                "Antigravity cannot fork this conversation unattended; "
                "check its authentication and pending input."
            )
        if state["agent_state"] == "authenticating":
            if self.auth_started_at is None:
                self.auth_started_at = time.monotonic()
            if time.monotonic() - self.auth_started_at < AUTH_SETTLE_TIMEOUT_SECONDS:
                return {}
            raise RuntimeError(
                "Antigravity cannot fork this conversation unattended; "
                "check its authentication and pending input."
            )
        self.auth_started_at = None
        if state["agent_state"] == "error":
            raise RuntimeError(
                "Antigravity cannot fork this conversation unattended; "
                "check its authentication and pending input."
            )
        return state

    def active_draft(self, conversation_id: str) -> str | None:
        """Extract single-line composer text above the `footer:conversation_id` status row.

        Verifies that the bottom-most non-empty screen line carries this invocation's nonce footer
        and that the composer immediately above it is framed by horizontal `─` rules, preventing
        menus or modal prompts from being mistaken for an active prompt box.
        """
        rows = [row.strip() for row in self.screen.display]
        while rows and not rows[-1]:
            rows.pop()
        if len(rows) < 4 or f"{self.footer}:{conversation_id}" not in rows[-1]:
            return None
        bottom = next(
            (row for row in range(len(rows) - 2, 1, -1) if set(rows[row]) == {"─"}),
            None,
        )
        if bottom is None or set(rows[bottom - 2]) != {"─"} or not rows[bottom - 1].startswith(">"):
            return None
        return rows[bottom - 1][1:].removeprefix(" ")

    def drain_output(self) -> None:
        """Non-blockingly feed all readable PTY chunks into `self.stream` (`pyte.Screen`)."""
        while self.reader.select(0):
            try:
                output = self.process.read(65536)
            except EOFError:
                return
            if not output:
                return
            self.stream.feed(output)


def close_fork_pty(process: PtyProcess) -> None:
    """Close `process` and terminate any surviving detached child session (`agy_launch.py` child)."""
    descendants: list[psutil.Process] = []
    if process.pid is not None:
        with suppress(psutil.Error):
            descendants = psutil.Process(process.pid).children(recursive=True)
    process.close(force=True)
    for child in descendants:
        with suppress(psutil.Error):
            if os.name != "nt":
                with suppress(ProcessLookupError, PermissionError):
                    os.killpg(child.pid, signal.SIGTERM)
            child.terminate()
    _, alive = psutil.wait_procs(descendants, timeout=0.5)
    for child in alive:
        with suppress(psutil.Error):
            if os.name != "nt":
                with suppress(ProcessLookupError, PermissionError):
                    os.killpg(child.pid, signal.SIGKILL)
            child.kill()
