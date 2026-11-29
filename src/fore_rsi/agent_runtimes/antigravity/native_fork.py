# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Fork an idle Antigravity conversation in a private native terminal, then hand off its child ID."""

import asyncio
import json
import os
import selectors
from pathlib import Path
from tempfile import TemporaryDirectory

import pyte

from .native_status import (
    FORK_FOOTER_ENV,
    status_line_environment,
    status_line_settings,
)

if os.name == "nt":
    from winpty import PtyProcess
else:
    from ptyprocess import PtyProcessUnicode as PtyProcess


async def fork_conversation(executable: Path, parent_id: str, *, working_directory: Path, environment: dict[str, str]) -> str:
    """Fork at the retained parent's native tip, closing the sole bootstrap writer before returning the child ID."""
    with TemporaryDirectory(prefix="fore-rsi-agy-fork-") as directory, selectors.DefaultSelector() as reader:
        report = Path(directory) / "status.json"
        settings = status_line_settings(stack_with_default=False) | {"editorMode": "default"}
        command = [str(executable), "--conversation", parent_id, "--settings", json.dumps(settings)]
        footer = report.parent.name
        # This PTY has its own VT screen even if the workflow host is a batch process with TERM=dumb.
        terminal_environment = environment | status_line_environment(report) | {FORK_FOOTER_ENV: footer, "TERM": "vt100"}
        process = PtyProcess.spawn(command, cwd=str(working_directory), env=terminal_environment, dimensions=(40, 120))
        try:
            reader.register(process.fileno(), selectors.EVENT_READ)
            terminal = ForkTerminal(process, report, footer, reader)
            async with asyncio.timeout(90):
                await terminal.wait_for_parent(parent_id)
                # Enter also accepts permission and workspace-trust dialogs. First type only the
                # command, then verify that the native composer actually received it before submitting.
                process.write("/fork")
                await terminal.wait_for_draft(parent_id)
                process.write("\r")
                child_id = await terminal.wait_for_child(parent_id)
                process.write("\x04")  # Ctrl+D exits the CLI at its empty prompt without submitting another turn.
                while process.isalive():
                    terminal.drain_output()
                    await asyncio.sleep(0.05)
                if process.exitstatus != 0:
                    raise RuntimeError(f"Antigravity did not exit cleanly after forking {child_id}.")
                return child_id
        except TimeoutError as error:
            raise RuntimeError("Antigravity did not complete its native /fork. Check CLI authentication and workspace trust.") from error
        finally:
            process.close(force=True)


class ForkTerminal:
    """Keep the native status and rendered composer scoped to the one TUI that receives /fork."""

    def __init__(self, process: PtyProcess, report: Path, footer: str, reader: selectors.BaseSelector) -> None:
        """Bind the rendered screen and status-line report to the newly opened pseudo-terminal."""
        self.process = process
        self.report = report
        self.footer = footer
        self.reader = reader
        rows, columns = process.getwinsize()
        self.screen = pyte.Screen(columns, rows)
        self.screen.write_process_input = process.write
        self.stream = pyte.Stream(self.screen)

    def drain_output(self) -> None:
        """Render available output without retaining a transcript or blocking the workflow on a quiet PTY."""
        if self.reader.select(0):
            try:
                output = self.process.read(65536)
            except EOFError:
                return
            self.stream.feed(output)

    def active_draft(self, conversation_id: str) -> str | None:
        """Read a single-line prompt only when the private status line marks it as the live composer."""
        rows = [row.strip() for row in self.screen.display]
        while rows and not rows[-1]:
            rows.pop()
        # A menu following an old inline frame isn't input. Only use the nearest
        # ruled composer above the single-line footer rendered by this invocation.
        if len(rows) < 4 or f"{self.footer}:{conversation_id}" not in rows[-1]:
            return None
        bottom = next((row for row in range(len(rows) - 2, 1, -1) if set(rows[row]) == {"─"}), None)
        if bottom is None or set(rows[bottom - 2]) != {"─"} or not rows[bottom - 1].startswith(">"):
            return None
        return rows[bottom - 1][1:].removeprefix(" ")

    async def next_status(self) -> dict[str, object]:
        """Update the terminal view and check its own status callback for identity and pending prompts."""
        await asyncio.sleep(0.05)
        self.drain_output()
        if not self.process.isalive():
            raise RuntimeError(f"Antigravity exited before completing /fork (status {self.process.exitstatus}).")
        try:
            state = json.loads(self.report.read_bytes())
        except FileNotFoundError:
            return {}
        if state["tool_confirmation_pending"] or state["pending_input_count"] or state["agent_state"] in {"authenticating", "error"}:
            raise RuntimeError("Antigravity cannot fork this conversation unattended; check its authentication and pending input.")
        return state

    async def wait_for_parent(self, parent_id: str) -> None:
        """Require the requested parent in an idle composer before writing any command text."""
        while True:
            state = await self.next_status()
            if state.get("agent_state") == "idle" and state.get("conversation_id"):
                if state["conversation_id"] != parent_id:
                    raise RuntimeError("Antigravity resumed a different conversation instead of the requested fork source.")
                draft = self.active_draft(parent_id)
                if draft == "":
                    return
                if draft is not None:
                    raise RuntimeError("The Antigravity fork source has a draft; leaving it untouched.")

    async def wait_for_draft(self, parent_id: str) -> None:
        """Do not press Enter unless the input box contains exactly the native fork command."""
        while True:
            state = await self.next_status()
            if state.get("conversation_id") != parent_id:
                raise RuntimeError("Antigravity switched away from the fork source before /fork was submitted.")
            if state.get("agent_state") == "idle" and self.active_draft(parent_id) == "/fork":
                return

    async def wait_for_child(self, parent_id: str) -> str:
        """Read the new active ID from the same TUI after /fork switched away from the parent."""
        while True:
            state = await self.next_status()
            active = state.get("conversation_id")
            if (state.get("agent_state") == "idle" and isinstance(active, str) and active and active != parent_id
                    and self.active_draft(active) == ""):
                return active
