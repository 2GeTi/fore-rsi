# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Textual pane UI streaming an Antigravity ACP conversation and submitting operator commands."""

import argparse
import asyncio
import json
import os
from pathlib import Path
from subprocess import CalledProcessError
from typing import ClassVar
from urllib.parse import urlsplit

import httpx2
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.widgets import Footer, Static, TextArea
from textual.worker import Worker

from fore_rsi.utils.terminal import run_terminal

PANE_SOURCE = "fore-rsi:antigravity-panel"
# Strip C0 and C1 control characters (preserving tab `\t` and newline `\n`) so untrusted
# model output cannot inject terminal escape sequences into the pane.
PLAIN_TEXT = dict.fromkeys(
    code for code in (*range(32), *range(127, 160)) if code not in (9, 10)
)


class MemberPanel(App[str | None], inherit_bindings=False):
    """Render live ACP transcript chunks above an isolated operator message composer.

    Launched inside each Antigravity member's terminal pane by
    `AntigravityAgentRuntime.build_launch_command()`. Connects to `GET /panel` on the workflow's
    loopback MCP host, registers `"agy"` agent readiness with the terminal server, and posts
    manual prompts or turn-interrupt requests to `POST /panel`.
    """

    ENABLE_COMMAND_PALETTE = False
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("enter", "submit", "Send", priority=True),
        Binding("shift+enter", "newline", "New line", priority=True),
        Binding("escape", "interrupt", "Interrupt", priority=True),
    ]
    CSS = """
    #member-name { height: 1; padding: 0 1; text-style: bold; }
    #transcript { height: 1fr; border: none; padding: 0 1; }
    #panel-status { height: 1; padding: 0 1; color: $text-muted; }
    #message { height: 4; }
    """

    def __init__(
        self,
        client: httpx2.AsyncClient,
        endpoint: str,
        display_name: str,
    ) -> None:
        """Configure ANSI palette inheritance, widgets, and connection tracking for `endpoint`."""
        use_terminal_colors = not os.environ.get("TEXTUAL_THEME")
        super().__init__(ansi_color=True if use_terminal_colors else None)
        if use_terminal_colors:
            self.theme = "ansi-dark"
        self.client = client
        self.endpoint = endpoint
        self.display_name = " ".join(display_name.translate(PLAIN_TEXT).split())
        self.pane_id = (
            os.environ.get("HERDR_PANE_ID")
            if os.environ.get("HERDR_SOCKET_PATH")
            else None
        )
        self.report_attempted = False
        self.connected = False
        self.submission: Worker[None] | None = None
        self.transcript = TextArea(read_only=True, show_cursor=False, id="transcript")
        self.editor = TextArea(id="message", placeholder="Message to Antigravity")
        self.connection_status = Static("Connecting…", id="panel-status", markup=False)

    def compose(self) -> ComposeResult:
        """Mount the header, read-only transcript, status bar, message editor, and footer."""
        yield Static(self.display_name, id="member-name", markup=False)
        yield self.transcript
        yield self.connection_status
        yield self.editor
        yield Footer()

    def on_mount(self) -> None:
        """Focus the message editor and start `read_transcript()` in a background worker."""
        self.editor.focus()
        self.run_worker(self.read_transcript())

    async def read_transcript(self) -> None:
        """Stream NDJSON fragments from `GET /panel` until the `null` close sentinel arrives.

        Reports `pane report-agent` once HTTP 200 headers arrive so `AgentRuntime.start()` releases
        `wait_for_terminal_ready` only after the panel route is live. Auto-scrolls when pinned to
        the bottom while preserving manual scrollback inspection.
        """
        try:
            async with self.client.stream(
                "GET", self.endpoint, timeout=httpx2.Timeout(5, read=None)
            ) as response:
                response.raise_for_status()
                if self.pane_id:
                    self.report_attempted = True
                    try:
                        await run_terminal(
                            [
                                "pane",
                                "report-agent",
                                self.pane_id,
                                "--source",
                                PANE_SOURCE,
                                "--agent",
                                "agy",
                                "--state",
                                "idle",
                            ],
                            capture_output=True,
                        )
                    except (OSError, CalledProcessError):
                        self.exit("Could not report the Antigravity pane to ForeRSI.")
                        return
                self.connected = True
                self.connection_status.update("Connected")
                self.refresh_bindings()
                async for line in response.aiter_lines():
                    fragment = json.loads(line)
                    if fragment is None:
                        self.exit()
                        return
                    if not isinstance(fragment, str):
                        self.exit(
                            "The Antigravity panel returned non-text transcript data."
                        )
                        return
                    if text := fragment.translate(PLAIN_TEXT):
                        at_bottom = self.transcript.is_vertical_scroll_end
                        self.transcript.insert(text, self.transcript.document.end)
                        if at_bottom:
                            self.transcript.scroll_end(animate=False, x_axis=False)
        except httpx2.HTTPStatusError as error:
            self.exit(
                f"The Antigravity panel returned HTTP {error.response.status_code}."
            )
            return
        except httpx2.RequestError:
            self.exit(
                "The Antigravity panel could not connect or the connection was lost."
            )
            return
        except json.JSONDecodeError:
            self.exit("The Antigravity panel returned invalid transcript data.")
            return
        self.exit("The Antigravity transcript ended before its close marker.")

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Enable `submit`/`newline` only when the editor is focused and `interrupt` when connected."""
        if action in ("submit", "newline"):
            return self.editor.has_focus
        if action == "interrupt":
            return self.connected
        return super().check_action(action, parameters)

    def action_submit(self) -> None:
        """POST the current non-empty draft to `/panel`, preserving the draft if rejected."""
        if not self.connected or (
            self.submission is not None and not self.submission.is_finished
        ):
            return
        if (draft := self.editor.text).strip():
            self.submission = self.run_worker(self.post_command(draft))

    def action_interrupt(self) -> None:
        """POST `{cancel: true}` to `/panel` without altering any text in `self.editor`."""
        self.run_worker(self.post_command())

    def action_newline(self) -> None:
        """Insert a literal newline at the current editor selection (`Shift+Enter`)."""
        self.editor.replace(
            "\n", *self.editor.selection, maintain_selection_offset=False
        )

    async def post_command(self, message: str | None = None) -> None:
        """Send an operator prompt or cancel request to `POST /panel` and update `#panel-status`."""
        payload = {"cancel": True} if message is None else {"message": message}
        action = "Interrupt" if message is None else "Send"
        try:
            response = await self.client.post(self.endpoint, json=payload)
            response.raise_for_status()
        except httpx2.HTTPStatusError as error:
            detail = error.response.text.translate(PLAIN_TEXT).strip()
            self.connection_status.update(
                detail or f"{action} rejected (HTTP {error.response.status_code})."
            )
        except httpx2.RequestError:
            self.connection_status.update(f"{action} was not confirmed.")
        else:
            if message is not None and self.editor.text == message:
                self.editor.clear()
            self.connection_status.update(
                "Interrupt requested" if message is None else "Message sent"
            )

    async def release_pane(self) -> bool:
        """Clear this panel's `report-agent` registration with the terminal server on exit."""
        if not self.report_attempted or not self.pane_id:
            return True
        try:
            await run_terminal(
                [
                    "pane",
                    "release-agent",
                    self.pane_id,
                    "--source",
                    PANE_SOURCE,
                    "--agent",
                    "agy",
                ],
                capture_output=True,
            )
        except (OSError, CalledProcessError):
            return False
        return True


async def run_panel(endpoint: str, display_name: str) -> str | None:
    """Execute `MemberPanel` against `endpoint` and ensure `release_pane()` runs on exit.

    Called by `main()`. Temporarily strips `TEXTUAL_ALLOW_SIGNALS` so session-level `Ctrl+C`
    interrupts remain owned by the enclosing ForeRSI terminal client.
    """
    allow_signals = os.environ.pop("TEXTUAL_ALLOW_SIGNALS", None)
    try:
        async with httpx2.AsyncClient(trust_env=False) as client:
            app = MemberPanel(client, endpoint, display_name)
            try:
                error = await app.run_async()
            finally:
                released = await app.release_pane()
            return error or (
                None if released else "Could not release the Antigravity pane report."
            )
    finally:
        if allow_signals is not None:
            os.environ["TEXTUAL_ALLOW_SIGNALS"] = allow_signals


def panel_endpoint(address_file: Path) -> str:
    """Convert a `127.0.0.1` `<token>/mcp` URL from `address_file` into `<token>/panel`."""
    address = address_file.read_text(encoding="utf-8").strip()
    url = urlsplit(address)
    if (
        url.scheme != "http"
        or url.port is None
        or url.netloc != f"127.0.0.1:{url.port}"
        or not url.path.endswith("/mcp")
        or url.query
        or url.fragment
    ):
        raise ValueError("Expected a local ForeRSI MCP URL")
    return url._replace(path=url.path.removesuffix("/mcp") + "/panel").geturl()


def main() -> None:
    """CLI entry point invoked as `python -I -m fore_rsi.agent_runtimes.antigravity.panel`."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "address_file", type=Path, help="Member's .mcp-url discovery file"
    )
    parser.add_argument("display_name", help="Member name shown above the conversation")
    args = parser.parse_args()
    try:
        endpoint = panel_endpoint(args.address_file)
    except (OSError, ValueError):
        parser.error("could not read a valid local MCP discovery URL")
    if error := asyncio.run(run_panel(endpoint, args.display_name)):
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
