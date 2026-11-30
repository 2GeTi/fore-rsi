# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Inline primary-screen terminal UI streaming an Antigravity ACP conversation."""

import argparse
import asyncio
import codecs
import json
import os
import shutil
import signal
import sys
import threading
import time
import unicodedata
from collections.abc import Coroutine
from pathlib import Path
from subprocess import CalledProcessError
from typing import TextIO
from urllib.parse import urlsplit

import httpx2

from fore_rsi.config import UiLanguage, read_ui_language, ui_language_path
from fore_rsi.utils.terminal import run_terminal

if os.name == "nt":
    import msvcrt
else:
    import termios

PANE_SOURCE = "fore-rsi:antigravity-panel"
# Strip C0 and C1 control characters (preserving tab `\t` and newline `\n`) so untrusted
# model output cannot inject terminal escape sequences into the pane.
PLAIN_TEXT = dict.fromkeys(
    code for code in (*range(32), *range(127, 160)) if code not in (9, 10)
)

ANSI_RESET = "\x1b[0m"
ANSI_BOLD = "\x1b[1m"
ANSI_DIM = "\x1b[2m"
ANSI_YELLOW = "\x1b[33m"
ANSI_CYAN = "\x1b[36m"
ANSI_BOLD_CYAN = "\x1b[1;36m"
BRACKETED_PASTE_ENABLE = "\x1b[?2004h"
BRACKETED_PASTE_DISABLE = "\x1b[?2004l"
PASTE_START = "\x1b[200~"
PASTE_END = "\x1b[201~"
ESCAPE_TIMEOUT_SECONDS = 0.025
STATUS_RESET_SECONDS = 4.0

__all__ = [
    "PANE_SOURCE",
    "PLAIN_TEXT",
    "InlinePanel",
    "main",
    "panel_endpoint",
    "run_panel",
]


class InlinePanel:
    """Render ACP history and live streaming chunks above an inline `agy`-style composer.

    Launched inside each Antigravity member's terminal pane by
    `AntigravityAgentRuntime.build_launch_command()`. Writes directly to the primary terminal
    screen buffer without entering the alternate screen (`?1049h`) or enabling mouse capture
    (`?1000h`), preserving native Ghostty VT scrollback, scrollbar, link clicking, and mouse
    drag-selection in ForeRSI's terminal workspace.

    Inline rendering and input lifecycle:
        print startup header --> draw initial composer (`─` rule, `> <draft>`, `─` rule, footer)
            --> connect `GET /panel` --> report `pane report-agent` (`agy`, `idle`)
            --> on NDJSON chunk:
                erase transient bottom region (`\\r\\x1b[<row>A\\x1b[J`)
                --> commit completed `\\n` lines permanently into native scrollback
                --> redraw unfinished partial line + composer + position cursor in draft
            --> on raw stdin bytes:
                decode UTF-8 & bracketed paste --> edit `draft` / `POST /panel` (submit or cancel)
            --> on `null` sentinel or disconnect:
                flush partial line, erase composer, restore TTY & release pane
    """

    def __init__(
        self,
        client: httpx2.AsyncClient,
        endpoint: str,
        display_name: str,
        *,
        model: str | None = None,
        effort: str | None = None,
        output: TextIO = sys.stdout,
    ) -> None:
        """Initialize transcript, draft editor, and terminal coordinate tracking for `endpoint`."""
        self.client = client
        self.endpoint = endpoint
        self.display_name = " ".join(display_name.translate(PLAIN_TEXT).split())
        self.model = model.translate(PLAIN_TEXT).strip() if model else None
        self.effort = effort.translate(PLAIN_TEXT).strip() if effort else None
        self.output = output
        self.interactive_tty = output.isatty()
        self.pane_id = (
            os.environ.get("HERDR_PANE_ID")
            if os.environ.get("HERDR_SOCKET_PATH")
            else None
        )
        self.language_file = ui_language_path()
        self.last_language: UiLanguage = read_ui_language(self.language_file)
        self.report_attempted = False
        self.connected = False
        self.closed = False

        # Transcript partial-line and inline transient-region cursor tracking.
        self.partial_line = ""
        self.region_drawn = False
        self.drawn_cursor_row = 0

        # Interactive composer draft, codepoint cursor index, and transient status banner.
        self.draft = ""
        self.cursor = 0
        self.status_notice: tuple[str, str] | None = None
        self.status_timer: asyncio.TimerHandle | None = None
        self.submission_task: asyncio.Task[None] | None = None
        self.background_tasks: set[asyncio.Task[None]] = set()

        # Incremental UTF-8, CSI/SS3 escape, and bracketed-paste input parser state.
        self.utf8_decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self.input_buffer = ""
        self.in_paste = False
        self.escape_timer: asyncio.TimerHandle | None = None

    async def run(self) -> str | None:
        """Attach terminal input/resize hooks and stream `GET /panel` until EOF or error."""
        loop = asyncio.get_running_loop()
        stdin_fd: int | None = None
        saved_termios: list[object] | None = None
        reader_registered = False
        sigwinch_registered = False

        if self.interactive_tty:
            self.write_raw(self.format_startup_header() + BRACKETED_PASTE_ENABLE)
            self.redraw()

        try:
            if sys.stdin.isatty() and os.name != "nt":
                try:
                    stdin_fd = sys.stdin.fileno()
                    saved_termios = termios.tcgetattr(stdin_fd)
                    raw_attrs = termios.tcgetattr(stdin_fd)
                    raw_attrs[0] &= ~(
                        termios.ICRNL | termios.INLCR | termios.IGNCR | termios.IXON
                    )
                    raw_attrs[3] &= ~(
                        termios.ECHO | termios.ICANON | termios.IEXTEN | termios.ISIG
                    )
                    raw_attrs[6][termios.VMIN] = 1
                    raw_attrs[6][termios.VTIME] = 0
                    termios.tcsetattr(stdin_fd, termios.TCSANOW, raw_attrs)
                    loop.add_reader(stdin_fd, self.on_stdin_ready, stdin_fd)
                    reader_registered = True
                except (OSError, termios.error):
                    stdin_fd = None
                    saved_termios = None
            elif sys.stdin.isatty() and os.name == "nt":
                threading.Thread(
                    target=self.read_windows_console,
                    args=(loop,),
                    daemon=True,
                ).start()

            if self.interactive_tty and hasattr(signal, "SIGWINCH"):
                try:
                    loop.add_signal_handler(signal.SIGWINCH, self.on_resize)
                    sigwinch_registered = True
                except (NotImplementedError, RuntimeError, ValueError):
                    sigwinch_registered = False

            if self.interactive_tty:
                self.spawn_task(self.watch_language())

            return await self.read_transcript()
        finally:
            self.closed = True
            if self.escape_timer is not None:
                self.escape_timer.cancel()
                self.escape_timer = None
            if self.status_timer is not None:
                self.status_timer.cancel()
                self.status_timer = None
            if sigwinch_registered:
                loop.remove_signal_handler(signal.SIGWINCH)
            if reader_registered and stdin_fd is not None:
                loop.remove_reader(stdin_fd)
            for task in list(self.background_tasks):
                task.cancel()
            if self.background_tasks:
                await asyncio.gather(*self.background_tasks, return_exceptions=True)
            if saved_termios is not None and stdin_fd is not None:
                try:
                    termios.tcsetattr(stdin_fd, termios.TCSADRAIN, saved_termios)
                except termios.error:
                    pass
            if self.interactive_tty:
                self.finish_screen()

    async def read_transcript(self) -> str | None:
        """Stream NDJSON fragments from `GET /panel` until the `null` close sentinel arrives.

        Reports `pane report-agent` once HTTP 200 headers arrive so `AgentRuntime.start()` releases
        `wait_for_terminal_ready` only after the panel route is live and initial history is ready.
        """
        try:
            async with self.client.stream(
                "GET", self.endpoint, timeout=httpx2.Timeout(5, read=None)
            ) as response:
                response.raise_for_status()
                if self.model is None and (hdr_model := response.headers.get("x-fore-rsi-model")):
                    self.model = hdr_model.translate(PLAIN_TEXT).strip() or None
                if self.effort is None and (hdr_effort := response.headers.get("x-fore-rsi-effort")):
                    self.effort = hdr_effort.translate(PLAIN_TEXT).strip() or None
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
                        return "Could not report the Antigravity pane to ForeRSI."
                self.connected = True
                self.redraw()
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    fragment = json.loads(line)
                    if fragment is None:
                        return None
                    if not isinstance(fragment, str):
                        return "The Antigravity panel returned non-text transcript data."
                    if text := fragment.translate(PLAIN_TEXT):
                        self.append_transcript(text)
        except httpx2.HTTPStatusError as error:
            return f"The Antigravity panel returned HTTP {error.response.status_code}."
        except httpx2.RequestError:
            return "The Antigravity panel could not connect or the connection was lost."
        except json.JSONDecodeError:
            return "The Antigravity panel returned invalid transcript data."
        return "The Antigravity transcript ended before its close marker."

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

    # -------------------------------------------------------------------------
    # Operator command submission (`POST /panel`) and localized status notices
    # -------------------------------------------------------------------------

    def submit_draft(self) -> None:
        """Submit `self.draft` to `POST /panel` when connected and no send is already in flight."""
        if not self.connected or (
            self.submission_task is not None and not self.submission_task.done()
        ):
            return
        if self.draft.strip():
            self.submission_task = self.spawn_task(self.post_command(self.draft))

    def request_interrupt(self) -> None:
        """Send `{cancel: true}` to `POST /panel` without altering `self.draft`."""
        if not self.connected:
            return
        self.spawn_task(self.post_command(None))

    def spawn_task(self, coro: Coroutine[object, object, None]) -> asyncio.Task[None]:
        """Track a background command coroutine until completion."""
        task = asyncio.create_task(coro)
        self.background_tasks.add(task)
        task.add_done_callback(self.background_tasks.discard)
        return task

    async def post_command(self, message: str | None) -> None:
        """POST an operator prompt or cancel request to `/panel` and update footer status."""
        payload = {"cancel": True} if message is None else {"message": message}
        en_action = "Interrupt" if message is None else "Send"
        zh_action = "中断" if message is None else "发送"
        try:
            response = await self.client.post(self.endpoint, json=payload)
            response.raise_for_status()
        except httpx2.HTTPStatusError as error:
            detail = " ".join(error.response.text.translate(PLAIN_TEXT).split())
            code = error.response.status_code
            self.set_status_notice(
                detail or f"{en_action} rejected (HTTP {code})",
                detail or f"{zh_action}被拒绝 (HTTP {code})",
            )
        except httpx2.RequestError:
            self.set_status_notice(
                f"{en_action} was not confirmed",
                f"{zh_action}未确认",
            )
        else:
            if message is not None and self.draft == message:
                self.draft = ""
                self.cursor = 0
            if message is None:
                self.set_status_notice("Interrupt requested", "已请求中断")
            else:
                self.set_status_notice("Message sent", "消息已发送")

    def set_status_notice(self, english: str, chinese: str) -> None:
        """Show a momentary status notice in the footer before reverting to default hints."""
        self.status_notice = (english, chinese)
        if self.status_timer is not None:
            self.status_timer.cancel()
        if not self.closed:
            self.status_timer = asyncio.get_running_loop().call_later(
                STATUS_RESET_SECONDS, self.clear_status_notice
            )
        self.redraw()

    def clear_status_notice(self) -> None:
        """Restore the default `Connected` / `已连接` footer message."""
        self.status_timer = None
        if self.status_notice is not None:
            self.status_notice = None
            self.redraw()

    # -------------------------------------------------------------------------
    # Inline primary-screen rendering (scrollback commit + bottom composer)
    # -------------------------------------------------------------------------

    def append_transcript(self, text: str) -> None:
        """Commit completed lines into native scrollback and redraw partial line + composer."""
        if not self.interactive_tty:
            self.write_raw(text)
            return
        combined = self.partial_line + text.replace("\t", "    ")
        segments = combined.split("\n")
        committed = segments[:-1]
        self.partial_line = segments[-1]
        prefix = self.erase_transient_region()
        committed_output = "".join(
            f"{style_transcript_line(line)}\r\n" for line in committed
        )
        self.write_raw(prefix + committed_output + self.build_transient_region())

    def redraw(self) -> None:
        """Repaint the transient bottom region (unfinished line + composer + cursor)."""
        if not self.interactive_tty or self.closed:
            return
        self.write_raw(self.erase_transient_region() + self.build_transient_region())

    def on_resize(self) -> None:
        """Redraw the composer at the updated terminal width after `SIGWINCH`."""
        self.redraw()

    def finish_screen(self) -> None:
        """Erase the live input composer on exit while keeping all transcript lines on screen."""
        prefix = self.erase_transient_region()
        trailing = (
            f"{style_transcript_line(self.partial_line)}\r\n"
            if self.partial_line
            else ""
        )
        self.partial_line = ""
        self.write_raw(f"{prefix}{trailing}{BRACKETED_PASTE_DISABLE}{ANSI_RESET}")

    def erase_transient_region(self) -> str:
        """Return ANSI sequence moving from `drawn_cursor_row` to region top and clearing below."""
        if not self.region_drawn:
            return ""
        move_up = f"\x1b[{self.drawn_cursor_row}A" if self.drawn_cursor_row > 0 else ""
        self.region_drawn = False
        self.drawn_cursor_row = 0
        return f"\r{move_up}\x1b[J"

    def build_transient_region(self) -> str:
        """Format any unfinished partial line plus the `agy` composer and position the cursor."""
        cols, rows = self.terminal_dimensions()
        cols = max(20, cols)
        rows = max(6, rows)
        wrap_width = max(1, cols - 1)

        max_draft_rows = max(1, min(8, rows - 5))
        draft_rows, draft_cursor_row, draft_cursor_col = wrap_draft_lines(
            self.draft,
            self.cursor,
            width=wrap_width,
            max_rows=max_draft_rows,
            connected=self.connected,
        )

        early_commit = ""
        partial_rows: list[str] = []
        if self.partial_line:
            wrapped_partial = wrap_plain_cells(self.partial_line, wrap_width)
            max_partial_rows = max(1, rows - (len(draft_rows) + 3) - 1)
            if len(wrapped_partial) > max_partial_rows:
                overflow = wrapped_partial[:-max_partial_rows]
                early_commit = "".join(
                    f"{style_transcript_line(line)}\r\n" for line in overflow
                )
                wrapped_partial = wrapped_partial[-max_partial_rows:]
                self.partial_line = "".join(wrapped_partial)
            partial_rows = [style_transcript_line(line) for line in wrapped_partial]

        rule = f"{ANSI_DIM}{'─' * cols}{ANSI_RESET}"
        footer_plain = truncate_cells(self.footer_text(), wrap_width)
        footer = f"{ANSI_DIM}{footer_plain}{ANSI_RESET}"

        visual_rows = [*partial_rows, rule, *draft_rows, rule, footer]
        target_row = len(partial_rows) + 1 + draft_cursor_row
        bottom_row = len(visual_rows) - 1
        up_from_bottom = bottom_row - target_row
        move_up = f"\x1b[{up_from_bottom}A" if up_from_bottom > 0 else ""
        move_right = f"\x1b[{draft_cursor_col}C" if draft_cursor_col > 0 else ""

        self.region_drawn = True
        self.drawn_cursor_row = min(target_row, rows - 1)
        body = "\r\n".join(visual_rows)
        return f"{early_commit}{body}\r{move_up}{move_right}"

    def format_startup_header(self) -> str:
        """Build the compact one-line member header printed at the top of the pane."""
        details = [self.display_name] if self.display_name else []
        if self.model and self.effort:
            details.append(f"{self.model} ({self.effort})")
        elif self.model:
            details.append(self.model)
        elif self.effort:
            details.append(self.effort)
        suffix = f" {ANSI_DIM}· {' · '.join(details)}{ANSI_RESET}" if details else ""
        return f"{ANSI_BOLD}Antigravity{ANSI_RESET}{suffix}\r\n"

    async def watch_language(self) -> None:
        """Poll `self.language_file` every second so sidebar language toggles update the footer."""
        while not self.closed:
            await asyncio.sleep(1.0)
            current = read_ui_language(self.language_file)
            if current != self.last_language:
                self.last_language = current
                self.redraw()

    def footer_text(self) -> str:
        """Build the localized one-line composer status and keyboard shortcut hint."""
        language = self.last_language = read_ui_language(self.language_file)
        if not self.connected:
            return "正在连接…" if language == "zh" else "Connecting…"
        if language == "zh":
            lead = self.status_notice[1] if self.status_notice is not None else "已连接"
            return f"{lead} · Enter 发送 · Ctrl+J 换行 · Esc 中断"
        lead = self.status_notice[0] if self.status_notice is not None else "Connected"
        return f"{lead} · Enter send · Ctrl+J newline · Esc interrupt"

    def terminal_dimensions(self) -> tuple[int, int]:
        """Query `(columns, lines)` from `self.output` TTY, falling back to `80x24`."""
        try:
            size = os.get_terminal_size(self.output.fileno())
            return size.columns, size.lines
        except (AttributeError, OSError, ValueError):
            size = shutil.get_terminal_size((80, 24))
            return size.columns, size.lines

    def write_raw(self, data: str) -> None:
        """Write `data` to `self.output` and flush immediately."""
        if not data:
            return
        self.output.write(data)
        self.output.flush()

    # -------------------------------------------------------------------------
    # Asynchronous raw-key, CSI/SS3 escape, and bracketed-paste handling
    # -------------------------------------------------------------------------

    def on_stdin_ready(self, fd: int) -> None:
        """Read available stdin bytes, decode UTF-8 incrementally, and advance key parsing."""
        try:
            chunk = os.read(fd, 4096)
        except OSError:
            return
        if not chunk:
            asyncio.get_running_loop().remove_reader(fd)
            return
        decoded = self.utf8_decoder.decode(chunk, final=False)
        if decoded:
            self.feed_input_text(decoded)

    def read_windows_console(self, loop: asyncio.AbstractEventLoop) -> None:
        """Poll `msvcrt.getwch` on Windows and forward keystrokes to the asyncio loop."""
        scan_map = {
            "K": "\x1b[D",
            "M": "\x1b[C",
            "H": "\x1b[A",
            "P": "\x1b[B",
            "G": "\x1b[H",
            "O": "\x1b[F",
            "S": "\x1b[3~",
        }
        while not self.closed:
            if not msvcrt.kbhit():
                time.sleep(0.015)
                continue
            ch = msvcrt.getwch()
            if ch in ("\x00", "\xe0"):
                code = msvcrt.getwch()
                mapped = scan_map.get(code)
                if mapped:
                    loop.call_soon_threadsafe(self.feed_input_text, mapped)
                continue
            loop.call_soon_threadsafe(self.feed_input_text, ch)

    def feed_input_text(self, text: str) -> None:
        """Append decoded characters to `self.input_buffer` and advance key parsing."""
        if self.closed or not text:
            return
        self.input_buffer += text
        self.process_input_buffer()

    def process_input_buffer(self) -> None:
        """Consume complete keys, escape sequences, and bracketed pastes from `input_buffer`."""
        if self.escape_timer is not None:
            self.escape_timer.cancel()
            self.escape_timer = None

        dirty = False
        while self.input_buffer:
            if self.in_paste:
                end_index = self.input_buffer.find(PASTE_END)
                if end_index != -1:
                    pasted = self.input_buffer[:end_index]
                    self.input_buffer = self.input_buffer[end_index + len(PASTE_END) :]
                    self.in_paste = False
                    dirty |= self.insert_pasted_text(pasted)
                    continue
                hold = trailing_prefix_length(self.input_buffer, PASTE_END)
                if self.input_buffer.endswith("\r") and hold == 0:
                    hold = 1
                flush_upto = len(self.input_buffer) - hold
                if flush_upto > 0:
                    dirty |= self.insert_pasted_text(self.input_buffer[:flush_upto])
                    self.input_buffer = self.input_buffer[flush_upto:]
                break

            if not self.input_buffer.startswith("\x1b"):
                char = self.input_buffer[0]
                self.input_buffer = self.input_buffer[1:]
                dirty |= self.handle_key_char(char)
                continue

            if len(self.input_buffer) == 1:
                self.arm_escape_timeout()
                break

            second = self.input_buffer[1]
            if second == "[":
                if self.input_buffer.startswith(PASTE_START):
                    self.input_buffer = self.input_buffer[len(PASTE_START) :]
                    self.in_paste = True
                    continue
                csi_end = find_csi_end(self.input_buffer)
                if csi_end is None:
                    self.arm_escape_timeout()
                    break
                sequence = self.input_buffer[: csi_end + 1]
                self.input_buffer = self.input_buffer[csi_end + 1 :]
                dirty |= self.handle_escape_sequence(sequence)
                continue

            if second == "O":
                if len(self.input_buffer) < 3:
                    self.arm_escape_timeout()
                    break
                sequence = self.input_buffer[:3]
                self.input_buffer = self.input_buffer[3:]
                dirty |= self.handle_escape_sequence(sequence)
                continue

            if second in ("\r", "\n"):
                self.input_buffer = self.input_buffer[2:]
                dirty |= self.insert_text("\n")
                continue

            if second == "\x1b":
                self.input_buffer = self.input_buffer[1:]
                self.request_interrupt()
                continue

            # Unknown Alt+key sequence: consume the 2-char chord without mutating the draft.
            self.input_buffer = self.input_buffer[2:]

        if dirty:
            self.redraw()

    def arm_escape_timeout(self) -> None:
        """Schedule standalone `Esc` handling if no trailing sequence bytes arrive in time."""
        if not self.closed:
            self.escape_timer = asyncio.get_running_loop().call_later(
                ESCAPE_TIMEOUT_SECONDS, self.flush_pending_escape
            )

    def flush_pending_escape(self) -> None:
        """Treat an isolated `\x1b` as operator `Esc` (interrupt turn) after timeout."""
        self.escape_timer = None
        if self.input_buffer == "\x1b":
            self.input_buffer = ""
            self.request_interrupt()
        elif self.input_buffer.startswith("\x1b"):
            self.input_buffer = ""

    def insert_pasted_text(self, raw: str) -> bool:
        """Normalize CRLF/CR line endings inside a bracketed paste and insert into `draft`."""
        normalized = raw.replace("\r\n", "\n").replace("\r", "\n").translate(PLAIN_TEXT)
        return self.insert_text(normalized)

    def insert_text(self, text: str) -> bool:
        """Insert `text` at `self.cursor` and advance the cursor."""
        if not text:
            return False
        expanded = text.replace("\t", "    ")
        self.draft = self.draft[: self.cursor] + expanded + self.draft[self.cursor :]
        self.cursor += len(expanded)
        return True

    def handle_key_char(self, char: str) -> bool:
        """Apply a single non-escape keystroke to `self.draft` or trigger submit/interrupt."""
        if char == "\r":
            self.submit_draft()
            return False
        if char == "\n":
            return self.insert_text("\n")
        if char in ("\x7f", "\x08"):
            if self.cursor == 0:
                return False
            self.draft = self.draft[: self.cursor - 1] + self.draft[self.cursor :]
            self.cursor -= 1
            return True
        if char == "\x15":  # Ctrl+U: clear entire draft.
            if not self.draft:
                return False
            self.draft = ""
            self.cursor = 0
            return True
        if char == "\x0b":  # Ctrl+K: delete to end of current line.
            line_end = self.draft.find("\n", self.cursor)
            if line_end == -1:
                line_end = len(self.draft)
            if line_end == self.cursor:
                return False
            self.draft = self.draft[: self.cursor] + self.draft[line_end:]
            return True
        if char == "\x17":  # Ctrl+W: delete previous word.
            if self.cursor == 0:
                return False
            pos = self.cursor
            while pos > 0 and self.draft[pos - 1] in (" ", "\t"):
                pos -= 1
            while pos > 0 and self.draft[pos - 1] not in (" ", "\t", "\n"):
                pos -= 1
            if pos == self.cursor:
                pos -= 1
            self.draft = self.draft[:pos] + self.draft[self.cursor :]
            self.cursor = pos
            return True
        if char == "\x01":  # Ctrl+A: start of current line.
            return self.move_line_home()
        if char == "\x05":  # Ctrl+E: end of current line.
            return self.move_line_end()
        if char == "\x02":  # Ctrl+B: backward one character.
            if self.cursor > 0:
                self.cursor -= 1
                return True
            return False
        if char == "\x06":  # Ctrl+F: forward one character.
            if self.cursor < len(self.draft):
                self.cursor += 1
                return True
            return False
        if char == "\x04":  # Ctrl+D: forward delete when draft is non-empty.
            if self.cursor < len(self.draft):
                self.draft = self.draft[: self.cursor] + self.draft[self.cursor + 1 :]
                return True
            return False
        if char == "\x03":  # Ctrl+C: clear active draft, or interrupt if empty.
            if self.draft:
                self.draft = ""
                self.cursor = 0
                return True
            self.request_interrupt()
            return False
        if char == "\t" or ord(char) >= 32 and not (127 <= ord(char) < 160):
            return self.insert_text(char)
        return False

    def handle_escape_sequence(self, sequence: str) -> bool:
        """Handle CSI/SS3 cursor navigation, forward delete, and modified Enter chords."""
        if sequence in ("\x1b[D", "\x1bOD"):  # Left
            if self.cursor > 0:
                self.cursor -= 1
                return True
            return False
        if sequence in ("\x1b[C", "\x1bOC"):  # Right
            if self.cursor < len(self.draft):
                self.cursor += 1
                return True
            return False
        if sequence in ("\x1b[A", "\x1bOA"):  # Up across multi-line draft
            return self.move_vertical(-1)
        if sequence in ("\x1b[B", "\x1bOB"):  # Down across multi-line draft
            return self.move_vertical(1)
        if sequence in ("\x1b[H", "\x1bOH", "\x1b[1~", "\x1b[7~"):  # Home
            return self.move_line_home()
        if sequence in ("\x1b[F", "\x1bOF", "\x1b[4~", "\x1b[8~"):  # End
            return self.move_line_end()
        if sequence == "\x1b[3~":  # Delete
            if self.cursor < len(self.draft):
                self.draft = self.draft[: self.cursor] + self.draft[self.cursor + 1 :]
                return True
            return False
        if sequence == "\x1bOM":  # Keypad Enter
            self.submit_draft()
            return False
        if sequence in ("\x1b[13;2u", "\x1b[13;5u", "\x1b[27;2;13~", "\x1b[27;5;13~"):
            return self.insert_text("\n")
        return False

    def move_line_home(self) -> bool:
        """Move `self.cursor` to the start of its current logical line."""
        line_start = self.draft.rfind("\n", 0, self.cursor) + 1
        if self.cursor != line_start:
            self.cursor = line_start
            return True
        return False

    def move_line_end(self) -> bool:
        """Move `self.cursor` to the end of its current logical line."""
        line_end = self.draft.find("\n", self.cursor)
        if line_end == -1:
            line_end = len(self.draft)
        if self.cursor != line_end:
            self.cursor = line_end
            return True
        return False

    def move_vertical(self, delta: int) -> bool:
        """Move `self.cursor` to the adjacent logical line in `self.draft`."""
        line_start = self.draft.rfind("\n", 0, self.cursor) + 1
        column = self.cursor - line_start
        if delta < 0:
            if line_start == 0:
                return False
            prev_end = line_start - 1
            prev_start = self.draft.rfind("\n", 0, prev_end) + 1
            self.cursor = min(prev_start + column, prev_end)
            return True
        line_end = self.draft.find("\n", self.cursor)
        if line_end == -1:
            return False
        next_start = line_end + 1
        next_end = self.draft.find("\n", next_start)
        if next_end == -1:
            next_end = len(self.draft)
        self.cursor = min(next_start + column, next_end)
        return True


async def run_panel(
    endpoint: str,
    display_name: str,
    *,
    model: str | None = None,
    effort: str | None = None,
) -> str | None:
    """Execute `InlinePanel` against `endpoint` and guarantee `release_pane()` runs on exit."""
    async with httpx2.AsyncClient(trust_env=False) as client:
        panel = InlinePanel(
            client,
            endpoint,
            display_name,
            model=model,
            effort=effort,
        )
        try:
            error = await panel.run()
        finally:
            released = await panel.release_pane()
        return error or (
            None if released else "Could not release the Antigravity pane report."
        )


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


# -------------------------------------------------------------------------
# Transcript styling, cell-width line wrapping, and CSI sequence helpers
# -------------------------------------------------------------------------


def style_transcript_line(line: str) -> str:
    """Apply `agy`-matching ANSI emphasis to user prompts, tool step bullets, and notices."""
    expanded = line.replace("\t", "    ")
    if expanded == ">" or expanded.startswith("> "):
        return f"{ANSI_BOLD}{expanded}{ANSI_RESET}"
    if expanded.startswith("  • "):
        summary = expanded[4:]
        if summary.startswith("Permission denied:") or summary.endswith("(failed)"):
            return f"  {ANSI_YELLOW}•{ANSI_RESET} {ANSI_DIM}{summary}{ANSI_RESET}"
        return f"  {ANSI_CYAN}•{ANSI_RESET} {ANSI_DIM}{summary}{ANSI_RESET}"
    if expanded.startswith("[compact] "):
        return f"{ANSI_DIM}{expanded}{ANSI_RESET}"
    stripped = expanded.lstrip(" ")
    if stripped.startswith(("# ", "## ", "### ")):
        return f"{ANSI_BOLD}{expanded}{ANSI_RESET}"
    return expanded


def wrap_draft_lines(
    draft: str,
    cursor: int,
    *,
    width: int,
    max_rows: int,
    connected: bool,
) -> tuple[list[str], int, int]:
    """Wrap `> <draft>` into visual rows (`<= width` cells) and locate `(cursor_row, cursor_col)`."""
    gutter_width = 2
    content_width = max(1, width - gutter_width)
    prompt_prefix = f"{ANSI_BOLD_CYAN if connected else ANSI_DIM}>{ANSI_RESET} "

    visual_rows: list[str] = []
    cursor_row = 0
    cursor_col = gutter_width

    logical_lines = draft.split("\n")
    char_offset = 0
    cursor_located = False

    for line_idx, logical in enumerate(logical_lines):
        line_prefix = prompt_prefix if line_idx == 0 else "  "
        if not logical:
            if not cursor_located and cursor == char_offset:
                cursor_row = len(visual_rows)
                cursor_col = gutter_width
                cursor_located = True
            visual_rows.append(line_prefix)
            char_offset += 1
            continue

        row_chars: list[str] = []
        row_cells = 0
        for idx, ch in enumerate(logical):
            abs_idx = char_offset + idx
            ch_width = char_cell_width(ch)
            if row_cells + ch_width > content_width and row_chars:
                visual_rows.append(line_prefix + "".join(row_chars))
                line_prefix = "  "
                row_chars = []
                row_cells = 0
            if not cursor_located and cursor == abs_idx:
                cursor_row = len(visual_rows)
                cursor_col = gutter_width + row_cells
                cursor_located = True
            row_chars.append(ch)
            row_cells += ch_width

        if not cursor_located and cursor == char_offset + len(logical):
            if row_cells >= content_width:
                visual_rows.append(line_prefix + "".join(row_chars))
                line_prefix = "  "
                row_chars = []
                row_cells = 0
            cursor_row = len(visual_rows)
            cursor_col = gutter_width + row_cells
            cursor_located = True

        visual_rows.append(line_prefix + "".join(row_chars))
        char_offset += len(logical) + 1

    if len(visual_rows) <= max_rows:
        return visual_rows, cursor_row, min(cursor_col, width)

    start = min(
        max(0, cursor_row - max_rows + 1),
        len(visual_rows) - max_rows,
    )
    return (
        visual_rows[start : start + max_rows],
        cursor_row - start,
        min(cursor_col, width),
    )


def wrap_plain_cells(text: str, width: int) -> list[str]:
    """Wrap single-line `text` into visual segments each occupying at most `width` cells."""
    limit = max(1, width)
    if not text:
        return [""]
    rows: list[str] = []
    current: list[str] = []
    cells = 0
    for ch in text:
        ch_width = char_cell_width(ch)
        if cells + ch_width > limit and current:
            rows.append("".join(current))
            current = [ch]
            cells = ch_width
        else:
            current.append(ch)
            cells += ch_width
    if current or not rows:
        rows.append("".join(current))
    return rows


def truncate_cells(text: str, width: int) -> str:
    """Truncate single-line `text` to fit within `width` display cells, appending `…` if clipped."""
    limit = max(1, width)
    if cell_width(text) <= limit:
        return text
    if limit == 1:
        return "…"
    kept: list[str] = []
    used = 0
    for ch in text:
        ch_width = char_cell_width(ch)
        if used + ch_width > limit - 1:
            break
        kept.append(ch)
        used += ch_width
    return "".join(kept) + "…"


def cell_width(text: str) -> int:
    """Return total terminal column width of `text`."""
    return sum(char_cell_width(ch) for ch in text)


def char_cell_width(char: str) -> int:
    """Return terminal cell width (`0`, `1`, or `2`) for a single Unicode codepoint."""
    if unicodedata.combining(char) or unicodedata.category(char) in ("Cf", "Mn", "Me"):
        return 0
    if unicodedata.east_asian_width(char) in ("W", "F"):
        return 2
    return 1


def find_csi_end(buffer: str) -> int | None:
    """Return index of the final byte (`0x40..0x7E`) of a leading `\x1b[` CSI sequence, or `None`."""
    idx = 2
    while idx < len(buffer):
        code = ord(buffer[idx])
        if 0x20 <= code <= 0x3F:
            idx += 1
            continue
        if 0x40 <= code <= 0x7E:
            return idx
        return idx - 1
    return None


def trailing_prefix_length(text: str, marker: str) -> int:
    """Return length of the longest non-empty suffix of `text` that is a proper prefix of `marker`."""
    max_check = min(len(text), len(marker) - 1)
    for size in range(max_check, 0, -1):
        if text.endswith(marker[:size]):
            return size
    return 0


def main() -> None:
    """CLI entry point invoked as `python -I -m fore_rsi.agent_runtimes.antigravity.panel`."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "address_file", type=Path, help="Member's .mcp-url discovery file"
    )
    parser.add_argument("display_name", help="Member name shown above the conversation")
    parser.add_argument("--model", default=None, help="Configured model label")
    parser.add_argument("--effort", default=None, help="Configured reasoning effort")
    args = parser.parse_args()
    try:
        endpoint = panel_endpoint(args.address_file)
    except (OSError, ValueError):
        parser.error("could not read a valid local MCP discovery URL")
    if error := asyncio.run(
        run_panel(endpoint, args.display_name, model=args.model, effort=args.effort)
    ):
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
