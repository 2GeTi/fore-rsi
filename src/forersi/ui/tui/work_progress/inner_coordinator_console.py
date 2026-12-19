# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Interactive steering console mounted on live subordinate `global/coordinator` sidebar panes."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import ClassVar

from rich.text import Text
from textual import on
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.events import Click
from textual.widgets import Button, Input, Static

from forersi.__main__ import configure_utf8_stdio
from forersi.agent_runtimes.saved_transcript import (
    list_saved_member_transcript_files,
    normalize_transcript_model_label,
    parse_dormant_transcript_blocks,
    render_saved_member_transcript,
)
from forersi.config import UiLanguage, WorkflowConfig, read_ui_language, ui_language_path
from forersi.workflow_runtimes.run_state import WorkflowState
from forersi.workflow_runtimes.task_pool_workflow import enqueue_coordinator_prompt
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

from .detail_widgets import (
    install_forersi_ansi_themes,
    resolve_tui_theme_config,
    set_active_syntax_light_theme,
)

__all__ = [
    "InnerCoordinatorConsole",
    "main",
]


class InnerCoordinatorConsole(App[None]):
    """Live expandable transcript viewer and prompt composer for a subordinate `Coordinator`."""

    ENABLE_COMMAND_PALETTE = False
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("end", "scroll_bottom", show=False),
        Binding("ctrl+e", "toggle_all_folds", show=False),
    ]

    CSS = """
    Screen {
        background: $background;
        color: $text;
    }
    #console-root {
        height: 1fr;
        width: 1fr;
    }
    #console-header-bar {
        height: 2;
        padding: 0 2;
        border-bottom: solid #64748b;
        background: $background;
        align-vertical: middle;
    }
    #console-header-title {
        width: 1fr;
        height: 1;
        min-width: 0;
        overflow: hidden;
    }
    #btn-toggle-folds,
    #btn-toggle-folds:hover,
    #btn-toggle-folds:focus,
    #btn-toggle-folds.-active {
        width: auto;
        min-width: 0;
        height: 1;
        min-height: 1;
        padding: 0;
        border: none !important;
        tint: transparent;
        background: $surface !important;
        color: $text !important;
        text-style: bold !important;
    }
    #btn-toggle-folds:hover,
    #btn-toggle-folds:focus {
        background: #2563eb !important;
        color: #ffffff !important;
    }
    #transcript-scroll {
        height: 1fr;
        padding: 1 2;
        scrollbar-size: 1 1;
        scrollbar-background: $background;
        scrollbar-background-hover: $background;
        scrollbar-color: $text-muted;
        scrollbar-color-hover: #2563eb;
    }
    .transcript-plain-block {
        width: 1fr;
        height: auto;
        margin: 0;
    }
    .transcript-fold-row {
        width: 1fr;
        height: auto;
        padding: 0;
    }
    .transcript-fold-row:hover {
        background: $surface;
    }
    #pending-echo-block {
        width: 1fr;
        height: auto;
        margin-top: 1;
    }
    #composer-bar {
        height: 3;
        padding: 1 2 0 2;
        border-top: solid #64748b;
        background: $background;
        align-vertical: middle;
    }
    #composer-prompt-mark {
        width: 2;
        height: 1;
        color: #2f6fed;
        text-style: bold;
    }
    #composer-input,
    #composer-input:hover {
        width: 1fr;
        height: 1;
        min-height: 1;
        border: none !important;
        padding: 0 1;
        background: $surface !important;
        color: $text !important;
        text-style: none;
    }
    #composer-input:focus {
        background: $panel !important;
        color: $text !important;
    }
    #composer-input > .input--placeholder {
        color: $text-muted !important;
    }
    #composer-input > .input--cursor {
        background: #2563eb !important;
        color: #ffffff !important;
    }
    #btn-send-prompt,
    #btn-send-prompt:hover,
    #btn-send-prompt:focus,
    #btn-send-prompt.-active {
        width: auto;
        min-width: 0;
        height: 1;
        min-height: 1;
        margin-left: 1;
        padding: 0;
        border: none !important;
        tint: transparent;
        background: #2563eb !important;
        color: #ffffff !important;
        text-style: bold !important;
    }
    #btn-send-prompt:hover,
    #btn-send-prompt:focus {
        background: #1d4ed8 !important;
    }
    Screen *:disabled, Screen *:disabled:can-focus {
        opacity: 1 !important;
        text-opacity: 1 !important;
    }
    #composer-input:disabled,
    #composer-input:disabled:hover {
        background: $surface !important;
        color: $text-disabled !important;
    }
    #btn-send-prompt:disabled,
    #btn-send-prompt:disabled:hover,
    #btn-send-prompt:disabled:focus {
        width: auto;
        min-width: 0;
        height: 1;
        min-height: 1;
        margin-left: 1;
        padding: 0;
        border: none !important;
        tint: transparent;
        background: $surface !important;
        color: $text-disabled !important;
        text-style: dim !important;
    }
    """

    def __init__(self, session_directory: Path) -> None:
        """Initialize the console bound to `session_directory`."""
        resolved_session_dir = session_directory.resolve()
        ansi_color, theme_name = resolve_tui_theme_config(resolved_session_dir)
        super().__init__(ansi_color=ansi_color)
        install_forersi_ansi_themes(self)
        if theme_name in self.available_themes:
            self.theme = theme_name
        set_active_syntax_light_theme(not self.current_theme.dark)
        self.animation_level = "none"
        self.session_directory = resolved_session_dir
        self.display_session_name = WorkflowRunner.display_session_name(self.session_directory)
        self.language: UiLanguage = read_ui_language(ui_language_path())
        self.last_render_signature: tuple[object, ...] | None = None
        self.last_rendered_body: str | None = None
        self.expanded_fold_ids: set[int] = set()
        self.known_fold_ids: set[int] = set()
        self.pending_echoes: list[str] = []
        self.pending_echo_baseline_mtimes: tuple[tuple[str, int, int], ...] | None = None
        self.pending_echo_baseline_body: str | None = None

    @property
    def is_zh(self) -> bool:
        """Return whether the active UI language is Chinese (`zh`)."""
        return self.language == "zh"

    def composer_placeholder(self) -> str:
        """Format the localized prompt-composer placeholder using `self.display_session_name`."""
        if self.is_zh:
            return f"向 {self.display_session_name} 协调者发送指令（回车发送）"
        return f"Send instructions to {self.display_session_name} Coordinator (Enter to send)"

    def compose(self) -> ComposeResult:
        """Build the pinned header bar, scrollable foldable transcript, and prompt composer."""
        is_zh = self.is_zh
        placeholder = self.composer_placeholder()
        with Vertical(id="console-root"):
            with Horizontal(id="console-header-bar"):
                yield Static("", id="console-header-title", markup=False)
                yield Button(
                    Text("[展开详情]" if is_zh else "[Expand all]"),
                    id="btn-toggle-folds",
                )
            with VerticalScroll(id="transcript-scroll"):
                yield Vertical(id="transcript-blocks")
                yield Static("", id="pending-echo-block", markup=False)
            with Horizontal(id="composer-bar"):
                yield Static("› ", id="composer-prompt-mark", markup=False)
                yield Input(placeholder=placeholder, id="composer-input")
                yield Button(Text("[发送]" if is_zh else "[Send]"), id="btn-send-prompt")

    async def on_mount(self) -> None:
        """Perform the initial transcript render, focus the composer, and poll disk updates."""
        await self.refresh_transcript(initial=True)
        self.query_one("#composer-input", Input).focus()
        self.set_interval(0.8, self.refresh_transcript)

    def read_coordinator_status(self) -> tuple[str, str, bool]:
        """Return `(agent_state, model_badge, session_live)` for `<session>/global/coordinator`."""
        workflow_record = WorkflowRunner.read_workflow_session(self.session_directory) or {}
        self.display_session_name = WorkflowRunner.display_session_name(self.session_directory)
        session_live = workflow_record.get("state") == WorkflowState.RUNNING.value
        states_path = self.session_directory / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json"
        agent_state = "ready" if session_live else "paused"
        model_badge = normalize_transcript_model_label(
            str(workflow_record.get("entry_model") or "")
        )
        if states_path.is_file():
            try:
                parsed_states = json.loads(states_path.read_text(encoding="utf-8"))
                members = (
                    parsed_states.get("members", ()) if isinstance(parsed_states, dict) else ()
                )
                for member_entry in members:
                    if (
                        isinstance(member_entry, dict)
                        and member_entry.get("workgroup") == "global"
                        and member_entry.get("agent") == "coordinator"
                    ):
                        raw_state = str(member_entry.get("state") or "").strip().lower()
                        if session_live:
                            agent_state = "ready" if raw_state in ("", "sleeping") else raw_state
                        else:
                            agent_state = "paused"
                        model_name = str(member_entry.get("model") or "").strip()
                        effort_name = str(member_entry.get("effort") or "").strip()
                        if model_name:
                            model_badge = normalize_transcript_model_label(model_name, effort_name)
                        break
            except (OSError, UnicodeError, json.JSONDecodeError):
                pass
        return agent_state, model_badge, session_live

    def update_fold_button_label(self) -> None:
        """Synchronize `#btn-toggle-folds` visibility and expand/collapse label."""
        toggle_button = self.query_one("#btn-toggle-folds", Button)
        toggle_button.display = bool(self.known_fold_ids)
        all_open = bool(self.known_fold_ids) and len(self.expanded_fold_ids) >= len(
            self.known_fold_ids
        )
        next_toggle_label = (
            ("[折叠详情]" if all_open else "[展开详情]")
            if self.is_zh
            else ("[Collapse all]" if all_open else "[Expand all]")
        )
        if str(toggle_button.label) != next_toggle_label:
            toggle_button.label = Text(next_toggle_label)
            toggle_button.refresh(layout=True)

    def toggle_fold(self, fold_id: int) -> None:
        """Toggle a single `TranscriptFoldRow` in place without rebuilding the scroll container."""
        if fold_id in self.expanded_fold_ids:
            self.expanded_fold_ids.discard(fold_id)
            now_open = False
        else:
            self.expanded_fold_ids.add(fold_id)
            now_open = True
        for row in self.query(TranscriptFoldRow):
            if row.fold_id == fold_id:
                row.set_expanded(now_open)
        self.update_fold_button_label()

    def action_toggle_all_folds(self) -> None:
        """Expand all collapsed detail blocks, or collapse all when already expanded."""
        if not self.known_fold_ids:
            return
        open_all = len(self.expanded_fold_ids) < len(self.known_fold_ids)
        if open_all:
            self.expanded_fold_ids = set(self.known_fold_ids)
        else:
            self.expanded_fold_ids.clear()
        for row in self.query(TranscriptFoldRow):
            row.set_expanded(open_all)
        self.update_fold_button_label()

    async def rebuild_transcript_blocks(self, rendered_body: str) -> None:
        """Mount structured plain prose blocks and interactive `TranscriptFoldRow` widgets."""
        blocks_container = self.query_one("#transcript-blocks", Vertical)
        await blocks_container.remove_children()
        self.known_fold_ids.clear()
        if not rendered_body.strip():
            is_zh = self.is_zh
            empty_msg = "暂无协调者历史记录" if is_zh else "No saved Coordinator transcript yet"
            await blocks_container.mount(
                Static(Text(empty_msg, style="dim"), classes="transcript-plain-block", markup=False)
            )
            self.update_fold_button_label()
            return

        parsed_entries = parse_dormant_transcript_blocks(rendered_body)
        widgets_to_mount: list[Static] = []
        plain_buffer: list[str] = []

        def flush_plain_buffer() -> None:
            if not plain_buffer:
                return
            joined_plain = "\n".join(plain_buffer)
            plain_buffer.clear()
            widgets_to_mount.append(
                Static(
                    Text.from_ansi(joined_plain),
                    classes="transcript-plain-block",
                    markup=False,
                )
            )

        for fold_id, summary_line, detail_lines in parsed_entries:
            if fold_id is not None:
                flush_plain_buffer()
                self.known_fold_ids.add(fold_id)
                widgets_to_mount.append(
                    TranscriptFoldRow(
                        fold_id,
                        summary_line,
                        detail_lines,
                        expanded=fold_id in self.expanded_fold_ids,
                    )
                )
            else:
                plain_buffer.append(summary_line)
        flush_plain_buffer()
        if widgets_to_mount:
            await blocks_container.mount(*widgets_to_mount)
        self.update_fold_button_label()

    def collect_coordinator_file_mtimes(self) -> tuple[tuple[str, int, int], ...]:
        """Snapshot `(path, st_mtime_ns, st_size)` tuples for Coordinator transcript and state files."""
        candidate_paths = list(
            list_saved_member_transcript_files(
                self.session_directory,
                "global",
                "coordinator",
            )
        )
        harnesses_directory = (
            self.session_directory
            / WorkflowConfig.RUNTIME_DIR_NAME
            / WorkflowConfig.HARNESSES_DIR_NAME
        )
        coordinator_stem = f"member-{b'global'.hex()}-{b'coordinator'.hex()}"
        if harnesses_directory.is_dir():
            for file_path in sorted(harnesses_directory.rglob("*")):
                if not file_path.is_file():
                    continue
                if coordinator_stem in file_path.name or any(
                    part in ("coordinator", coordinator_stem) for part in file_path.parts
                ):
                    candidate_paths.append(file_path)

        seen_paths: set[Path] = set()
        file_mtimes: list[tuple[str, int, int]] = []
        for file_path in candidate_paths:
            try:
                resolved = file_path.resolve()
                if resolved in seen_paths:
                    continue
                seen_paths.add(resolved)
                stat_result = resolved.stat()
                file_mtimes.append((str(resolved), stat_result.st_mtime_ns, stat_result.st_size))
            except OSError:
                continue
        file_mtimes.sort(key=lambda entry: entry[0])
        return tuple(file_mtimes)

    def clear_pending_echoes(self) -> None:
        """Reset temporary submitted-prompt echoes once persisted transcript activity catches up."""
        self.pending_echoes.clear()
        self.pending_echo_baseline_mtimes = None
        self.pending_echo_baseline_body = None

    async def refresh_transcript(self, *, initial: bool = False) -> None:
        """Re-render the saved/live Coordinator transcript whenever disk state or language changes."""
        self.language = read_ui_language(ui_language_path())
        _, desired_theme = resolve_tui_theme_config(self.session_directory)
        if desired_theme != self.theme and desired_theme in self.available_themes:
            self.theme = desired_theme
            set_active_syntax_light_theme(not self.current_theme.dark)
            self.last_rendered_body = None
        agent_state, model_badge, session_live = self.read_coordinator_status()
        file_mtimes = self.collect_coordinator_file_mtimes()
        if (
            self.pending_echoes
            and agent_state == "ready"
            and self.pending_echo_baseline_mtimes is not None
            and file_mtimes != self.pending_echo_baseline_mtimes
        ):
            self.clear_pending_echoes()

        render_signature: tuple[object, ...] = (
            self.language,
            self.theme,
            self.display_session_name,
            agent_state,
            model_badge,
            session_live,
            file_mtimes,
            tuple(self.pending_echoes),
        )
        if render_signature == self.last_render_signature:
            return
        self.last_render_signature = render_signature

        is_zh = self.is_zh
        state_labels_zh = {
            "ready": "就绪",
            "running": "运行中",
            "queued": "排队中",
            "paused": "已暂停",
            "retired": "已结束",
            "failed": "失败",
        }
        state_display = state_labels_zh.get(agent_state, agent_state) if is_zh else agent_state
        state_color = (
            "#16a34a"
            if agent_state == "ready"
            else ("#0284c7" if agent_state == "running" else "#64748b")
        )
        header_text = Text(no_wrap=True)
        header_text.append(f"{self.display_session_name} / coordinator", style="bold #2563eb")
        if model_badge:
            header_text.append(f"  ·  {model_badge}", style="dim")
        header_text.append("  ·  ", style="dim")
        header_text.append(f"● {state_display}", style=f"bold {state_color}")
        self.query_one("#console-header-title", Static).update(header_text)

        send_button = self.query_one("#btn-send-prompt", Button)
        prompt_input = self.query_one("#composer-input", Input)
        next_send_label = "[发送]" if is_zh else "[Send]"
        if str(send_button.label) != next_send_label:
            send_button.label = Text(next_send_label)
            send_button.refresh(layout=True)
        self.update_fold_button_label()
        prompt_input.placeholder = self.composer_placeholder()
        send_button.disabled = not session_live
        prompt_input.disabled = not session_live

        scroll_container = self.query_one("#transcript-scroll", VerticalScroll)
        at_bottom = initial or (scroll_container.max_scroll_y - scroll_container.scroll_y <= 4)

        rendered_body = await asyncio.to_thread(
            render_saved_member_transcript,
            self.session_directory,
            "global",
            "coordinator",
        )
        if rendered_body != self.last_rendered_body:
            self.last_rendered_body = rendered_body
            await self.rebuild_transcript_blocks(rendered_body)
        if (
            self.pending_echoes
            and self.pending_echo_baseline_body is not None
            and rendered_body != self.pending_echo_baseline_body
        ):
            self.clear_pending_echoes()
            self.last_render_signature = (
                self.language,
                self.theme,
                self.display_session_name,
                agent_state,
                model_badge,
                session_live,
                file_mtimes,
                tuple(self.pending_echoes),
            )

        pending_block = self.query_one("#pending-echo-block", Static)
        if self.pending_echoes:
            echo_text = Text()
            for idx, pending_prompt in enumerate(self.pending_echoes):
                if idx > 0:
                    echo_text.append("\n\n")
                echo_text.append(f"❯ {pending_prompt}\n", style="bold #2563eb")
                echo_text.append(
                    "  ● 已提交给协调者，正在处理…"
                    if is_zh
                    else "  ● Sent to Coordinator, running…",
                    style="#0284c7",
                )
            pending_block.display = True
            pending_block.update(echo_text)
        else:
            pending_block.display = False
            pending_block.update("")

        if at_bottom:
            self.call_after_refresh(scroll_container.scroll_end, animate=False)

    def action_scroll_bottom(self) -> None:
        """Scroll the Coordinator transcript viewport to the latest message."""
        self.query_one("#transcript-scroll", VerticalScroll).scroll_end(animate=False)

    @on(Button.Pressed, "#btn-toggle-folds")
    def on_toggle_folds_pressed(self) -> None:
        """Handle clicks on the header `[展开详情]` / `[折叠详情]` toggle pill."""
        self.action_toggle_all_folds()

    @on(Input.Submitted, "#composer-input")
    async def on_prompt_submitted(self) -> None:
        """Submit the active prompt when the operator presses `Enter` in `#composer-input`."""
        await self.submit_current_prompt()

    @on(Button.Pressed, "#btn-send-prompt")
    async def on_send_pressed(self) -> None:
        """Submit the active prompt when the operator clicks `#btn-send-prompt`."""
        await self.submit_current_prompt()

    async def submit_current_prompt(self) -> None:
        """Enqueue a non-empty operator instruction to `<session>/runtime/.coordinator-prompts.jsonl`."""
        prompt_input = self.query_one("#composer-input", Input)
        prompt_value = prompt_input.value.strip()
        if not prompt_value:
            return
        queued = await asyncio.to_thread(
            enqueue_coordinator_prompt,
            self.session_directory,
            prompt_value,
        )
        if queued:
            prompt_input.value = ""
            if not self.pending_echoes:
                self.pending_echo_baseline_mtimes = self.collect_coordinator_file_mtimes()
                self.pending_echo_baseline_body = self.last_rendered_body
            self.pending_echoes.append(prompt_value)
            await self.refresh_transcript()
            prompt_input.focus()


class TranscriptFoldRow(Static):
    """Clickable expandable/collapsible row for one prompt, reasoning block, or tool call."""

    def __init__(
        self,
        fold_id: int,
        summary_ansi: str,
        detail_ansi_lines: list[str],
        *,
        expanded: bool,
    ) -> None:
        """Bind `fold_id`, summary text, detail lines, and initial `expanded` state."""
        super().__init__("", classes="transcript-fold-row", markup=False)
        self.fold_id = fold_id
        self.summary_ansi = summary_ansi
        self.detail_ansi_lines = detail_ansi_lines
        self.expanded = expanded
        self.refresh_row_content()

    def set_expanded(self, expanded: bool) -> None:
        """Update `self.expanded` and re-render the fold summary and optional detail block."""
        if self.expanded != expanded:
            self.expanded = expanded
            self.refresh_row_content()

    def refresh_row_content(self) -> None:
        """Render the `▸`/`▾` summary line plus indented detail lines when expanded."""
        stripped_summary = (
            self.summary_ansi[2:] if self.summary_ansi.startswith("  ") else self.summary_ansi
        )
        rendered = Text()
        rendered.append(
            "▾ " if self.expanded else "▸ ",
            style="bold #0284c7" if self.expanded else "dim",
        )
        rendered.append_text(Text.from_ansi(stripped_summary))
        if self.expanded and self.detail_ansi_lines:
            for detail_line in self.detail_ansi_lines:
                rendered.append("\n")
                rendered.append_text(Text.from_ansi(detail_line))
        self.update(rendered)

    def on_click(self, event: Click) -> None:
        """Toggle this fold row in place when clicked."""
        event.stop()
        app = self.app
        if isinstance(app, InnerCoordinatorConsole):
            app.toggle_fold(self.fold_id)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point launched inside a subordinate session's `global/coordinator` pane."""
    configure_utf8_stdio()
    cli_arguments = argv if argv is not None else sys.argv[1:]
    if not cli_arguments:
        sys.stderr.write(
            "Usage: python -m forersi.ui.tui.work_progress.inner_coordinator_console <session_dir>\n"
        )
        return 2
    target_directory = Path(cli_arguments[0]).expanduser().resolve()
    InnerCoordinatorConsole(target_directory).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
