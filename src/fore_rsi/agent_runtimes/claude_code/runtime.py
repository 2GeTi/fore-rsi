# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Claude Code CLI runtime adapter streaming prompts and turn lifecycle events via `turn_events`."""

import asyncio
import json
import os
import shutil
import sys
import time
from collections import deque
from collections.abc import AsyncIterator, Sequence
from contextlib import suppress
from pathlib import Path
from uuid import UUID

from mcp.server.mcpserver.exceptions import ToolError
from starlette.requests import Request
from starlette.responses import Response, StreamingResponse

from fore_rsi.agent_runtimes.authentication import (
    CANCELLED_SIGN_IN,
    prompt_login_choice,
    run_auth_probe,
    run_interactive_login,
)
from fore_rsi.agent_runtimes.base_runtime import (
    AgentRuntime,
    MessageDeliveryMode,
    RuntimeForkSource,
)
from fore_rsi.agent_runtimes.claude_code.context_window import (
    resolve_claude_launch_context,
)
from fore_rsi.agent_runtimes.claude_code.record_file import (
    bind_session_transcript,
    fork_claude_session,
    get_claude_project_link,
    prepare_claude_session,
    remove_project_link,
    session_directory,
    snapshot_claude_session,
)
from fore_rsi.agent_runtimes.ephemeral import EphemeralSubagentResult, run_headless_cli
from fore_rsi.agent_runtimes.installation import find_installed_cli, get_or_install_cli
from fore_rsi.agent_runtimes.pricing import float_field, int_field
from fore_rsi.agent_runtimes.tool_mcp import (
    AgentTool,
    ToolMcpHost,
)
from fore_rsi.config import AgentConfig, ReasoningEffort
from fore_rsi.utils.paths import stage_runtime_asset, write_private_text


class ClaudeCodeAgentRuntime(AgentRuntime):
    """Drive one visible Claude Code TUI session over private `/inputs` and `/turn` HTTP routes.

    Each member mounts two custom Starlette routes alongside its MCP endpoint on `self.tool_mcp`:
    the bundled `turn_events` plugin opens a long-lived `GET /inputs` NDJSON stream to pull
    workflow prompts without touching the operator's prompt box, and posts `POST /turn` events
    (`session`, `start`, `complete`, `failed`) as Claude Code executes turns.

    Prompt stream & turn state machine:
        turn_events plugin --> GET /inputs (marks `connected = True`)
        send_message(mode) --> enqueue on `steers` (priority) or `queue` (idle-only)
                           --> `open_inputs` yields `{mode, text}` when `!awaiting_start`
                               and (`steers` non-empty or `active_turn is None`)
        POST /turn:
            +-- "session"  --> bind_session_transcript (link native transcript to workflow store)
            +-- "start"    --> set `active_turn`; if `workflow`, set `workflow_turn` & clear `awaiting_start`
            +-- "complete" --> clear matching turn; latch `failure` if reason not in {"answer", "steered"}
            +-- "failed"   --> latch `failure` and wake `wait_for_settle()`
    """

    harness_name = "claude"
    supports_ephemeral_subagent = True
    START_ACK_TIMEOUT_SECONDS = 30.0

    def __init__(
        self,
        agent_config: AgentConfig,
        workflow_directory: Path,
        *,
        workgroup_name: str,
        agent_name: str,
        tool_mcp_host: ToolMcpHost,
        tools: Sequence[AgentTool] = (),
    ) -> None:
        """Mount `/inputs` and `/turn` routes on `self.tool_mcp` and initialize turn queues."""
        super().__init__(
            agent_config,
            workflow_directory,
            workgroup_name=workgroup_name,
            agent_name=agent_name,
            tool_mcp_host=tool_mcp_host,
            tools=tools,
        )
        self.tool_mcp.custom_route("/inputs", methods=["GET"])(self.open_inputs)
        self.tool_mcp.custom_route("/turn", methods=["POST"])(self.on_turn_event)
        self.profile_environment: dict[str, str] = {}
        self.conversation_id: str | None = None
        self.changed = asyncio.Condition()
        self.active_input_stream: object | None = None
        self.queue: deque[str] = deque()
        self.steers: deque[str] = deque()
        self.awaiting_start = False
        self.awaiting_start_deadline: float | None = None
        self.complete_step_requested = False
        self.active_turn: str | None = None
        self.workflow_turn: str | None = None
        self.failure: str | None = None
        self.launched_max_subagents: int | None = agent_config.max_subagents
        self.config_restart_pending = False

    @property
    def connected(self) -> bool:
        """Return whether an active `turn_events` `/inputs` stream is attached."""
        return self.active_input_stream is not None

    # -------------------------------------------------------------------------
    # Pre-session CLI installation and interactive authentication
    # -------------------------------------------------------------------------

    @classmethod
    async def ensure_installed(cls) -> Path:
        """Resolve `$FORE_RSI_CLAUDE_EXECUTABLE` if set, or locate/install the official `claude` CLI.

        Called by `sessions.host` before session creation and by `AgentRuntime.start()`.
        """
        if launcher := os.environ.get("FORE_RSI_CLAUDE_EXECUTABLE"):
            executable = shutil.which(os.path.expanduser(launcher))
            if executable is None:
                raise FileNotFoundError(
                    f"FORE_RSI_CLAUDE_EXECUTABLE is not an executable: {launcher!r}"
                )
            return Path(executable).absolute()
        return await get_or_install_cli(
            cls.harness_name,
            Path.home() / ".local" / "bin" / ("claude.exe" if os.name == "nt" else "claude"),
            "https://claude.ai/install.ps1" if os.name == "nt" else "https://claude.ai/install.sh",
            shell="bash",
        )

    @classmethod
    async def ensure_authenticated(cls, executable: Path, *, model: str | None = None) -> None:
        """Check `claude auth status --json` and guide interactive login when signed out.

        Called by `sessions.host` on the foreground terminal before starting a session.
        """
        environment = (
            {"CLAUDE_CONFIG_DIR": os.environ["CLAUDE_CONFIG_DIR"]}
            if "CLAUDE_CONFIG_DIR" in os.environ
            else {}
        )
        if await cls.is_authenticated(executable, environment):
            return
        choice = await prompt_login_choice(
            "Claude Code is not signed in. Choose how to authenticate:",
            (
                "Sign in with Claude subscription",
                "Sign in with Anthropic Console (API billing)",
            ),
        )
        flag = "--claudeai" if choice == 0 else "--console"
        returncode = await run_interactive_login(
            [str(executable), "auth", "login", flag],
            environment=environment,
        )
        if returncode != 0 or not await cls.is_authenticated(executable, environment):
            raise SystemExit(CANCELLED_SIGN_IN)

    @classmethod
    async def can_open_standby(cls, *, model: str | None = None) -> bool:
        """Return non-interactively whether `claude` is installed and signed in."""
        if launcher := os.environ.get("FORE_RSI_CLAUDE_EXECUTABLE"):
            found = shutil.which(os.path.expanduser(launcher))
            executable = Path(found).absolute() if found is not None else None
        else:
            executable = find_installed_cli(
                cls.harness_name,
                Path.home() / ".local" / "bin" / ("claude.exe" if os.name == "nt" else "claude"),
            )
        if executable is None:
            return False
        environment = (
            {"CLAUDE_CONFIG_DIR": os.environ["CLAUDE_CONFIG_DIR"]}
            if "CLAUDE_CONFIG_DIR" in os.environ
            else {}
        )
        try:
            return await cls.is_authenticated(executable, environment)
        except (OSError, SystemExit):
            return False

    # -------------------------------------------------------------------------
    # Core member lifecycle (fork, launch command, prompt dispatch, settlement)
    # -------------------------------------------------------------------------

    async def capture_fork_snapshot(self) -> RuntimeForkSource:
        """Copy this settled Claude member's `.jsonl` transcript into an immutable snapshot folder."""
        async with self.changed:
            if (
                self.steers
                or self.queue
                or self.awaiting_start
                or self.active_turn is not None
                or self.workflow_turn is not None
            ):
                raise RuntimeError("Finish the Claude Code turn before snapshotting its conversation.")
        snapshots_dir = self.harness_directory / "snapshots"
        snapshot_stem = snapshot_claude_session(self.get_agent_file_path(""), snapshots_dir)
        return RuntimeForkSource(self.harness_name, self.workflow_directory, str(snapshot_stem))

    @classmethod
    def has_fork_snapshot(cls, workflow_directory: Path, identifier: str) -> bool:
        """Return whether `identifier` points to a saved Claude snapshot `.session` and `.jsonl`."""
        snapshots_dir = (cls.harness_dir(workflow_directory) / "snapshots").resolve()
        stem = Path(identifier).resolve()
        session_file = stem.with_suffix(".session")
        if not session_file.is_relative_to(snapshots_dir) or not session_file.is_file():
            return False
        try:
            transcript = Path(json.loads(session_file.read_bytes())["snapshot_transcript"]).resolve()
        except (OSError, KeyError, ValueError, TypeError):
            return False
        return transcript.is_relative_to(snapshots_dir) and transcript.is_file()

    async def fork_from(self, seed: AgentRuntime | RuntimeForkSource) -> None:
        """Bind a new session UUID that forks `seed`'s saved `.jsonl` transcript on first launch.

        Called by `AgentRuntime.start()` when `fork_source` is supplied.
        """
        seed_stem = (
            Path(seed.identifier)
            if isinstance(seed, RuntimeForkSource)
            else seed.get_agent_file_path("")
        )
        fork_claude_session(seed_stem, self.get_agent_file_path(""))

    def build_launch_command(
        self,
        executable: Path,
        *,
        system_prompt: str | None = None,
    ) -> list[str]:
        """Prepare the member's session binding and return the replayable `claude` CLI command.

        Called by `AgentRuntime.start()`. Uses `--permission-mode dontAsk` while disallowing
        `EnterPlanMode`, `ExitPlanMode`, and `AskUserQuestion` (which exit `dontAsk` and block
        unattended turns), attaches the `turn_events` plugin, and passes role instructions via
        `FORE_RSI_ROLE_FILE`.
        """
        profile = Path(
            os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude"
        ).expanduser().resolve()
        self.profile_environment, session_arguments, self.conversation_id = prepare_claude_session(
            self.get_agent_file_path(""), profile
        )
        resuming_in_place = (
            "--resume" in session_arguments and "--fork-session" not in session_arguments
        )
        selected_model, auto_compact_window, context_env = resolve_claude_launch_context(
            profile,
            Path.cwd(),
            requested_model=self.agent_config.model,
            resuming_in_place=resuming_in_place,
        )
        self.profile_environment.update(context_env)

        disallowed_tools = ["EnterPlanMode", "ExitPlanMode", "AskUserQuestion"]
        if self.agent_config.max_subagents == 0:
            disallowed_tools.extend(["Task", "Agent"])
        self.launched_max_subagents = self.agent_config.max_subagents
        self.config_restart_pending = False
        options = [
            *session_arguments,
            "--permission-mode",
            "dontAsk",
            # Plan mode and interactive question forms exit `dontAsk` and stall unattended turns.
            f"--disallowedTools={','.join(disallowed_tools)}",
            "--name",
            self.session_display_name,
            "--plugin-dir",
            str(stage_runtime_asset(Path(__file__).resolve().with_name("turn_events"), "claude_code")),
        ]
        if selected_model is not None:
            options.extend(["--model", selected_model])
        if auto_compact_window is not None:
            options.extend(["--autocompact", str(auto_compact_window)])
        if self.agent_config.effort is not None:
            options.extend(["--effort", self.agent_config.effort])
        instructions = self.get_agent_file_path(".instructions.md")
        if system_prompt is not None:
            write_private_text(instructions, system_prompt)
        if instructions.is_file():
            self.profile_environment["FORE_RSI_ROLE_FILE"] = str(instructions)
        return [str(executable), *self.tool_mcp_args(), *options]

    def prepare_dormant_identity(self, *, system_prompt: str | None) -> None:
        """Allocate `.session` UUID and `.instructions.md` so `native_session_id` resolves while dormant."""
        profile = Path(
            os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude"
        ).expanduser().resolve()
        self.profile_environment, _, self.conversation_id = prepare_claude_session(
            self.get_agent_file_path(""), profile
        )
        if system_prompt is not None:
            write_private_text(self.get_agent_file_path(".instructions.md"), system_prompt)

    async def reset_conversation(self) -> bool:
        """Archive `.session` while keeping prior `<uuid>.jsonl` transcripts for monotonic usage."""
        async with self.lifecycle, self.message_lock:
            if not self.dormant:
                await self.suspend_to_dormant_pane()
            session_file = self.get_agent_file_path(".session")
            had_session = session_file.is_file()
            if had_session:
                with suppress(OSError, ValueError):
                    parsed = json.loads(session_file.read_text(encoding="utf-8"))
                    if isinstance(parsed, dict) and parsed.get("id"):
                        history_file = self.get_agent_file_path(".history-sessions")
                        existing = (
                            [
                                line.strip()
                                for line in history_file.read_text(encoding="utf-8").splitlines()
                                if line.strip()
                            ]
                            if history_file.is_file()
                            else []
                        )
                        encoded = json.dumps(parsed, separators=(",", ":"))
                        if encoded not in existing:
                            existing.append(encoded)
                            write_private_text(history_file, "\n".join(existing) + "\n")
            session_file.unlink(missing_ok=True)
            self.conversation_id = None
            if self.workspace_id is not None:
                self.prepare_dormant_identity(system_prompt=self.effective_system_prompt())
                await self.suspend_to_dormant_pane()
            return had_session

    def refresh_agent_config(self) -> None:
        """Rewrite `.instructions.md` and schedule a resume restart if `max_subagents=0` toggled."""
        instructions = self.get_agent_file_path(".instructions.md")
        if instructions.is_file() and (prompt := self.effective_system_prompt()) is not None:
            write_private_text(instructions, prompt)
        if (self.launched_max_subagents == 0) != (self.agent_config.max_subagents == 0):
            self.config_restart_pending = True

    def launch_environment(self) -> dict[str, str]:
        """Return pane environment variables configuring MCP routing and model-aware compaction."""
        environment = {
            "FORE_RSI_MCP_ADDRESS_FILE": str(self.get_agent_file_path(".mcp-url")),
            "FORE_RSI_PYTHON": sys.executable,
        }
        if "CLAUDE_CONFIG_DIR" in os.environ:
            environment["CLAUDE_CONFIG_DIR"] = os.environ["CLAUDE_CONFIG_DIR"]
        return environment | self.profile_environment

    async def wait_for_dispatch_ready(self, agent: dict[str, object]) -> None:
        """Wait up to 30 seconds for the `turn_events` plugin to connect to `GET /inputs`.

        Called by `AgentRuntime.start()` after the terminal pane becomes ready.
        """
        try:
            async with asyncio.timeout(30), self.changed:
                await self.changed.wait_for(lambda: self.connected or self.failure is not None)
        except TimeoutError as error:
            raise RuntimeError(
                "Claude Code did not connect its ForeRSI turn plugin. Check the member terminal."
            ) from error
        if not self.connected:
            raise RuntimeError(self.failure)

    async def send_message(self, message: str, mode: MessageDeliveryMode = "queue") -> None:
        """Enqueue `message` on `self.steers` (`"steer"`) or `self.queue` (`"queue"`).

        Called by `BaseAgent.send_message`. Returns as soon as the prompt is buffered for the
        connected `open_inputs` stream; steers preempt queued prompts and inject into active turns.
        """
        if mode not in {"queue", "steer"} or not message.strip():
            raise ValueError("Claude Code requires a nonempty queue or steer message.")
        if self.dormant and mode == "steer":
            raise RuntimeError("Claude Code member has no active workflow turn to steer.")
        if mode == "queue":
            await self.ensure_turn_ready()
            self.last_prompt_accepted = False
        async with self.changed:
            if not self.connected or self.terminal_id is None:
                raise RuntimeError("Claude Code's input channel is not connected.")
            if mode == "steer" and self.workflow_turn is None and not self.awaiting_start:
                raise RuntimeError("Claude Code member has no active workflow turn to steer.")
            if mode == "queue":
                self.failure = None
            (self.steers if mode == "steer" else self.queue).append(message)
            self.changed.notify_all()

    async def wait_for_settle(self) -> None:
        """Wait until all queued/steered prompts have started and `self.workflow_turn` completes.

        Called by `BaseAgent.wait_for_settle`. Enforces `START_ACK_TIMEOUT_SECONDS` while a
        streamed prompt awaits `turn.start` (`self.awaiting_start`) so paused plugin prompts raise
        a descriptive `RuntimeError` instead of stalling forever, while letting active workflow
        and manual operator turns run without a wall-clock deadline.
        """
        async with self.changed:
            while True:
                if self.failure is not None:
                    failure, self.failure = self.failure, None
                    raise RuntimeError(failure)
                if not self.connected:
                    raise RuntimeError("Claude Code's input channel closed.")
                if (
                    not self.steers
                    and not self.queue
                    and not self.awaiting_start
                    and self.workflow_turn is None
                ):
                    return
                if self.awaiting_start and self.awaiting_start_deadline is not None:
                    remaining = self.awaiting_start_deadline - time.monotonic()
                    if remaining <= 0:
                        self.awaiting_start = False
                        self.awaiting_start_deadline = None
                        self.changed.notify_all()
                        raise RuntimeError(
                            "Claude Code did not start the workflow turn within "
                            f"{self.START_ACK_TIMEOUT_SECONDS:.0f}s; plugin input may be paused."
                        )
                    try:
                        await asyncio.wait_for(self.changed.wait(), timeout=remaining)
                    except TimeoutError:
                        continue
                else:
                    await self.changed.wait()

    def reset_step_completion(self) -> None:
        """Clear post-submission turn-completion flags before dispatching a new workflow turn."""
        super().reset_step_completion()
        self.complete_step_requested = False

    async def interrupt_completed_turn(self) -> None:
        """Signal `turn_events` to abort the idle post-submission workflow turn in place."""
        async with self.changed:
            if (
                self.connected
                and self.workflow_turn is not None
                and not self.awaiting_start
                and not self.steers
            ):
                self.complete_step_requested = True
                self.changed.notify_all()

    async def stop_agent_runtime(self, *, fast: bool = False) -> None:
        """Close the `/inputs` stream, stop the Claude TUI pane, and reset latched turn errors."""
        await self.disconnect()
        await super().stop_agent_runtime(fast=fast)
        self.failure = None

    @classmethod
    def has_saved_member(
        cls, workflow_directory: Path, workgroup_name: str, agent_name: str,
    ) -> bool:
        """Return whether this Claude member already owns a `.session` binding file."""
        return cls.member_file_path(workflow_directory, workgroup_name, agent_name, ".session").is_file()

    async def is_healthy(self) -> bool:
        """Return whether the pane and `/inputs` stream are live and no CLI flag restart is pending."""
        if self.dormant:
            return await super().is_healthy()
        if self.config_restart_pending and self.active_turn is None and not self.awaiting_start:
            return False
        return self.connected and await super().is_healthy()

    def native_session_id(self) -> str | None:
        """Return this member's Claude Code session UUID (live or persisted in `.session`)."""
        if self.conversation_id is None:
            record = self.get_agent_file_path(".session")
            if record.is_file():
                try:
                    parsed = json.loads(record.read_bytes())
                    raw = parsed.get("id") if isinstance(parsed, dict) else None
                    if isinstance(raw, str) and raw.strip():
                        self.conversation_id = str(UUID(raw.strip()))
                except (OSError, ValueError, TypeError):
                    pass
        return self.conversation_id

    def conversation_files(self) -> tuple[Path, ...]:
        """Return this member's workflow-owned `<conversation_id>.jsonl` transcript if present."""
        conv_id = self.native_session_id()
        if conv_id is None:
            return ()
        path = session_directory(self.get_agent_file_path("")) / f"{conv_id}.jsonl"
        return (path.resolve(),) if path.is_file() else ()

    @classmethod
    async def remove_workflow_storage(cls, workflow_directory: Path) -> None:
        """Unlink profile-level project and transcript symlinks pointing into `workflow_directory`.

        Called by `WorkflowRunner.delete_workflow_session` during `fore-rsi delete`.
        """
        claude_directory = cls.harness_dir(workflow_directory)
        records_and_bindings: list[tuple[Path, dict[str, object]]] = []
        for record in claude_directory.glob("member-*.session"):
            with suppress(OSError, ValueError):
                parsed = json.loads(record.read_bytes())
                if isinstance(parsed, dict) and "id" in parsed:
                    records_and_bindings.append((record, parsed))
        for history_record in claude_directory.glob("member-*.history-sessions"):
            anchor = history_record.with_suffix(".session")
            with suppress(OSError):
                for raw_line in history_record.read_text(encoding="utf-8").splitlines():
                    if not raw_line.strip():
                        continue
                    with suppress(ValueError):
                        parsed = json.loads(raw_line)
                        if isinstance(parsed, dict) and "id" in parsed:
                            records_and_bindings.append((anchor, parsed))
        for record, binding in records_and_bindings:
            conversation = str(binding["id"])
            project_directory = session_directory(record)
            if "native_profile" not in binding:
                profile = Path(binding.get("profile") or binding["home"])
                remove_project_link(
                    get_claude_project_link(profile, conversation), project_directory
                )
            if "transcript_link" in binding:
                from uuid import UUID

                link_path = Path(binding["transcript_link"])
                remove_project_link(
                    link_path,
                    project_directory / f"{conversation}.jsonl",
                )
                try:
                    valid_uuid = str(UUID(conversation))
                except ValueError:
                    valid_uuid = ""
                if valid_uuid:
                    subagent_root = link_path.parent / valid_uuid
                    if subagent_root.is_dir() and not subagent_root.is_symlink():
                        shutil.rmtree(subagent_root, ignore_errors=True)

    # -------------------------------------------------------------------------
    # Custom HTTP routes (`/inputs`, `/turn`) and MCP / auth helpers
    # -------------------------------------------------------------------------

    async def open_inputs(self, request: Request) -> Response:
        """Stream NDJSON `{mode, text}` prompts to this member's `turn_events` plugin.

        Mounted at `GET /inputs` on `self.tool_mcp`. Rejects duplicate connections with HTTP 409,
        binds a unique `stream_token` so a closing prior stream after `reconnect()` cannot clobber
        a newly attached stream, holds ordinary `"queue"` messages until `self.active_turn is None`
        (so manual foreground turns finish uninterrupted), and calls `disconnect(stream_token)` on
        exit.

        Stream delivery flow:
            `GET /inputs` --> bind `stream_token` (409 if already attached)
                --> wait for `!awaiting_start` & (`complete_step_requested` | `steers` | idle `queue`)
                --> emit NDJSON `{mode, text}` --> on EOF/cancel: `disconnect(stream_token)`
        """
        if self.active_input_stream is not None:
            return Response(status_code=409)
        stream_token = object()
        self.active_input_stream = stream_token

        async def inputs() -> AsyncIterator[bytes]:
            try:
                async with self.changed:
                    self.changed.notify_all()
                while self.active_input_stream is stream_token:
                    async with self.changed:
                        await self.changed.wait_for(
                            lambda: (
                                self.active_input_stream is not stream_token
                                or (
                                    not self.awaiting_start
                                    and (
                                        self.complete_step_requested
                                        or self.steers
                                        or (self.active_turn is None and self.queue)
                                    )
                                )
                            )
                        )
                        if self.active_input_stream is not stream_token:
                            return
                        if self.complete_step_requested:
                            self.complete_step_requested = False
                            if self.workflow_turn is None or self.steers:
                                continue
                            line = json.dumps({"mode": "complete_step", "text": ""}) + "\n"
                        else:
                            mode, messages = (
                                ("steer", self.steers) if self.steers else ("queue", self.queue)
                            )
                            self.awaiting_start = True
                            self.awaiting_start_deadline = (
                                time.monotonic() + self.START_ACK_TIMEOUT_SECONDS
                            )
                            self.changed.notify_all()
                            line = json.dumps({"mode": mode, "text": messages.popleft()}) + "\n"
                    yield line.encode()
            finally:
                await self.disconnect(stream_token)

        return StreamingResponse(inputs(), media_type="application/x-ndjson")

    async def on_turn_event(self, request: Request) -> Response:
        """Process native session, model, and turn notifications from the Claude mod.

        Mounted at `POST /turn` on `self.tool_mcp`. Distinguishes automated workflow turns
        (`event["workflow"] == True`) from manual operator turns typed directly into the TUI, so
        manual turns reserve `active_turn` without satisfying or failing `wait_for_settle()`.
        """
        event = await request.json()
        if event["session_id"] != self.conversation_id:
            return Response(status_code=409)
        kind = event.get("event")
        if kind == "model":
            model = event.get("model")
            previous_model, effort = self.model_selection()
            if self.live_model_selection is not None and model != previous_model:
                effort = None
            self.record_model_selection(model, effort)
            return Response(status_code=200)
        async with self.changed:
            if kind == "session":
                bind_session_transcript(self.get_agent_file_path(""), Path(event["transcript"]))
            elif kind == "start":
                self.active_turn = event["turnId"]
                if event["workflow"]:
                    self.workflow_turn = self.active_turn
                    self.last_prompt_accepted = True
                    self.awaiting_start = False
                    self.awaiting_start_deadline = None
            elif kind == "complete":
                turn = event["turnId"]
                if self.active_turn == turn:
                    self.active_turn = None
                if self.workflow_turn == turn:
                    self.workflow_turn = None
                    self.complete_step_requested = False
                    if event["reason"] not in {"answer", "steered", "completed_step"}:
                        self.failure = f"Claude Code turn ended: {event['reason']}"
            elif kind == "failed":
                self.failure = event["error"]
                self.awaiting_start = False
                self.awaiting_start_deadline = None
                self.active_turn = None
                self.workflow_turn = None
                self.complete_step_requested = False
            self.changed.notify_all()
        return Response(status_code=200)

    async def disconnect(self, stream_token: object | None = None) -> None:
        """Detach the matching plugin stream, clear pending queues, and wake all turn waiters.

        When `stream_token` is supplied by `open_inputs`, leaves state untouched if a newer
        reconnected stream has already replaced it.
        """
        async with self.changed:
            if stream_token is not None and self.active_input_stream is not stream_token:
                return
            self.active_input_stream = None
            self.queue.clear()
            self.steers.clear()
            self.complete_step_requested = False
            self.awaiting_start = False
            self.awaiting_start_deadline = None
            self.active_turn = self.workflow_turn = None
            self.changed.notify_all()

    def tool_mcp_args(self) -> list[str]:
        """Build `--mcp-config` and `--allowedTools` flags for this member's ForeRSI role tools.

        Auto-allows only `mcp__fore_rsi__*` role tools while preserving user-configured MCP servers
        and explicit ask/deny rules in the operator's Claude profile.
        """
        if not self.tools:
            return []
        config = {"mcpServers": {"fore_rsi": self.tool_stdio_server()}}
        role_tools = ",".join(f"mcp__fore_rsi__{tool.__name__}" for tool in self.tools)
        return [
            f"--mcp-config={json.dumps(config, ensure_ascii=False)}",
            f"--allowedTools={role_tools}",
        ]

    @classmethod
    async def is_authenticated(cls, executable: Path, environment: dict[str, str]) -> bool:
        """Return whether `claude auth status --json` reports `loggedIn: true`."""
        returncode, stdout, _ = await run_auth_probe(
            [str(executable), "auth", "status", "--json"],
            environment=environment,
        )
        if returncode != 0:
            return False
        start = stdout.find("{")
        end = stdout.rfind("}")
        if start == -1 or end == -1 or end < start:
            return False
        try:
            return json.loads(stdout[start : end + 1]).get("loggedIn") is True
        except json.JSONDecodeError:
            return False

    @classmethod
    async def run_ephemeral_subagent(
        cls,
        executable: Path,
        *,
        prompt: str,
        cwd: Path,
        model: str | None = None,
        effort: ReasoningEffort | None = None,
        read_only: bool = False,
    ) -> EphemeralSubagentResult:
        """Execute `claude -p --output-format json --no-session-persistence`."""
        disallowed = ["EnterPlanMode", "ExitPlanMode", "AskUserQuestion", "Task", "Agent"]
        if read_only:
            disallowed.extend(["Edit", "Write", "NotebookEdit", "Bash"])
        cmd = [
            str(executable),
            "-p",
            "--output-format",
            "json",
            "--no-session-persistence",
            "--permission-mode",
            "dontAsk",
            f"--disallowedTools={','.join(disallowed)}",
        ]
        if model is not None:
            cmd.extend(["--model", model])
        if effort is not None:
            cmd.extend(["--effort", effort])
        stdout, stderr, code = await run_headless_cli(
            cmd, cwd=cwd, stdin_text=prompt, env=dict(os.environ)
        )
        parsed = parse_claude_ephemeral_json(stdout, fallback_model=model)
        if code != 0 and not parsed.output:
            detail = (stderr or stdout).strip()[-1200:] or f"exit status {code}"
            raise ToolError(f"Ephemeral `claude -p` failed: {detail}")
        return parsed


def parse_claude_ephemeral_json(
    stdout: str,
    *,
    fallback_model: str | None = None,
) -> EphemeralSubagentResult:
    """Extract final result text, model, tokens, and USD cost from `claude -p --output-format json`."""
    raw_text = stdout.strip()
    parsed: dict[str, object] | None = None
    for candidate in (raw_text, *(reversed(raw_text.splitlines()))):
        stripped = candidate.strip()
        if not stripped.startswith("{"):
            continue
        try:
            loaded = json.loads(stripped)
        except ValueError:
            continue
        if isinstance(loaded, dict):
            parsed = loaded
            break
    if parsed is None:
        return EphemeralSubagentResult(harness="claude", model=fallback_model, output=raw_text)

    if parsed.get("is_error") is True:
        raise ToolError(
            f"Ephemeral `claude -p` returned an error: {parsed.get('result') or raw_text}"
        )

    detected_model = fallback_model
    if isinstance(model_usage := parsed.get("modelUsage"), dict) and model_usage:
        first_model = next(iter(model_usage))
        if isinstance(first_model, str) and first_model:
            detected_model = first_model
    elif isinstance(parsed.get("model"), str) and parsed["model"]:
        detected_model = str(parsed["model"])

    usage = parsed.get("usage") if isinstance(parsed.get("usage"), dict) else {}
    assert isinstance(usage, dict)
    raw_cost = (
        float_field(parsed, "total_cost_usd")
        if isinstance(parsed.get("total_cost_usd"), (int, float))
        else None
    )
    result_text = str(parsed.get("result") or "").strip()
    return EphemeralSubagentResult(
        harness="claude",
        model=detected_model,
        output=result_text,
        input_tokens=int_field(usage, "input_tokens"),
        cache_read_tokens=int_field(usage, "cache_read_input_tokens"),
        cache_write_tokens=int_field(usage, "cache_creation_input_tokens"),
        output_tokens=int_field(usage, "output_tokens"),
        provider_cost_usd=raw_cost if raw_cost and raw_cost > 0.0 else None,
    )
