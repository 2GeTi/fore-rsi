# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Claude Code CLI runtime adapter streaming prompts and turn lifecycle events via `turn_events`."""

import asyncio
import json
import os
import subprocess
import sys
import time
from collections.abc import AsyncIterator, Sequence
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, ClassVar
from uuid import UUID, uuid4

from mcp.server.mcpserver.exceptions import ToolError
from starlette.requests import Request
from starlette.responses import Response, StreamingResponse

from forersi.agent_runtimes.account_profiles import (
    SIGNED_OUT_PROFILE_ID,
    apply_harness_profile_environment,
    default_harness_config_dir,
    describe_session_auth,
    find_claude_cli,
    harness_launch_environment_overrides,
    probe_session_oauth_pool_login,
    resolve_profile_config_dir,
    session_key_launch_overrides,
)
from forersi.agent_runtimes.authentication import (
    cached_account_auth_probe,
    prompt_login_choice,
    role_tool_permission_flags,
    run_auth_probe,
    run_interactive_login,
)
from forersi.agent_runtimes.base_runtime import (
    LOOPBACK_MCP_TIMEOUT_SECONDS,
    AgentRuntime,
    MessageDeliveryMode,
    PromptStartTimeout,
    resolve_ephemeral_subagent_auth,
)
from forersi.agent_runtimes.claude_code.context_window import (
    CLAUDE_1M_OPT_IN_SLUGS,
    build_claude_isolated_settings_payload,
    resolve_claude_effective_compact_tokens,
    resolve_claude_launch_context,
    same_claude_model_family,
)
from forersi.agent_runtimes.claude_code.record_file import (
    bind_session_transcript,
    heal_dangling_claude_tool_uses,
    is_bound_claude_transcript,
    prepare_claude_session,
    reconcile_claude_relocated_storage,
    remove_claude_workflow_storage,
    remove_project_link,
    session_directory,
    snapshot_claude_member_transcript,
    snapshot_claude_portable_storage,
)
from forersi.agent_runtimes.ephemeral import (
    DEFAULT_EPHEMERAL_TIMEOUT_SECONDS,
    EphemeralSubagentError,
    EphemeralSubagentResult,
    run_headless_cli,
    spawn_headless_tree,
    stop_headless_runner,
    terminate_ephemeral_tree,
    wait_for_leader_exit,
)
from forersi.agent_runtimes.installation import (
    get_or_install_cli,
    resolve_cli_executable,
)
from forersi.agent_runtimes.isolation import (
    CLAUDE_SECRET_ENV_KEYS,
    isolated_harness_cli_flags,
)
from forersi.agent_runtimes.lifecycle.context_window import normalize_model_slug
from forersi.agent_runtimes.tools.tool_mcp import (
    AgentTool,
    ToolMcpHost,
)
from forersi.agent_runtimes.usage.pricing import float_field, int_field
from forersi.config import AgentConfig, ReasoningEffort
from forersi.utils.paths import append_unique_lines, stage_runtime_asset, write_private_text

if TYPE_CHECKING:
    from forersi.agent_runtimes.lifecycle.windows_job import WindowsProcessJob

__all__ = [
    "ClaudeCodeAgentRuntime",
]


class ClaudeCodeAgentRuntime(AgentRuntime):
    """Drive one visible Claude Code TUI session over private `/inputs` and `/turn` HTTP routes.

    Each member mounts two custom Starlette routes alongside its MCP endpoint on `self.tool_mcp`:
    the bundled `turn_events` plugin opens a long-lived `GET /inputs` NDJSON stream to pull
    workflow prompts without touching the operator's prompt box, and posts `POST /turn` events
    (`session`, `start`, `complete`, `failed`) as Claude Code executes turns.

    Prompt stream & turn state machine:
        turn_events plugin --> GET /inputs (marks `connected = True`)
        send_message(mode) --> enqueue on `steers` (priority) or `queue` (idle-only)
                           --> `open_inputs` yields `{mode, text}` when `!pending_delivery`
                               and (`steers` non-empty or `active_turn is None`)
        POST /turn:
            +-- "session"  --> bind_session_transcript (link native transcript to workflow store)
            +-- "start"    --> set `active_turn`; if `workflow`, set `workflow_turn` & clear `pending_delivery`
            +-- "complete" --> clear matching turn; latch `failure` if reason not in {"answer", "steered"}
            +-- "failed"   --> latch `failure` and wake `wait_for_settle()`
    """

    harness_name = "claude"
    has_native_web_fetch: ClassVar[bool] = True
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
        extra_directories: Sequence[Path] = (),
        agent_working_directory: Path | None = None,
        context_scope_root: Path | None = None,
    ) -> None:
        """Mount `/inputs` and `/turn` routes on `self.tool_mcp` and initialize turn queues."""
        super().__init__(
            agent_config,
            workflow_directory,
            workgroup_name=workgroup_name,
            agent_name=agent_name,
            tool_mcp_host=tool_mcp_host,
            tools=tools,
            extra_directories=extra_directories,
            agent_working_directory=agent_working_directory,
            context_scope_root=context_scope_root,
        )
        self.tool_mcp.custom_route("/inputs", methods=["GET"])(self.open_inputs)
        self.tool_mcp.custom_route("/turn", methods=["POST"])(self.on_turn_event)
        self.profile_environment: dict[str, str] = {}
        self.conversation_id: str | None = None
        self.changed = asyncio.Condition()
        self.active_input_stream: object | None = None
        self.awaiting_start_deadline: float | None = None
        self.complete_step_requested = False
        self.active_turn: str | None = None
        self.workflow_turn: str | None = None
        self.launched_max_subagents: int | None = agent_config.max_subagents
        self.launched_context_settings: int = agent_config.auto_compact_tokens
        self.launched_tool_names: tuple[str, ...] = tuple(tool.__name__ for tool in self.tools)
        self.launched_directories: tuple[Path, ...] = self.accessible_directories()
        self.launched_skill_directories: tuple[Path, ...] = self.skill_directories
        self.config_restart_pending = False
        self.headless_executable: Path | None = None
        self.headless_runner_task: asyncio.Task[None] | None = None
        self.headless_process: asyncio.subprocess.Process | None = None
        self.headless_job = None
        self.headless_in_flight_tool_ids: set[str] = set()
        self.headless_subagent_tool_ids: set[str] = set()
        self.headless_compacting = False
        self.interactive_subagent_turns: set[tuple[str, str]] = set()
        self.headless_preempt_requested = False
        self.kick_in_progress = False
        self._headless_stdin_lock = asyncio.Lock()
        self._headless_turn_result_seq: int = 0
        self._headless_control_error_ids: set[str] = set()

    @property
    def connected(self) -> bool:
        """Return whether an active `turn_events` `/inputs` stream is attached."""
        return self.active_input_stream is not None

    # -------------------------------------------------------------------------
    # Pre-session CLI installation and interactive authentication
    # -------------------------------------------------------------------------

    @classmethod
    async def ensure_installed(cls) -> Path:
        """Resolve `$FORERSI_CLAUDE_EXECUTABLE` if set, or locate/install the official `claude` CLI.

        Called by `sessions.host` before session creation and by `AgentRuntime.start()`.
        """
        if launcher := os.environ.get("FORERSI_CLAUDE_EXECUTABLE"):
            executable = resolve_cli_executable(os.path.expanduser(launcher))
            if executable is None:
                raise FileNotFoundError(
                    f"FORERSI_CLAUDE_EXECUTABLE is not an executable: {launcher!r}"
                )
            return executable
        return await get_or_install_cli(
            cls.harness_name,
            Path.home() / ".local" / "bin" / ("claude.exe" if os.name == "nt" else "claude"),
            "https://claude.ai/install.ps1" if os.name == "nt" else "https://claude.ai/install.sh",
            shell="bash",
        )

    @classmethod
    async def _has_session_oauth_login(
        cls,
        executable: Path,
        *,
        model: str | None,
        session_dir: Path | None,
    ) -> bool:
        auth_mode = describe_session_auth("claude", session_dir, default_model=model).mode
        extra = session_key_launch_overrides("claude", session_dir, entry=None, auth_mode=auth_mode)

        async def _probe_one(profile_id: str | None) -> bool:
            env = apply_harness_profile_environment(
                "claude",
                extra_overrides=extra,
                profile_id=profile_id,
            )
            return await cls.is_authenticated(executable, env)

        return await probe_session_oauth_pool_login(
            "claude",
            session_dir,
            model=model,
            probe_profile=_probe_one,
        )

    @classmethod
    async def ensure_authenticated(
        cls,
        executable: Path,
        *,
        model: str | None = None,
        session_dir: Path | None = None,
    ) -> None:
        """Check `claude auth status --json` (or 1-token session keys) across the session pool and guide interactive login."""
        await cls._ensure_session_or_interactive_auth(
            executable,
            lambda exe: cls._has_session_oauth_login(exe, model=model, session_dir=session_dir),
            harness_key="claude",
            model=model,
            session_dir=session_dir,
        )

    @classmethod
    async def interactive_sign_in(
        cls,
        executable: Path,
        *,
        environment: dict[str, str],
        model: str | None = None,
    ) -> bool:
        """Run interactive `claude auth login` scoped to `environment`."""
        _ = model
        choice = await prompt_login_choice(
            "Choose how to authenticate Claude Code:",
            (
                "Sign in with Claude subscription",
                "Sign in with Anthropic Console (API billing)",
            ),
        )
        flag = "--claudeai" if choice == 0 else "--console"
        return_code = await run_interactive_login(
            [str(executable), "auth", "login", flag],
            environment=environment,
        )
        return return_code == 0 and await cls.is_authenticated(executable, environment)

    @classmethod
    async def can_open_standby(
        cls,
        *,
        model: str | None = None,
        session_dir: Path | None = None,
    ) -> bool:
        """Return non-interactively whether `claude` is installed and signed in."""
        return await cls._can_open_session_standby(
            find_claude_cli(),
            lambda exe: cls._has_session_oauth_login(exe, model=model, session_dir=session_dir),
            model=model,
            session_dir=session_dir,
        )

    # -------------------------------------------------------------------------
    # Core member lifecycle (launch command, prompt dispatch, settlement)
    # -------------------------------------------------------------------------

    def prepare_claude_command_options(
        self,
        *,
        system_prompt: str | None,
        disable_slash_commands_when_no_skills: bool = False,
    ) -> tuple[list[str], Path, Path]:
        """Bind the member's Claude session/context state and return `(common_options, profile, instructions)`."""
        profile = resolve_profile_config_dir(
            "claude",
            self.resolve_member_oauth_profile_id(),
        ).resolve()
        self.profile_environment = {}
        session_arguments, self.conversation_id = prepare_claude_session(
            self.get_agent_file_path(""), profile
        )
        selected_model, auto_compact_window, context_env = resolve_claude_launch_context(
            profile,
            self.agent_working_directory,
            requested_model=self.agent_config.model,
            resuming_in_place="--resume" in session_arguments,
            auto_compact_tokens=self.agent_config.auto_compact_tokens,
            session_env_overrides=self.member_session_key_overrides(),
        )
        self.profile_environment.update(context_env)
        disallowed_tools = ["EnterPlanMode", "ExitPlanMode", "AskUserQuestion"]
        if self.agent_config.max_subagents == 0:
            disallowed_tools.extend(["Task", "Agent"])
        permission_flags = role_tool_permission_flags(
            "claude",
            writable=True,
            extra_allowed=tuple(f"mcp__forersi__{tool.__name__}" for tool in self.tools),
            extra_disallowed=disallowed_tools,
        )
        self.launched_max_subagents = self.agent_config.max_subagents
        self.launched_context_settings = self.agent_config.auto_compact_tokens
        self.launched_tool_names = tuple(tool.__name__ for tool in self.tools)
        self.launched_directories = self.accessible_directories()
        self.launched_skill_directories = self.skill_directories
        self.config_restart_pending = False
        self.acknowledge_profile_reload()
        options = [
            *session_arguments,
            *permission_flags,
            *isolated_harness_cli_flags("claude"),
            *self.claude_add_dir_args(),
            "--name",
            self.session_display_name,
        ]
        settings_file = self.get_agent_file_path(".settings.json")
        if settings_payload := build_claude_isolated_settings_payload(
            profile,
            self.context_scope_root,
            writable=True,
        ):
            write_private_text(
                settings_file,
                json.dumps(settings_payload, ensure_ascii=False) + "\n",
            )
            options.extend(["--settings", str(settings_file.resolve())])
        else:
            settings_file.unlink(missing_ok=True)
        if selected_model is not None:
            options.extend(["--model", selected_model])
        if auto_compact_window is not None:
            options.extend(["--autocompact", str(auto_compact_window)])
        if self.agent_config.effort is not None:
            options.extend(["--effort", self.agent_config.effort])
        skill_plugin_dir: Path | None = None
        if self.skill_directories:
            from forersi.workflow_runtimes.knowledge.skills import ensure_claude_skill_plugin_dir

            skill_plugin_dir = ensure_claude_skill_plugin_dir(self.skill_directories)
            if skill_plugin_dir is not None:
                options.extend(["--plugin-dir", str(skill_plugin_dir)])
                if not any(
                    skill_plugin_dir.is_relative_to(accessible)
                    for accessible in self.launched_directories
                ):
                    options.extend(["--add-dir", str(skill_plugin_dir)])
        if disable_slash_commands_when_no_skills and skill_plugin_dir is None:
            options.append("--disable-slash-commands")
        instructions = self._write_instructions_unless_frozen(system_prompt)
        return options, profile, instructions

    HEADLESS_STDIN_WRITE_TIMEOUT_SECONDS: ClassVar[float] = 15.0
    HEADLESS_INTERRUPT_TIMEOUT_SECONDS: ClassVar[float] = 2.5
    HEADLESS_STREAM_POLL_INTERVAL_SECONDS: ClassVar[float] = 30.0
    HEADLESS_IDLE_STALL_TIMEOUT_SECONDS: ClassVar[float] = 900.0
    HEADLESS_TOOL_STALL_TIMEOUT_SECONDS: ClassVar[float] = 1_800.0
    HEADLESS_LEADER_EXIT_TIMEOUT_SECONDS: ClassVar[float] = 3.0
    HEADLESS_STDERR_DRAIN_TIMEOUT_SECONDS: ClassVar[float] = 2.0
    HEADLESS_PROCESS_WAIT_TIMEOUT_SECONDS: ClassVar[float] = 2.0

    def has_live_headless_process(self) -> bool:
        """Return whether the sticky warm persistent `claude` stream-json daemon is alive."""
        return (
            self.headless_active
            and self.headless_process is not None
            and self.headless_process.returncode is None
        )

    def build_launch_command(
        self,
        executable: Path,
        *,
        system_prompt: str | None = None,
    ) -> list[str]:
        """Prepare the member's session binding and return the replayable `claude` CLI command."""
        options, _, instructions = self.prepare_claude_command_options(system_prompt=system_prompt)
        plugin_dir = stage_runtime_asset(
            Path(__file__).resolve().with_name("turn_events"), "claude_code"
        )
        options.extend(["--plugin-dir", str(plugin_dir)])
        if instructions.is_file():
            self.profile_environment["FORERSI_ROLE_FILE"] = str(instructions)
        return [str(executable), *self.tool_mcp_args(), *options]

    def prepare_dormant_identity(self, *, system_prompt: str | None) -> None:
        """Allocate `.session` UUID and `.instructions.md` so `native_session_id` resolves while dormant."""
        profile = resolve_profile_config_dir(
            "claude",
            self.resolve_member_oauth_profile_id(),
        ).resolve()
        self.profile_environment = {}
        _, self.conversation_id = prepare_claude_session(self.get_agent_file_path(""), profile)
        self._write_instructions_unless_frozen(system_prompt)

    async def open_headless_turn(self) -> bool:
        """Prepare PTY-less persistent `claude -p --input-format stream-json` execution."""
        if self.has_live_headless_process():
            return True
        self.headless_executable = await self.ensure_installed()
        self.prepare_dormant_identity(system_prompt=self.effective_system_prompt())
        self.failure = None
        return True

    async def release_headless_for_pane_attach(self) -> None:
        """Stop any lingering headless Claude daemon cleanly before attaching an interactive TUI pane."""
        await self.stop_headless_turn()

    def build_headless_command(self, executable: Path) -> tuple[list[str], Path]:
        """Build a persistent `claude -p --input-format stream-json` command and return `(argv, profile)`."""
        common_options, profile, instructions = self.prepare_claude_command_options(
            system_prompt=self.effective_system_prompt(),
            disable_slash_commands_when_no_skills=True,
        )
        options = [
            "-p",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--verbose",
            "--include-hook-events",
            "--forward-subagent-text",
            *common_options,
        ]
        if instructions.is_file() and instructions.stat().st_size > 0:
            options.extend(["--append-system-prompt-file", str(instructions)])
        return [str(executable), *self.tool_mcp_args(), *options], profile

    async def run_headless_turn_loop(self) -> None:
        """Drive a sticky warm persistent `claude -p --input-format stream-json` daemon across turns.

        Persistent daemon loop:
            claim initial `queue`/`steer` --> `build_headless_command` --> `spawn_headless_tree`
                --> write NDJSON `{"type":"user",...}` (keeping `stdin` open)
                --> stream NDJSON events (`system`, `assistant`, `user`, `control_response`, `result`)
                --> on `result`: sync transcript, release `wait_for_settle()`, flush steers or park at 0 CPU
                --> on next turn: write next NDJSON `user` line (resetting stall timers)
                --> on restart/reload/failure/close: close `stdin`, reap tree, heal dangling tools only if crashed
        """
        current_task = asyncio.current_task()
        try:
            while not self.closed:
                async with self.changed:
                    has_pending_steer = bool(self.steers) and not self.step_completed
                    if self.failure is not None or (not has_pending_steer and not self.queue):
                        self.pending_delivery = None
                        self.awaiting_start_deadline = None
                        self.active_turn = None
                        self.workflow_turn = None
                        if self.headless_runner_task is current_task:
                            self.headless_runner_task = None
                        self.changed.notify_all()
                        return
                    dispatched_mode: MessageDeliveryMode = "queue" if self.queue else "steer"
                    prompt = self.begin_prompt(dispatched_mode)
                    self._begin_headless_turn_state()

                executable = self.headless_executable or await self.ensure_installed()
                self.headless_executable = executable
                command, profile = await asyncio.to_thread(self.build_headless_command, executable)
                environment = apply_harness_profile_environment(
                    "claude",
                    profile_id=self.resolve_member_oauth_profile_id(),
                    extra_overrides=self.launch_environment(),
                )
                process, job = await spawn_headless_tree(
                    command,
                    cwd=self.agent_working_directory,
                    env=environment,
                    stdin_mode=asyncio.subprocess.PIPE,
                    stdout_mode=asyncio.subprocess.PIPE,
                    stderr_mode=asyncio.subprocess.PIPE,
                )
                self.headless_process = process
                self.headless_job = job
                assert process.stdout is not None and process.stderr is not None
                stderr_task = asyncio.create_task(process.stderr.read())
                err_bytes = b""
                turn_in_flight = True
                active_prompt = prompt
                active_mode: MessageDeliveryMode = dispatched_mode
                result_error: str | None = None
                try:
                    try:
                        await self._write_headless_line(
                            process,
                            _format_claude_stream_user_input(prompt),
                            timeout=self.HEADLESS_STDIN_WRITE_TIMEOUT_SECONDS,
                        )
                    except (BrokenPipeError, ConnectionResetError, OSError, TimeoutError):
                        _close_headless_stdin(process)
                    (
                        turn_in_flight,
                        active_prompt,
                        active_mode,
                        result_error,
                    ) = await self._stream_headless_daemon(
                        process,
                        profile=profile,
                        initial_prompt=prompt,
                        initial_mode=dispatched_mode,
                    )
                except BaseException:
                    _close_headless_stdin(process)
                    await terminate_ephemeral_tree(process, job)
                    raise
                finally:
                    # Close stdin and reap the process tree with bounded timeouts so slots never hang.
                    _close_headless_stdin(process)
                    try:
                        try:
                            with suppress(TimeoutError):
                                await asyncio.wait_for(
                                    wait_for_leader_exit(process),
                                    timeout=self.HEADLESS_LEADER_EXIT_TIMEOUT_SECONDS,
                                )
                            await terminate_ephemeral_tree(process, job)
                        except asyncio.CancelledError:
                            await asyncio.shield(terminate_ephemeral_tree(process, job))
                            if not stderr_task.done():
                                stderr_task.cancel()
                            with suppress(asyncio.CancelledError, OSError, RuntimeError):
                                await stderr_task
                            raise
                        try:
                            err_bytes = await asyncio.wait_for(
                                stderr_task,
                                timeout=self.HEADLESS_STDERR_DRAIN_TIMEOUT_SECONDS,
                            )
                        except asyncio.CancelledError:
                            if not stderr_task.done():
                                stderr_task.cancel()
                            with suppress(asyncio.CancelledError, OSError, RuntimeError):
                                await stderr_task
                            raise
                        except (TimeoutError, OSError, RuntimeError):
                            if not stderr_task.done():
                                stderr_task.cancel()
                            try:
                                await stderr_task
                            except asyncio.CancelledError:
                                if current_task is not None and current_task.cancelling() > 0:
                                    raise
                            except (OSError, RuntimeError):
                                pass
                            err_bytes = b""
                        with suppress(TimeoutError, OSError, RuntimeError):
                            await asyncio.wait_for(
                                process.wait(),
                                timeout=self.HEADLESS_PROCESS_WAIT_TIMEOUT_SECONDS,
                            )
                    finally:
                        if not stderr_task.done():
                            stderr_task.cancel()
                        self.headless_process = None
                        self.headless_job = None
                        self.headless_in_flight_tool_ids.clear()
                        self.headless_compacting = False
                        self._headless_control_error_ids.clear()
                        had_subs = bool(self.headless_subagent_tool_ids)
                        self.headless_subagent_tool_ids.clear()
                        if had_subs and self.on_model_selection_changed is not None:
                            self.on_model_selection_changed()
                    await asyncio.to_thread(self.sync_headless_transcript, profile)
                    # Heal dangling tool_use blocks ONLY on crash/kill/broken-pipe mid-turn.
                    if (
                        turn_in_flight
                        and (
                            self.headless_preempt_requested
                            or result_error is not None
                            or (process.returncode or 0) != 0
                        )
                        and self.conversation_id is not None
                    ):
                        owned_path = (
                            session_directory(self.get_agent_file_path(""))
                            / f"{self.conversation_id}.jsonl"
                        )
                        with suppress(OSError):
                            await asyncio.to_thread(heal_dangling_claude_tool_uses, owned_path)

                if turn_in_flight:
                    rc = process.returncode or 0
                    async with self.changed:
                        self.active_turn = None
                        self.workflow_turn = None
                        was_completed_step = self.complete_step_requested
                        was_preempted = self.headless_preempt_requested
                        self.complete_step_requested = False
                        self.headless_preempt_requested = False
                        if was_preempted and self.pending_delivery is not None:
                            self._requeue_preempted_unstarted_prompt(active_prompt, active_mode)
                        if not was_completed_step and not was_preempted and not self.closed:
                            if result_error:
                                self.failure = result_error
                            elif rc != 0:
                                err_tail = err_bytes.decode("utf-8", errors="replace").strip()[
                                    -800:
                                ]
                                self.failure = (
                                    f"Claude Code headless turn failed: {err_tail}"
                                    if err_tail
                                    else f"Claude Code headless turn exited with status {rc}"
                                )
                            elif self.pending_delivery is not None:
                                self.failure = "Claude Code exited before starting the turn."
                        self.changed.notify_all()
        except Exception as error:
            async with self.changed:
                if not self.closed and self.failure is None:
                    self.failure = str(error) or type(error).__name__
                self.awaiting_start_deadline = None
                self.active_turn = None
                self.workflow_turn = None
                self.complete_step_requested = False
                self.headless_preempt_requested = False
                self.changed.notify_all()
        finally:
            async with self.changed:
                if self.headless_runner_task is current_task:
                    self.headless_runner_task = None
                    self.pending_delivery = None
                    self.awaiting_start_deadline = None
                    if (
                        not self.closed
                        and self.headless_active
                        and self.failure is None
                        and (self.queue or self.has_ready_steers)
                    ):
                        next_mode: MessageDeliveryMode = "queue" if self.queue else "steer"
                        self.pending_delivery = next_mode
                        self.awaiting_start_deadline = (
                            time.monotonic() + self.START_ACK_TIMEOUT_SECONDS
                        )
                        self.headless_runner_task = asyncio.create_task(
                            self.run_headless_turn_loop()
                        )
                self.changed.notify_all()

    def _begin_headless_turn_state(self) -> None:
        """Reset per-turn tracking fields while holding `self.changed`."""
        self.awaiting_start_deadline = time.monotonic() + self.START_ACK_TIMEOUT_SECONDS
        turn_id = f"headless-{uuid4().hex}"
        self.active_turn = turn_id
        self.workflow_turn = turn_id
        self.complete_step_requested = False
        self.headless_preempt_requested = False
        self.headless_in_flight_tool_ids.clear()
        self.headless_subagent_tool_ids.clear()
        self.headless_compacting = False
        self._headless_control_error_ids.clear()
        self.changed.notify_all()

    def _requeue_preempted_unstarted_prompt(
        self,
        prompt: str,
        dispatched_mode: MessageDeliveryMode,
    ) -> None:
        """Combine an unstarted queued prompt with pending steers while holding `self.changed`."""
        if dispatched_mode == "queue":
            steered_notes = "\n\n".join(
                entry["message"] for entry in self.steers if entry.get("message")
            )
            self.clear_steers()
            self.pending_delivery = None
            self.queue.appendleft(f"{prompt}\n\n{steered_notes}" if steered_notes else prompt)
        else:
            self.pending_delivery = None

    async def _write_headless_line(
        self,
        process: asyncio.subprocess.Process,
        payload: str,
        *,
        timeout: float,
    ) -> None:
        """Write one NDJSON line to `process.stdin` under `_headless_stdin_lock` without closing."""
        async with self._headless_stdin_lock:
            if (
                process.stdin is None
                or process.stdin.is_closing()
                or process.returncode is not None
            ):
                raise BrokenPipeError("Claude Code headless stdin pipe is closed.")
            encoded = (payload.rstrip("\r\n") + "\n").encode("utf-8")
            process.stdin.write(encoded)
            await asyncio.wait_for(process.stdin.drain(), timeout=timeout)

    async def _interrupt_headless_turn(
        self,
        process: asyncio.subprocess.Process,
        job: "WindowsProcessJob | None",
        *,
        target_turn_id: str | None,
        target_result_seq: int,
    ) -> None:
        """Send native `control_request` (`interrupt`) on stdin, falling back to tree kill on timeout."""
        request_id = f"interrupt-{uuid4().hex}"
        payload = _format_claude_control_interrupt(request_id)
        try:
            async with self._headless_stdin_lock:
                async with self.changed:
                    if (
                        self.headless_process is not process
                        or process.returncode is not None
                        or self._headless_turn_result_seq != target_result_seq
                        or (target_turn_id is not None and self.workflow_turn != target_turn_id)
                    ):
                        return
                if process.stdin is None or process.stdin.is_closing():
                    raise BrokenPipeError("Claude Code headless stdin pipe is closed.")
                process.stdin.write((payload + "\n").encode("utf-8"))
                await asyncio.wait_for(
                    process.stdin.drain(),
                    timeout=self.HEADLESS_INTERRUPT_TIMEOUT_SECONDS,
                )
        except (BrokenPipeError, ConnectionResetError, OSError, TimeoutError):
            await terminate_ephemeral_tree(process, job)
            return

        deadline = time.monotonic() + self.HEADLESS_INTERRUPT_TIMEOUT_SECONDS
        async with self.changed:
            while True:
                if (
                    self.headless_process is not process
                    or process.returncode is not None
                    or self._headless_turn_result_seq != target_result_seq
                    or (target_turn_id is not None and self.workflow_turn != target_turn_id)
                ):
                    return
                if request_id in self._headless_control_error_ids:
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                with suppress(TimeoutError):
                    await asyncio.wait_for(self.changed.wait(), timeout=remaining)
        await terminate_ephemeral_tree(process, job)

    async def _stream_headless_daemon(
        self,
        process: asyncio.subprocess.Process,
        *,
        profile: Path,
        initial_prompt: str,
        initial_mode: MessageDeliveryMode,
    ) -> tuple[bool, str, MessageDeliveryMode, str | None]:
        """Read NDJSON turns from a persistent `claude` daemon, parking at 0 CPU between turns.

        Returns `(turn_in_flight, active_prompt, active_mode, result_error)`. When `turn_in_flight`
        is `False`, the daemon exited cleanly while parked or after settling its final turn.
        """
        stdout = process.stdout
        assert stdout is not None
        active_prompt = initial_prompt
        active_mode: MessageDeliveryMode = initial_mode
        result_error: str | None = None
        buffer = bytearray()
        last_activity_mono = time.monotonic()
        last_stdout_mono = last_activity_mono

        while True:
            try:
                chunk = await asyncio.wait_for(
                    stdout.read(16384),
                    timeout=self.HEADLESS_STREAM_POLL_INTERVAL_SECONDS,
                )
            except TimeoutError:
                now = time.monotonic()
                if self.headless_in_flight_tool_ids or self.headless_subagent_tool_ids:
                    tool_silent = now - last_stdout_mono
                    if tool_silent >= self.HEADLESS_TOOL_STALL_TIMEOUT_SECONDS:
                        raise TimeoutError(
                            f"Claude Code headless turn stalled with silent in-flight "
                            f"tool/subagent for {tool_silent:.0f}s."
                        ) from None
                    last_activity_mono = now
                    continue
                idle_elapsed = now - last_activity_mono
                if idle_elapsed >= self.HEADLESS_IDLE_STALL_TIMEOUT_SECONDS:
                    raise TimeoutError(
                        f"Claude Code headless turn stalled with no stream or tool "
                        f"activity for {idle_elapsed:.0f}s."
                    ) from None
                continue
            if not chunk:
                if buffer:
                    tail_line = buffer.decode("utf-8", errors="replace")
                    saw_result, stream_error = await self._apply_headless_raw_line(tail_line)
                    if stream_error:
                        result_error = stream_error
                    if saw_result:
                        await self._settle_headless_daemon_result(
                            profile=profile,
                            active_prompt=active_prompt,
                            active_mode=active_mode,
                            result_error=result_error,
                        )
                        return False, active_prompt, active_mode, None
                return True, active_prompt, active_mode, result_error
            now = time.monotonic()
            last_activity_mono = now
            last_stdout_mono = now
            buffer.extend(chunk)
            while (nl := buffer.find(b"\n")) != -1:
                raw_line = bytes(buffer[:nl]).decode("utf-8", errors="replace")
                del buffer[: nl + 1]
                saw_result, stream_error = await self._apply_headless_raw_line(raw_line)
                if stream_error:
                    result_error = stream_error
                if saw_result:
                    await self._settle_headless_daemon_result(
                        profile=profile,
                        active_prompt=active_prompt,
                        active_mode=active_mode,
                        result_error=result_error,
                    )
                    result_error = None
                    next_turn = await self._park_and_dispatch_next_headless_turn(process)
                    if next_turn is None:
                        return False, active_prompt, active_mode, None
                    active_prompt, active_mode = next_turn
                    woke_mono = time.monotonic()
                    last_activity_mono = woke_mono
                    last_stdout_mono = woke_mono

    async def _settle_headless_daemon_result(
        self,
        *,
        profile: Path,
        active_prompt: str,
        active_mode: MessageDeliveryMode,
        result_error: str | None,
    ) -> None:
        """Sync transcript and settle one completed/interrupted turn on the warm daemon."""
        await asyncio.to_thread(self.sync_headless_transcript, profile)
        async with self.changed:
            self._headless_turn_result_seq += 1
            was_completed_step = self.complete_step_requested
            was_preempted = self.headless_preempt_requested
            self.complete_step_requested = False
            self.headless_preempt_requested = False
            self.active_turn = None
            if was_preempted and self.pending_delivery is not None:
                self._requeue_preempted_unstarted_prompt(active_prompt, active_mode)
            if not was_completed_step and not was_preempted and not self.closed:
                if result_error:
                    self.failure = result_error
                elif self.pending_delivery is not None:
                    self.failure = "Claude Code exited before starting the turn."
            if self.failure is not None or (not self.has_ready_steers and not self.queue):
                self.workflow_turn = None
                self.awaiting_start_deadline = None
            self.changed.notify_all()

    async def _park_and_dispatch_next_headless_turn(
        self,
        process: asyncio.subprocess.Process,
    ) -> tuple[str, MessageDeliveryMode] | None:
        """Park the warm daemon purely event-driven (0 CPU, 0 polling) until next prompt or exit."""
        while True:
            self.sync_profile_reload_if_needed()
            if (
                self.closed
                or not self.headless_active
                or self.failure is not None
                or self.config_restart_pending
                or self.profile_reload_pending
                or process.returncode is not None
                or process.stdin is None
                or process.stdin.is_closing()
            ):
                _close_headless_stdin(process)
                return None

            next_prompt: str | None = None
            next_mode: MessageDeliveryMode = "queue"
            wait_needed = False
            async with self.changed:
                if self.closed or not self.headless_active or self.failure is not None:
                    _close_headless_stdin(process)
                    return None
                has_pending_steer = bool(self.steers) and not self.step_completed
                if self.queue or has_pending_steer:
                    next_mode = "queue" if self.queue else "steer"
                    next_prompt = self.begin_prompt(next_mode)
                    self._begin_headless_turn_state()
                else:
                    wait_needed = True

            if wait_needed:

                async def _wait_for_state_change() -> None:
                    async with self.changed:
                        if (
                            self.closed
                            or not self.headless_active
                            or self.failure is not None
                            or self.config_restart_pending
                            or self.profile_reload_pending
                            or self.queue
                            or (bool(self.steers) and not self.step_completed)
                        ):
                            return
                        await self.changed.wait()

                change_task = asyncio.create_task(_wait_for_state_change())
                exit_task = asyncio.create_task(process.wait())
                try:
                    await asyncio.wait(
                        (change_task, exit_task),
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                finally:
                    for task in (change_task, exit_task):
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(change_task, exit_task, return_exceptions=True)
                continue

            if next_prompt is not None:
                try:
                    await self._write_headless_line(
                        process,
                        _format_claude_stream_user_input(next_prompt),
                        timeout=self.HEADLESS_STDIN_WRITE_TIMEOUT_SECONDS,
                    )
                    return next_prompt, next_mode
                except (BrokenPipeError, ConnectionResetError, OSError, TimeoutError):
                    async with self.changed:
                        if next_mode == "queue":
                            self.queue.appendleft(next_prompt)
                        else:
                            self.steers.appendleft({"sender": "workflow", "message": next_prompt})
                        self.pending_delivery = None
                        self.awaiting_start_deadline = None
                        self.active_turn = None
                        self.workflow_turn = None
                        self.changed.notify_all()
                    _close_headless_stdin(process)
                    return None

    async def _apply_headless_raw_line(self, raw_line: str) -> tuple[bool, str | None]:
        """Decode one NDJSON line and return `(is_result_event, error_message)`."""
        stripped = raw_line.strip()
        if not stripped.startswith("{"):
            return False, None
        try:
            event = json.loads(stripped)
        except ValueError:
            return False, None
        if not isinstance(event, dict):
            return False, None
        is_result = event.get("type") == "result"
        return is_result, await self.apply_headless_stream_event(event)

    async def _accept_headless_turn_started(self) -> None:
        """Mark the pending turn prompt as accepted by the warm daemon once turn output starts."""
        if self.pending_delivery is None or self.headless_preempt_requested:
            return
        async with self.changed:
            if self.pending_delivery is not None and not self.headless_preempt_requested:
                self.accept_prompt()
                self.awaiting_start_deadline = None
                self.changed.notify_all()

    async def apply_headless_stream_event(self, event: dict[str, object]) -> str | None:
        """Update model selection, stream activity, compaction, and tool state; return `result` error."""
        kind = event.get("type")
        is_root_event = not event.get("parent_tool_use_id") and not event.get("parentToolUseID")
        if kind == "control_response":
            response = event.get("response")
            if isinstance(response, dict) and response.get("subtype") == "error":
                req_id = response.get("request_id")
                if isinstance(req_id, str) and req_id:
                    async with self.changed:
                        self._headless_control_error_ids.add(req_id)
                        self.changed.notify_all()
            return None
        if kind == "system":
            subtype = event.get("subtype")
            if subtype == "init" or subtype in (
                "hook_started",
                "hook_progress",
                "hook_response",
                "task_started",
            ):
                await self._accept_headless_turn_started()
            hook_event = str(event.get("hook_event") or event.get("hook_name") or "")
            if (
                subtype in ("pre_compact", "PreCompact", "compacting")
                or (subtype == "status" and event.get("status") == "compacting")
                or (subtype == "hook_started" and "PreCompact" in hook_event)
            ):
                self.headless_compacting = True
            elif (
                subtype in ("compact_boundary", "post_compact", "PostCompact")
                or (
                    subtype == "status" and event.get("status") is None and self.headless_compacting
                )
                or (subtype in ("hook_started", "hook_response") and "PostCompact" in hook_event)
            ):
                self.headless_compacting = False
            if is_root_event and isinstance(model := event.get("model"), str) and model:
                self.record_model_selection(model, self.agent_config.effort)
            self.record_stream_activity(assistant_output=False)
        elif kind == "assistant":
            await self._accept_headless_turn_started()
            msg = event.get("message")
            if isinstance(msg, dict):
                if is_root_event and isinstance(model := msg.get("model"), str) and model:
                    prior = self.live_model_selection[0] if self.live_model_selection else ""
                    effective_model = (
                        f"{model.strip()}[1m]"
                        if "[1m]" in prior.lower()
                        and "[1m]" not in model.lower()
                        and same_claude_model_family(model, prior)
                        and normalize_model_slug(model) in CLAUDE_1M_OPT_IN_SLUGS
                        else model
                    )
                    self.record_model_selection(effective_model, self.agent_config.effort)
                content = msg.get("content")
                saw_tool = False
                sub_before = len(self.headless_subagent_tool_ids)
                if is_root_event and isinstance(content, list):
                    for idx, block in enumerate(content):
                        if isinstance(block, dict) and block.get("type") in (
                            "tool_use",
                            "server_tool_use",
                        ):
                            saw_tool = True
                            tool_id = str(block.get("id") or f"anon-{time.monotonic_ns()}-{idx}")
                            self.headless_in_flight_tool_ids.add(tool_id)
                            if block.get("name") in ("Task", "Agent"):
                                self.headless_subagent_tool_ids.add(tool_id)
                if (
                    self.on_model_selection_changed is not None
                    and len(self.headless_subagent_tool_ids) != sub_before
                ):
                    self.on_model_selection_changed()
                if saw_tool or not is_root_event:
                    self.record_stream_activity(assistant_output=False)
                else:
                    self.record_stream_activity(assistant_output=True)
            else:
                self.record_stream_activity(assistant_output=is_root_event)
        elif kind == "user":
            await self._accept_headless_turn_started()
            if is_root_event:
                msg = event.get("message")
                content = msg.get("content") if isinstance(msg, dict) else None
                matched_any = False
                sub_before = len(self.headless_subagent_tool_ids)
                if isinstance(content, list):
                    for block in content:
                        if isinstance(block, dict) and block.get("type") in (
                            "tool_result",
                            "mcp_tool_result",
                        ):
                            matched_any = True
                            if tool_id := str(block.get("tool_use_id") or ""):
                                self.headless_in_flight_tool_ids.discard(tool_id)
                                self.headless_subagent_tool_ids.discard(tool_id)
                            elif self.headless_in_flight_tool_ids:
                                popped = self.headless_in_flight_tool_ids.pop()
                                self.headless_subagent_tool_ids.discard(popped)
                if not matched_any and self.headless_in_flight_tool_ids:
                    popped = self.headless_in_flight_tool_ids.pop()
                    self.headless_subagent_tool_ids.discard(popped)
                if (
                    self.on_model_selection_changed is not None
                    and len(self.headless_subagent_tool_ids) != sub_before
                ):
                    self.on_model_selection_changed()
            self.record_stream_activity(assistant_output=False)
        elif kind == "result":
            if not self.headless_preempt_requested and not self.complete_step_requested:
                await self._accept_headless_turn_started()
            self.headless_in_flight_tool_ids.clear()
            self.headless_compacting = False
            if self.headless_subagent_tool_ids:
                self.headless_subagent_tool_ids.clear()
                if self.on_model_selection_changed is not None:
                    self.on_model_selection_changed()
            self.record_stream_activity(assistant_output=True)
            if event.get("is_error") is True:
                return str(event.get("result") or "Claude Code headless turn returned an error.")
        return None

    def sync_headless_transcript(self, profile: Path) -> None:
        """Bind `<profile>/projects/*/<conversation_id>.jsonl` into workflow storage once written."""
        conv_id = self.conversation_id
        if conv_id is None:
            return
        member_base = self.get_agent_file_path("")
        owned = session_directory(member_base) / f"{conv_id}.jsonl"
        already_linked = False
        record = member_base.with_suffix(".session")
        if owned.is_file() and record.is_file():
            with suppress(OSError, ValueError):
                binding = json.loads(record.read_bytes())
                raw_link = binding.get("transcript_link") if isinstance(binding, dict) else None
                if isinstance(raw_link, str) and raw_link:
                    link_candidate = Path(raw_link)
                    already_linked = is_bound_claude_transcript(link_candidate, owned)
        if not already_linked:
            projects_root = profile / "projects"
            if projects_root.is_dir():
                for candidate in projects_root.glob(f"*/{conv_id}.jsonl"):
                    if candidate.is_file():
                        with suppress(OSError, ValueError):
                            bind_session_transcript(member_base, candidate)
                        break
        with suppress(OSError):
            self.snapshot_active_transcript(profile)

    async def stop_headless_turn(self) -> None:
        """Close stdin cleanly, cancel any active headless Claude daemon, and reap its tree."""
        task, self.headless_runner_task = self.headless_runner_task, None
        process, self.headless_process = self.headless_process, None
        job, self.headless_job = self.headless_job, None
        if process is not None:
            _close_headless_stdin(process)
        await stop_headless_runner(task, process, job)
        async with self.changed:
            self.headless_in_flight_tool_ids.clear()
            self.headless_subagent_tool_ids.clear()
            self.headless_compacting = False
            self._headless_control_error_ids.clear()
            if self.headless_active:
                self.queue.clear()
                self.pending_delivery = None
                self.awaiting_start_deadline = None
                self.active_turn = None
                self.workflow_turn = None
                self.changed.notify_all()

    def record_session_history(self, parsed: dict[str, object]) -> None:
        """Record materialized `parsed` session metadata in `.history-sessions` so usage stays monotonic."""
        session_id = parsed.get("id")
        if not (isinstance(session_id, str) and session_id.strip()):
            return
        owned_jsonl = (
            session_directory(self.get_agent_file_path("")) / f"{session_id.strip()}.jsonl"
        )
        if "transcript_link" not in parsed and not owned_jsonl.is_file():
            return
        append_unique_lines(
            self.get_agent_file_path(".history-sessions"),
            (json.dumps(parsed, separators=(",", ":")),),
        )

    async def archive_active_conversation(self) -> bool:
        """Archive `.session` while keeping prior `<uuid>.jsonl` transcripts for monotonic usage."""
        had_session = self.archive_active_session_file()
        if self.workspace_id is not None and (had_session or not self.dormant):
            self.prepare_dormant_identity(system_prompt=self.effective_system_prompt())
        return had_session

    def archive_active_session_file(self) -> bool:
        """Record active `.session` into `.history-sessions`, unlink `.session`, and clear ID."""
        session_file = self.get_agent_file_path(".session")
        had_session = session_file.is_file()
        if had_session:
            with suppress(OSError, ValueError):
                parsed = json.loads(session_file.read_text(encoding="utf-8"))
                if isinstance(parsed, dict) and parsed.get("id"):
                    self.record_session_history(parsed)
        session_file.unlink(missing_ok=True)
        self.conversation_id = None
        return had_session

    async def purge_unsettled_conversation_files(self) -> bool:
        """Delete a zero-progress Turn-1 `.session` binding without recording `.history-sessions`."""
        from loguru import logger

        from forersi.sessions.location import owns_native_harness_storage

        session_file = self.get_agent_file_path(".session")
        had_session = session_file.is_file()
        conv_id = self.native_session_id()
        candidate_links: list[Path] = []
        native_profiles: list[Path] = []
        if had_session:
            with suppress(OSError, ValueError):
                parsed = json.loads(session_file.read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    raw_id = parsed.get("id")
                    if isinstance(raw_id, str) and raw_id.strip():
                        conv_id = raw_id.strip()
                    raw_link = parsed.get("transcript_link")
                    if isinstance(raw_link, str) and raw_link:
                        candidate_links.append(Path(raw_link))
                    raw_prev = parsed.get("previous_transcript_links")
                    if isinstance(raw_prev, list):
                        for item in raw_prev:
                            if isinstance(item, str) and item:
                                candidate_links.append(Path(item))
                    raw_prof = parsed.get("native_profile")
                    if isinstance(raw_prof, str) and raw_prof.strip():
                        native_profiles.append(Path(raw_prof.strip()).expanduser())
        if conv_id:
            owned_jsonl = session_directory(self.get_agent_file_path("")) / f"{conv_id}.jsonl"
            for link_path in candidate_links:
                remove_project_link(link_path, owned_jsonl)
            if owns_native_harness_storage(self.workflow_directory):
                active_prof = resolve_profile_config_dir(
                    "claude",
                    self.resolve_member_oauth_profile_id(),
                )
                if active_prof not in native_profiles:
                    native_profiles.append(active_prof)
                for prof_dir in native_profiles:
                    projects_root = prof_dir / "projects"
                    if not projects_root.is_dir():
                        continue
                    for unbound in projects_root.glob(f"*/{conv_id}.jsonl"):
                        try:
                            if unbound.is_symlink() or unbound.is_file():
                                unbound.unlink(missing_ok=True)
                        except OSError as error:
                            logger.debug(
                                "Failed to unlink unbound Claude transcript {}: {}", unbound, error
                            )
            owned_jsonl.unlink(missing_ok=True)
        session_file.unlink(missing_ok=True)
        self.conversation_id = None
        return had_session

    async def preempt_and_steer(
        self,
        message: str,
        *,
        sender: str = "workflow",
    ) -> bool:
        """Interrupt Claude's active headless turn via `control_request` (or TUI steer) and inject `message`."""
        if not message.strip():
            raise ValueError("Claude Code preempt_and_steer requires a non-empty message.")
        async with self.preempt_lock:
            if not self.headless_active:
                await self.send_message(message, mode="steer", sender=sender)
                return True
            process: asyncio.subprocess.Process | None = None
            job = None
            target_turn_id: str | None = None
            target_result_seq = 0
            async with self.changed:
                if (
                    self.closed
                    or self.dormant
                    or self.step_completed
                    or self.failure is not None
                    or (
                        self.workflow_turn is None
                        and self.pending_delivery is None
                        and not self.queue
                    )
                ):
                    raise RuntimeError(
                        "Claude Code member has no active headless workflow turn to preempt."
                    )
                self.enqueue_prompt(message, "steer", sender)
                if (
                    self.active_turn is not None
                    and self.headless_process is not None
                    and self.headless_process.returncode is None
                ):
                    self.headless_preempt_requested = True
                    process = self.headless_process
                    job = self.headless_job
                    target_turn_id = self.workflow_turn
                    target_result_seq = self._headless_turn_result_seq
                elif self.headless_runner_task is None or self.headless_runner_task.done():
                    self.pending_delivery = "steer"
                    self.awaiting_start_deadline = time.monotonic() + self.START_ACK_TIMEOUT_SECONDS
                    self.headless_runner_task = asyncio.create_task(self.run_headless_turn_loop())
                self.changed.notify_all()
            if process is not None:
                await self._interrupt_headless_turn(
                    process,
                    job,
                    target_turn_id=target_turn_id,
                    target_result_seq=target_result_seq,
                )
            return True

    async def kick_and_archive_conversation(self) -> bool:
        """Kill any active Claude process tree out-of-band and archive `.session` to history."""
        async with self.preempt_lock:
            had_in_flight_turn = (
                self.turn_in_progress
                or self.active_turn is not None
                or self.workflow_turn is not None
                or self.has_pending_prompt
            )
            profile_dir = resolve_profile_config_dir(
                "claude",
                self.resolve_member_oauth_profile_id(),
            )
            finalized = False
            async with self.changed:
                self.kick_in_progress = True
            try:
                if self.headless_active or self.headless_process is not None:
                    await self.stop_headless_turn()
                    with suppress(OSError):
                        await asyncio.to_thread(self.sync_headless_transcript, profile_dir)
                elif not self.dormant:
                    with suppress(OSError):
                        await asyncio.to_thread(self.snapshot_active_transcript, profile_dir)
                    await self.disconnect()
                    with suppress(OSError, subprocess.CalledProcessError, RuntimeError):
                        await super().stop_agent_runtime(fast=True)
                else:
                    with suppress(OSError):
                        await asyncio.to_thread(self.snapshot_active_transcript, profile_dir)
                had_session = self.archive_active_session_file()
                await self.finalize_kicked_pane_and_permits()
                finalized = True
                return had_session
            finally:
                if not finalized:
                    await self.finalize_kicked_pane_and_permits()
                async with self.changed:
                    self.failure = (
                        "Claude Code workflow turn terminated by kick_and_respawn."
                        if had_in_flight_turn
                        else None
                    )
                    self.active_turn = None
                    self.workflow_turn = None
                    self.pending_delivery = None
                    self.awaiting_start_deadline = None
                    self.kick_in_progress = False
                    self.changed.notify_all()

    def refresh_agent_config(self) -> None:
        """Rewrite `.instructions.md` (unless frozen on a saved session) and flag restart on drift."""
        self.sync_profile_reload_if_needed()
        instructions = self.get_agent_file_path(".instructions.md")
        if (
            instructions.is_file()
            and not self.has_saved_conversation()
            and (prompt := self.effective_system_prompt()) is not None
        ):
            write_private_text(instructions, prompt)
        current_tools = tuple(tool.__name__ for tool in self.tools)
        current_context = self.agent_config.auto_compact_tokens
        if (
            self.launched_max_subagents != self.agent_config.max_subagents
            or self.launched_context_settings != current_context
            or self.launched_tool_names != current_tools
            or self.launched_directories != self.accessible_directories()
            or self.launched_skill_directories != self.skill_directories
        ):
            self.config_restart_pending = True

    def claude_add_dir_args(self) -> list[str]:
        """Return repeatable `--add-dir <dir>` arguments for all `accessible_directories()`."""
        args: list[str] = []
        for directory in self.accessible_directories():
            args.extend(["--add-dir", str(directory)])
        return args

    def launch_environment(self) -> dict[str, str | None]:
        """Return pane environment variables configuring MCP routing, timeout, and key isolation."""
        environment: dict[str, str | None] = {
            **harness_launch_environment_overrides(
                "claude",
                profile_id=self.resolve_member_oauth_profile_id(),
            ),
            **self.member_session_key_overrides(),
            "FORERSI_MCP_ADDRESS_FILE": str(self.get_agent_file_path(".mcp-url")),
            "FORERSI_PYTHON": sys.executable,
            "MCP_TOOL_TIMEOUT": str(LOOPBACK_MCP_TIMEOUT_SECONDS * 1000),
            **(
                {"CLAUDE_CODE_MAX_CONCURRENT_SUBAGENTS": str(self.agent_config.max_subagents)}
                if self.agent_config.max_subagents is not None
                and self.agent_config.max_subagents > 0
                else {}
            ),
        }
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

    async def send_message(
        self,
        message: str,
        mode: MessageDeliveryMode = "queue",
        *,
        sender: str = "workflow",
    ) -> None:
        """Enqueue `message` on `self.steers` (`"steer"`) or `self.queue` (`"queue"`).

        Called by `BaseAgent.send_message`. Buffers prompts for the connected `open_inputs` stream
        in interactive mode or starts `run_headless_turn_loop` in PTY-less headless mode.
        """
        if mode not in {"queue", "steer"} or not message.strip():
            raise ValueError("Claude Code requires a nonempty queue or steer message.")
        if mode == "queue":
            await self.ensure_turn_ready()
            self.last_prompt_accepted = False
        async with self.changed:
            if mode == "steer" and (
                self.dormant
                or self.step_completed
                or self.failure is not None
                or (self.workflow_turn is None and not self.pending_delivery)
            ):
                raise RuntimeError("Claude Code member has no active workflow turn to steer.")
            if not self.headless_active and (not self.connected or self.terminal_id is None):
                raise RuntimeError("Claude Code's input channel is not connected.")
            if mode == "queue":
                self.failure = None
            self.enqueue_prompt(message, mode, sender)
            if self.headless_active and (
                self.headless_runner_task is None or self.headless_runner_task.done()
            ):
                self.pending_delivery = mode
                self.awaiting_start_deadline = time.monotonic() + self.START_ACK_TIMEOUT_SECONDS
                self.headless_runner_task = asyncio.create_task(self.run_headless_turn_loop())
            self.changed.notify_all()

    @property
    def turn_active(self) -> bool:
        """Return whether an interactive or headless Claude turn is active or queued."""
        return self.turn_in_progress or self.active_turn is not None or self.has_pending_prompt

    @property
    def start_ack_remaining(self) -> float | None:
        """Time left for the current prompt to start, or None when no start is due."""
        if self.awaiting_start_deadline is None:
            return None
        return max(0.0, self.awaiting_start_deadline - time.monotonic())

    async def wait_for_settle(self) -> None:
        """Wait until all queued/steered prompts have started and `self.workflow_turn` completes.

        Called by `BaseAgent.wait_for_settle`. Enforces `START_ACK_TIMEOUT_SECONDS` while a
        streamed prompt awaits `turn.start` (`self.pending_delivery`) so paused plugin prompts raise
        a descriptive `RuntimeError` instead of stalling forever, while letting active workflow
        and manual operator turns run without a wall-clock deadline.
        """
        async with self.changed:
            while True:
                if self.kick_in_progress:
                    await self.changed.wait()
                    continue
                if self.failure is not None:
                    failure, self.failure = self.failure, None
                    raise RuntimeError(failure)
                if not self.connected and not self.headless_active:
                    raise RuntimeError("Claude Code's input channel closed.")
                if (
                    not self.has_ready_steers
                    and not self.has_pending_prompt
                    and self.workflow_turn is None
                ):
                    return
                remaining = self.start_ack_remaining
                if remaining == 0:
                    raise PromptStartTimeout(
                        "Claude Code did not start the workflow turn within "
                        f"{self.START_ACK_TIMEOUT_SECONDS:.0f}s; plugin input may be paused."
                    )
                try:
                    await asyncio.wait_for(self.changed.wait(), timeout=remaining)
                except TimeoutError:
                    continue

    def reset_step_completion(self) -> None:
        """Clear post-submission turn-completion flags before dispatching a new workflow turn."""
        super().reset_step_completion()
        self.complete_step_requested = False

    def is_operator_turn_busy(self) -> bool:
        """Return whether Claude Code is executing a workflow turn or manual operator turn."""
        return super().is_operator_turn_busy() or self.active_turn is not None

    async def wait_for_operator_turn(self) -> None:
        """Wait for any running manual operator turn in the interactive Claude Code pane to settle."""
        await super().wait_for_operator_turn()
        if self.dormant or self.headless_active:
            return
        async with self.changed:
            while not self.closed and self.workflow_turn is None and self.active_turn is not None:
                await self.changed.wait()

    def has_active_foreground_work(self) -> bool:
        """Return whether a foreground tool or context compaction is active inside headless Claude Code."""
        return self.headless_active and (
            bool(self.headless_in_flight_tool_ids) or self.headless_compacting
        )

    async def interrupt_completed_turn(self) -> None:
        """Interrupt the idle post-submission workflow turn in place once step deliverables commit."""
        if self.headless_active:
            process: asyncio.subprocess.Process | None = None
            job = None
            target_turn_id: str | None = None
            target_result_seq = 0
            async with self.changed:
                if (
                    self.workflow_turn is not None
                    and not self.pending_delivery
                    and not self.headless_in_flight_tool_ids
                    and not self.headless_compacting
                ):
                    self.complete_step_requested = True
                    if (
                        self.active_turn is not None
                        and self.headless_process is not None
                        and self.headless_process.returncode is None
                    ):
                        process = self.headless_process
                        job = self.headless_job
                        target_turn_id = self.workflow_turn
                        target_result_seq = self._headless_turn_result_seq
                    self.changed.notify_all()
            if process is not None:
                await self._interrupt_headless_turn(
                    process,
                    job,
                    target_turn_id=target_turn_id,
                    target_result_seq=target_result_seq,
                )
            return
        async with self.changed:
            if self.connected and self.workflow_turn is not None and not self.pending_delivery:
                self.complete_step_requested = True
                self.changed.notify_all()

    async def stop_agent_runtime(self, *, fast: bool = False) -> None:
        """Stop any headless runner, close `/inputs`, stop the TUI pane, and clear latched errors."""
        await self.stop_headless_turn()
        await self.disconnect()
        await super().stop_agent_runtime(fast=fast)
        self.failure = None

    @classmethod
    def has_saved_member(
        cls,
        workflow_directory: Path,
        workgroup_name: str,
        agent_name: str,
    ) -> bool:
        """Return whether this Claude member owns an active, stashed, or historical session binding."""
        base = cls.member_file_path(workflow_directory, workgroup_name, agent_name)
        with suppress(OSError):
            if (
                base.with_suffix(".session").is_file()
                or base.with_suffix(".history-sessions").is_file()
            ):
                return True
            parent = base.parent
            return parent.is_dir() and any(parent.glob(f"{base.name}.scope-*.session"))
        return False

    def has_saved_conversation(self) -> bool:
        """Return whether this Claude member currently has a materialized `<uuid>.jsonl` to `--resume`."""
        return bool(self.conversation_files())

    async def is_healthy(self) -> bool:
        """Return whether the pane or headless channel is live and no CLI flag or profile restart is pending."""
        if self.dormant:
            return await super().is_healthy()
        self.sync_profile_reload_if_needed()
        if self.config_restart_pending and not self.turn_active:
            return False
        return (
            self.start_ack_remaining != 0
            and (self.headless_active or self.connected)
            and await super().is_healthy()
        )

    def effective_auto_compact_tokens(self) -> int:
        """Return Claude Code's active auto-compaction token budget across aliases and overrides."""
        profile = resolve_profile_config_dir(
            "claude",
            self.resolve_member_oauth_profile_id(),
        ).resolve()
        return resolve_claude_effective_compact_tokens(
            profile,
            self.agent_working_directory,
            requested_model=self.agent_config.model,
            live_model=self.live_model_selection[0] if self.live_model_selection else None,
            auto_compact_tokens=self.agent_config.auto_compact_tokens,
            session_env_overrides=self.member_session_key_overrides(),
        )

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

    def native_active_subagents(self) -> int:
        """Return the number of native Claude `Task`/`Agent` subagents currently running."""
        if self.closed or self.dormant:
            return 0
        if self.headless_active:
            return len(self.headless_subagent_tool_ids)
        return len({aid for aid, _ in self.interactive_subagent_turns if aid})

    def conversation_files(self) -> tuple[Path, ...]:
        """Return this member's workflow-owned `<conversation_id>.jsonl` transcript if present."""
        conv_id = self.native_session_id()
        if conv_id is None:
            return ()
        path = session_directory(self.get_agent_file_path("")) / f"{conv_id}.jsonl"
        return (path.resolve(),) if path.is_file() else ()

    @classmethod
    async def remove_workflow_storage(cls, workflow_directory: Path) -> None:
        """Unlink profile-level transcript links pointing into `workflow_directory`."""
        remove_claude_workflow_storage(workflow_directory, cls.harness_dir(workflow_directory))

    def snapshot_active_transcript(self, profile: Path | None = None) -> None:
        """Mirror only this member's active Claude session and its active subagents."""
        snapshot_claude_member_transcript(
            self.workflow_directory,
            self.harness_dir(self.workflow_directory),
            self.get_agent_file_path(""),
            conversation_id=self.conversation_id,
            profile=profile,
        )

    @classmethod
    def snapshot_portable_storage(cls, workflow_directory: Path) -> None:
        """Mirror unbound turn-1 headless transcripts and native subagent JSONLs into `workflow_directory`."""
        snapshot_claude_portable_storage(workflow_directory, cls.harness_dir(workflow_directory))

    @classmethod
    def reconcile_relocated_storage(cls, workflow_directory: Path) -> None:
        """Archive relocated `member-*.session` bindings whose native profile or transcript differs."""
        reconcile_claude_relocated_storage(workflow_directory, cls.harness_dir(workflow_directory))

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
                --> wait for `!pending_delivery` & (`complete_step_requested` | `steers` | idle `queue`)
                --> emit NDJSON `{mode, text}` --> on EOF/cancel: `disconnect(stream_token)`
        """
        if self.active_input_stream is not None:
            return Response(status_code=409)
        stream_token = object()
        self.active_input_stream = stream_token

        def input_ready() -> bool:
            if self.active_input_stream is not stream_token:
                return True
            if self.pending_delivery is not None:
                return False
            return (
                self.complete_step_requested
                or (self.workflow_turn is not None and self.has_ready_steers)
                or (self.active_turn is None and bool(self.queue))
            )

        async def inputs() -> AsyncIterator[bytes]:
            try:
                async with self.changed:
                    self.changed.notify_all()
                while self.active_input_stream is stream_token:
                    async with self.changed:
                        await self.changed.wait_for(input_ready)
                        if self.active_input_stream is not stream_token:
                            return
                        if self.complete_step_requested:
                            self.complete_step_requested = False
                            if self.workflow_turn is None or self.has_ready_steers:
                                continue
                            line = json.dumps({"mode": "complete_step", "text": ""}) + "\n"
                        else:
                            steering = self.workflow_turn is not None and self.has_ready_steers
                            text = self.begin_prompt("steer" if steering else "queue")
                            self.awaiting_start_deadline = (
                                time.monotonic() + self.START_ACK_TIMEOUT_SECONDS
                            )
                            self.changed.notify_all()
                            line = json.dumps({"mode": self.pending_delivery, "text": text}) + "\n"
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
        sub_before = self.native_active_subagents()
        async with self.changed:
            if kind == "session":
                bind_session_transcript(self.get_agent_file_path(""), Path(event["transcript"]))
            elif kind == "subagent_start":
                agent_id = str(event.get("agentId") or "")
                turn_id = str(event.get("turnId") or "turn")
                if agent_id:
                    self.interactive_subagent_turns.add((agent_id, turn_id))
            elif kind == "subagent_complete":
                agent_id = str(event.get("agentId") or "")
                turn_id = str(event.get("turnId") or "turn")
                self.interactive_subagent_turns.discard((agent_id, turn_id))
            elif kind == "start":
                self.active_turn = event["turnId"]
                if event["workflow"]:
                    self.workflow_turn = self.active_turn
                    self.accept_prompt()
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
                self.pending_delivery = None
                self.awaiting_start_deadline = None
                self.active_turn = None
                self.workflow_turn = None
                self.complete_step_requested = False
                self.interactive_subagent_turns.clear()
            self.changed.notify_all()
        if (
            self.on_model_selection_changed is not None
            and self.native_active_subagents() != sub_before
        ):
            self.on_model_selection_changed()
        if kind in ("subagent_complete", "complete", "failed"):
            with suppress(OSError):
                await asyncio.to_thread(self.snapshot_active_transcript)
        return Response(status_code=200)

    async def disconnect(self, stream_token: object | None = None) -> None:
        """Detach the matching stream, preserve unsent steers, and wake all turn waiters.

        When `stream_token` is supplied by `open_inputs`, leaves state untouched if a newer
        reconnected stream has already replaced it.
        """
        had_subs = False
        async with self.changed:
            if stream_token is not None and self.active_input_stream is not stream_token:
                return
            had_subs = bool(self.interactive_subagent_turns)
            self.interactive_subagent_turns.clear()
            self.active_input_stream = None
            self.queue.clear()
            self.complete_step_requested = False
            self.pending_delivery = None
            self.awaiting_start_deadline = None
            self.active_turn = self.workflow_turn = None
            self.changed.notify_all()
        if had_subs and self.on_model_selection_changed is not None:
            self.on_model_selection_changed()

    def tool_mcp_args(self) -> list[str]:
        """Build `--mcp-config` for this member's loopback ForeRSI role tools."""
        if not self.tools:
            return []
        config = {
            "mcpServers": {
                "forersi": {
                    **self.tool_stdio_server(),
                    "timeout": LOOPBACK_MCP_TIMEOUT_SECONDS * 1000,
                }
            }
        }
        return [f"--mcp-config={json.dumps(config, ensure_ascii=False)}"]

    @classmethod
    async def is_authenticated(cls, executable: Path, environment: dict[str, str]) -> bool:
        """Return whether `claude auth status --json` reports `loggedIn: true`."""
        config_dir = (
            Path(environment["CLAUDE_CONFIG_DIR"]).expanduser()
            if environment.get("CLAUDE_CONFIG_DIR")
            else resolve_profile_config_dir("claude")
        )
        is_default = config_dir.resolve() == default_harness_config_dir("claude").resolve()
        effective_environment = (
            environment
            if "PATH" in environment
            else apply_harness_profile_environment(
                "claude",
                os.environ,
                profile_id="default" if is_default else SIGNED_OUT_PROFILE_ID,
            )
        )
        if "CLAUDE_CONFIG_DIR" in environment:
            effective_environment = {
                **effective_environment,
                "CLAUDE_CONFIG_DIR": environment["CLAUDE_CONFIG_DIR"],
            }

        async def probe() -> bool:
            returncode, stdout, _ = await run_auth_probe(
                [str(executable), "auth", "status", "--json"],
                environment=effective_environment,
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

        if any(effective_environment.get(key) for key in CLAUDE_SECRET_ENV_KEYS):
            return await probe()
        watched = (
            config_dir / "settings.json",
            config_dir / ".claude.json",
            *([Path.home() / ".claude.json"] if is_default else []),
        )
        cache_key = "claude:default" if is_default else f"claude:{config_dir.name}"
        return await cached_account_auth_probe(cache_key, executable, watched, probe)

    @classmethod
    async def run_ephemeral_subagent(
        cls,
        executable: Path,
        *,
        prompt: str,
        cwd: Path,
        model: str | None = None,
        effort: ReasoningEffort | None = None,
        timeout_seconds: float | None = DEFAULT_EPHEMERAL_TIMEOUT_SECONDS,
        extra_directories: Sequence[Path] = (),
        skill_directories: Sequence[Path] = (),
        read_only: bool = False,
        auto_compact_tokens: int = AgentConfig.AUTO_COMPACT_TOKENS,
        context_scope_root: Path | None = None,
        profile_id: str | None = None,
    ) -> EphemeralSubagentResult:
        """Execute `claude -p --output-format json --no-session-persistence`."""
        resolved_cwd = cwd.resolve()
        scope_root = (context_scope_root or resolved_cwd).expanduser().resolve()
        key_entry, _, effective_profile, key_overrides = resolve_ephemeral_subagent_auth(
            "claude",
            cwd=cwd,
            context_scope_root=context_scope_root,
            extra_directories=extra_directories,
            prompt=prompt,
            model=model,
            profile_id=profile_id,
        )
        profile = resolve_profile_config_dir("claude", effective_profile).resolve()
        selected_model, auto_compact_window, context_env = resolve_claude_launch_context(
            profile,
            resolved_cwd,
            requested_model=model,
            resuming_in_place=False,
            auto_compact_tokens=auto_compact_tokens,
            session_env_overrides=key_overrides,
        )
        writable = not read_only
        disallowed = ["EnterPlanMode", "ExitPlanMode", "AskUserQuestion", "Task", "Agent"]
        if read_only:
            disallowed.extend(["WebSearch", "WebFetch"])
        skill_plugin_dir: Path | None = None
        if skill_directories:
            from forersi.workflow_runtimes.knowledge.skills import ensure_claude_skill_plugin_dir

            skill_plugin_dir = ensure_claude_skill_plugin_dir(skill_directories)
        extra_candidates = (
            (*extra_directories, skill_plugin_dir)
            if skill_plugin_dir is not None
            else tuple(extra_directories)
        )
        resolved_extra_dirs = tuple(
            Path(item).expanduser().resolve() for item in extra_candidates if Path(item).exists()
        )
        add_dir_args: list[str] = []
        for directory in dict.fromkeys(resolved_extra_dirs):
            add_dir_args.extend(["--add-dir", str(directory)])
        if skill_plugin_dir is not None:
            add_dir_args.extend(["--plugin-dir", str(skill_plugin_dir)])
        if read_only and not resolved_extra_dirs:
            permission_flags: tuple[str, ...] = ("--permission-mode", "dontAsk", "--tools", "")
        else:
            permission_flags = role_tool_permission_flags(
                "claude",
                writable=writable,
                extra_disallowed=disallowed,
            )
        cmd = [
            str(executable),
            "-p",
            "--output-format",
            "json",
            "--no-session-persistence",
            *(("--bare",) if key_entry is not None and not skill_directories else ()),
            *permission_flags,
            *isolated_harness_cli_flags("claude"),
            *add_dir_args,
            *([] if skill_plugin_dir is not None else ["--disable-slash-commands"]),
        ]
        settings_payload = build_claude_isolated_settings_payload(
            profile,
            scope_root,
            writable=writable,
        )
        if selected_model is not None:
            cmd.extend(["--model", selected_model])
        if auto_compact_window is not None:
            cmd.extend(["--autocompact", str(auto_compact_window)])
        if effort is not None:
            cmd.extend(["--effort", effort])
        with TemporaryDirectory(prefix="forersi-claude-sub-") as tmp_dir:
            launch_cmd = list(cmd)
            if settings_payload:
                settings_file = Path(tmp_dir) / "settings.json"
                write_private_text(
                    settings_file,
                    json.dumps(settings_payload, ensure_ascii=False) + "\n",
                )
                launch_cmd.extend(["--settings", str(settings_file.resolve())])
            stdout, stderr, code, timed_out = await run_headless_cli(
                launch_cmd,
                cwd=cwd,
                stdin_text=prompt,
                env=apply_harness_profile_environment(
                    "claude",
                    profile_id=effective_profile,
                    extra_overrides={**context_env, **key_overrides},
                ),
                timeout_seconds=timeout_seconds,
            )
        effective_fallback = selected_model or model
        if timed_out:
            try:
                parsed = parse_claude_ephemeral_json(stdout, fallback_model=effective_fallback)
            except EphemeralSubagentError as error:
                parsed = error.partial_result or EphemeralSubagentResult(
                    harness="claude",
                    model=effective_fallback,
                    output=(stdout or stderr).strip(),
                )
            except ToolError:
                parsed = EphemeralSubagentResult(
                    harness="claude",
                    model=effective_fallback,
                    output=(stdout or stderr).strip(),
                )
            return replace(parsed, timed_out=True)
        parsed = parse_claude_ephemeral_json(stdout, fallback_model=effective_fallback)
        if code != 0 and not parsed.output:
            detail = (stderr or stdout).strip()[-1200:] or f"exit status {code}"
            raise EphemeralSubagentError(
                f"Ephemeral `claude -p` failed: {detail}",
                partial_result=parsed,
            )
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
    result = EphemeralSubagentResult(
        harness="claude",
        model=detected_model,
        output=result_text,
        input_tokens=int_field(usage, "input_tokens"),
        cache_read_tokens=int_field(usage, "cache_read_input_tokens"),
        cache_write_tokens=int_field(usage, "cache_creation_input_tokens"),
        output_tokens=int_field(usage, "output_tokens"),
        provider_cost_usd=raw_cost if raw_cost and raw_cost > 0.0 else None,
    )
    if parsed.get("is_error") is True:
        raise EphemeralSubagentError(
            f"Ephemeral `claude -p` returned an error: {parsed.get('result') or raw_text}",
            partial_result=result,
        )
    return result


def _format_claude_stream_user_input(prompt: str) -> str:
    """Format one user turn as a single NDJSON line for `claude --input-format stream-json`."""
    return json.dumps(
        {"type": "user", "message": {"role": "user", "content": prompt}},
        ensure_ascii=False,
    )


def _format_claude_control_interrupt(request_id: str) -> str:
    """Format a native `control_request` (`interrupt`) line for `claude --input-format stream-json`."""
    return json.dumps(
        {
            "type": "control_request",
            "request_id": request_id,
            "request": {"subtype": "interrupt"},
        },
        ensure_ascii=False,
    )


def _close_headless_stdin(process: asyncio.subprocess.Process) -> None:
    """Close `process.stdin` idempotently so persistent `claude --input-format stream-json` exits cleanly."""
    if process.stdin is None:
        return
    with suppress(OSError):
        if not process.stdin.is_closing():
            process.stdin.close()
