# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Codex CLI runtime adapter coordinating a member-local `app-server` and attached TUI pane."""

import asyncio
import json
import os
import platform
import sqlite3
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import replace
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Self
from uuid import uuid4

from mcp.server.mcpserver.exceptions import ToolError
from websockets.exceptions import WebSocketException

from fore_rsi.agent_runtimes.authentication import (
    CANCELLED_SIGN_IN,
    prompt_login_choice,
    prompt_secret,
    run_interactive_login,
)
from fore_rsi.agent_runtimes.base_runtime import (
    AgentRuntime,
    MessageDeliveryMode,
    RuntimeForkSource,
)
from fore_rsi.agent_runtimes.codex.app_server import CodexAppServer, CodexAppServerError
from fore_rsi.agent_runtimes.codex.threads import (
    CodexThread,
    archive_member_thread,
    member_record_files,
    member_thread_id,
    open_thread_index,
    register_subagent_thread,
)
from fore_rsi.agent_runtimes.ephemeral import (
    DEFAULT_EPHEMERAL_TIMEOUT_SECONDS,
    EphemeralSubagentResult,
    run_headless_cli,
)
from fore_rsi.agent_runtimes.installation import find_installed_cli, get_or_install_cli
from fore_rsi.agent_runtimes.pricing import int_field
from fore_rsi.agent_runtimes.tool_mcp import AgentTool, ToolMcpHost
from fore_rsi.config import AgentConfig, ReasoningEffort
from fore_rsi.utils.paths import write_private_text


class CodexAgentRuntime(AgentRuntime):
    """Run one workflow member against a private `codex app-server` with an attached TUI pane.

    ForeRSI spawns a dedicated authenticated loopback `codex app-server` per active member so
    MCP role tools, developer instructions, and turn events stay isolated to that member. Once
    the thread is created (or resumed/forked) and named on the server, the visible pane attaches
    via `codex --remote <ws_url> resume <thread_id>`.

    Member startup & turn lifecycle:
        AgentRuntime.open_runtime():
            +-- fresh / resume --> open_conversation()
            +-- fork_source    --> fork_from(seed) --> open_conversation(seed_id=...)
            open_conversation:
                --> launch `CodexAppServer` with `-c mcp_servers.fore_rsi.*` and developer instructions
                --> server.open_member() --> register thread in SQLite index
                --> name thread & persist empty history
            --> attach TUI pane (`codex --remote ... resume <thread_id>`)
        send_message(mode) --> register_input(client_id) --> `thread/queue/add` or `turn/start`
        wait_for_settle()  --> wait until `CodexAppServer` clears all `pending_inputs`
        stop_agent_runtime --> stop the TUI pane --> close `CodexAppServer` and its process tree
    """

    harness_name = "codex"
    supports_ephemeral_subagent = True
    can_attach_pane_mid_turn = True
    NON_INTERACTIVE_SETTINGS = (
        "-c",
        "features.default_mode_request_user_input=false",
        "-c",
        "features.send_message_to_user_async=false",
        "-c",
        "tools.experimental_request_user_input.enabled=false",
        "-c",
        "include_collaboration_mode_instructions=false",
    )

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
        """Initialize empty `app_server` and `thread` handles for this workflow member."""
        super().__init__(
            agent_config,
            workflow_directory,
            workgroup_name=workgroup_name,
            agent_name=agent_name,
            tool_mcp_host=tool_mcp_host,
            tools=tools,
        )
        self.app_server: CodexAppServer | None = None
        self.thread: CodexThread | None = None
        self.saved_thread_id: str | None = None
        self.pending_subagent_thread_ids: set[str] = set()
        self.launched_max_subagents: int | None = agent_config.max_subagents
        self.config_restart_pending = False

    # -------------------------------------------------------------------------
    # Pre-session CLI installation and interactive authentication
    # -------------------------------------------------------------------------

    @classmethod
    async def ensure_installed(cls) -> Path:
        """Locate the `codex` binary on `PATH` or in its user install directory, installing if missing.

        Called by `sessions.host`, `start_app_server()`, and `remove_workflow_storage()`.
        """
        if executable := cls.find_executable():
            return executable
        return await get_or_install_cli(
            "codex.exe" if os.name == "nt" else cls.harness_name,
            cls.default_bin_directory() / ("codex.exe" if os.name == "nt" else "codex"),
            (
                "https://chatgpt.com/codex/install.ps1"
                if os.name == "nt"
                else "https://chatgpt.com/codex/install.sh"
            ),
            environment={"CODEX_NON_INTERACTIVE": "1"},
        )

    @classmethod
    async def can_open_standby(cls, *, model: str | None = None) -> bool:
        """Return non-interactively whether `codex` is installed and authenticated."""
        executable = cls.find_executable()
        if executable is None:
            return False
        try:
            return await cls.is_authenticated(executable)
        except (OSError, ValueError, TimeoutError, WebSocketException, CodexAppServerError, SystemExit):
            return False

    @classmethod
    def default_bin_directory(cls) -> Path:
        """Return the default user installation directory for the `codex` executable."""
        if "CODEX_INSTALL_DIR" in os.environ:
            return Path(os.environ["CODEX_INSTALL_DIR"])
        if os.name == "nt":
            return (
                Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
                / "Programs"
                / "OpenAI"
                / "Codex"
                / "bin"
            )
        return Path.home() / ".local" / "bin"

    @classmethod
    def find_executable(cls) -> Path | None:
        """Resolve the native CLI for startup, standby checks, and native-thread cleanup.

        Windows npm shims invoke cmd.exe, whose command-line limit truncates role prompts.
        Prefer the selected npm package's bundled executable, then a native PATH/user install.
        """
        installed = cls.default_bin_directory() / ("codex.exe" if os.name == "nt" else "codex")
        executable = find_installed_cli(cls.harness_name, installed)
        if executable is None or os.name != "nt" or executable.suffix.lower() == ".exe":
            return executable
        architecture = "arm64" if platform.machine().lower() in {"arm64", "aarch64"} else "x64"
        triple = "aarch64" if architecture == "arm64" else "x86_64"
        npm_modules = executable.parent / "node_modules"
        package = npm_modules / "@openai" / "codex"
        for root in (package / "node_modules", npm_modules):
            native = (
                root / "@openai" / f"codex-win32-{architecture}" / "vendor"
                / f"{triple}-pc-windows-msvc" / "bin" / "codex.exe"
            )
            if native.is_file():
                return native
        legacy = package / "vendor" / f"{triple}-pc-windows-msvc" / "codex" / "codex.exe"
        if legacy.is_file():
            return legacy
        return find_installed_cli("codex.exe", installed)

    @classmethod
    async def ensure_authenticated(cls, executable: Path, *, model: str | None = None) -> None:
        """Probe Codex account/provider readiness and run `codex login` if unauthenticated.

        Called by `sessions.host` on the foreground terminal before starting a session.
        """
        if await cls.is_authenticated(executable):
            return
        choice = await prompt_login_choice(
            "Codex is not signed in. Choose how to authenticate:",
            (
                "Sign in with ChatGPT (browser)",
                "Sign in with ChatGPT (device code)",
                "Sign in with OpenAI API key",
            ),
        )
        if choice == 0:
            returncode = await run_interactive_login([str(executable), "login"])
        elif choice == 1:
            returncode = await run_interactive_login([str(executable), "login", "--device-auth"])
        else:
            api_key = await prompt_secret("OpenAI API key: ")
            returncode = await run_interactive_login(
                [str(executable), "login", "--with-api-key"],
                stdin_text=api_key + "\n",
            )
        if returncode != 0 or not await cls.is_authenticated(executable):
            raise SystemExit(CANCELLED_SIGN_IN)

    # -------------------------------------------------------------------------
    # Core member lifecycle (thread open/fork, dispatch, app-server teardown)
    # -------------------------------------------------------------------------

    async def open_conversation(self, *, seed_id: str | None = None) -> None:
        """Start the member-private app-server, then create, resume, or fork its Codex thread.

        Called by `AgentRuntime.open_runtime()` (`seed_id=None`) and `fork_from()`
        (`seed_id=<uuid>`) while `self.lifecycle` is held. `stop_agent_runtime` closes the server
        on close, reconnect, and failed-start rollback. Shielding `bind_conversation` guarantees a
        newly allocated native thread ID is always recorded in `open_thread_index()` even if
        startup is cancelled mid-flight.
        """
        server = await self.start_app_server()
        existing = member_thread_id(self.workflow_directory, self.get_agent_file_path(".id"))
        if seed_id is not None and existing is not None:
            raise FileExistsError(f"Codex member {self.session_display_name} already has a thread.")
        opening = asyncio.create_task(self.bind_conversation(server, existing, seed_id))
        try:
            await asyncio.shield(opening)
        except asyncio.CancelledError:
            await opening
            raise

    async def start_app_server(self) -> CodexAppServer:
        """Launch this member's `CodexAppServer` with its MCP bridge and developer instructions."""
        if self.app_server is not None:
            raise RuntimeError("This runtime already owns a Codex app-server.")
        server = self.app_server = CodexAppServer(
            on_activity=lambda assistant: self.record_stream_activity(assistant_output=assistant),
            on_prompt_accepted=self.mark_prompt_accepted,
            on_model_selection=self.record_model_selection,
            on_subagent_changed=self.notify_subagent_activity,
            on_subagent_thread=self.record_subagent_thread,
        )
        settings = [
            *self.NON_INTERACTIVE_SETTINGS,
            *self.subagent_settings(),
            *self.tool_mcp_args(),
        ]
        if (effective_prompt := self.effective_system_prompt()) is not None:
            settings.extend(["-c", f"developer_instructions={json.dumps(effective_prompt)}"])
        self.launched_max_subagents = self.agent_config.max_subagents
        self.config_restart_pending = False
        await server.start(await self.ensure_installed(), settings)
        return server

    def subagent_settings(self) -> list[str]:
        """Return native Codex `-c` overrides enforcing `self.agent_config.max_subagents`."""
        limit = self.agent_config.max_subagents
        if limit is None:
            return []
        if limit <= 0:
            return [
                "-c",
                "features.multi_agent=false",
                "-c",
                "features.multi_agent_v2=false",
            ]
        return ["-c", f"agents.max_threads={limit}"]

    async def capture_fork_snapshot(self) -> RuntimeForkSource:
        """Fork this settled Codex thread into an immutable snapshot thread registered for cleanup."""
        server = self.app_server
        if server is None or server.pending_inputs or self.thread is None:
            raise RuntimeError("Finish the Codex member's pending turns before snapshotting its thread.")
        record = self.harness_directory / f"snapshot-{uuid4().hex}.id"

        async def allocate_snapshot() -> None:
            snapshot_thread = await server.open_member(
                thread_id=None,
                seed_id=self.thread.id,
                model=self.agent_config.model,
                effort=self.agent_config.effort,
                bind_active=False,
            )
            try:
                snapshot_thread.register(self.workflow_directory, record)
            except Exception:
                await server.request("thread/delete", {"threadId": snapshot_thread.id})
                raise
            await server.prepare_thread(snapshot_thread, f"{self.session_display_name}/snapshot")

        task = asyncio.create_task(allocate_snapshot())
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            await task
            raise
        return RuntimeForkSource(self.harness_name, self.workflow_directory, str(record.resolve()))

    @classmethod
    def has_fork_snapshot(cls, workflow_directory: Path, identifier: str) -> bool:
        """Return whether `identifier` points to a registered Codex snapshot `.id` file."""
        harness_dir = cls.harness_dir(workflow_directory).resolve()
        record = Path(identifier).resolve()
        if not record.is_relative_to(harness_dir) or not record.is_file():
            return False
        try:
            return member_thread_id(workflow_directory, record) is not None
        except ValueError:
            return False

    async def fork_from(self, seed: Self | RuntimeForkSource) -> None:
        """Fork `seed`'s settled thread onto this child's `CodexAppServer` without disturbing `seed`.

        Called by `AgentRuntime.open_runtime()` when `fork_source` is given.
        """
        if isinstance(seed, RuntimeForkSource):
            record = Path(seed.identifier)
            seed_id = member_thread_id(self.workflow_directory, record)
            if seed_id is None:
                raise RuntimeError(f"Codex snapshot {record} has no saved conversation.")
        else:
            if self.harness_directory.resolve() != seed.harness_directory.resolve():
                raise ValueError("Codex fork requires a seed from the same workflow.")
            if seed.app_server is not None:
                raise RuntimeError("Close or snapshot the Codex member before forking its thread.")
            seed_id = member_thread_id(seed.workflow_directory, seed.get_agent_file_path(".id"))
            if seed_id is None:
                raise RuntimeError(
                    f"Codex seed {seed.workgroup_name}/{seed.agent_name} has no saved conversation."
                )
        await self.open_conversation(seed_id=seed_id)

    def build_launch_command(
        self,
        executable: Path,
        *,
        system_prompt: str | None = None,
    ) -> list[str]:
        """Return the `codex --remote ... resume <thread_id>` argv attaching the TUI to `app_server`."""
        if (
            self.app_server is None
            or self.app_server.url is None
            or self.app_server.thread_id is None
        ):
            raise RuntimeError("Open the Codex member's thread before attaching the TUI.")
        return [
            str(executable),
            *self.NON_INTERACTIVE_SETTINGS,
            "--remote",
            self.app_server.url,
            "--remote-auth-token-env",
            CodexAppServer.TOKEN_ENV,
            "resume",
            self.app_server.thread_id,
        ]

    def refresh_agent_config(self) -> None:
        """Schedule an `app_server` restart on the next idle boundary when `max_subagents` changes."""
        if (
            self.app_server is not None
            and self.launched_max_subagents != self.agent_config.max_subagents
        ):
            self.config_restart_pending = True

    def launch_environment(self) -> dict[str, str]:
        """Pass `CODEX_HOME` and the private WebSocket capability token to the attached TUI pane."""
        if self.app_server is None:
            raise RuntimeError("Start the Codex app-server before attaching the TUI.")
        return {
            "CODEX_HOME": os.environ.get("CODEX_HOME") or str(self.app_server.codex_home),
            CodexAppServer.TOKEN_ENV: self.app_server.token,
        }

    async def open_headless_turn(self) -> bool:
        """Start `CodexAppServer` directly without spawning a `codex --remote` PTY client."""
        if self.app_server is None:
            await self.open_conversation()
        return True

    async def reset_conversation(self) -> bool:
        """Archive the active Codex thread and reset so the next turn starts a fresh thread."""
        async with self.lifecycle, self.message_lock:
            if not self.dormant:
                await self.suspend_to_dormant_pane()
            archived = archive_member_thread(
                self.workflow_directory, self.get_agent_file_path(".id")
            )
            self.thread = None
            self.saved_thread_id = None
            if self.workspace_id is not None:
                await self.suspend_to_dormant_pane()
            return archived

    async def send_message(
        self,
        message: str,
        mode: MessageDeliveryMode = "queue",
    ) -> None:
        """Register and submit a `"queue"` or `"steer"` message over `self.app_server`."""
        if mode not in {"queue", "steer"}:
            raise ValueError(f"Unsupported Codex message delivery mode: {mode!r}")
        if self.dormant and mode == "steer":
            raise RuntimeError("Codex member has no active workflow turn to steer.")
        if mode == "queue":
            await self.ensure_turn_ready()
        server = self.app_server
        if server is None:
            raise RuntimeError("Start the Codex member before sending a message.")
        if mode == "queue":
            self.last_prompt_accepted = False
        async with server.register_input() as client_id, self.message_lock:
            if not self.headless_active and await self.get_agent() is None:
                raise RuntimeError("The Codex member is no longer running.")
            await server.submit_message(client_id, message, mode)

    def mark_prompt_accepted(self) -> None:
        """Record that `CodexAppServer` committed the queued user message into its native thread."""
        self.last_prompt_accepted = True

    async def wait_for_settle(self) -> None:
        """Wait until `self.app_server` observes completion of all registered workflow inputs."""
        if self.app_server is None:
            raise RuntimeError("Submit a Codex message before waiting for settle.")
        await self.app_server.wait_for_settle()

    def has_active_foreground_work(self) -> bool:
        """Return whether `CodexAppServer` currently has an in-flight tool or command item."""
        return self.app_server is not None and bool(self.app_server.in_flight_items)

    async def interrupt_completed_turn(self) -> None:
        """Interrupt an idle post-submission Codex turn in place via `turn/interrupt`."""
        if self.app_server is not None:
            await self.app_server.interrupt_completed_turns()

    async def stop_agent_runtime(self, *, fast: bool = False) -> None:
        """Stop the attached TUI pane, then close the member `CodexAppServer` and its tool processes.

        Runs on close, reconnect, and failed-start rollback; the thread stays on disk for resume.
        """
        try:
            await super().stop_agent_runtime(fast=fast)
        finally:
            if self.app_server is not None:
                server, self.app_server = self.app_server, None
                await server.close()

    @classmethod
    def has_saved_member(
        cls, workflow_directory: Path, workgroup_name: str, agent_name: str,
    ) -> bool:
        """Return whether this Codex member already owns a registered native thread ID."""
        try:
            record = cls.member_file_path(workflow_directory, workgroup_name, agent_name, ".id")
            return member_thread_id(workflow_directory, record) is not None
        except ValueError:
            return False

    async def is_healthy(self) -> bool:
        """Return whether `CodexAppServer`'s WebSocket and pane (or dormant state) are healthy."""
        if self.dormant:
            return await super().is_healthy()
        if (
            self.config_restart_pending
            and self.app_server is not None
            and not self.app_server.pending_inputs
            and not self.app_server.in_flight_items
        ):
            return False
        if self.headless_active:
            return self.app_server is not None and self.app_server.connection is not None
        return (
            self.app_server is not None
            and self.app_server.connection is not None
            and await super().is_healthy()
        )

    def native_session_id(self) -> str | None:
        """Return this member's Codex `thread_id` (live on `self.thread` or persisted in `.id`)."""
        if self.thread is not None:
            self.saved_thread_id = self.thread.id
            return self.thread.id
        if self.saved_thread_id is not None:
            return self.saved_thread_id
        record = self.get_agent_file_path(".id")
        if not record.is_file():
            return None
        try:
            resolved = member_thread_id(self.workflow_directory, record)
        except (OSError, ValueError, sqlite3.Error):
            return None
        if resolved is not None:
            self.saved_thread_id = resolved
        return resolved

    def native_active_subagents(self) -> int:
        """Return the number of native Codex subagent threads currently running inside `app_server`."""
        if self.closed or self.dormant or self.app_server is None:
            return 0
        return self.app_server.active_subagents_count()

    def notify_subagent_activity(self) -> None:
        """Publish updated live subagent counts when native Codex subagent threads start or finish."""
        if self.on_model_selection_changed is not None:
            self.on_model_selection_changed()

    def record_subagent_thread(self, subagent_thread_id: str) -> None:
        """Persist a native child subagent `thread_id` under this member for usage and cleanup."""
        if self.thread is None:
            self.pending_subagent_thread_ids.add(subagent_thread_id)
            return
        with suppress(OSError, sqlite3.Error):
            register_subagent_thread(
                self.workflow_directory,
                self.get_agent_file_path(".id"),
                subagent_thread_id,
                self.thread,
            )

    def conversation_files(self) -> tuple[Path, ...]:
        """Return rollout files belonging exclusively to this member's Codex thread(s)."""
        if self.thread is not None:
            return self.thread.record_files()
        try:
            return member_record_files(self.workflow_directory, self.get_agent_file_path(".id"))
        except (OSError, sqlite3.Error, ValueError):
            return ()

    @classmethod
    async def remove_workflow_storage(cls, workflow_directory: Path) -> None:
        """Delete native Codex threads owned by `workflow_directory` in reverse creation order."""
        with open_thread_index() as index:
            subagent_records = index.execute(
                "SELECT codex_home, sqlite_home, log_dir, thread_id FROM codex_subagent_threads "
                "WHERE workflow = ? ORDER BY rowid DESC",
                (str(workflow_directory),),
            ).fetchall()
            active_records = index.execute(
                "SELECT codex_home, sqlite_home, log_dir, thread_id FROM codex_threads "
                "WHERE workflow = ? ORDER BY rowid DESC",
                (str(workflow_directory),),
            ).fetchall()
            history_records = index.execute(
                "SELECT codex_home, sqlite_home, log_dir, thread_id FROM codex_thread_history "
                "WHERE workflow = ? ORDER BY rowid DESC",
                (str(workflow_directory),),
            ).fetchall()
        records = sorted(
            [*subagent_records, *active_records, *history_records],
            key=lambda row: (row[0], row[1], row[2] or ""),
        )
        if not records:
            return
        executable = cls.find_executable()
        if executable is None:
            with open_thread_index() as index:
                index.execute(
                    "DELETE FROM codex_threads WHERE workflow = ?",
                    (str(workflow_directory),),
                )
                index.execute(
                    "DELETE FROM codex_thread_history WHERE workflow = ?",
                    (str(workflow_directory),),
                )
                index.execute(
                    "DELETE FROM codex_subagent_threads WHERE workflow = ?",
                    (str(workflow_directory),),
                )
            return
        for (home, sqlite_home, log_dir), threads in groupby(records, key=itemgetter(0, 1, 2)):
            server = CodexAppServer()
            settings = ["-c", f"sqlite_home={json.dumps(sqlite_home)}"]
            if log_dir is not None:
                settings.extend(["-c", f"log_dir={json.dumps(log_dir)}"])
            try:
                await server.start(executable, settings, codex_home=home)
                for *_, thread_id in threads:
                    try:
                        await server.request("thread/delete", {"threadId": thread_id})
                    except CodexAppServerError as error:
                        if str(error) != f"thread not found: {thread_id}":
                            raise
                    with open_thread_index() as index:
                        index.execute(
                            "DELETE FROM codex_threads WHERE thread_id = ?", (thread_id,)
                        )
                        index.execute(
                            "DELETE FROM codex_thread_history WHERE thread_id = ?", (thread_id,)
                        )
                        index.execute(
                            "DELETE FROM codex_subagent_threads WHERE thread_id = ?", (thread_id,)
                        )
            finally:
                await server.close()

    # -------------------------------------------------------------------------
    # Thread binding, MCP configuration, and credential probe helpers
    # -------------------------------------------------------------------------

    async def bind_conversation(
        self,
        server: CodexAppServer,
        existing: str | None,
        seed_id: str | None,
    ) -> None:
        """Open and register the native thread, then persist it before attaching the TUI pane.

        Called under the startup cancellation shield by `open_conversation`. Registration precedes
        history persistence so cleanup retains ownership if preparing an empty thread fails.

        Binding flow:
            open thread --> register ownership --> name and persist history --> attach-ready
        """
        thread = await server.open_member(
            thread_id=existing,
            seed_id=seed_id,
            model=self.agent_config.model,
            effort=self.agent_config.effort,
        )
        if existing is None:
            try:
                thread.register(self.workflow_directory, self.get_agent_file_path(".id"))
            except Exception:
                await server.request("thread/delete", {"threadId": thread.id})
                raise
        else:
            write_private_text(self.get_agent_file_path(".id"), f"{thread.id}\n")
        self.thread = thread
        if self.pending_subagent_thread_ids:
            queued_ids = tuple(self.pending_subagent_thread_ids)
            self.pending_subagent_thread_ids.clear()
            for child_tid in queued_ids:
                self.record_subagent_thread(child_tid)
        await server.prepare_thread(thread, self.session_display_name)

    def tool_mcp_args(self) -> list[str]:
        """Build `-c mcp_servers.fore_rsi.*` overrides without modifying the user's `config.toml`."""
        options: list[str] = []
        for key, value in self.tool_stdio_server().items():
            options.extend(
                [
                    "-c",
                    f"mcp_servers.fore_rsi.{key}={json.dumps(value, ensure_ascii=False)}",
                ]
            )
        return options

    @classmethod
    async def is_authenticated(cls, executable: Path) -> bool:
        """Check local Codex credentials/config first, falling back to a short-lived `CodexAppServer`."""
        if codex_home := os.environ.get("CODEX_HOME"):
            Path(codex_home).expanduser().mkdir(mode=0o700, parents=True, exist_ok=True)
        local_status = check_local_codex_auth()
        if local_status is not None:
            return local_status
        server = CodexAppServer()
        try:
            await server.start(executable, [])
            config = (await server.request("config/read", {"cwd": str(Path.cwd())}))["config"]
            provider_name = config.get("model_provider")
            if isinstance(provider_name, str):
                providers = config.get("model_providers") or {}
                env_key = (
                    (providers.get(provider_name) or {}).get("env_key")
                    if isinstance(providers, dict)
                    else None
                )
                if isinstance(env_key, str) and env_key and not os.environ.get(env_key):
                    raise SystemExit(
                        f"fore-rsi: Codex model provider {provider_name!r} "
                        f"requires environment variable {env_key}."
                    )
            account = await server.request("account/read", {"refreshToken": False})
            return not account.get("requiresOpenaiAuth") or account.get("account") is not None
        finally:
            await server.close()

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
    ) -> EphemeralSubagentResult:
        """Execute `codex exec --ephemeral --json` without persisting host threads."""
        with TemporaryDirectory(prefix="fore-rsi-codex-sub-") as tmp:
            last_msg_file = Path(tmp) / "last_message.txt"
            cmd = [
                str(executable),
                "exec",
                "--ephemeral",
                "--json",
                "--skip-git-repo-check",
                "-C",
                str(cwd),
                "-s",
                "danger-full-access",
                "-o",
                str(last_msg_file),
                "-c",
                "features.multi_agent=false",
                "-c",
                "features.multi_agent_v2=false",
                *cls.NON_INTERACTIVE_SETTINGS,
            ]
            if model is not None:
                cmd.extend(["-m", model])
            if effort is not None:
                cmd.extend(["-c", f"model_reasoning_effort={json.dumps(effort)}"])
            cmd.append("-")
            stdout, stderr, code, timed_out = await run_headless_cli(
                cmd, cwd=cwd, stdin_text=prompt, timeout_seconds=timeout_seconds
            )
            last_msg = (
                last_msg_file.read_text(encoding="utf-8", errors="replace").strip()
                if last_msg_file.is_file()
                else ""
            )
        parsed = parse_codex_ephemeral_jsonl(
            stdout, fallback_model=model, fallback_text=last_msg
        )
        if timed_out:
            return replace(parsed, timed_out=True)
        if code != 0 and not parsed.output:
            detail = (stderr or stdout).strip()[-1200:] or f"exit status {code}"
            raise ToolError(f"Ephemeral `codex exec` failed: {detail}")
        return parsed


def parse_codex_ephemeral_jsonl(
    stdout: str,
    *,
    fallback_model: str | None = None,
    fallback_text: str = "",
) -> EphemeralSubagentResult:
    """Extract final assistant text and normalized token counts from `codex exec --json` stdout."""
    detected_model = fallback_model
    messages: list[str] = []
    inp = 0
    cr = 0
    cw = 0
    out = 0
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        ev_type = event.get("type")
        if isinstance(event.get("model"), str) and event["model"]:
            detected_model = event["model"]
        if ev_type == "item.completed" and isinstance(item := event.get("item"), dict):
            if item.get("type") in ("agent_message", "message") and isinstance(
                txt := item.get("text"), str
            ):
                messages.append(txt.strip())
        elif ev_type == "turn.completed" and isinstance(usage := event.get("usage"), dict):
            raw_in = int_field(usage, "input_tokens")
            c_read = int_field(usage, "cached_input_tokens")
            c_write = int_field(usage, "cache_write_input_tokens")
            inp += max(0, raw_in - c_read - c_write)
            cr += max(0, c_read)
            cw += max(0, c_write)
            out += max(0, int_field(usage, "output_tokens"))
        elif (
            ev_type == "event_msg"
            and isinstance(payload := event.get("payload"), dict)
            and payload.get("type") == "agent_message"
            and isinstance(msg_txt := payload.get("message"), str)
        ):
            messages.append(msg_txt.strip())

    final_text = fallback_text.strip() or (
        "\n\n".join(m for m in messages if m) if messages else ""
    )
    return EphemeralSubagentResult(
        harness="codex",
        model=detected_model,
        output=final_text,
        input_tokens=inp,
        cache_read_tokens=cr,
        cache_write_tokens=cw,
        output_tokens=out,
    )


def check_local_codex_auth() -> bool | None:
    """Inspect `$CODEX_HOME/{config.toml,auth.json}` directly when unambiguous; return `None` to fall back."""
    import tomllib

    codex_home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex").expanduser()
    if (Path.cwd() / ".codex" / "config.toml").is_file():
        return None
    config: dict[str, object] = {}
    config_file = codex_home / "config.toml"
    if config_file.is_file():
        try:
            config = tomllib.loads(config_file.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError):
            return None

    provider_name = config.get("model_provider")
    if isinstance(provider_name, str) and provider_name != "openai":
        providers = config.get("model_providers")
        provider_cfg = providers.get(provider_name) if isinstance(providers, dict) else None
        if not isinstance(provider_cfg, dict):
            return None
        env_key = provider_cfg.get("env_key")
        if isinstance(env_key, str) and env_key:
            if not os.environ.get(env_key):
                raise SystemExit(
                    f"fore-rsi: Codex model provider {provider_name!r} "
                    f"requires environment variable {env_key}."
                )
            return True
        if provider_cfg.get("requires_openai_auth") is False:
            return True

    if os.environ.get("OPENAI_API_KEY", "").strip():
        return True
    if config.get("cli_auth_credentials_store") == "keyring":
        return None
    auth_file = codex_home / "auth.json"
    if not auth_file.is_file():
        return None
    try:
        auth = json.loads(auth_file.read_bytes())
    except (OSError, ValueError):
        return None
    if not isinstance(auth, dict):
        return None
    api_key = auth.get("OPENAI_API_KEY")
    if isinstance(api_key, str) and api_key.strip():
        return True
    tokens = auth.get("tokens")
    if isinstance(tokens, dict) and any(
        isinstance(tokens.get(k), str) and tokens[k].strip()
        for k in ("access_token", "refresh_token", "id_token")
    ):
        return True
    return None
