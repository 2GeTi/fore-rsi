# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Antigravity CLI (`agy`) runtime adapter coordinating ACP sessions and Textual member panels."""

import asyncio
import json
import os
import shutil
import subprocess
import sys
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Self
from uuid import UUID, uuid4

from starlette.requests import Request
from starlette.responses import Response, StreamingResponse

from fore_rsi.agent_runtimes.authentication import (
    CANCELLED_SIGN_IN,
    prompt_login_choice,
    prompt_secret,
    run_auth_probe,
    run_interactive_login,
)
from fore_rsi.agent_runtimes.base_runtime import (
    AgentRuntime,
    MessageDeliveryMode,
    RuntimeForkSource,
)
from fore_rsi.agent_runtimes.installation import find_installed_cli, get_or_install_cli
from fore_rsi.agent_runtimes.tool_mcp import AgentTool, ToolMcpHost
from fore_rsi.config import AgentConfig
from fore_rsi.utils.paths import write_private_text
from fore_rsi.utils.terminal import run_terminal

from .acp import AgyConnection
from .native_fork import fork_conversation


class AntigravityAgentRuntime(AgentRuntime):
    """Own one native Antigravity ACP conversation (`AgyConnection`) and its attached `MemberPanel`.

    Antigravity runs its agent loop over stdio ACP (`agy acp --stdio --process-per-session`) owned
    directly by the workflow host, while a lightweight Textual UI (`panel.py`) runs in the visible
    terminal pane and attaches to `/panel` on `self.tool_mcp` to render live output and submit
    manual operator messages or cancellations.

    Conversation, fork, and turn lifecycle:
        AgentRuntime.open_runtime():
            +-- fresh / resume --> open_conversation() --> bind `mcp-name` & `AgyConnection.open()`
            +-- fork_source    --> fork_from(seed):
                                   close `seed.connection` (releases single-writer lock)
                                   --> `fork_conversation()` in private PTY (`/fork`)
                                   --> persist child `.id` --> open_conversation()
            --> launch `panel.py` in pane --> wait_for_dispatch_ready (`panel_connected`)
        send_message(mode) --> spawn `run_prompt()` in `workflow_turns`
            +-- "queue"        --> serialize on `ordinary_turn` lock
            +-- "steer"        --> bypass `ordinary_turn` when locked to steer active ACP turn
        panel_input (POST /panel) --> cancel active turn OR run `operator_turn` when idle
    """

    harness_name = "agy"  # Canonical agent kind reported to the ForeRSI terminal server.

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
        """Mount `/panel` routes on `self.tool_mcp` and initialize ACP and panel coordination state."""
        super().__init__(
            agent_config,
            workflow_directory,
            workgroup_name=workgroup_name,
            agent_name=agent_name,
            tool_mcp_host=tool_mcp_host,
            tools=tools,
        )
        self.tool_mcp.custom_route("/panel", methods=["GET"])(self.open_panel)
        self.tool_mcp.custom_route("/panel", methods=["POST"])(self.panel_input)
        self.server_name = ""
        self.conversation_id: str | None = None
        self.connection: AgyConnection | None = None
        self.panel_output: asyncio.Queue[str | None] | None = None
        self.panel_connected = asyncio.Event()
        self.ordinary_turn = asyncio.Lock()
        self.compacting = False
        self.workflow_turns: list[asyncio.Task[None]] = []
        self.operator_turn: asyncio.Task[None] | None = None

    # -------------------------------------------------------------------------
    # Pre-session CLI installation, authentication, and workspace trust
    # -------------------------------------------------------------------------

    @classmethod
    async def ensure_installed(cls) -> Path:
        """Locate the `agy` launcher on `PATH` or in its user install directory, installing if absent.

        Called by `sessions.host`, `AgentRuntime.start()`, `open_conversation()`, and `fork_from()`.
        """
        windows = os.name == "nt"
        return await get_or_install_cli(
            "agy",
            cls.default_installed_path(),
            "https://antigravity.google/cli/install." + ("ps1" if windows else "sh"),
            shell="bash",
        )

    @classmethod
    async def can_open_standby(cls, *, model: str | None = None) -> bool:
        """Return non-interactively whether `agy` is installed, authenticated, and workspace-trusted."""
        executable = find_installed_cli("agy", cls.default_installed_path())
        if executable is None or not cls.is_workspace_trusted(Path.cwd()):
            return False
        try:
            if os.environ.get("AGY_ADC_AUTH", "").lower() == "true":
                return await AgyConnection.check_auth_method(
                    executable, os.environ, method_id="agent-platform"
                )
            if os.environ.get("GEMINI_API_KEY"):
                return await AgyConnection.check_auth_method(
                    executable, os.environ, method_id="gemini-api-key"
                )
            return await cls.has_account_login(executable)
        except (OSError, TimeoutError, RuntimeError, SystemExit):
            return False

    @staticmethod
    def default_installed_path() -> Path:
        """Return the default user installation path for the `agy` launcher."""
        if os.name == "nt":
            return (
                Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local"))
                / "agy/bin/agy.exe"
            )
        return Path.home() / ".local/bin/agy"

    @classmethod
    async def ensure_authenticated(cls, executable: Path, *, model: str | None = None) -> None:
        """Verify Antigravity credentials and workspace trust, guiding interactive setup if needed.

        Called by `sessions.host` on the foreground terminal before starting a session.

        Authentication & trust flow:
            check auth mode:
                +-- AGY_ADC_AUTH=true  --> verify ACP `agent-platform` or run `gcloud auth application-default login`
                +-- GEMINI_API_KEY set --> verify ACP `gemini-api-key` (exit if rejected)
                +-- account / settings --> probe `agy models`; if unauthenticated, run `agy acp --login`
                                           or prompt for `GEMINI_API_KEY`
            --> check `is_workspace_trusted(Path.cwd())`
                +-- trusted   --> return
                +-- untrusted --> launch foreground `agy` for trust approval --> re-verify or exit
        """
        if os.environ.get("AGY_ADC_AUTH", "").lower() == "true":
            if not await AgyConnection.check_auth_method(
                executable, os.environ, method_id="agent-platform"
            ):
                gcloud = shutil.which("gcloud")
                if gcloud is None:
                    raise SystemExit(
                        "fore-rsi: AGY_ADC_AUTH=true requires Google Cloud Application Default Credentials. "
                        "Install gcloud and run 'gcloud auth application-default login', or unset AGY_ADC_AUTH."
                    )
                await prompt_login_choice(
                    "Antigravity ADC authentication (AGY_ADC_AUTH=true) is not configured:",
                    ("Sign in with gcloud auth application-default login",),
                )
                if await run_interactive_login([gcloud, "auth", "application-default", "login"]) != 0:
                    raise SystemExit(CANCELLED_SIGN_IN)
                if not await AgyConnection.check_auth_method(
                    executable, os.environ, method_id="agent-platform"
                ):
                    raise SystemExit(CANCELLED_SIGN_IN)
        elif os.environ.get("GEMINI_API_KEY"):
            if not await AgyConnection.check_auth_method(
                executable, os.environ, method_id="gemini-api-key"
            ):
                raise SystemExit("fore-rsi: Antigravity rejected GEMINI_API_KEY authentication.")
        elif not await cls.has_account_login(executable):
            if cls.configured_model_provider() == "gemini":
                os.environ["GEMINI_API_KEY"] = await prompt_secret(
                    "Antigravity settings.json selects modelProvider='gemini'. Enter GEMINI_API_KEY: "
                )
                if not await AgyConnection.check_auth_method(
                    executable, os.environ, method_id="gemini-api-key"
                ):
                    raise SystemExit(CANCELLED_SIGN_IN)
            else:
                choice = await prompt_login_choice(
                    "Antigravity is not signed in. Choose how to authenticate:",
                    (
                        "Sign in with Google / Gemini Enterprise account",
                        "Enter GEMINI_API_KEY for this session",
                    ),
                )
                if choice == 0:
                    if await run_interactive_login([str(executable), "acp", "--login"]) != 0:
                        raise SystemExit(CANCELLED_SIGN_IN)
                    if not await cls.has_account_login(executable):
                        raise SystemExit(CANCELLED_SIGN_IN)
                else:
                    os.environ["GEMINI_API_KEY"] = await prompt_secret("GEMINI_API_KEY: ")
                    if not await AgyConnection.check_auth_method(
                        executable, os.environ, method_id="gemini-api-key"
                    ):
                        raise SystemExit(CANCELLED_SIGN_IN)

        # Headless ACP sessions cannot display the interactive workspace-trust dialog; ensure
        # the project directory is already trusted in `settings.json` before spawning agents.
        if not cls.is_workspace_trusted(Path.cwd()):
            print(
                "Review workspace trust for this directory in Antigravity, "
                "then exit (/exit or Ctrl+D twice) to continue.",
                file=sys.stderr,
            )
            trust_command = [str(executable)]
            if (
                os.environ.get("GEMINI_API_KEY")
                and os.environ.get("AGY_ADC_AUTH", "").lower() != "true"
            ):
                trust_command.extend(["--settings", json.dumps({"modelProvider": "gemini"})])
            await run_interactive_login(trust_command)
            if not cls.is_workspace_trusted(Path.cwd()):
                raise SystemExit(
                    "fore-rsi: Workspace trust was not approved in Antigravity; session was not started."
                )

    # -------------------------------------------------------------------------
    # Core member lifecycle (ACP open/fork, prompt dispatch, teardown)
    # -------------------------------------------------------------------------

    @staticmethod
    def agy_environment() -> dict[str, str]:
        """Return `os.environ` with ForeRSI's default 80% auto-compaction override unless user-set."""
        environment = dict(os.environ)
        environment.setdefault(
            "AGY_CLI_AUTO_COMPACT_OVERRIDE",
            f"{AgentConfig.AUTO_COMPACT_PERCENT}%",
        )
        return environment

    async def open_conversation(self) -> None:
        """Spawn an `AgyConnection`, create or load `self.conversation_id`, and save `<member>.id`.

        Called by `AgentRuntime.open_runtime()` and at the end of `fork_from()`. Enforces a
        90-second startup deadline on ACP initialization, session load, and model/effort selection.
        """
        if not self.server_name:
            self.server_name = self.ensure_mcp_server_name()
        record = self.get_agent_file_path(".id")
        if record.is_file():
            self.conversation_id = str(UUID(record.read_text(encoding="utf-8").strip()))
        connection = self.connection = AgyConnection(self.display)
        server = {"name": self.server_name, **self.tool_stdio_server()}
        executable = await self.ensure_installed()
        try:
            async with asyncio.timeout(90):
                session_id = await connection.open(
                    executable,
                    cwd=Path.cwd(),
                    environment=self.agy_environment(),
                    session_id=self.conversation_id,
                    mcp_server=server,
                    system_prompt=self.system_prompt_text,
                    model=self.agent_config.model,
                    effort=self.agent_config.effort,
                    additional_directories=[self.workflow_directory.resolve()],
                )
        except TimeoutError as error:
            raise RuntimeError("Timed out opening the Antigravity ACP conversation.") from error
        self.conversation_id = str(UUID(session_id))
        write_private_text(record, self.conversation_id + "\n")

    async def capture_fork_snapshot(self) -> RuntimeForkSource:
        """Fork this settled Antigravity conversation into an immutable snapshot UUID and reconnect ACP."""
        if not self.conversation_id or self.workflow_turns or self.operator_turn is not None:
            raise RuntimeError("Snapshotting requires an identified, settled Antigravity conversation.")
        record = self.harness_directory / f"snapshot-{uuid4().hex}.id"
        await self.close_connection()
        try:
            snapshot_id = await fork_conversation(
                await self.ensure_installed(),
                self.conversation_id,
                working_directory=Path.cwd(),
                environment=self.agy_environment(),
            )
            write_private_text(record, snapshot_id + "\n")
        finally:
            await self.open_conversation()
        return RuntimeForkSource(self.harness_name, self.workflow_directory, snapshot_id)

    @classmethod
    def has_fork_snapshot(cls, workflow_directory: Path, identifier: str) -> bool:
        """Return whether `identifier` matches a recorded `snapshot-*.id` in `workflow_directory`."""
        try:
            expected = str(UUID(identifier))
        except ValueError:
            return False
        agy_directory = workflow_directory / "harnesses" / cls.harness_name
        for record in agy_directory.glob("snapshot-*.id"):
            try:
                if str(UUID(record.read_text(encoding="utf-8").strip())) == expected:
                    return True
            except (OSError, ValueError):
                continue
        return False

    async def fork_from(self, seed: Self | RuntimeForkSource) -> None:
        """Fork `seed`'s native Antigravity conversation in a private PTY, then open ACP.

        Called by `AgentRuntime.start()` when branching from a snapshot or closed session.
        Persisting `<member>.id` immediately before `open_conversation()` guarantees retries load
        the allocated child rather than forking a duplicate branch.
        """
        record = self.get_agent_file_path(".id")
        if record.exists():
            raise FileExistsError(
                f"Antigravity member already has a conversation: {self.session_display_name}"
            )
        if isinstance(seed, RuntimeForkSource):
            parent_id = str(UUID(seed.identifier))
            self.conversation_id = await fork_conversation(
                await self.ensure_installed(),
                parent_id,
                working_directory=Path.cwd(),
                environment=self.agy_environment(),
            )
        else:
            if self.harness_directory != seed.harness_directory:
                raise ValueError("An Antigravity fork must belong to the same workflow.")
            if seed.conversation_id is None:
                seed_record = seed.get_agent_file_path(".id")
                if seed_record.is_file():
                    seed.conversation_id = str(UUID(seed_record.read_text(encoding="utf-8").strip()))
            if not seed.conversation_id or seed.workflow_turns or seed.operator_turn is not None:
                raise RuntimeError("Forking requires an identified, settled Antigravity conversation.")
            async with seed.message_lock:
                await seed.close_connection()
                self.conversation_id = await fork_conversation(
                    await self.ensure_installed(),
                    seed.conversation_id,
                    working_directory=Path.cwd(),
                    environment=self.agy_environment(),
                )
        write_private_text(record, self.conversation_id + "\n")
        await self.open_conversation()

    def build_launch_command(
        self,
        executable: Path,
        *,
        system_prompt: str | None = None,
    ) -> list[str]:
        """Return the Python command launching `antigravity.panel` against `.mcp-url`."""
        return [
            sys.executable,
            "-I",
            "-m",
            "fore_rsi.agent_runtimes.antigravity.panel",
            str(self.get_agent_file_path(".mcp-url")),
            self.session_display_name,
        ]

    async def wait_for_dispatch_ready(self, agent: dict[str, object]) -> None:
        """Wait up to 30 seconds for `MemberPanel` to connect to `GET /panel` before first dispatch."""
        async with asyncio.timeout(30):
            await self.panel_connected.wait()

    async def wait_for_operator_turn(self) -> None:
        """Wait for any running human-submitted panel turn to finish before arming workflow tools."""
        while self.operator_turn is not None:
            await asyncio.wait([self.operator_turn])

    async def send_message(
        self,
        message: str,
        mode: MessageDeliveryMode = "queue",
    ) -> None:
        """Schedule `run_prompt` on `self.workflow_turns` for `"queue"` or `"steer"` delivery.

        Called by `BaseAgent.send_message`. Requires both an open ACP connection and an attached
        member panel so live streaming output is visible in the workspace.
        """
        if (
            self.connection is None
            or not self.connection.is_running()
            or not self.panel_connected.is_set()
        ):
            raise RuntimeError("Antigravity workflow dispatch requires a connected ACP member.")
        if mode not in ("queue", "steer") or not message.strip():
            raise ValueError("Expected a nonempty queue or steer message.")
        self.workflow_turns.append(
            asyncio.create_task(self.run_prompt(message, steer=mode == "steer"))
        )

    async def wait_for_settle(self) -> None:
        """Await every task in `self.workflow_turns`, including steers added while waiting."""
        if not self.workflow_turns:
            raise RuntimeError("Submit an Antigravity prompt before waiting for its result.")
        while self.workflow_turns:
            task = self.workflow_turns[0]
            try:
                await asyncio.shield(task)
            finally:
                if task.done() and task in self.workflow_turns:
                    self.workflow_turns.remove(task)

    async def stop_agent_runtime(self, *, fast: bool = False) -> None:
        """Detach and send EOF to `MemberPanel`, wait for pane stop, then close `self.connection`."""
        try:
            queue, self.panel_output = self.panel_output, None
            self.panel_connected.clear()
            if queue is not None:
                queue.put_nowait(None)
                if self.terminal_id is not None:
                    timeout_ms = "1500" if fast else "30000"
                    try:
                        await run_terminal(
                            [
                                "agent",
                                "wait",
                                self.terminal_id,
                                "--until-stopped",
                                "--timeout",
                                timeout_ms,
                            ],
                            self.terminal_session_name,
                            capture_output=True,
                        )
                    except subprocess.CalledProcessError:
                        if not fast:
                            raise
                        try:
                            await run_terminal(
                                [
                                    "pane",
                                    "remove",
                                    "--key",
                                    self.pane_key,
                                    "--terminal-id",
                                    self.terminal_id,
                                ],
                                self.terminal_session_name,
                                capture_output=True,
                            )
                        except subprocess.CalledProcessError:
                            pass
        finally:
            await self.close_connection()

    def has_saved_conversation(self) -> bool:
        """Return whether this Antigravity member already owns a persisted `<member>.id` UUID."""
        return self.get_agent_file_path(".id").is_file()

    async def is_healthy(self) -> bool:
        """Return whether the ACP subprocess, `MemberPanel` stream, and terminal pane are live."""
        return (
            self.connection is not None
            and self.connection.is_running()
            and self.panel_connected.is_set()
            and await super().is_healthy()
        )

    def conversation_files(self) -> tuple[Path, ...]:
        """Return native `transcript.jsonl` files for this member's bound `conversation_id`."""
        if self.conversation_id is None:
            return ()
        native_root = Path.home() / ".gemini"
        roots = [
            (native_root / store / "brain" / self.conversation_id).resolve()
            for store in ("antigravity-cli", "antigravity")
        ]
        records: list[Path] = []
        for root in roots:
            path = (root / ".system_generated/logs/transcript.jsonl").resolve()
            if not path.is_relative_to(root):
                raise ValueError(
                    f"Antigravity transcript is outside this member's conversation: {path}"
                )
            if path.is_file() and path not in records:
                records.append(path)
        return tuple(records)

    @classmethod
    async def remove_workflow_storage(cls, workflow_directory: Path) -> None:
        """Delete `.pb` conversation blobs and `brain/<uuid>` directories owned by this workflow.

        Called by `WorkflowRunner.delete_workflow_session` on `fore-rsi delete`.
        """
        agy_directory = workflow_directory / "harnesses" / cls.harness_name
        native_root = Path.home() / ".gemini"
        for record in (*agy_directory.glob("member-*.id"), *agy_directory.glob("snapshot-*.id")):
            session_id = str(UUID(record.read_text(encoding="utf-8").strip()))
            for store in ("antigravity-cli", "antigravity"):
                store_root = native_root / store
                (store_root / "conversations" / f"{session_id}.pb").unlink(missing_ok=True)
                shutil.rmtree(store_root / "brain" / session_id, ignore_errors=True)

    # -------------------------------------------------------------------------
    # Panel HTTP routes (`/panel`), prompt serialization, and auth helpers
    # -------------------------------------------------------------------------

    async def open_panel(self, request: Request) -> Response:
        """Stream live NDJSON transcript chunks to the attached `MemberPanel` (`GET /panel`).

        Emits an initial `""` heartbeat line so `MemberPanel` immediately confirms connection and
        reports the pane ready to the terminal server; terminates cleanly when `None` is enqueued
        and clears panel state in `finally` only if this `queue` is still the active stream.
        """
        if (
            self.connection is None
            or not self.connection.is_running()
            or self.panel_output is not None
        ):
            return Response(status_code=409)
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        self.panel_output = queue
        self.panel_connected.set()

        async def events() -> AsyncIterator[str]:
            try:
                yield '""\n'
                while True:
                    text = await queue.get()
                    yield json.dumps(text) + "\n"
                    if text is None:
                        return
            finally:
                if self.panel_output is queue:
                    self.panel_output = None
                    self.panel_connected.clear()

        return StreamingResponse(events(), media_type="application/x-ndjson")

    async def panel_input(self, request: Request) -> Response:
        """Handle operator message submissions or turn cancellations from `MemberPanel` (`POST /panel`)."""
        if self.connection is None or not self.panel_connected.is_set():
            return Response("This conversation is not accepting input.", status_code=409)
        data = await request.json()
        if data.get("cancel") is True:
            await self.connection.cancel()
            return Response(status_code=204)
        message = data.get("message")
        if not isinstance(message, str) or not message.strip():
            return Response("Expected a nonempty message.", status_code=400)
        if self.workflow_turns or self.operator_turn is not None:
            return Response(
                "A turn is running. Send after it finishes, or interrupt it first.",
                status_code=409,
            )
        self.operator_turn = asyncio.create_task(self.run_prompt(message, steer=False))
        self.operator_turn.add_done_callback(self.operator_finished)
        return Response(status_code=202)

    def operator_finished(self, task: asyncio.Task[None]) -> None:
        """Clear `self.operator_turn` and render any manual-turn error in the member's panel."""
        self.operator_turn = None
        if not task.cancelled() and (error := task.exception()) is not None:
            self.display(f"\n{error}\n")

    async def run_prompt(self, message: str, *, steer: bool) -> None:
        """Echo `message` to the panel and dispatch it over `self.connection`.

        Ordinary prompts serialize on `self.ordinary_turn`; when `steer=True` and a model turn is
        already holding `ordinary_turn` (outside post-turn compaction), dispatches concurrently so
        ACP injects the steer into the active turn.
        """
        connection = self.connection
        if connection is None:
            raise RuntimeError("No Antigravity ACP session is running.")
        if steer and self.ordinary_turn.locked() and not self.compacting:
            self.display(f"\n> {message}\n")
            await connection.prompt(message)
        else:
            async with self.ordinary_turn:
                self.display(f"\n> {message}\n")
                await connection.prompt(message)
                if "AGY_CLI_AUTO_COMPACT_OVERRIDE" not in os.environ:
                    self.compacting = True
                    try:
                        await connection.compact_if_needed(
                            context_window_tokens=AgentConfig.CONTEXT_WINDOW_TOKENS,
                            auto_compact_percent=AgentConfig.AUTO_COMPACT_PERCENT,
                        )
                    finally:
                        self.compacting = False

    def display(self, text: str) -> None:
        """Push live text output to `self.panel_output` when `MemberPanel` is attached."""
        if self.panel_output is not None:
            self.panel_output.put_nowait(text)

    async def close_connection(self) -> None:
        """Close `self.connection` and cancel/reap all in-flight `workflow_turns` and `operator_turn`."""
        connection, self.connection = self.connection, None
        if connection is None:
            return
        try:
            await connection.close()
        finally:
            tasks = [
                *self.workflow_turns,
                *([self.operator_turn] if self.operator_turn is not None else []),
            ]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self.workflow_turns.clear()

    def ensure_mcp_server_name(self) -> str:
        """Allocate or read one workflow-wide MCP server identifier (`fore_rsi_<uuid>`).

        Sharing the same server name across seeds and forked children ensures tool names preserved
        in forked conversation history continue matching `AgyConnection.request_permission`.
        """
        name_file = self.harness_directory / "mcp-name"
        if name_file.is_file():
            return name_file.read_text(encoding="utf-8").strip()
        name = f"fore_rsi_{uuid4().hex}"
        write_private_text(name_file, name + "\n")
        return name

    @classmethod
    async def has_account_login(cls, executable: Path) -> bool:
        """Return whether `agy models` succeeds with at least one tabular model row."""
        returncode, stdout, stderr = await run_auth_probe([str(executable), "models"])
        return (
            returncode == 0
            and "Error:" not in stdout
            and "Error:" not in stderr
            and any("\t" in line for line in stdout.splitlines())
        )

    @staticmethod
    def configured_model_provider() -> str | None:
        """Read `modelProvider` from `~/.gemini/antigravity-cli/settings.json` if configured."""
        settings_path = Path.home() / ".gemini" / "antigravity-cli" / "settings.json"
        if not settings_path.is_file():
            return None
        try:
            provider = json.loads(settings_path.read_bytes()).get("modelProvider")
        except (OSError, json.JSONDecodeError):
            return None
        return provider if isinstance(provider, str) else None

    @staticmethod
    def is_workspace_trusted(working_directory: Path) -> bool:
        """Return whether `working_directory` is covered by `trustedWorkspaces` in `settings.json`."""
        settings_path = Path.home() / ".gemini" / "antigravity-cli" / "settings.json"
        if not settings_path.is_file():
            return False
        try:
            settings = json.loads(settings_path.read_bytes())
        except (OSError, json.JSONDecodeError):
            return False
        if settings.get("allowNonWorkspaceAccess") is True:
            return True
        raw_trusted = settings.get("trustedWorkspaces")
        if isinstance(raw_trusted, dict):
            entries = [path for path, allowed in raw_trusted.items() if allowed]
        elif isinstance(raw_trusted, list):
            entries = [path for path in raw_trusted if isinstance(path, str)]
        else:
            return False
        resolved_cwd = working_directory.resolve()
        for entry in entries:
            trusted_root = Path(entry).expanduser().resolve()
            if resolved_cwd == trusted_root or resolved_cwd.is_relative_to(trusted_root):
                return True
        return False
