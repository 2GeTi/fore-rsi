# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""WebSocket JSON-RPC client managing one member-local `codex app-server` subprocess."""

import asyncio
import json
import os
from collections.abc import AsyncGenerator, Callable, Sequence
from contextlib import asynccontextmanager, suppress
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from secrets import token_urlsafe
from typing import Any, Literal
from uuid import uuid4

from loguru import logger
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import WebSocketException

from forersi.agent_runtimes.account_profiles import (
    default_harness_config_dir,
    resolve_profile_config_dir,
)
from forersi.agent_runtimes.codex.threads import CodexThread
from forersi.agent_runtimes.context_window import resolve_model_context_window
from forersi.config import AgentConfig
from forersi.utils.process import (
    BACKGROUND_PROCESS_FLAGS,
    read_stream_line,
    terminate_process_tree,
)

__all__ = [
    "CodexAppServer",
    "CodexAppServerError",
    "resolve_codex_auto_compact_tokens",
]


try:
    CLIENT_VERSION = version("forersi")
except PackageNotFoundError:
    CLIENT_VERSION = "0+source"


class CodexAppServerError(RuntimeError):
    """Raised when the member's `codex app-server` fails a transport, RPC, or turn invariant."""


class CodexAppServer:
    """Spawn and control one authenticated `127.0.0.1` `codex app-server` for a single member.

    Owned by `CodexAgentRuntime` (and instantiated briefly during auth checks and storage cleanup).
    Both ForeRSI's control client and the visible `codex --remote` TUI connect to this server with
    the same per-instance bearer capability token.

    Protocol & turn tracking flow:
        start()
            --> spawn `codex app-server --listen ws://127.0.0.1:0 --ws-token-sha256 <sha256>`
            --> parse bound port from stderr --> open WebSocket & start `read_messages()`
            --> RPC `initialize` + notification `initialized`
        open_member()
            --> RPC `config/read` [+ `configRequirements/read` if `web_search` unset]
            --> `thread/resume` | `thread/start` | `thread/fork` --> CodexThread
        submit_message(client_id, mode)
            +-- "queue" --> `thread/queue/add` (`item/started` later maps `client_id -> turnId`)
            +-- "start" --> `turn/start` on an idle private worker
            +-- "steer" --> `turn/start` on an active workflow turn
        read_messages()
            +-- `turn/completed` / non-retrying `error` --> clear matching `pending_inputs`, wake `settled`
            +-- ForeRSI MCP tool approval --> let the attached Codex pane respond
            +-- other unattended requests --> decline via `unattended_reply()`
    """

    TOKEN_ENV = "FORERSI_CODEX_REMOTE_TOKEN"
    TERMINATE_TIMEOUT_SECONDS = 5.0
    STDERR_STREAM_LIMIT_BYTES = 16 * 1024 * 1024

    def __init__(
        self,
        *,
        on_activity: Callable[[bool], None] | None = None,
        on_prompt_accepted: Callable[[], None] | None = None,
        on_model_selection: Callable[[object, object], None] | None = None,
        on_subagent_changed: Callable[[], None] | None = None,
        on_subagent_thread: Callable[[str], None] | None = None,
        writable_roots: Sequence[str] = (),
    ) -> None:
        """Allocate a fresh capability token and empty RPC/turn tracking tables."""
        self.codex_home: Path
        self.on_activity = on_activity
        self.on_prompt_accepted = on_prompt_accepted
        self.on_model_selection = on_model_selection
        self.on_subagent_changed = on_subagent_changed
        self.on_subagent_thread = on_subagent_thread
        self.writable_roots: tuple[str, ...] = tuple(dict.fromkeys(writable_roots))
        self.token = token_urlsafe(32)
        self.url: str | None = None
        self.process: asyncio.subprocess.Process | None = None
        self.connection: ClientConnection | None = None
        self.reader: asyncio.Task[None] | None = None
        self.diagnostics: asyncio.Task[None] | None = None
        self.requests: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self.dispatch_replies: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self.request_number = 0
        self.thread_id: str | None = None
        # Maps each registered `clientUserMessageId` to the native `turnId` consuming it (`None` until started).
        self.pending_inputs: dict[str, str | None] = {}
        self.completed_step_turns: set[str] = set()
        self.preempted_turns: set[str] = set()
        self.in_flight_items: dict[str, str] = {}
        self.reconciled_turns: set[str] = set()
        self.active_subagent_turns: set[tuple[str, str]] = set()
        self.last_auto_compact_tokens: int | None = None
        self.collab_running_threads: set[str] = set()
        self.known_subagent_threads: set[str] = set()
        self.settled = asyncio.Condition()
        self.turn_failure: CodexAppServerError | None = None

    def active_subagents_count(self) -> int:
        """Return the number of distinct child subagent threads currently running inside this server."""
        return len({tid for tid, _ in self.active_subagent_turns} | self.collab_running_threads)

    def note_subagent_thread(self, child_tid: str) -> None:
        """Invoke `on_subagent_thread` the first time a child subagent `thread_id` is observed."""
        clean = child_tid.strip()
        if not clean or clean == self.thread_id or clean in self.known_subagent_threads:
            return
        self.known_subagent_threads.add(clean)
        if self.on_subagent_thread is not None:
            self.on_subagent_thread(clean)

    # -------------------------------------------------------------------------
    # Server startup, thread opening, message submission, and teardown
    # -------------------------------------------------------------------------

    async def start(
        self,
        executable: Path,
        settings: Sequence[str],
        *,
        codex_home: str | None = None,
    ) -> None:
        """Spawn `codex app-server` on an ephemeral loopback port and complete `initialize`.

        Called by `CodexAgentRuntime.start_app_server()`, `is_authenticated()`, and
        `remove_workflow_storage()`.

        Handshake flow:
            spawn `codex app-server --listen ws://127.0.0.1:0 --ws-auth capability-token`
                --> read bound port from stderr --> connect Bearer WebSocket --> start `read_messages`
                --> RPC `initialize` --> notify `initialized` (or `close()` on any startup failure)
        """
        effective_dir = (
            Path(codex_home).expanduser() if codex_home else resolve_profile_config_dir("codex")
        )
        child_env = {**os.environ, "CODEX_HOME": str(effective_dir)}
        with suppress(OSError):
            if effective_dir.resolve() != default_harness_config_dir("codex").resolve():
                child_env.pop("OPENAI_API_KEY", None)
        self.process = await asyncio.create_subprocess_exec(
            str(executable),
            "app-server",
            *settings,
            "--listen",
            "ws://127.0.0.1:0",
            "--ws-auth",
            "capability-token",
            "--ws-token-sha256",
            sha256(self.token.encode()).hexdigest(),
            env=child_env,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
            limit=self.STDERR_STREAM_LIMIT_BYTES,
            start_new_session=(os.name != "nt"),
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        # Port 0 lets the OS assign a free port atomically; read the bound port from stderr, then
        # drain remaining stderr lines asynchronously into debug logs.
        stderr = self.process.stderr
        assert stderr is not None
        try:
            async with asyncio.timeout(30):
                try:
                    await stderr.readuntil(b"  listening on: ws://127.0.0.1:")
                except asyncio.IncompleteReadError as error:
                    detail = error.partial.decode(errors="replace").strip()
                    raise CodexAppServerError(
                        f"Codex app-server exited before binding: {detail}"
                    ) from error
                port = int(await read_stream_line(stderr))
                self.url = f"ws://127.0.0.1:{port}"
                self.diagnostics = asyncio.create_task(self.read_diagnostics(stderr))
                self.connection = await connect(
                    self.url,
                    additional_headers={"Authorization": f"Bearer {self.token}"},
                    proxy=None,
                    max_size=None,
                )
                self.reader = asyncio.create_task(self.read_messages(self.connection))
                initialized = await self.request(
                    "initialize",
                    {
                        "clientInfo": {
                            "name": "forersi",
                            "title": "ForeRSI",
                            "version": CLIENT_VERSION,
                        },
                        "capabilities": {"experimentalApi": True},
                    },
                )
                self.codex_home = Path(initialized["codexHome"])
                await self.connection.send(json.dumps({"method": "initialized", "params": {}}))
        except BaseException:
            await self.close()
            raise

    async def open_member(
        self,
        *,
        thread_id: str | None,
        model: str | None,
        effort: str | None,
        context_window_tokens: int = AgentConfig.CONTEXT_WINDOW_TOKENS,
        auto_compact_percent: int = AgentConfig.AUTO_COMPACT_PERCENT,
    ) -> CodexThread:
        """Resume `thread_id` or start a new paginated thread and return `CodexThread`.

        Called by `CodexAgentRuntime.bind_conversation()` before attaching the TUI pane.

        Thread allocation flow:
            `config/read` --> resolve active model, context/compaction & unset `web_search`
                +-- `thread_id` present --> `thread/resume(excludeTurns=True)`
                +-- fresh member        --> `thread/start(historyMode="paginated")`
        """
        cwd = str(Path.cwd())
        native = (await self.request("config/read", {"cwd": cwd}))["config"]
        active_model = await self.resolve_active_model(
            native, thread_id=thread_id, requested_model=model
        )
        overrides: dict[str, Any] = {}
        resolved_window = resolve_codex_context_window(
            native,
            self.codex_home,
            active_model,
            target=context_window_tokens,
        )
        if native["model_context_window"] is None and resolved_window is not None:
            overrides["model_context_window"] = resolved_window
        if (
            native["model_auto_compact_token_limit"] is None
            and native.get("model_post_turn_compact_threshold_percent") is None
        ):
            overrides["model_post_turn_compact_threshold_percent"] = auto_compact_percent
        self.last_auto_compact_tokens = resolve_codex_auto_compact_tokens(
            native,
            self.codex_home,
            active_model,
            context_window_tokens=context_window_tokens,
            auto_compact_percent=auto_compact_percent,
        )
        features = native.get("features")
        if native.get("web_search") is None and (
            not isinstance(features, dict)
            or (
                features.get("web_search_cached") is not True
                and features.get("web_search_request") is not False
                and features.get("web_search") is not False
            )
        ):
            try:
                requirements = (await self.request("configRequirements/read", {})).get(
                    "requirements"
                )
            except CodexAppServerError:
                requirements = False
            if requirements is not False:
                allowed_modes = (
                    requirements.get("allowedWebSearchModes")
                    if isinstance(requirements, dict)
                    else None
                )
                if allowed_modes is None or (
                    isinstance(allowed_modes, list) and "live" in allowed_modes
                ):
                    overrides["web_search"] = "live"

        parameters: dict[str, Any] = {"config": overrides, "cwd": cwd}
        if self.writable_roots:
            native_sandbox_write = native.get("sandbox_workspace_write")
            workspace_write = (
                dict(native_sandbox_write) if isinstance(native_sandbox_write, dict) else {}
            )
            workspace_write["writable_roots"] = list(self.writable_roots)
            overrides["sandbox_workspace_write"] = workspace_write
        if effort is not None:
            overrides["model_reasoning_effort"] = effort
        if thread_id is not None:
            method = "thread/resume"
            parameters.update(threadId=thread_id, excludeTurns=True)
            if model is not None:
                parameters["model"] = model
        else:
            method = "thread/start"
            parameters["model"] = model
            parameters["historyMode"] = "paginated"

        result = await self.request(method, parameters)
        allocated_id = result["thread"]["id"]
        self.thread_id = allocated_id
        if self.on_model_selection is not None:
            self.on_model_selection(result.get("model"), result.get("reasoningEffort"))
        sqlite_home = (
            native.get("sqlite_home") or os.environ.get("CODEX_SQLITE_HOME") or self.codex_home
        )
        raw_path = result["thread"].get("path")
        rollout_path = (
            Path(raw_path)
            if isinstance(raw_path, str) and raw_path
            else self.codex_home / "sessions" / f"rollout-{allocated_id}.jsonl"
        )
        return CodexThread(
            allocated_id,
            rollout_path,
            self.codex_home,
            Path(sqlite_home).absolute(),
            native.get("log_dir"),
        )

    async def prepare_thread(self, thread: CodexThread, name: str) -> None:
        """Name an owned thread and persist empty history before TUI attachment.

        Called after registration by `CodexAgentRuntime`. Paginated threads may have metadata
        without a rollout before their first user turn; reading their turns flushes that history
        through Codex without starting inference.

        Preparation flow:
            set name --> rollout absent? read turns --> require persisted rollout --> ready
        """
        await self.request("thread/name/set", {"threadId": thread.id, "name": name})
        if not thread.record_files():
            await self.request("thread/read", {"threadId": thread.id, "includeTurns": True})
            if not thread.record_files():
                raise CodexAppServerError(
                    f"Codex thread {thread.id} has no persisted rollout after reading its history."
                )

    @asynccontextmanager
    async def register_input(self) -> AsyncGenerator[str]:
        """Reserve a `clientUserMessageId` in `pending_inputs`, rolling it back if dispatch fails.

        Entered by `CodexAgentRuntime.send_message()` before acquiring `message_lock` so
        `wait_for_settle()` accounts for in-flight submissions immediately.
        """
        client_id = str(uuid4())
        self.pending_inputs[client_id] = None
        try:
            yield client_id
        except BaseException:
            async with self.settled:
                self.pending_inputs.pop(client_id, None)
                self.settled.notify_all()
            raise

    async def submit_message(
        self,
        client_id: str,
        message: str,
        mode: Literal["queue", "start", "steer"],
    ) -> None:
        """Start an idle private turn, queue a follow-up or steer an active turn."""
        if mode != "steer":
            async with self.settled:
                self.turn_failure = None
        parameters = {
            "threadId": self.thread_id,
            "clientUserMessageId": client_id,
            "input": [{"type": "text", "text": message}],
        }
        if mode == "queue":
            await self.request("thread/queue/add", parameters)
        else:
            if mode == "steer" and len(self.pending_inputs) <= 1:
                raise RuntimeError("Codex member has no active workflow turn to steer.")
            response = await self.request("turn/start", parameters)
            # Guard against fast turns where `read_messages` already observed `turn/completed`.
            if client_id in self.pending_inputs:
                self.pending_inputs[client_id] = response["turn"]["id"]
                if mode == "start" and self.on_prompt_accepted is not None:
                    self.on_prompt_accepted()

    async def preempt_and_steer_turn(self, message: str) -> str:
        """Interrupt active foreground Codex turns/subagents immediately and start a steered turn.

        Reserves the replacement `clientUserMessageId` in `self.pending_inputs` before sending
        `turn/interrupt` so `wait_for_settle()` stays continuously blocked across the mid-turn
        interruption and only resolves once the steered continuation turn completes.
        """
        thread_id = self.thread_id
        if thread_id is None or self.connection is None or not self.pending_inputs:
            raise RuntimeError("Codex member has no active workflow turn to preempt.")
        active_turn_ids = [tid for tid in set(self.pending_inputs.values()) if tid is not None]
        active_subagents = list(self.active_subagent_turns)
        steer_client_id = str(uuid4())
        self.pending_inputs[steer_client_id] = None
        self.preempted_turns.update(active_turn_ids)
        try:
            for sub_tid, sub_turn in active_subagents:
                with suppress(CodexAppServerError):
                    await self.request(
                        "turn/interrupt",
                        {"threadId": sub_tid, "turnId": sub_turn},
                    )
            for turn_id in active_turn_ids:
                with suppress(CodexAppServerError):
                    await self.request(
                        "turn/interrupt",
                        {"threadId": thread_id, "turnId": turn_id},
                    )
            if active_turn_ids:
                with suppress(TimeoutError):
                    async with asyncio.timeout(2.0), self.settled:
                        await self.settled.wait_for(
                            lambda: (
                                self.connection is None
                                or not any(
                                    tid in self.pending_inputs.values() for tid in active_turn_ids
                                )
                            )
                        )
            response = await self.request(
                "turn/start",
                {
                    "threadId": thread_id,
                    "clientUserMessageId": steer_client_id,
                    "input": [{"type": "text", "text": message}],
                },
            )
            if steer_client_id in self.pending_inputs:
                self.pending_inputs[steer_client_id] = response["turn"]["id"]
            return steer_client_id
        except BaseException:
            async with self.settled:
                self.pending_inputs.pop(steer_client_id, None)
                self.settled.notify_all()
            raise

    async def interrupt_completed_turns(self) -> None:
        """Interrupt idle submitted turns and reconcile a missing completion on the next wake.

        First request --> wait for the native completion
        Rejected or already requested --> inspect recent turns by identity --> settle or retry
        """
        thread_id = self.thread_id
        pending = self.pending_inputs.copy()
        if thread_id is None or self.connection is None or not pending or self.in_flight_items:
            return
        reconcile = None in pending.values()
        for turn_id in set(pending.values()):
            if turn_id is None:
                continue
            if turn_id in self.completed_step_turns:
                reconcile = True
                continue
            if self.pending_inputs != pending or self.in_flight_items:
                return
            self.completed_step_turns.add(turn_id)
            try:
                await self.request("turn/interrupt", {"threadId": thread_id, "turnId": turn_id})
            except CodexAppServerError as error:
                self.completed_step_turns.discard(turn_id)
                logger.warning("Could not interrupt Codex turn {}: {}", turn_id, error)
                reconcile = True

        if reconcile:
            await self.reconcile_turns(thread_id, pending)

    async def reconcile_turns(self, thread_id: str, pending: dict[str, str | None]) -> None:
        """Walk newest-first pages until the submitted inputs are found or state changes.

        A pane can append unrelated turns after submission. Only request full items
        for an input whose start notification never supplied its native turn ID.
        """
        remaining = set(pending)
        cursor = None
        while remaining and self.pending_inputs == pending and not self.in_flight_items:
            result = await self.request(
                "thread/turns/list",
                {
                    "threadId": thread_id,
                    "cursor": cursor,
                    "itemsView": "full" if None in pending.values() else "notLoaded",
                },
            )
            if (
                self.thread_id != thread_id
                or self.pending_inputs != pending
                or self.in_flight_items
            ):
                return
            for turn in result["data"]:
                self.bind_turn_inputs(turn)
                turn_id = turn["id"]
                clients = {key for key in remaining if self.pending_inputs.get(key) == turn_id}
                if not clients:
                    continue
                remaining.difference_update(clients)
                if turn["status"] in {"completed", "failed", "interrupted", "cancelled"}:
                    await self.record_event("turn/completed", {"threadId": thread_id, "turn": turn})
                    self.reconciled_turns.add(turn_id)
            cursor = result.get("nextCursor")
            if not cursor:
                return
            pending = self.pending_inputs.copy()

    def bind_turn_inputs(self, turn: dict[str, Any]) -> None:
        """Recover a missing userMessage start only from the original client ID."""
        for item in turn.get("items", ()):
            client = item.get("clientId")
            if item.get("type") == "userMessage" and client in self.pending_inputs:
                self.bind_input(client, turn["id"])

    def bind_input(self, client: str, turn_id: str) -> None:
        """A matching user message proves delivery even if the RPC reply never arrives."""
        if self.pending_inputs[client] is not None:
            return
        self.pending_inputs[client] = turn_id
        reply = self.dispatch_replies.get(client)
        if reply is not None and not reply.done():
            reply.set_result({"turn": {"id": turn_id}})
        if self.on_prompt_accepted is not None:
            self.on_prompt_accepted()

    async def wait_for_settle(self) -> None:
        """Block until `pending_inputs` is empty or `turn_failure` is latched by `read_messages`."""
        async with self.settled:
            await self.settled.wait_for(
                lambda: not self.pending_inputs or self.turn_failure is not None
            )
            if self.turn_failure is not None:
                failure, self.turn_failure = self.turn_failure, None
                raise failure

    async def close(self) -> None:
        """Close the WebSocket, stop the `app-server` process tree within bounded time, and await tasks.

        The app-server runs the agent's shell commands as its own descendants, so a server that
        ignores `SIGTERM` is killed after `TERMINATE_TIMEOUT_SECONDS` and any surviving tool
        processes are reaped with it. Workflow shutdown therefore never waits on a hung server.
        """
        connection, self.connection = self.connection, None
        reader, self.reader = self.reader, None
        process, self.process = self.process, None
        diagnostics, self.diagnostics = self.diagnostics, None
        try:
            if connection is not None:
                with suppress(OSError, WebSocketException):
                    await connection.close()
            if reader is not None:
                await asyncio.gather(reader, return_exceptions=True)
        finally:
            try:
                if process is not None:
                    await terminate_process_tree(process, timeout=self.TERMINATE_TIMEOUT_SECONDS)
            finally:
                if diagnostics is not None:
                    # Descendant processes can retain stderr after the app-server exits on Windows.
                    diagnostics.cancel()
                    await asyncio.gather(diagnostics, return_exceptions=True)

    # -------------------------------------------------------------------------
    # JSON-RPC transport, event correlation, and unattended request replies
    # -------------------------------------------------------------------------

    async def request(self, method: str, parameters: dict[str, Any]) -> dict[str, Any]:
        """Send one numbered JSON-RPC request over `self.connection` and await its result."""
        if self.connection is None:
            raise CodexAppServerError("Codex app-server is not connected.")
        self.request_number += 1
        request_id = self.request_number
        response: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self.requests[request_id] = response
        client_id = parameters.get("clientUserMessageId")
        if client_id:
            self.dispatch_replies[client_id] = response
        try:
            await self.connection.send(
                json.dumps({"id": request_id, "method": method, "params": parameters})
            )
            return await response
        finally:
            self.requests.pop(request_id, None)
            if client_id:
                self.dispatch_replies.pop(client_id, None)

    async def read_messages(self, connection: ClientConnection) -> None:
        """Consume WebSocket frames, routing RPC replies, turn events, and unattended declines.

        On disconnect or reader exception, fails all in-flight RPC futures and wakes `settled`
        waiters with a `CodexAppServerError`.
        """
        failure = CodexAppServerError("Codex app-server disconnected.")
        try:
            async for raw in connection:
                message = json.loads(raw)
                if "method" in message:
                    if "id" not in message:
                        await self.record_event(message["method"], message.get("params", {}))
                    elif (
                        reply := self.unattended_reply(message["method"], message["params"])
                    ) is not None:
                        await connection.send(json.dumps({"id": message["id"], "result": reply}))
                elif "id" in message:
                    response = self.requests.pop(message["id"], None)
                    if response is not None and not response.done():
                        if "error" in message:
                            response.set_exception(CodexAppServerError(message["error"]["message"]))
                        else:
                            response.set_result(message["result"])
        except Exception as error:
            failure = CodexAppServerError(str(error))
            failure.__cause__ = error
        finally:
            self.connection = None
            self.in_flight_items.clear()
            self.active_subagent_turns.clear()
            self.collab_running_threads.clear()
            for response in self.requests.values():
                if not response.done():
                    response.set_exception(failure)
            self.requests.clear()
            async with self.settled:
                if self.pending_inputs:
                    self.pending_inputs.clear()
                    self.turn_failure = failure
                self.settled.notify_all()

    async def record_event(self, method: str, parameters: dict[str, Any]) -> None:
        """Correlate `item/started` user messages with `turnId` and settle completed/failed turns.

        Event correlation flow:
            `item/started` (`userMessage`)  --> bind `pending_inputs[client_id] = turnId`
            `item/started` / `completed`    --> track `in_flight_items` & stream activity
            `turn/completed`                --> pop matching `pending_inputs`, latch error if failed, notify `settled`
        """
        event_tid = parameters.get("threadId")
        if event_tid != self.thread_id:
            if self.thread_id is not None and isinstance(event_tid, str) and event_tid:
                before = self.active_subagents_count()
                if method == "turn/started":
                    self.note_subagent_thread(event_tid)
                    turn = parameters.get("turn")
                    tid_turn = str(turn.get("id") or "turn") if isinstance(turn, dict) else "turn"
                    self.active_subagent_turns.add((event_tid, tid_turn))
                elif method == "turn/completed":
                    self.note_subagent_thread(event_tid)
                    turn = parameters.get("turn")
                    tid_turn = str(turn.get("id") or "turn") if isinstance(turn, dict) else "turn"
                    self.active_subagent_turns.discard((event_tid, tid_turn))
                    self.collab_running_threads.discard(event_tid)
                elif method == "error" and not parameters.get("willRetry"):
                    tid_turn = str(parameters.get("turnId") or "turn")
                    self.active_subagent_turns.discard((event_tid, tid_turn))
                    self.collab_running_threads.discard(event_tid)
                elif method == "thread/closed":
                    self.active_subagent_turns = {
                        pair for pair in self.active_subagent_turns if pair[0] != event_tid
                    }
                    self.collab_running_threads.discard(event_tid)
                if self.on_subagent_changed is not None and self.active_subagents_count() != before:
                    self.on_subagent_changed()
            return
        if method == "thread/settings/updated":
            settings = parameters.get("threadSettings")
            if self.on_model_selection is not None and isinstance(settings, dict):
                self.on_model_selection(settings.get("model"), settings.get("effort"))
            return
        if method == "item/started":
            item = parameters["item"]
            item_type = item.get("type")
            if item_type == "collabAgentToolCall":
                self.sync_collab_agent_states(item)
            if item_type == "agentMessage":
                self.clear_turn_items(parameters["turnId"])
            if self.on_activity is not None:
                self.on_activity(item_type == "agentMessage")
            if item_type not in (None, "userMessage", "agentMessage", "reasoning") and item.get(
                "id"
            ):
                self.in_flight_items[str(item["id"])] = parameters["turnId"]
            client_id = item.get("clientId")
            if item_type == "userMessage" and client_id in self.pending_inputs:
                self.bind_input(client_id, parameters["turnId"])
            return
        if method == "item/completed":
            item = parameters.get("item") or {}
            if item.get("type") == "collabAgentToolCall":
                self.sync_collab_agent_states(item)
            if item.get("id"):
                self.in_flight_items.pop(str(item["id"]), None)
            if self.on_activity is not None:
                self.on_activity(item.get("type") == "agentMessage")
            return
        is_agent_message = method.startswith("item/agentMessage")
        if is_agent_message:
            self.clear_turn_items(parameters["turnId"])
        if self.on_activity is not None:
            self.on_activity(is_agent_message)
        if method == "turn/completed":
            turn = parameters["turn"]
            turn_id = turn["id"]
            if turn_id in self.reconciled_turns:
                self.reconciled_turns.remove(turn_id)
                return
            self.bind_turn_inputs(turn)
            was_intentional_interrupt = (
                turn_id in self.completed_step_turns or turn_id in self.preempted_turns
            )
            self.completed_step_turns.discard(turn_id)
            self.preempted_turns.discard(turn_id)
            accepted_statuses = (
                {"completed", "interrupted", "cancelled"}
                if was_intentional_interrupt
                else {"completed"}
            )
            error = (
                None
                if turn["status"] in accepted_statuses
                else f"{turn['status']}: {turn.get('error')}"
            )
        elif method == "error" and not parameters["willRetry"]:
            turn_id = parameters["turnId"]
            self.completed_step_turns.discard(turn_id)
            self.preempted_turns.discard(turn_id)
            error = parameters["error"]["message"]
        else:
            return

        self.clear_turn_items(turn_id)
        completed = [client for client, target in self.pending_inputs.items() if target == turn_id]
        if (
            not completed
            and error is not None
            and turn_id not in self.reconciled_turns
            and not any(
                item.get("type") == "userMessage" and item.get("clientId")
                for item in parameters.get("turn", {}).get("items", ())
            )
            and all(target is None for target in self.pending_inputs.values())
        ):
            completed = [client for client, target in self.pending_inputs.items() if target is None]
        if completed:
            if error is None and self.on_prompt_accepted is not None:
                self.on_prompt_accepted()
            async with self.settled:
                for client in completed:
                    self.pending_inputs.pop(client, None)
                if error is not None:
                    self.turn_failure = CodexAppServerError(f"Codex turn {turn_id}: {error}")
                self.settled.notify_all()

    def clear_turn_items(self, turn_id: str) -> None:
        """Keep foreground commands from other turns protected against interruption."""
        self.in_flight_items = {
            item: owner for item, owner in self.in_flight_items.items() if owner != turn_id
        }

    def sync_collab_agent_states(self, item: dict[str, Any]) -> None:
        """Update `collab_running_threads` from a `collabAgentToolCall` item's `agentsStates` map."""
        if isinstance(new_tid := item.get("newThreadId"), str) and new_tid:
            self.note_subagent_thread(new_tid)
        if isinstance(receivers := item.get("receiverThreadIds"), list):
            for rec_tid in receivers:
                if isinstance(rec_tid, str) and rec_tid:
                    self.note_subagent_thread(rec_tid)
        states = item.get("agentsStates")
        if not isinstance(states, dict):
            return
        before = self.active_subagents_count()
        for child_tid, raw_state in states.items():
            if not isinstance(child_tid, str) or not child_tid or not isinstance(raw_state, dict):
                continue
            self.note_subagent_thread(child_tid)
            status = raw_state.get("status")
            if status in ("pendingInit", "running"):
                self.collab_running_threads.add(child_tid)
            elif status in ("completed", "errored", "shutdown", "notFound"):
                self.collab_running_threads.discard(child_tid)
                self.active_subagent_turns = {
                    pair for pair in self.active_subagent_turns if pair[0] != child_tid
                }
        if self.on_subagent_changed is not None and self.active_subagents_count() != before:
            self.on_subagent_changed()

    def unattended_reply(self, method: str, parameters: dict[str, Any]) -> dict[str, Any] | None:
        """Auto-resolve unattended workflow prompts while leaving manual pane approvals interactive.

        Server-initiated requests are broadcast to all subscribers (both ForeRSI and the attached
        TUI), and the first reply wins. Dismiss questionnaires and arbitrary external MCP forms
        across the thread. For ForeRSI's own loopback MCP tools (`serverName == "forersi"`,
        `codex_approval_kind == "mcp_tool_call"`), auto-accept during unattended workflow turns
        (`turnId` in `pending_inputs`) so background members never block on user confirmation, while
        returning `None` on manual TUI turns so the attached Codex pane handles confirmations.
        Command and file approvals likewise remain interactive on manual TUI turns.
        """
        if parameters.get("threadId") != self.thread_id:
            return None
        turn_id = parameters.get("turnId")
        is_workflow_turn = turn_id is not None and turn_id in self.pending_inputs.values()
        match method:
            case "item/tool/requestUserInput":
                return {"answers": {}}
            case "mcpServer/elicitation/request":
                metadata = parameters.get("_meta")
                if (
                    parameters.get("serverName") == "forersi"
                    and isinstance(metadata, dict)
                    and metadata.get("codex_approval_kind") == "mcp_tool_call"
                ):
                    return (
                        {"action": "accept", "content": {}, "_meta": None}
                        if is_workflow_turn
                        else None
                    )
                return {"action": "decline", "content": None, "_meta": None}
        if not is_workflow_turn:
            return None
        match method:
            case "item/commandExecution/requestApproval" | "item/fileChange/requestApproval":
                return {"decision": "decline"}
            case "item/permissions/requestApproval":
                return {"permissions": {}, "scope": "turn"}
            case _:
                return None

    async def resolve_active_model(
        self,
        native: dict[str, Any],
        *,
        thread_id: str | None,
        requested_model: str | None,
    ) -> str | None:
        """Return the model slug that will execute turns on this member's Codex thread."""
        if requested_model:
            return requested_model
        if thread_id is not None:
            existing = (await self.request("thread/read", {"threadId": thread_id}))["thread"]
            if isinstance(existing_model := existing.get("model"), str) and existing_model:
                return existing_model
        if isinstance(configured := native.get("model"), str) and configured:
            return configured
        models = (await self.request("model/list", {"limit": 50})).get("data") or []
        for entry in models:
            if (
                isinstance(entry, dict)
                and entry.get("isDefault")
                and isinstance(entry.get("id"), str)
            ):
                return entry["id"]
        first = models[0] if models and isinstance(models[0], dict) else None
        return first["id"] if first and isinstance(first.get("id"), str) else None

    @staticmethod
    async def read_diagnostics(stream: asyncio.StreamReader) -> None:
        """Forward `codex app-server` stderr lines to `logger.debug` until EOF."""
        while line := await read_stream_line(stream):
            logger.debug("Codex app-server: {}", line.decode(errors="replace").rstrip())


def resolve_codex_auto_compact_tokens(
    native: dict[str, Any],
    codex_home: Path,
    active_model: str | None,
    *,
    context_window_tokens: int,
    auto_compact_percent: int,
) -> int:
    """Compute Codex's effective auto-compaction token budget from `native` config and catalogs."""
    explicit_limit = native.get("model_auto_compact_token_limit")
    if (
        isinstance(explicit_limit, int)
        and not isinstance(explicit_limit, bool)
        and explicit_limit > 0
    ):
        return explicit_limit
    explicit_window = native.get("model_context_window")
    if (
        isinstance(explicit_window, int)
        and not isinstance(explicit_window, bool)
        and explicit_window > 0
    ):
        window = explicit_window
    else:
        window = (
            resolve_codex_context_window(
                native, codex_home, active_model, target=context_window_tokens
            )
            or context_window_tokens
        )
    raw_pct = native.get("model_post_turn_compact_threshold_percent")
    pct = (
        raw_pct
        if isinstance(raw_pct, int) and not isinstance(raw_pct, bool) and 1 <= raw_pct <= 100
        else auto_compact_percent
    )
    return max(1, window * pct // 100)


def resolve_codex_context_window(
    native: dict[str, Any],
    codex_home: Path,
    active_model: str | None,
    *,
    target: int,
) -> int | None:
    """Resolve `min(target, max_capacity)` for `active_model` across Codex catalogs and defaults."""
    if catalog_setting := native.get("model_catalog_json"):
        catalog_path = Path(str(catalog_setting)).expanduser()
        if not catalog_path.is_absolute():
            catalog_path = codex_home / catalog_path
        return catalog_context_window(catalog_path, active_model, target=target)

    providers = native.get("model_providers")
    provider_name = native.get("model_provider")
    provider_config = (
        providers.get(provider_name) if isinstance(providers, dict) and provider_name else None
    ) or {}
    uses_openai_catalog = (
        provider_name in (None, "openai", "openai-http")
        and isinstance(provider_config, dict)
        and not provider_config.get("base_url")
        and not provider_config.get("model_catalog_url")
    )
    if uses_openai_catalog:
        cached = catalog_context_window(
            codex_home / "models_cache.json", active_model, target=target
        )
        if cached is not None:
            return cached
    return resolve_model_context_window(active_model, target=target)


def catalog_context_window(
    catalog_path: Path,
    model_slug: str | None,
    *,
    target: int,
) -> int | None:
    """Read `max_context_window` (or `context_window`) for `model_slug` from a Codex catalog JSON."""
    if not model_slug or not catalog_path.is_file():
        return None
    try:
        models = json.loads(catalog_path.read_bytes()).get("models")
    except (OSError, json.JSONDecodeError, AttributeError):
        return None
    if not isinstance(models, list):
        return None
    normalized = model_slug.strip().lower()
    for entry in models:
        if not isinstance(entry, dict):
            continue
        slug = entry.get("slug")
        if isinstance(slug, str) and slug.strip().lower() == normalized:
            capacity = entry.get("max_context_window") or entry.get("context_window")
            if isinstance(capacity, int) and capacity > 0:
                return min(target, capacity)
            return None
    return None
