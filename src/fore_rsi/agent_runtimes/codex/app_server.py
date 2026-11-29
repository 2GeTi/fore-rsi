# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Control the Codex app-server shared by one member's TUI and workflow."""

import asyncio
import json
import os
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager, suppress
from hashlib import sha256
from pathlib import Path
from secrets import token_urlsafe
from typing import Any, Literal
from uuid import uuid4

from loguru import logger
from websockets.asyncio.client import ClientConnection, connect

from fore_rsi.config import AgentConfig


class CodexAppServerError(RuntimeError):
    """Report an app-server transport or protocol failure."""


class CodexAppServer:
    """Own one authenticated loopback server and subscribe to its visible member thread."""

    TOKEN_ENV = "FORE_RSI_CODEX_REMOTE_TOKEN"

    def __init__(self, profile: Path) -> None:
        self.profile = profile
        self.token = token_urlsafe(32)
        self.url: str | None = None
        self.process: asyncio.subprocess.Process | None = None
        self.connection: ClientConnection | None = None
        self.reader: asyncio.Task[None] | None = None
        self.diagnostics: asyncio.Task[None] | None = None
        self.requests: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self.request_number = 0
        self.thread_id: str | None = None
        self.pending_inputs: dict[str, str | None] = {}  # Client message ID → consuming turn ID.
        self.settled = asyncio.Condition()
        self.turn_failure: CodexAppServerError | None = None

    async def start(self, executable: Path, settings: Sequence[str]) -> None:
        """Start the member's foreground app-server and establish its control connection."""
        self.process = await asyncio.create_subprocess_exec(
            str(executable), "app-server", *settings, "--listen", "ws://127.0.0.1:0",
            "--ws-auth", "capability-token", "--ws-token-sha256", sha256(self.token.encode()).hexdigest(),
            env={**os.environ, "CODEX_HOME": str(self.profile)},
            stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
        )
        # Port zero lets the kernel bind a free port atomically. Only the startup
        # address is read here; message acceptance and completion are protocol events.
        stderr = self.process.stderr
        assert stderr is not None
        try:
            await stderr.readuntil(b"  listening on: ws://127.0.0.1:")
        except asyncio.IncompleteReadError as error:
            detail = error.partial.decode(errors="replace").strip()
            raise CodexAppServerError(f"Codex app-server exited before binding: {detail}") from error
        port = int(await stderr.readline())
        self.url = f"ws://127.0.0.1:{port}"
        self.diagnostics = asyncio.create_task(self.read_diagnostics(stderr))
        self.connection = await connect(
            self.url, additional_headers={"Authorization": f"Bearer {self.token}"}, proxy=None, max_size=None,
        )
        self.reader = asyncio.create_task(self.read_messages(self.connection))
        await self.request("initialize", {
            "clientInfo": {"name": "fore-rsi", "title": "ForeRSI", "version": "0.0.1"},
            "capabilities": {"experimentalApi": True},
        })
        await self.connection.send(json.dumps({"method": "initialized", "params": {}}))

    async def open_member(
        self, member_name: str, *, seed_id: str | None, model: str | None, effort: str | None,
    ) -> str:
        """Open and subscribe to the member's thread with its effective settings, before the TUI joins it."""
        cwd = str(Path.cwd())
        native = (await self.request("config/read", {"cwd": cwd}))["config"]
        overrides: dict[str, Any] = {}
        # Ask Codex to use the long window up to its model's catalog maximum. A custom
        # provider/catalog can omit that maximum, so leave its declared window alone.
        if (native["model_context_window"] is None and native["model_provider"] in (None, "openai")
                and not native.get("model_catalog_json")):
            overrides["model_context_window"] = AgentConfig.CONTEXT_WINDOW_TOKENS
        if (native["model_auto_compact_token_limit"] is None
                and native.get("model_post_turn_compact_threshold_percent") is None):
            overrides["model_post_turn_compact_threshold_percent"] = AgentConfig.AUTO_COMPACT_PERCENT
        parameters: dict[str, Any] = {"config": overrides}
        if self.thread_id is not None:
            method = "thread/resume"
            parameters.update(threadId=self.thread_id, excludeTurns=True)
        else:
            parameters.update(cwd=cwd, model=model)
            if effort is not None:
                overrides["model_reasoning_effort"] = effort
            if seed_id is None:
                method = "thread/start"
                parameters["historyMode"] = "paginated"
            else:
                method = "thread/fork"
                seed = (await self.request("thread/read", {"threadId": seed_id}))["thread"]
                if seed.get("historyMode") == "paginated" and seed["path"] is not None:
                    # Forking a compressed paginated rollout would rewrite the seed in place.
                    plain = Path(seed["path"].removesuffix(".zst"))
                    if not plain.is_file() and plain.with_suffix(".jsonl.zst").is_file():
                        raise CodexAppServerError(f"Cannot fork compressed Codex seed {seed_id} without modifying it.")
                parameters.update(threadId=seed_id, excludeTurns=True)
        result = await self.request(method, parameters)
        thread_id = result["thread"]["id"]
        # Naming materializes even an empty rollout, so the TUI can join before the first input.
        await self.request("thread/name/set", {"threadId": thread_id, "name": member_name})
        self.thread_id = thread_id
        return thread_id

    @asynccontextmanager
    async def register_input(self) -> AsyncIterator[str]:
        """Count a dispatch before the runtime waits its turn; release rejected inputs immediately."""
        client_id = str(uuid4())
        self.pending_inputs[client_id] = None
        try:
            yield client_id
        except BaseException:
            async with self.settled:
                self.pending_inputs.pop(client_id, None)
                self.settled.notify_all()
            raise

    async def submit_message(self, client_id: str, message: str, mode: Literal["queue", "steer"]) -> None:
        """Submit a registered input once: turn/start steers the active turn or starts one when idle."""
        parameters = {
            "threadId": self.thread_id,
            "clientUserMessageId": client_id,
            "input": [{"type": "text", "text": message}],
        }
        if mode == "queue":
            await self.request("thread/queue/add", parameters)
        else:
            response = await self.request("turn/start", parameters)
            # The reader may have consumed item/started and turn/completed before this reply.
            if client_id in self.pending_inputs:
                self.pending_inputs[client_id] = response["turn"]["id"]

    async def wait_for_settle(self) -> None:
        """Wait for native completion of the turns that consumed this member's inputs."""
        async with self.settled:
            await self.settled.wait_for(lambda: not self.pending_inputs or self.turn_failure is not None)
            if self.turn_failure is not None:
                failure, self.turn_failure = self.turn_failure, None
                raise failure

    async def record_event(self, method: str, parameters: dict[str, Any]) -> None:
        """Bind our inputs to their actual turns and release all inputs sharing one completed turn."""
        if parameters.get("threadId") != self.thread_id:
            return
        if method == "item/started":
            item = parameters["item"]
            client_id = item.get("clientId")
            if item["type"] == "userMessage" and client_id in self.pending_inputs:
                self.pending_inputs[client_id] = parameters["turnId"]
            return
        if method == "turn/completed":
            turn = parameters["turn"]
            turn_id = turn["id"]
            error = None if turn["status"] == "completed" else f"{turn['status']}: {turn.get('error')}"
        elif method == "error" and not parameters["willRetry"]:
            turn_id = parameters["turnId"]
            error = parameters["error"]["message"]
        else:
            return
        completed = [client for client, target in self.pending_inputs.items() if target == turn_id]
        if completed:
            async with self.settled:
                for client in completed:
                    del self.pending_inputs[client]
                if error is not None:
                    self.turn_failure = CodexAppServerError(f"Codex turn {turn_id}: {error}")
                self.settled.notify_all()

    def unattended_reply(self, method: str, parameters: dict[str, Any]) -> dict[str, Any] | None:
        """Resolve interactive requests for workflow turns without speaking for a person or granting access."""
        # Requests are broadcast to thread subscribers; the first reply wins. Leave a human
        # turn's requests (and TUI-owned operations such as sign-in) to the native client.
        turn_id = parameters.get("turnId")
        if parameters.get("threadId") != self.thread_id or turn_id is None or turn_id not in self.pending_inputs.values():
            return None
        match method:
            case "item/tool/requestUserInput":
                return {"answers": {}}
            case "item/commandExecution/requestApproval" | "item/fileChange/requestApproval":
                return {"decision": "decline"}
            case "item/permissions/requestApproval":
                return {"permissions": {}, "scope": "turn"}
            case "mcpServer/elicitation/request":
                return {"action": "decline", "content": None, "_meta": None}
            case _:
                return None

    async def request(self, method: str, parameters: dict[str, Any]) -> dict[str, Any]:
        """Send one JSON-RPC request; only its matching response completes it."""
        if self.connection is None:
            raise CodexAppServerError("Codex app-server is not connected.")
        self.request_number += 1
        request_id = self.request_number
        response: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self.requests[request_id] = response
        try:
            await self.connection.send(json.dumps({"id": request_id, "method": method, "params": parameters}))
            return await response
        finally:
            self.requests.pop(request_id, None)

    async def read_messages(self, connection: ClientConnection) -> None:
        """Dispatch RPC responses and turn notifications until the native connection closes."""
        failure = CodexAppServerError("Codex app-server disconnected.")
        try:
            async for raw in connection:
                message = json.loads(raw)
                if "method" in message:
                    if "id" not in message:
                        await self.record_event(message["method"], message.get("params", {}))
                    elif (reply := self.unattended_reply(message["method"], message["params"])) is not None:
                        await connection.send(json.dumps({"id": message["id"], "result": reply}))
                elif "id" in message:
                    response = self.requests.pop(message["id"], None)
                    if response is not None and not response.done():
                        if "error" in message:
                            response.set_exception(CodexAppServerError(message["error"]["message"]))
                        else:
                            response.set_result(message["result"])
        except Exception as error:  # noqa: BLE001 -- propagate the reader failure to every RPC and turn waiter.
            failure = CodexAppServerError(str(error))
            failure.__cause__ = error
        finally:
            self.connection = None
            for response in self.requests.values():
                if not response.done():
                    response.set_exception(failure)
            self.requests.clear()
            async with self.settled:
                if self.pending_inputs:
                    self.pending_inputs.clear()
                    self.turn_failure = failure
                self.settled.notify_all()

    @staticmethod
    async def read_diagnostics(stream: asyncio.StreamReader) -> None:
        """Drain native diagnostics without mixing them into the JSON-RPC channel."""
        async for line in stream:
            logger.debug("Codex app-server: {}", line.decode(errors="replace").rstrip())

    async def close(self) -> None:
        """Close the workflow connection and stop only the server started for this member."""
        if self.connection is not None:
            await self.connection.close()
        if self.reader is not None:
            await self.reader
        if self.process is not None:
            if self.process.returncode is None:
                with suppress(ProcessLookupError):
                    self.process.terminate()
            await self.process.wait()
        if self.diagnostics is not None:
            await self.diagnostics
