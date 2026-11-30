# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Workflow-owned loopback MCP host and dependency-binding helpers for agent role tools."""

from __future__ import annotations

import asyncio
import socket
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import AbstractContextManager, asynccontextmanager, nullcontext
from dataclasses import dataclass, field
from functools import partial, update_wrapper
from inspect import signature
from pathlib import Path
from secrets import token_urlsafe

import anyio
import uvicorn
from anyio.abc import TaskGroup, TaskStatus
from mcp.server import MCPServer
from starlette.routing import Mount, Router

from fore_rsi.utils.paths import write_private_text

type AgentTool = Callable[..., Awaitable[dict[str, object]]]

__all__ = [
    "AgentTool",
    "ToolMcpHost",
    "create_tool_mcp",
    "register_agent_tool",
]


class ToolMcpHost:
    """Serve per-agent MCP tool sets over one shared `127.0.0.1` HTTP listener per workflow.

    Owned by `BaseWorkflow` and entered once for the lifetime of `WorkflowRunner.run()`. Each
    `AgentRuntime` publishes its own `MCPServer` under an unguessable capability path
    (`/<24-byte-token>/mcp`) on `start()` and unpublishes that route on `close()` without
    interrupting sibling agents sharing the listener.

    Host & per-agent endpoint lifecycle:
        WorkflowRunner.run() --> async with tool_mcp_host.serve(): (opens TaskGroup)
            AgentRuntime.start() --> publish(server, address_file)
                +-- first publish --> LocalMcpServer.listen (bind 127.0.0.1:0) --> server_origin
                +-> serve_tools   --> run session_manager --> mount /<token>/mcp --> write .mcp-url
            AgentRuntime.close() --> unpublish(server)
                --> stop_event.set() --> unmount route & delete matching .mcp-url --> closed_event
            serve() exit --> cancel TaskGroup --> graceful Uvicorn shutdown
    """

    def __init__(self) -> None:
        """Initialize an idle router; the loopback socket binds lazily on the first `publish()`."""
        self.mcp_router = Router()
        self.task_group: TaskGroup | None = None
        self.server_origin: str | None = None
        self.tool_endpoints: dict[MCPServer, ToolServerEndpoint] = {}
        self.host_lock = asyncio.Lock()

    @asynccontextmanager
    async def serve(self) -> AsyncIterator[None]:
        """Run the background `anyio.TaskGroup` owning the loopback Uvicorn server and routes.

        Entered by `WorkflowRunner.run()` around `workflow.run()`. Cancels all active routes and
        shuts down the loopback socket when the workflow exits.
        """
        async with anyio.create_task_group() as task_group:
            self.task_group = task_group
            try:
                yield
            finally:
                self.task_group = None
                self.server_origin = None
                task_group.cancel_scope.cancel()

    async def publish(self, server: MCPServer, *, address_file: Path | None = None) -> str:
        """Mount `server` on a capability URL, optionally write `address_file`, and return the URL.

        Called by `AgentRuntime.start()` before launching the member's CLI pane. Serialized by
        `self.host_lock`; idempotent if `server` is already published.
        """
        async with self.host_lock:
            if self.task_group is None:
                raise RuntimeError("The workflow's MCP host is not running.")
            if server in self.tool_endpoints:
                return self.tool_endpoints[server].url
            if self.server_origin is None:
                config = uvicorn.Config(
                    self.mcp_router,
                    host="127.0.0.1",
                    port=0,
                    lifespan="off",
                    ws="none",
                    access_log=False,
                    log_config=None,
                )
                self.server_origin = await self.task_group.start(LocalMcpServer(config).listen)
            return await self.task_group.start(
                self.serve_tools, server, self.server_origin, address_file
            )

    async def unpublish(self, server: MCPServer) -> None:
        """Unmount `server`'s route and wait for its MCP session manager to close cleanly.

        Called by `AgentRuntime.close()` and `rollback_failed_start()`. Shielded from outer task
        cancellation so route removal and `.mcp-url` cleanup complete deterministically.
        """
        with anyio.CancelScope(shield=True):
            async with self.host_lock:
                endpoint = self.tool_endpoints.get(server)
                if endpoint is not None:
                    endpoint.stop_event.set()
                    await endpoint.closed_event.wait()

    async def serve_tools(
        self,
        server: MCPServer,
        server_origin: str,
        address_file: Path | None,
        *,
        task_status: TaskStatus[str],
    ) -> None:
        """Run one agent's `MCPServer` session manager and capability route until `stop_event` fires.

        Spawned inside `self.task_group` by `publish()`. Writes `address_file` atomically before
        signaling `task_status.started(url)`, and unlinks `address_file` on teardown only if it
        still points to this endpoint's URL.
        """
        path = f"/{token_urlsafe(24)}"
        route = Mount(
            path,
            app=server.streamable_http_app(stateless_http=True, json_response=True),
        )
        endpoint = ToolServerEndpoint(f"{server_origin}{path}/mcp")
        try:
            async with server.session_manager.run():
                self.mcp_router.routes.append(route)
                self.tool_endpoints[server] = endpoint
                try:
                    if address_file is not None:
                        write_private_text(address_file, endpoint.url)
                    task_status.started(endpoint.url)
                    await endpoint.stop_event.wait()
                finally:
                    self.mcp_router.routes.remove(route)
                    del self.tool_endpoints[server]
                    if address_file is not None:
                        try:
                            if address_file.read_text(encoding="utf-8") == endpoint.url:
                                address_file.unlink()
                        except FileNotFoundError:
                            pass
        finally:
            endpoint.closed_event.set()


def register_agent_tool(
    tool: AgentTool,
    **dependencies: object,
) -> AgentTool:
    """Bind workflow-internal `dependencies` onto `tool` and strip them from its MCP schema.

    Part of the public ForeRSI workflow SDK, called by `BaseAgent` subclasses when wiring role
    tools (e.g., binding `task`, `exploration_pool`, or `agent`). Because `MCPServer` derives the
    JSON input schema from `inspect.signature(tool)`, bound dependency parameters are removed so
    models only see arguments they are permitted to supply.
    """
    registered_tool = partial(tool, **dependencies)
    update_wrapper(registered_tool, tool)
    public = signature(tool)
    registered_tool.__signature__ = public.replace(
        parameters=[
            parameter
            for parameter in public.parameters.values()
            if parameter.name not in dependencies
        ]
    )
    return registered_tool


def create_tool_mcp(tools: Sequence[AgentTool]) -> MCPServer:
    """Create a ForeRSI `MCPServer` instance with `tools` registered for structured JSON output.

    Called by `AgentRuntime.__init__` to package one workflow member's peer-messaging and role
    tools before `ToolMcpHost.publish()` mounts the server.
    """
    server = MCPServer("fore-rsi")
    for tool in tools:
        server.add_tool(tool, structured_output=True)
    return server


@dataclass
class ToolServerEndpoint:
    """Capability URL and shutdown handshake events for one mounted `MCPServer` route."""

    url: str
    stop_event: anyio.Event = field(default_factory=anyio.Event)
    closed_event: anyio.Event = field(default_factory=anyio.Event)


class LocalMcpServer(uvicorn.Server):
    """Embedded loopback `uvicorn.Server` that leaves process signal handling to ForeRSI."""

    def __init__(self, config: uvicorn.Config) -> None:
        """Bind `config` and prepare the `anyio` task-status handshake state."""
        super().__init__(config)
        self.ready_status: TaskStatus[str] | None = None
        self.server_origin: str | None = None

    async def listen(self, *, task_status: TaskStatus[str]) -> None:
        """Bind an ephemeral `127.0.0.1` TCP socket and serve HTTP until the host task cancels."""
        self.ready_status = task_status
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind((self.config.host, self.config.port))
            host, port = listener.getsockname()
            self.server_origin = f"http://{host}:{port}"
            try:
                await self.serve(sockets=[listener])
            except asyncio.CancelledError:
                if self.started:
                    with anyio.CancelScope(shield=True):
                        await self.shutdown(sockets=[listener])
                raise

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        """Notify `ToolMcpHost.publish()` only after Uvicorn is actively accepting connections."""
        await super().startup(sockets=sockets)
        if self.ready_status is None or self.server_origin is None:
            raise RuntimeError("The MCP loopback server was not initialized before startup.")
        self.ready_status.started(self.server_origin)

    def capture_signals(self) -> AbstractContextManager[None]:
        """Disable Uvicorn's signal handlers so `SIGINT`/`SIGTERM` stay with the workflow host."""
        return nullcontext()
