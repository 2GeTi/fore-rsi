# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Session-scoped shared `@playwright/mcp` Streamable HTTP server for non-native web-fetch harnesses."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import socket
import time
from collections.abc import Callable
from contextlib import suppress
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary

from loguru import logger

from forersi.agent_runtimes.account_profiles.session_keys import is_offline_verification_sandbox
from forersi.agent_runtimes.ephemeral import spawn_headless_tree, terminate_ephemeral_tree

if TYPE_CHECKING:
    from forersi.agent_runtimes.lifecycle.windows_job import WindowsProcessJob
    from forersi.agent_runtimes.tools.tool_mcp import ToolMcpHost

__all__ = [
    "PLAYWRIGHT_MCP_IDLE_TIMEOUT_MS",
    "PLAYWRIGHT_MCP_START_TIMEOUT_SECONDS",
    "SharedPlaywrightMcpServer",
    "bind_playwright_mcp_server",
    "resolve_playwright_mcp_server",
]

PLAYWRIGHT_MCP_IDLE_TIMEOUT_MS = 1_800_000
PLAYWRIGHT_MCP_START_TIMEOUT_SECONDS = 12.0
_READINESS_POLL_INTERVAL_SECONDS = 0.15
_PROBE_HTTP_TIMEOUT_SECONDS = 1.5
_PROCESS_WAIT_TIMEOUT_SECONDS = 2.0
_LOOPBACK_HOST = "127.0.0.1"
_LOOPBACK_NO_PROXY_HOSTS: tuple[str, ...] = ("127.0.0.1", "localhost", "::1")
_PROXY_ENV_KEYS: tuple[str, ...] = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)
_MCP_INITIALIZE_PAYLOAD = json.dumps(
    {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "forersi-probe", "version": "1.0"},
        },
    }
).encode("utf-8")

_HOST_SERVERS: WeakKeyDictionary[ToolMcpHost, SharedPlaywrightMcpServer] = WeakKeyDictionary()


def bind_playwright_mcp_server(host: ToolMcpHost, server: SharedPlaywrightMcpServer) -> None:
    """Associate `host` with its session-scoped `SharedPlaywrightMcpServer` without mutating `host`."""
    _HOST_SERVERS[host] = server


def resolve_playwright_mcp_server(host: ToolMcpHost) -> SharedPlaywrightMcpServer | None:
    """Return the `SharedPlaywrightMcpServer` registered for `host`, if any."""
    return _HOST_SERVERS.get(host)


class SharedPlaywrightMcpServer:
    """Manage one lazy, session-scoped `@playwright/mcp` Streamable HTTP daemon per workflow.

    Launches a single headless Node MCP server on `127.0.0.1:<free_port>/mcp` with `--isolated`
    (giving every connected agent its own in-memory browser context without cross-seat cookies or
    disk profiles), `--idle-timeout 1800000` (auto-reaping Chromium after 30 minutes idle while
    keeping the lightweight Node MCP endpoint alive for transparent relaunch), and `--ignore-roots`.
    Uses `spawn_headless_tree` and `terminate_ephemeral_tree` so POSIX process groups and Windows
    Job Objects reap both Node and any spawned Chromium/renderer descendants deterministically.
    """

    def __init__(
        self,
        *,
        working_directory: Path | Callable[[], Path] | None = None,
        start_timeout_seconds: float = PLAYWRIGHT_MCP_START_TIMEOUT_SECONDS,
        idle_timeout_ms: int = PLAYWRIGHT_MCP_IDLE_TIMEOUT_MS,
    ) -> None:
        """Configure lazy server launch parameters without spawning any subprocesses."""
        self._working_directory = working_directory
        self._start_timeout_seconds = max(0.5, float(start_timeout_seconds))
        self._idle_timeout_ms = max(0, int(idle_timeout_ms))
        self._lock = asyncio.Lock()
        self._process: asyncio.subprocess.Process | None = None
        self._job: WindowsProcessJob | None = None
        self._url: str | None = None
        self._unavailable = False
        self._closed = False

    @property
    def url(self) -> str | None:
        """Return the active `http://127.0.0.1:<port>/mcp` endpoint while the server is alive."""
        if self._process is None or self._process.returncode is not None:
            return None
        return self._url

    @property
    def is_running(self) -> bool:
        """Return whether the shared `@playwright/mcp` subprocess is currently live."""
        return self.url is not None

    async def start(self) -> str | None:
        """Start the shared server lazily under a single-flight lock, degrading cleanly to `None`."""
        if self._closed or self._unavailable or is_offline_verification_sandbox():
            return None
        async with self._lock:
            if self._closed or self._unavailable or is_offline_verification_sandbox():
                return None
            if self._process is not None and self._process.returncode is None and self._url:
                return self._url
            if self._process is not None:
                await self._terminate_locked()

            launcher = _resolve_launcher_command()
            if launcher is None:
                self._unavailable = True
                logger.debug(
                    "Skipping shared Playwright MCP server: neither `playwright-mcp` nor `npx` is on PATH."
                )
                return None

            try:
                port = _reserve_loopback_port()
            except OSError as error:
                self._unavailable = True
                logger.debug("Skipping shared Playwright MCP server: {}", error)
                return None

            command = _build_server_command(
                launcher,
                port=port,
                idle_timeout_ms=self._idle_timeout_ms,
            )
            cwd = self._resolve_cwd()
            env = _build_server_environment()
            process: asyncio.subprocess.Process | None = None
            job: WindowsProcessJob | None = None
            try:
                process, job = await spawn_headless_tree(
                    command,
                    cwd=cwd,
                    env=env,
                    stdin_mode=asyncio.subprocess.DEVNULL,
                    stdout_mode=asyncio.subprocess.DEVNULL,
                    stderr_mode=asyncio.subprocess.DEVNULL,
                )
                ready = await self._wait_for_ready(process, port=port)
            except asyncio.CancelledError:
                if process is not None:
                    await _reap_tree(process, job)
                elif job is not None:
                    with suppress(OSError):
                        job.close()
                raise
            except (OSError, RuntimeError) as error:
                if process is not None:
                    await _reap_tree(process, job)
                elif job is not None:
                    with suppress(OSError):
                        job.close()
                self._unavailable = True
                logger.debug("Shared Playwright MCP server could not start: {}", error)
                return None

            if not ready or self._closed:
                await _reap_tree(process, job)
                if not self._closed:
                    self._unavailable = True
                    logger.debug(
                        "Shared Playwright MCP server did not become ready within {:.1f}s (exit={}).",
                        self._start_timeout_seconds,
                        process.returncode,
                    )
                return None

            self._process = process
            self._job = job
            self._url = f"http://{_LOOPBACK_HOST}:{port}/mcp"
            logger.debug("Started shared Playwright MCP server at {}", self._url)
            return self._url

    async def close(self) -> None:
        """Deterministically reap the Node MCP server and any Chromium descendant processes."""
        self._closed = True
        async with self._lock:
            await self._terminate_locked()

    def _resolve_cwd(self) -> Path:
        target = self._working_directory
        raw = target() if callable(target) else target
        if isinstance(raw, Path):
            resolved = raw.expanduser().resolve()
            if resolved.is_dir():
                return resolved
        return Path.cwd().resolve()

    async def _wait_for_ready(
        self,
        process: asyncio.subprocess.Process,
        *,
        port: int,
    ) -> bool:
        deadline = time.monotonic() + self._start_timeout_seconds
        while not self._closed:
            if process.returncode is not None:
                return False
            if await asyncio.to_thread(_probe_mcp_endpoint, port):
                return process.returncode is None and not self._closed
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            await asyncio.sleep(min(_READINESS_POLL_INTERVAL_SECONDS, remaining))
        return False

    async def _terminate_locked(self) -> None:
        process, self._process = self._process, None
        job, self._job = self._job, None
        self._url = None
        if process is not None:
            await _reap_tree(process, job)
        elif job is not None:
            with suppress(OSError):
                job.close()


def _resolve_launcher_command() -> list[str] | None:
    """Prefer a directly installed `playwright-mcp` binary, falling back to `npx -y @playwright/mcp@latest`."""
    if direct := shutil.which("playwright-mcp"):
        return [direct]
    if npx := shutil.which("npx"):
        return [npx, "-y", "@playwright/mcp@latest"]
    return None


def _build_server_command(
    launcher: list[str],
    *,
    port: int,
    idle_timeout_ms: int,
) -> list[str]:
    """Assemble official `@playwright/mcp` Streamable HTTP flags for multi-agent headless isolation."""
    return [
        *launcher,
        "--host",
        _LOOPBACK_HOST,
        "--port",
        str(port),
        "--headless",
        "--isolated",
        "--idle-timeout",
        str(idle_timeout_ms),
        "--ignore-roots",
    ]


def _reserve_loopback_port() -> int:
    """Allocate a free ephemeral TCP port on `127.0.0.1`."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind((_LOOPBACK_HOST, 0))
        return int(listener.getsockname()[1])


def _build_server_environment() -> dict[str, str]:
    """Copy `os.environ` while ensuring `127.0.0.1` bypasses configured HTTP/HTTPS proxies."""
    env = dict(os.environ)
    if any((env.get(var) or "").strip() for var in _PROXY_ENV_KEYS):
        merged: list[str] = []
        seen_lower: set[str] = set()
        for key in ("NO_PROXY", "no_proxy"):
            for token in (env.get(key) or "").split(","):
                cleaned = token.strip()
                if cleaned and cleaned.lower() not in seen_lower:
                    seen_lower.add(cleaned.lower())
                    merged.append(cleaned)
        for host in _LOOPBACK_NO_PROXY_HOSTS:
            if host.lower() not in seen_lower:
                seen_lower.add(host.lower())
                merged.append(host)
        joined = ",".join(merged)
        env["NO_PROXY"] = joined
        env["no_proxy"] = joined
    return env


def _probe_mcp_endpoint(port: int) -> bool:
    """Send one direct loopback MCP `initialize` probe and immediately close its probe session."""
    conn: HTTPConnection | None = None
    try:
        conn = HTTPConnection(_LOOPBACK_HOST, port, timeout=_PROBE_HTTP_TIMEOUT_SECONDS)
        conn.request(
            "POST",
            "/mcp",
            body=_MCP_INITIALIZE_PAYLOAD,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
            },
        )
        response = conn.getresponse()
        _ = response.read()
        ok = 200 <= response.status < 300
        session_id = response.getheader("Mcp-Session-Id")
        if ok and session_id:
            with suppress(OSError, HTTPException):
                conn.request(
                    "DELETE",
                    "/mcp",
                    headers={"Mcp-Session-Id": session_id},
                )
                cleanup_resp = conn.getresponse()
                _ = cleanup_resp.read()
        return ok
    except (OSError, HTTPException):
        return False
    finally:
        if conn is not None:
            with suppress(OSError):
                conn.close()


async def _reap_tree(
    process: asyncio.subprocess.Process,
    job: WindowsProcessJob | None,
) -> None:
    """Terminate the entire process group / Windows Job Object and reap the leader PID."""
    try:
        await terminate_ephemeral_tree(process, job)
        with suppress(TimeoutError, OSError, RuntimeError):
            await asyncio.wait_for(process.wait(), timeout=_PROCESS_WAIT_TIMEOUT_SECONDS)
    finally:
        if job is not None:
            with suppress(OSError):
                job.close()
