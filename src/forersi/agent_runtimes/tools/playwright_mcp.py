# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Session-scoped shared `@playwright/mcp` Streamable HTTP server for non-native web-fetch harnesses."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import socket
import sys
import time
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO
from weakref import WeakKeyDictionary

from loguru import logger

from forersi.agent_runtimes.account_profiles.session_keys import is_offline_verification_sandbox
from forersi.agent_runtimes.ephemeral import (
    run_headless_cli,
    spawn_headless_tree,
    terminate_ephemeral_tree,
)
from forersi.agent_runtimes.installation import resolve_cli_executable
from forersi.config import user_state_dir
from forersi.utils.paths import (
    open_lock_file_handle,
    safe_expanduser,
    try_lock_file_nonblocking,
    unlock_file,
)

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
_NPX_START_TIMEOUT_SECONDS = 45.0
_NPM_INSTALL_TIMEOUT_SECONDS = 120.0
_BROWSER_INSTALL_TIMEOUT_SECONDS = 180.0
_INSTALL_LOCK_TIMEOUT_SECONDS = 195.0
_READINESS_POLL_INTERVAL_SECONDS = 0.15
_PROBE_HTTP_TIMEOUT_SECONDS = 1.5
_PROCESS_WAIT_TIMEOUT_SECONDS = 2.0
_STDERR_SNIPPET_LIMIT = 240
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
_PLAYWRIGHT_MCP_PACKAGE = "@playwright/mcp@latest"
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

_MACOS_BROWSER_APP_RELPATHS: tuple[tuple[str, ...], ...] = (
    ("Google Chrome.app", "Contents", "MacOS", "Google Chrome"),
    ("Chromium.app", "Contents", "MacOS", "Chromium"),
    ("Microsoft Edge.app", "Contents", "MacOS", "Microsoft Edge"),
    ("Brave Browser.app", "Contents", "MacOS", "Brave Browser"),
)
_LINUX_BROWSER_BINARIES: tuple[str, ...] = (
    "google-chrome",
    "google-chrome-stable",
    "chromium",
    "chromium-browser",
    "microsoft-edge",
    "microsoft-edge-stable",
    "brave-browser",
)
_WINDOWS_BROWSER_RELPATHS: tuple[tuple[str, ...], ...] = (
    ("Google", "Chrome", "Application", "chrome.exe"),
    ("Microsoft", "Edge", "Application", "msedge.exe"),
    ("Chromium", "Application", "chrome.exe"),
    ("BraveSoftware", "Brave-Browser", "Application", "brave.exe"),
)

_HOST_SERVERS: WeakKeyDictionary[ToolMcpHost, SharedPlaywrightMcpServer] = WeakKeyDictionary()


@dataclass(frozen=True, slots=True)
class _LauncherSpec:
    """Resolved `@playwright/mcp` launch command and provenance metadata."""

    command: tuple[str, ...]
    binary: Path | None
    managed_dir: Path | None
    via_npx: bool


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
    Auto-bootstraps `@playwright/mcp` once into `user_state_dir()/tools/playwright-mcp` under a
    cross-process OS lock when no global `playwright-mcp` exists, and resolves a working Chromium
    executable from Playwright's browser cache, system Chrome/Chromium/Edge/Brave, or a one-time
    `playwright install chromium` fallback. Uses `spawn_headless_tree` and `terminate_ephemeral_tree`
    so POSIX process groups and Windows Job Objects reap both Node and any spawned Chromium/renderer
    descendants deterministically.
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
        self._has_custom_start_timeout = (
            float(start_timeout_seconds) != PLAYWRIGHT_MCP_START_TIMEOUT_SECONDS
        )
        self._idle_timeout_ms = max(0, int(idle_timeout_ms))
        self._lock = asyncio.Lock()
        self._closed_event = asyncio.Event()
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
        """Start the shared server lazily under a single-flight lock, degrading cleanly to `None`.

        Called by `AgentRuntime.ensure_playwright_mcp_url` on harnesses without native web fetch.

        Startup flow:
            guard closed/unavailable/sandbox --> acquire self._lock
                --> resolve launcher: global `playwright-mcp`
                                  +-> managed cache `<state>/tools/playwright-mcp`
                                  +-> locked one-time `npm install --prefix`
                                  +-> `npx -y @playwright/mcp@latest` fallback
                --> resolve browser: cached `ms-playwright` Chromium
                                 +-> system Chrome / Chromium / Edge / Brave
                                 +-> locked one-time `playwright install chromium`
                --> reserve loopback port --> spawn_headless_tree --> wait_for_ready
                +-- failure or timeout --> reap tree & latch `self._unavailable = True`
                +-- close() / cancel   --> reap active bootstrap or server tree cleanly
        """
        if self._closed or self._unavailable or is_offline_verification_sandbox():
            return None
        async with self._lock:
            if self._closed or self._unavailable or is_offline_verification_sandbox():
                return None
            if self._process is not None and self._process.returncode is None and self._url:
                return self._url
            if self._process is not None:
                await self._terminate_locked()

            env = _build_server_environment()
            launcher = await self._resolve_or_bootstrap_launcher(env=env)
            if self._closed:
                return None
            if launcher is None:
                self._unavailable = True
                logger.debug(
                    "Skipping shared Playwright MCP server: neither `playwright-mcp`, `npm`, nor `npx` is on PATH."
                )
                return None

            browser_args = await self._resolve_or_bootstrap_browser_args(launcher, env=env)
            if self._closed:
                return None
            if browser_args is None:
                self._unavailable = True
                return None

            try:
                port = _reserve_loopback_port()
            except OSError as error:
                self._unavailable = True
                logger.debug("Skipping shared Playwright MCP server: {}", error)
                return None

            command = _build_server_command(
                launcher,
                browser_args,
                port=port,
                idle_timeout_ms=self._idle_timeout_ms,
            )
            cwd = self._resolve_cwd()
            ready_timeout = self._effective_start_timeout(via_npx=launcher.via_npx)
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
                ready = await self._wait_for_ready(
                    process,
                    port=port,
                    timeout_seconds=ready_timeout,
                )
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
                    logger.warning(
                        "Shared Playwright MCP server did not become ready within {:.1f}s (exit={}).",
                        ready_timeout,
                        process.returncode,
                    )
                return None

            self._process = process
            self._job = job
            self._url = f"http://{_LOOPBACK_HOST}:{port}/mcp"
            logger.debug("Started shared Playwright MCP server at {}", self._url)
            return self._url

    async def close(self) -> None:
        """Deterministically reap any in-flight bootstrap subprocess, Node MCP server, and Chromium descendants."""
        self._closed = True
        self._closed_event.set()
        async with self._lock:
            await self._terminate_locked()

    def _effective_start_timeout(self, *, via_npx: bool) -> float:
        if via_npx and not self._has_custom_start_timeout:
            return max(self._start_timeout_seconds, _NPX_START_TIMEOUT_SECONDS)
        return self._start_timeout_seconds

    def _resolve_cwd(self) -> Path:
        target = self._working_directory
        raw = target() if callable(target) else target
        if isinstance(raw, Path):
            resolved = raw.expanduser().resolve()
            if resolved.is_dir():
                return resolved
        return Path.cwd().resolve()

    async def _resolve_or_bootstrap_launcher(
        self,
        *,
        env: Mapping[str, str],
    ) -> _LauncherSpec | None:
        """Resolve global or cached `playwright-mcp`, bootstrapping into `user_state_dir()` once when needed."""
        managed_dir = _managed_package_dir()
        if existing := await asyncio.to_thread(_resolve_direct_launcher, managed_dir):
            return existing

        npm_executable = await asyncio.to_thread(resolve_cli_executable, "npm")
        if npm_executable is not None and not is_offline_verification_sandbox():
            lock_path = _install_lock_path(managed_dir)
            try:
                async with _async_install_lock(
                    lock_path,
                    timeout_seconds=_INSTALL_LOCK_TIMEOUT_SECONDS,
                    cancel_event=self._closed_event,
                ) as acquired:
                    if self._closed:
                        return None
                    # Stage: re-check after lock acquisition in case a sibling session just installed it.
                    if existing := await asyncio.to_thread(_resolve_direct_launcher, managed_dir):
                        return existing
                    if acquired:
                        await asyncio.to_thread(
                            managed_dir.mkdir,
                            mode=0o700,
                            parents=True,
                            exist_ok=True,
                        )
                        logger.info(
                            "Bootstrapping @playwright/mcp once into {} for shared headless web browsing...",
                            managed_dir,
                        )
                        _, stderr_text, returncode, timed_out = await self._run_cancellable_command(
                            [
                                str(npm_executable),
                                "install",
                                "--no-audit",
                                "--no-fund",
                                "--no-save",
                                "--prefix",
                                str(managed_dir),
                                _PLAYWRIGHT_MCP_PACKAGE,
                            ],
                            cwd=managed_dir,
                            env=env,
                            timeout_seconds=_NPM_INSTALL_TIMEOUT_SECONDS,
                        )
                        if self._closed:
                            return None
                        if returncode == 0 and not timed_out:
                            if installed := await asyncio.to_thread(
                                _resolve_direct_launcher, managed_dir
                            ):
                                return installed
                            logger.warning(
                                "Managed @playwright/mcp install succeeded in {}, but no executable was found; falling back to npx.",
                                managed_dir,
                            )
                        else:
                            detail = _format_stderr_snippet(stderr_text)
                            reason = (
                                f"timed out after {_NPM_INSTALL_TIMEOUT_SECONDS:.0f}s"
                                if timed_out
                                else f"exit={returncode}{detail}"
                            )
                            logger.warning(
                                "One-time @playwright/mcp bootstrap into {} failed ({}); falling back to npx.",
                                managed_dir,
                                reason,
                            )
            except OSError as error:
                logger.warning(
                    "One-time @playwright/mcp bootstrap into {} failed ({}); falling back to npx.",
                    managed_dir,
                    error,
                )

        return await asyncio.to_thread(_resolve_npx_launcher)

    async def _resolve_or_bootstrap_browser_args(
        self,
        launcher: _LauncherSpec,
        *,
        env: Mapping[str, str],
    ) -> list[str] | None:
        """Resolve a usable Chromium executable, running one-time `playwright install chromium` only when none exists."""
        managed_dir = launcher.managed_dir or _managed_package_dir()
        if cached_chromium := await asyncio.to_thread(
            _find_playwright_chromium_executable,
            managed_dir=managed_dir,
            launcher_binary=launcher.binary,
        ):
            return ["--browser", "chromium", "--executable-path", str(cached_chromium)]

        if system_browser := await asyncio.to_thread(_find_system_chromium_executable):
            return ["--browser", "chromium", "--executable-path", str(system_browser)]

        if is_offline_verification_sandbox() or self._closed:
            return None

        installer_command = await asyncio.to_thread(_resolve_browser_installer_command, launcher)
        if installer_command is None:
            logger.warning(
                "Skipping shared Playwright MCP server: no Chromium-family browser was found and no Playwright installer is available. "
                "Install Chrome/Chromium, run `npx playwright install chromium`, or set PLAYWRIGHT_BROWSERS_PATH."
            )
            return None

        lock_path = _install_lock_path(managed_dir)
        try:
            async with _async_install_lock(
                lock_path,
                timeout_seconds=_INSTALL_LOCK_TIMEOUT_SECONDS,
                cancel_event=self._closed_event,
            ) as acquired:
                if self._closed:
                    return None
                if cached_chromium := await asyncio.to_thread(
                    _find_playwright_chromium_executable,
                    managed_dir=managed_dir,
                    launcher_binary=launcher.binary,
                ):
                    return ["--browser", "chromium", "--executable-path", str(cached_chromium)]
                if not acquired:
                    logger.warning(
                        "Timed out waiting for another session's Playwright browser install lock; skipping shared Playwright MCP server."
                    )
                    return None

                install_cwd = managed_dir if managed_dir.is_dir() else self._resolve_cwd()
                logger.info(
                    "No system Chromium browser found; installing Playwright Chromium once (timeout {:.0f}s)...",
                    _BROWSER_INSTALL_TIMEOUT_SECONDS,
                )
                _, stderr_text, returncode, timed_out = await self._run_cancellable_command(
                    [*installer_command, "chromium"],
                    cwd=install_cwd,
                    env=env,
                    timeout_seconds=_BROWSER_INSTALL_TIMEOUT_SECONDS,
                )
                if self._closed:
                    return None
                if (
                    returncode == 0
                    and not timed_out
                    and (
                        installed_chromium := await asyncio.to_thread(
                            _find_playwright_chromium_executable,
                            managed_dir=managed_dir,
                            launcher_binary=launcher.binary,
                        )
                    )
                ):
                    return ["--browser", "chromium", "--executable-path", str(installed_chromium)]
                detail = _format_stderr_snippet(stderr_text)
                reason = (
                    f"timed out after {_BROWSER_INSTALL_TIMEOUT_SECONDS:.0f}s"
                    if timed_out
                    else f"exit={returncode}{detail}"
                )
                logger.warning(
                    "Could not install Playwright Chromium automatically ({}); skipping shared Playwright MCP server. "
                    "Install Chrome/Chromium, run `npx playwright install chromium`, or set PLAYWRIGHT_BROWSERS_PATH.",
                    reason,
                )
                return None
        except OSError as error:
            logger.warning(
                "Could not install Playwright Chromium automatically ({}); skipping shared Playwright MCP server. "
                "Install Chrome/Chromium, run `npx playwright install chromium`, or set PLAYWRIGHT_BROWSERS_PATH.",
                error,
            )
            return None

    async def _run_cancellable_command(
        self,
        command: Sequence[str],
        *,
        cwd: Path,
        env: Mapping[str, str],
        timeout_seconds: float,
    ) -> tuple[str, str, int, bool]:
        """Run a one-time bootstrap CLI command that reaps immediately when `close()` fires."""
        if self._closed:
            return "", "", -1, False
        cmd_task = asyncio.create_task(
            run_headless_cli(
                command,
                cwd=cwd,
                stdin_text=None,
                env=env,
                timeout_seconds=timeout_seconds,
            )
        )
        close_task = asyncio.create_task(self._closed_event.wait())
        try:
            done, _ = await asyncio.wait(
                (cmd_task, close_task),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if cmd_task in done:
                return cmd_task.result()
            cmd_task.cancel()
            with suppress(asyncio.CancelledError):
                await cmd_task
            return "", "", -1, False
        except BaseException:
            if not cmd_task.done():
                cmd_task.cancel()
            with suppress(BaseException):
                await cmd_task
            raise
        finally:
            if not close_task.done():
                close_task.cancel()
                with suppress(asyncio.CancelledError):
                    await close_task

    async def _wait_for_ready(
        self,
        process: asyncio.subprocess.Process,
        *,
        port: int,
        timeout_seconds: float,
    ) -> bool:
        deadline = time.monotonic() + timeout_seconds
        while not self._closed:
            if process.returncode is not None:
                return False
            if await asyncio.to_thread(_probe_mcp_endpoint, port):
                return process.returncode is None and not self._closed
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            await _sleep_or_cancel(
                min(_READINESS_POLL_INTERVAL_SECONDS, remaining),
                self._closed_event,
            )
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


def _managed_package_dir() -> Path:
    """Return ForeRSI's managed local npm prefix for `@playwright/mcp`."""
    return user_state_dir() / "tools" / "playwright-mcp"


def _install_lock_path(managed_dir: Path) -> Path:
    """Return the cross-process lock file serializing package and browser auto-bootstrap."""
    return managed_dir.parent / ".playwright-mcp-install.lock"


def _find_managed_binary(managed_dir: Path, name: str) -> Path | None:
    """Locate an executable binary inside `<managed_dir>/node_modules/.bin/`."""
    bin_dir = managed_dir / "node_modules" / ".bin"
    candidate_name = f"{name}.cmd" if os.name == "nt" else name
    candidate = bin_dir / candidate_name
    if not candidate.is_file():
        return None
    return resolve_cli_executable(str(candidate))


def _resolve_direct_launcher(managed_dir: Path) -> _LauncherSpec | None:
    """Check global `playwright-mcp` first, then ForeRSI's managed local package cache."""
    if direct := resolve_cli_executable("playwright-mcp"):
        return _LauncherSpec(
            command=(str(direct),),
            binary=direct,
            managed_dir=None,
            via_npx=False,
        )
    package_manifest = managed_dir / "node_modules" / "@playwright" / "mcp" / "package.json"
    if package_manifest.is_file() and (
        managed_bin := _find_managed_binary(managed_dir, "playwright-mcp")
    ):
        return _LauncherSpec(
            command=(str(managed_bin),),
            binary=managed_bin,
            managed_dir=managed_dir,
            via_npx=False,
        )
    return None


def _resolve_npx_launcher() -> _LauncherSpec | None:
    """Fall back to `npx -y @playwright/mcp@latest` when direct and managed installs are absent."""
    if npx := resolve_cli_executable("npx"):
        return _LauncherSpec(
            command=(str(npx), "-y", _PLAYWRIGHT_MCP_PACKAGE),
            binary=None,
            managed_dir=None,
            via_npx=True,
        )
    return None


def _playwright_browser_cache_roots(
    *,
    managed_dir: Path,
    launcher_binary: Path | None,
) -> list[Path]:
    """Return candidate Playwright browser cache directories honoring `PLAYWRIGHT_BROWSERS_PATH`."""
    raw_override = os.environ.get("PLAYWRIGHT_BROWSERS_PATH", "").strip()
    if raw_override and raw_override != "0":
        return [safe_expanduser(raw_override)]

    roots: list[Path] = []
    if raw_override == "0":
        local_candidates = [managed_dir / "node_modules" / "playwright-core" / ".local-browsers"]
        if launcher_binary is not None:
            local_candidates.append(
                launcher_binary.parent.parent / "playwright-core" / ".local-browsers"
            )
        for candidate in local_candidates:
            if candidate not in roots:
                roots.append(candidate)

    if sys.platform == "darwin":
        default_root = Path.home() / "Library" / "Caches" / "ms-playwright"
    elif sys.platform == "win32":
        if local_appdata := os.environ.get("LOCALAPPDATA"):
            default_root = Path(local_appdata) / "ms-playwright"
        else:
            default_root = Path.home() / "AppData" / "Local" / "ms-playwright"
    else:
        if xdg_cache := os.environ.get("XDG_CACHE_HOME"):
            default_root = Path(xdg_cache) / "ms-playwright"
        else:
            default_root = Path.home() / ".cache" / "ms-playwright"
    if default_root not in roots:
        roots.append(default_root)
    return roots


def _playwright_chromium_relpaths(*, headless_shell: bool) -> tuple[tuple[str, ...], ...]:
    """Return platform-specific relative browser executables inside a Playwright cache revision."""
    if sys.platform == "darwin":
        if headless_shell:
            return (
                ("chrome-headless-shell-mac-arm64", "chrome-headless-shell"),
                ("chrome-headless-shell-mac-x64", "chrome-headless-shell"),
                ("chrome-mac", "headless_shell"),
            )
        return (
            (
                "chrome-mac-arm64",
                "Google Chrome for Testing.app",
                "Contents",
                "MacOS",
                "Google Chrome for Testing",
            ),
            (
                "chrome-mac-x64",
                "Google Chrome for Testing.app",
                "Contents",
                "MacOS",
                "Google Chrome for Testing",
            ),
            ("chrome-mac", "Chromium.app", "Contents", "MacOS", "Chromium"),
        )
    if sys.platform == "win32":
        if headless_shell:
            return (
                ("chrome-headless-shell-win64", "chrome-headless-shell.exe"),
                ("chrome-win", "headless_shell.exe"),
            )
        return (
            ("chrome-win64", "chrome.exe"),
            ("chrome-win", "chrome.exe"),
        )
    if headless_shell:
        return (
            ("chrome-headless-shell-linux64", "chrome-headless-shell"),
            ("chrome-headless-shell-linux-arm64", "chrome-headless-shell"),
            ("chrome-linux", "headless_shell"),
        )
    return (
        ("chrome-linux64", "chrome"),
        ("chrome-linux-arm64", "chrome"),
        ("chrome-linux", "chrome"),
    )


def _revision_sort_key(directory_name: str) -> tuple[int, str]:
    _, _, suffix = directory_name.rpartition("-")
    return (int(suffix), directory_name) if suffix.isdigit() else (-1, directory_name)


def _is_usable_executable(path: Path) -> bool:
    return path.is_file() and (os.name == "nt" or os.access(path, os.X_OK))


def _find_playwright_chromium_executable(
    *,
    managed_dir: Path,
    launcher_binary: Path | None,
) -> Path | None:
    """Return the newest cached Playwright Chromium executable, ignoring empty stub directories."""
    roots = _playwright_browser_cache_roots(
        managed_dir=managed_dir,
        launcher_binary=launcher_binary,
    )
    for prefix, headless_shell in (
        ("chromium-", False),
        ("chromium_headless_shell-", True),
    ):
        relpaths = _playwright_chromium_relpaths(headless_shell=headless_shell)
        for root in roots:
            if not root.is_dir():
                continue
            try:
                entries = [
                    child
                    for child in root.iterdir()
                    if child.is_dir() and child.name.startswith(prefix)
                ]
            except OSError:
                continue
            entries.sort(key=lambda entry: _revision_sort_key(entry.name), reverse=True)
            for entry in entries:
                for parts in relpaths:
                    candidate = entry.joinpath(*parts)
                    if _is_usable_executable(candidate):
                        return candidate
    return None


def _find_system_chromium_executable() -> Path | None:
    """Detect a pre-installed system Chrome, Chromium, Edge, or Brave executable across all 3 OSes."""
    if sys.platform == "darwin":
        app_roots = (Path("/Applications"), Path.home() / "Applications")
        for app_root in app_roots:
            for relparts in _MACOS_BROWSER_APP_RELPATHS:
                candidate = app_root.joinpath(*relparts)
                if _is_usable_executable(candidate):
                    return candidate
        return None

    if sys.platform == "win32":
        seen_roots: list[Path] = []
        for env_key in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
            raw = os.environ.get(env_key, "").strip()
            if not raw:
                continue
            root = Path(raw)
            if root not in seen_roots:
                seen_roots.append(root)
        for root in seen_roots:
            for relparts in _WINDOWS_BROWSER_RELPATHS:
                candidate = root.joinpath(*relparts)
                if _is_usable_executable(candidate):
                    return candidate
        return None

    for binary_name in _LINUX_BROWSER_BINARIES:
        if found := shutil.which(binary_name):
            candidate = Path(found)
            if _is_usable_executable(candidate):
                return candidate
    return None


def _resolve_browser_installer_command(launcher: _LauncherSpec) -> list[str] | None:
    """Locate the `playwright` CLI (or `playwright-mcp install-browser`) for one-time Chromium download."""
    if launcher.binary is not None:
        sibling_name = "playwright.cmd" if os.name == "nt" else "playwright"
        sibling = launcher.binary.parent / sibling_name
        if sibling.is_file() and (resolved := resolve_cli_executable(str(sibling))):
            return [str(resolved), "install"]
    if launcher.managed_dir is not None and (
        managed_pw := _find_managed_binary(launcher.managed_dir, "playwright")
    ):
        return [str(managed_pw), "install"]
    if global_pw := resolve_cli_executable("playwright"):
        return [str(global_pw), "install"]
    if launcher.binary is not None:
        return [str(launcher.binary), "install-browser"]
    return None


def _build_server_command(
    launcher: _LauncherSpec,
    browser_args: Sequence[str],
    *,
    port: int,
    idle_timeout_ms: int,
) -> list[str]:
    """Assemble official `@playwright/mcp` Streamable HTTP flags for multi-agent headless isolation."""
    return [
        *launcher.command,
        *browser_args,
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


def _format_stderr_snippet(stderr_text: str) -> str:
    lines = [line.strip() for line in stderr_text.splitlines() if line.strip()]
    if not lines:
        return ""
    snippet = " | ".join(lines[-2:])
    if len(snippet) > _STDERR_SNIPPET_LIMIT:
        snippet = snippet[-_STDERR_SNIPPET_LIMIT:]
    return f": {snippet}"


async def _sleep_or_cancel(delay_seconds: float, cancel_event: asyncio.Event) -> None:
    if delay_seconds <= 0 or cancel_event.is_set():
        return
    with suppress(TimeoutError):
        await asyncio.wait_for(cancel_event.wait(), timeout=delay_seconds)


@asynccontextmanager
async def _async_install_lock(
    lock_path: Path,
    *,
    timeout_seconds: float,
    cancel_event: asyncio.Event,
) -> AsyncGenerator[bool]:
    """Acquire a non-blocking cross-process OS lock on `lock_path`, yielding `False` on timeout or cancel."""
    await asyncio.to_thread(lock_path.parent.mkdir, mode=0o700, parents=True, exist_ok=True)
    handle: BinaryIO | None = None
    locked = False
    try:
        handle = await asyncio.to_thread(open_lock_file_handle, lock_path)
        deadline = time.monotonic() + max(0.5, float(timeout_seconds))
        backoff = 0.05
        while not cancel_event.is_set():
            if await asyncio.to_thread(try_lock_file_nonblocking, handle):
                locked = True
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            await _sleep_or_cancel(min(backoff, remaining), cancel_event)
            backoff = min(0.5, backoff * 1.5)
        yield locked and not cancel_event.is_set()
    finally:
        if handle is not None:
            if locked:
                unlock_file(handle)
            with suppress(OSError):
                handle.close()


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
