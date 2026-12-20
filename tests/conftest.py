# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Shared pytest fixtures, short-path OS state sandboxing, and deterministic timing helpers.

Modeled on `pytest/testing/conftest.py` and `pydantic/tests/conftest.py`:
- Isolates `HOME`, `XDG_*`, `APPDATA`, and `LOCALAPPDATA` inside a short-path temporary sandbox so
  session locks, `sessions.sqlite3`, and `forersi-terminal` Unix domain sockets (`<= 104` bytes)
  never touch host developer state or exceed OS socket-path limits.
- Normalizes `COLUMNS=100` and `NO_COLOR=1` for deterministic CLI/TUI output across laptops and CI.
- Reaps any sandbox-tagged child processes (`forersi-terminal` daemons or detached hosts) on exit.
- Orders fast in-process contract tests ahead of `@pytest.mark.e2e` subprocess lifecycle tests.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Awaitable, Callable, Generator
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import psutil
import pytest

from forersi.utils.paths import remove_directory_tree
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS

__all__ = [
    "SANDBOX_ID_ENV",
    "ForersiSandbox",
    "reap_sandbox_processes",
    "wait_until_async",
]

SANDBOX_ID_ENV = "FORERSI_TEST_SANDBOX_ID"


@dataclass(frozen=True)
class ForersiSandbox:
    """Isolated per-test filesystem and OS-user-state sandbox."""

    root: Path
    home_dir: Path
    output_dir: Path
    cache_dir: Path
    sandbox_id: str

    def run_cli(
        self,
        arguments: list[str] | tuple[str, ...],
        *,
        cwd: Path | None = None,
        extra_env: dict[str, str] | None = None,
        timeout: float = 30.0,
    ) -> subprocess.CompletedProcess[str]:
        """Invoke `python -m forersi <arguments>` inside this isolated sandbox."""
        env = {**os.environ, **(extra_env or {})}
        return subprocess.run(
            [sys.executable, "-m", "forersi", *arguments],
            cwd=str(cwd or self.root),
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout,
            check=False,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )


async def wait_until_async(
    predicate: Callable[[], bool | Awaitable[bool]],
    *,
    timeout: float = 8.0,
    interval: float = 0.03,
    description: str = "condition",
) -> None:
    """Await `predicate` with a hard monotonic `timeout` deadline."""
    deadline = time.monotonic() + timeout
    while True:
        outcome = predicate()
        matched = await outcome if asyncio.iscoroutine(outcome) else bool(outcome)
        if matched:
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out after {timeout:.1f}s waiting for {description}.")
        await asyncio.sleep(interval)


def reap_sandbox_processes(sandbox_id: str) -> None:
    """Terminate and reap any child processes belonging to `sandbox_id`."""
    if not sandbox_id:
        return
    current_pid = os.getpid()
    targets: list[psutil.Process] = []
    for proc in psutil.process_iter(["pid"]):
        if proc.pid == current_pid:
            continue
        with suppress(psutil.Error, OSError):
            if proc.environ().get(SANDBOX_ID_ENV) == sandbox_id:
                targets.append(proc)
    for proc in targets:
        with suppress(psutil.Error, OSError):
            proc.terminate()
    _, alive = psutil.wait_procs(targets, timeout=2.0)
    for proc in alive:
        with suppress(psutil.Error, OSError):
            proc.kill()
    if alive:
        psutil.wait_procs(alive, timeout=1.0)


@pytest.fixture(autouse=True)
def isolated_forersi_sandbox(monkeypatch: pytest.MonkeyPatch) -> Generator[ForersiSandbox]:
    """Provide every test with an isolated short-path `HOME`/`XDG_*` sandbox and process reaper."""
    default_tmp = Path(tempfile.gettempdir())
    if os.name == "nt":
        sandbox_parent = None
    elif default_tmp.is_dir() and len(os.fsencode(str(default_tmp))) <= 36:
        sandbox_parent = default_tmp
    else:
        sandbox_parent = Path("/tmp") if Path("/tmp").is_dir() else None
    short_root = Path(tempfile.mkdtemp(prefix="frsi-", dir=sandbox_parent)).resolve()
    sandbox_id = uuid4().hex[:12]
    home_dir = short_root / "h"
    xdg_config = short_root / "c"
    xdg_state = short_root / "s"
    xdg_cache = short_root / "k"
    xdg_data = short_root / "d"
    output_dir = short_root / "outputs"
    cache_dir = short_root / "cache"
    for directory in (home_dir, xdg_config, xdg_state, xdg_cache, xdg_data, output_dir, cache_dir):
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)

    monkeypatch.setenv("HOME", str(home_dir))
    monkeypatch.setenv("USERPROFILE", str(home_dir))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg_config))
    monkeypatch.setenv("XDG_STATE_HOME", str(xdg_state))
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg_cache))
    monkeypatch.setenv("XDG_DATA_HOME", str(xdg_data))
    monkeypatch.setenv("APPDATA", str(xdg_config))
    monkeypatch.setenv("LOCALAPPDATA", str(xdg_state))
    monkeypatch.setenv("COLUMNS", "100")
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("FORERSI_VERIFY_LOCAL_ONLY", "1")
    monkeypatch.setenv(SANDBOX_ID_ENV, sandbox_id)

    try:
        yield ForersiSandbox(
            root=short_root,
            home_dir=home_dir,
            output_dir=output_dir,
            cache_dir=cache_dir,
            sandbox_id=sandbox_id,
        )
    finally:
        reap_sandbox_processes(sandbox_id)
        remove_directory_tree(short_root, ignore_errors=True)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Run fast in-process contract tests before heavier `@pytest.mark.e2e` lifecycle tests."""
    fast_items: list[pytest.Item] = []
    e2e_items: list[pytest.Item] = []
    for item in items:
        if item.get_closest_marker("e2e") is not None:
            e2e_items.append(item)
        else:
            fast_items.append(item)
    items[:] = [*fast_items, *e2e_items]
