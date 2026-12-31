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
import ctypes
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import zipfile
from collections.abc import Awaitable, Callable, Generator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

import psutil
import pytest

from forersi.utils.paths import remove_directory_tree
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS

__all__ = [
    "SANDBOX_ID_ENV",
    "ForersiSandbox",
    "isolated_forersi_sandbox",
    "pytest_collection_modifyitems",
    "reap_sandbox_processes",
    "scoped_environment",
    "wait_until_async",
    "write_cli_launcher",
    "write_windows_cli_exe",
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


@pytest.fixture(scope="session")
def _shared_matplotlib_config_dir() -> Generator[Path]:
    """Share one warmed Matplotlib font-cache directory across tests to prevent per-test font rescans."""
    mpl_dir = Path(tempfile.mkdtemp(prefix="frsi-mpl-")).resolve()
    try:
        yield mpl_dir
    finally:
        remove_directory_tree(mpl_dir, ignore_errors=True)


@pytest.fixture(autouse=True)
def isolated_forersi_sandbox(_shared_matplotlib_config_dir: Path) -> Generator[ForersiSandbox]:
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

    env_overrides = {
        "HOME": str(home_dir),
        "USERPROFILE": str(home_dir),
        "XDG_CONFIG_HOME": str(xdg_config),
        "XDG_STATE_HOME": str(xdg_state),
        "XDG_CACHE_HOME": str(xdg_cache),
        "XDG_DATA_HOME": str(xdg_data),
        "MPLCONFIGDIR": str(_shared_matplotlib_config_dir),
        "APPDATA": str(xdg_config),
        "LOCALAPPDATA": str(xdg_state),
        "COLUMNS": "100",
        "NO_COLOR": "1",
        "FORERSI_VERIFY_LOCAL_ONLY": "1",
        SANDBOX_ID_ENV: sandbox_id,
    }
    try:
        with scoped_environment(**env_overrides):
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


@contextmanager
def scoped_environment(**overrides: str) -> Generator[None]:
    """Temporarily apply `os.environ` `overrides` and restore prior process environment on exit."""
    previous = {key: os.environ.get(key) for key in overrides}
    os.environ.update(overrides)
    try:
        yield
    finally:
        for key, prior_val in previous.items():
            if prior_val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prior_val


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


def write_cli_launcher(
    target: Path,
    script_path: Path,
    subcommand: str | None = None,
) -> Path:
    """Create a direct `#!` script (POSIX) or native `.exe` wrapper (Windows) for subprocess tests."""
    argv_prefix = (
        f"[{json.dumps(str(script_path))}, {json.dumps(subcommand)}, *sys.argv[1:]]"
        if subcommand is not None
        else f"[{json.dumps(str(script_path))}, *sys.argv[1:]]"
    )
    entry_source = (
        "import runpy, sys\n"
        f"sys.path.insert(0, {json.dumps(str(script_path.parents[1]))})\n"
        f"sys.argv = {argv_prefix}\n"
        f"runpy.run_path({json.dumps(str(script_path))}, run_name='__main__')\n"
    )
    if sys.platform == "win32":
        exe_target = target.with_suffix(".exe")
        if write_windows_cli_exe(exe_target, entry_source):
            return exe_target
        cmd_target = target.with_suffix(".cmd")
        sub_arg = f"{subcommand} " if subcommand is not None else ""
        cmd_target.write_text(
            f'@echo off\r\n"{sys.executable}" -u "{script_path}" {sub_arg}%*\r\n',
            encoding="utf-8",
        )
        return cmd_target
    target.write_text(f"#!{sys.executable}\n{entry_source}", encoding="utf-8")
    target.chmod(target.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return target


def write_windows_cli_exe(exe_target: Path, entry_source: str) -> bool:
    """Materialize a native Win32 console `.exe` launcher avoiding `cmd.exe` `%*` newline splitting."""
    if sys.platform != "win32":
        return False
    scripts_dir = Path(sys.executable).parent
    stub_exe = next(
        (
            candidate
            for name in ("forersi.exe", "pytest.exe", "fore-rsi.exe")
            if (candidate := scripts_dir / name).is_file()
        ),
        None,
    )
    if stub_exe is None:
        return False

    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, mode="w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("__main__.py", entry_source.encode("utf-8"))
    zip_payload = zip_buffer.getvalue()
    python_path_bytes = str(Path(sys.executable).resolve()).encode("utf-8")

    from ctypes import wintypes

    kernel32: Any = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.LoadLibraryExW.argtypes = (wintypes.LPCWSTR, wintypes.HANDLE, wintypes.DWORD)
    kernel32.LoadLibraryExW.restype = wintypes.HMODULE
    kernel32.FindResourceW.argtypes = (wintypes.HMODULE, wintypes.LPCWSTR, ctypes.c_void_p)
    kernel32.FindResourceW.restype = wintypes.HRSRC
    kernel32.FreeLibrary.argtypes = (wintypes.HMODULE,)
    kernel32.FreeLibrary.restype = wintypes.BOOL
    kernel32.BeginUpdateResourceW.argtypes = (wintypes.LPCWSTR, wintypes.BOOL)
    kernel32.BeginUpdateResourceW.restype = wintypes.HANDLE
    kernel32.UpdateResourceW.argtypes = (
        wintypes.HANDLE,
        ctypes.c_void_p,
        wintypes.LPCWSTR,
        wintypes.WORD,
        ctypes.c_void_p,
        wintypes.DWORD,
    )
    kernel32.UpdateResourceW.restype = wintypes.BOOL
    kernel32.EndUpdateResourceW.argtypes = (wintypes.HANDLE, wintypes.BOOL)
    kernel32.EndUpdateResourceW.restype = wintypes.BOOL

    rt_rcdata = ctypes.c_void_p(10)
    shutil.copyfile(stub_exe, exe_target)
    module = kernel32.LoadLibraryExW(str(exe_target), None, 0x00000002)
    is_uv_trampoline = False
    if module:
        try:
            is_uv_trampoline = bool(kernel32.FindResourceW(module, "UV_TRAMPOLINE_KIND", rt_rcdata))
        finally:
            kernel32.FreeLibrary(module)

    if is_uv_trampoline:
        update = kernel32.BeginUpdateResourceW(str(exe_target), False)
        if not update:
            exe_target.unlink(missing_ok=True)
            return False
        kind_buf = ctypes.create_string_buffer(b"\x01", 1)
        py_buf = ctypes.create_string_buffer(python_path_bytes, len(python_path_bytes))
        empty_buf = ctypes.create_string_buffer(b"\x00", 1)
        ok = bool(
            kernel32.UpdateResourceW(update, rt_rcdata, "UV_TRAMPOLINE_KIND", 0, kind_buf, 1)
            and kernel32.UpdateResourceW(
                update, rt_rcdata, "UV_PYTHON_PATH", 0, py_buf, len(python_path_bytes)
            )
            and kernel32.UpdateResourceW(update, rt_rcdata, "UV_SCRIPT_DATA", 0, empty_buf, 1)
        )
        if not kernel32.EndUpdateResourceW(update, not ok) or not ok:
            exe_target.unlink(missing_ok=True)
            return False
        with exe_target.open("ab") as handle:
            handle.write(zip_payload)
        return True

    raw = stub_exe.read_bytes()
    pk_idx = raw.find(b"PK\x03\x04")
    shebang_idx = raw.rfind(b"#!", 0, pk_idx) if pk_idx != -1 else -1
    pe_stub = raw[:shebang_idx].rstrip(b"\r\n") if shebang_idx != -1 else raw
    shebang = f'\r\n#!"{Path(sys.executable).resolve()}"\r\n'.encode()
    exe_target.write_bytes(pe_stub + shebang + zip_payload)
    return True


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
