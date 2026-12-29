# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Zero-subprocess host resource telemetry, OS PID liveness, and remote Python/`forersi` discovery.

Owns all platform-specific OS probes (Linux `/proc`, macOS Mach `host_statistics64`, Windows
`kernel32` / `GlobalMemoryStatusEx`) and non-interactive SSH executable discovery using only the
Python 3.8+ standard library.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import platform
import shlex
import shutil
import sys
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any

from .primitives import safe_home_directory

__all__ = [
    "build_remote_forersi_cli_command",
    "is_remote_process_alive",
    "resolve_workflow_record_python",
    "sample_host_resources",
    "serialize_host_resources",
]

_WINDOWS_KERNEL32: Any = None
if os.name == "nt":
    from ctypes import wintypes

    _WINDOWS_KERNEL32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _WINDOWS_KERNEL32.OpenProcess.argtypes = (
        wintypes.DWORD,
        wintypes.BOOL,
        wintypes.DWORD,
    )
    _WINDOWS_KERNEL32.OpenProcess.restype = wintypes.HANDLE
    _WINDOWS_KERNEL32.GetExitCodeProcess.argtypes = (
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.DWORD),
    )
    _WINDOWS_KERNEL32.GetExitCodeProcess.restype = wintypes.BOOL
    _WINDOWS_KERNEL32.CloseHandle.argtypes = (wintypes.HANDLE,)
    _WINDOWS_KERNEL32.CloseHandle.restype = wintypes.BOOL

_DARWIN_HOST_VM_INFO64 = 4
_DARWIN_LIBC: Any = None
_DARWIN_TASK_SELF: int = 0


class _DarwinVmStatistics64(ctypes.Structure):
    """XNU `<mach/vm_statistics.h>` `struct vm_statistics64` rev1 layout (`38` 32-bit words)."""

    _fields_ = [
        ("free_count", ctypes.c_uint32),
        ("active_count", ctypes.c_uint32),
        ("inactive_count", ctypes.c_uint32),
        ("wire_count", ctypes.c_uint32),
        ("zero_fill_count", ctypes.c_uint64),
        ("reactivations", ctypes.c_uint64),
        ("pageins", ctypes.c_uint64),
        ("pageouts", ctypes.c_uint64),
        ("faults", ctypes.c_uint64),
        ("cow_faults", ctypes.c_uint64),
        ("lookups", ctypes.c_uint64),
        ("hits", ctypes.c_uint64),
        ("purges", ctypes.c_uint64),
        ("purgeable_count", ctypes.c_uint32),
        ("speculative_count", ctypes.c_uint32),
        ("decompressions", ctypes.c_uint64),
        ("compressions", ctypes.c_uint64),
        ("swapins", ctypes.c_uint64),
        ("swapouts", ctypes.c_uint64),
        ("compressor_page_count", ctypes.c_uint32),
        ("throttled_count", ctypes.c_uint32),
        ("external_page_count", ctypes.c_uint32),
        ("internal_page_count", ctypes.c_uint32),
        ("total_uncompressed_pages_in_compressor", ctypes.c_uint64),
    ]


if sys.platform == "darwin":
    with suppress(OSError, AttributeError, ValueError, TypeError):
        _darwin_cdll = ctypes.CDLL(None)
        _darwin_cdll.mach_host_self.argtypes = ()
        _darwin_cdll.mach_host_self.restype = ctypes.c_uint32
        _darwin_cdll.host_statistics64.argtypes = (
            ctypes.c_uint32,
            ctypes.c_int,
            ctypes.POINTER(_DarwinVmStatistics64),
            ctypes.POINTER(ctypes.c_uint32),
        )
        _darwin_cdll.host_statistics64.restype = ctypes.c_int
        _darwin_cdll.mach_port_deallocate.argtypes = (ctypes.c_uint32, ctypes.c_uint32)
        _darwin_cdll.mach_port_deallocate.restype = ctypes.c_int
        _DARWIN_TASK_SELF = int(ctypes.c_uint32.in_dll(_darwin_cdll, "mach_task_self_").value)
        _DARWIN_LIBC = _darwin_cdll

_cached_remote_forersi_python: str | None = None


def sample_host_resources(target_path: Path) -> dict[str, object]:
    """Sample zero-subprocess host OS, CPU, RAM, GPU, load, and disk headroom using stdlib only.

    Called both by the remote SSH responder loop (`serialize_host_resources`) and locally by
    `forersi.ui.tui.work_progress.session.resource_status` for Overview host telemetry.
    """
    sys_name = platform.system()
    os_label = "macOS" if sys_name == "Darwin" else (sys_name or "Host")
    arch = platform.machine() or ""
    os_arch = f"{os_label} {arch}".strip()
    cpu_cores = max(1, os.cpu_count() or 1)

    load_1m: float | None = None
    getloadavg_fn = getattr(os, "getloadavg", None)
    if callable(getloadavg_fn):
        with suppress(OSError):
            load_tuple = getloadavg_fn()
            if isinstance(load_tuple, tuple) and load_tuple:
                load_1m = round(float(load_tuple[0]), 1)

    ram_total_raw, ram_avail_raw = _detect_ram_gib()
    ram_total_gib = round(ram_total_raw, 1) if ram_total_raw is not None else None
    ram_available_gib = round(ram_avail_raw, 1) if ram_avail_raw is not None else None
    gpu_summary = _detect_host_gpus()

    disk_free_gib = 0.0
    disk_total_gib = 0.0
    disk_used_pct = 0.0
    probe = target_path if target_path.exists() else Path.cwd()
    with suppress(OSError):
        usage = shutil.disk_usage(probe)
        gib = float(1024**3)
        disk_free_gib = round(usage.free / gib, 1)
        disk_total_gib = round(usage.total / gib, 1)
        if usage.total > 0:
            disk_used_pct = round((usage.used / usage.total) * 100.0, 1)

    return {
        "os_arch": os_arch,
        "cpu_cores": cpu_cores,
        "load_1m": load_1m,
        "ram_total_gib": ram_total_gib,
        "ram_available_gib": ram_available_gib,
        "gpu_summary": gpu_summary,
        "disk_free_gib": disk_free_gib,
        "disk_total_gib": disk_total_gib,
        "disk_used_pct": disk_used_pct,
    }


def serialize_host_resources(session_directory: Path) -> bytes:
    """Serialize `sample_host_resources(session_directory)` to deterministic JSON bytes."""
    payload = sample_host_resources(session_directory)
    return (json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n").encode("utf-8")


def is_remote_process_alive(pid_value: object, created_at_value: object = None) -> bool:
    """Return whether `pid_value` is a live non-zombie process matching `created_at_value`.

    Uses `OpenProcess` + `GetExitCodeProcess` (`STILL_ACTIVE == 259`) on Windows (always closing
    the handle in `finally`), and `os.kill(pid, 0)` paired with Linux `/proc/<pid>/stat` zombie
    and `/proc/stat` `btime` PID-reuse checks on POSIX.
    """
    if not isinstance(pid_value, int) or isinstance(pid_value, bool) or pid_value <= 0:
        return False
    expected_created_at: float | None = None
    if (
        isinstance(created_at_value, (int, float))
        and not isinstance(created_at_value, bool)
        and math.isfinite(float(created_at_value))
        and float(created_at_value) > 0.0
    ):
        expected_created_at = float(created_at_value)

    if os.name == "nt":
        if _WINDOWS_KERNEL32 is None:
            return False
        handle = _WINDOWS_KERNEL32.OpenProcess(0x1000, False, pid_value)
        if not handle:
            return bool(ctypes.get_last_error() == 5)
        try:
            exit_code = ctypes.c_ulong(0)
            if not _WINDOWS_KERNEL32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return bool(exit_code.value == 259)
        finally:
            _WINDOWS_KERNEL32.CloseHandle(handle)

    try:
        os.kill(pid_value, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    except OSError:
        return False

    proc_stat_path = Path(f"/proc/{pid_value}/stat")
    if proc_stat_path.is_file():
        with suppress(OSError, ValueError):
            stat_text = proc_stat_path.read_text(encoding="utf-8", errors="replace")
            close_paren = stat_text.rfind(")")
            if close_paren != -1:
                fields = stat_text[close_paren + 2 :].split()
                if fields and fields[0] == "Z":
                    return False
                if expected_created_at is not None and len(fields) > 19:
                    boot_epoch = _read_linux_boot_time_seconds()
                    clock_ticks = int(os.sysconf("SC_CLK_TCK"))
                    if boot_epoch is not None and clock_ticks > 0:
                        process_start = boot_epoch + (int(fields[19]) / float(clock_ticks))
                        if abs(process_start - expected_created_at) > 5.0:
                            return False
    return True


def resolve_workflow_record_python(
    record: Mapping[str, object],
    *,
    session_directory: Path,
) -> str:
    """Resolve the remote Python executable owning `record` without dereferencing venv symlinks.

    Resolution priority:
        1. `record["python_executable"]` when present on disk
        2. Linux `/proc/<pid>/cmdline` argv[0] when pointing to a Python executable
        3. Sibling `.venv/<bin|Scripts>/python` paired with `forersi` under `working_directory`
           or `session_directory.parent.parent`
        4. Cached host-wide `_discover_remote_forersi_python()`
    """
    raw_recorded_python = record.get("python_executable")
    if isinstance(raw_recorded_python, str) and raw_recorded_python.strip():
        recorded_path = Path(raw_recorded_python.strip())
        with suppress(OSError):
            if recorded_path.is_file():
                return str(recorded_path)

    pid_value = record.get("pid")
    if (
        os.name != "nt"
        and isinstance(pid_value, int)
        and not isinstance(pid_value, bool)
        and pid_value > 0
    ):
        proc_cmdline = Path(f"/proc/{pid_value}/cmdline")
        with suppress(OSError):
            if proc_cmdline.is_file():
                raw_cmdline = proc_cmdline.read_bytes()
                first_arg = (
                    raw_cmdline.split(b"\x00", 1)[0].decode("utf-8", errors="ignore").strip()
                )
                if first_arg:
                    arg0_path = Path(first_arg)
                    if arg0_path.is_file() and "python" in arg0_path.name.lower():
                        return str(arg0_path)

    bin_subdir = Path("Scripts") if os.name == "nt" else Path("bin")
    python_name = "python.exe" if os.name == "nt" else "python"
    cli_name = "forersi.exe" if os.name == "nt" else "forersi"
    search_roots: list[Path] = []
    raw_workdir = record.get("working_directory")
    if isinstance(raw_workdir, str) and raw_workdir.strip():
        search_roots.append(Path(raw_workdir.strip()))
    search_roots.append(session_directory.parent.parent)
    for root_dir in search_roots:
        with suppress(OSError):
            venv_bin = root_dir / ".venv" / bin_subdir
            venv_python = venv_bin / python_name
            if venv_python.is_file() and (venv_bin / cli_name).is_file():
                return str(venv_python)
    return _discover_remote_forersi_python()


def build_remote_forersi_cli_command(
    *subcommand_tokens: str,
    session_name: str,
    session_directory: Path,
    record: Mapping[str, object] | None = None,
) -> list[str]:
    """Construct a remote `forersi <subcommand> --session ... --output-dir ...` argv vector."""
    cli_path = _discover_remote_forersi_executable()
    launcher = (
        [str(cli_path)]
        if cli_path is not None
        else [
            resolve_workflow_record_python(record or {}, session_directory=session_directory),
            "-m",
            "forersi",
        ]
    )
    return [
        *launcher,
        *subcommand_tokens,
        "--session",
        session_name,
        "--output-dir",
        str(session_directory.parent),
    ]


def _discover_remote_forersi_executable() -> Path | None:
    """Return the installed `forersi` CLI executable path on the remote host when present."""
    executable_name = "forersi.exe" if os.name == "nt" else "forersi"
    home_dir = safe_home_directory()
    candidates: list[Path] = []
    if which_path := shutil.which("forersi"):
        candidates.append(Path(which_path))
    if uv_tool_bin_dir := os.environ.get("UV_TOOL_BIN_DIR"):
        candidates.append(Path(uv_tool_bin_dir) / executable_name)
    if xdg_bin_home := os.environ.get("XDG_BIN_HOME"):
        candidates.append(Path(xdg_bin_home) / executable_name)
    if home_dir is not None:
        candidates.append(home_dir / ".local" / "bin" / executable_name)
    candidates.extend(bin_dir / executable_name for bin_dir in _remote_uv_forersi_bin_dirs())
    candidates.append(Path(sys.executable).parent / executable_name)
    if home_dir is not None:
        candidates.append(home_dir / ".cargo" / "bin" / executable_name)
    if os.name != "nt":
        candidates.append(Path("/opt/homebrew/bin") / executable_name)
        candidates.append(Path("/usr/local/bin") / executable_name)
    for candidate in candidates:
        with suppress(OSError):
            if candidate.is_file():
                return candidate
    return None


def _discover_remote_forersi_python() -> str:
    """Resolve and cache the Python interpreter backing the remote `forersi` installation."""
    global _cached_remote_forersi_python
    if _cached_remote_forersi_python is not None:
        return _cached_remote_forersi_python

    resolved = _discover_remote_forersi_python_uncached()
    _cached_remote_forersi_python = resolved
    return resolved


def _detect_ram_gib() -> tuple[float | None, float | None]:
    """Detect `(total_gib, available_gib)` physical RAM without spawning subprocesses."""
    gib = float(1024**3)
    kib_per_gib = float(1024**2)
    total_gib: float | None = None
    avail_gib: float | None = None

    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        with suppress(OSError, ValueError):
            for raw_line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if raw_line.startswith("MemTotal:"):
                    parts = raw_line.split()
                    if len(parts) >= 2 and int(parts[1]) > 0:
                        total_gib = int(parts[1]) / kib_per_gib
                elif raw_line.startswith("MemAvailable:"):
                    parts = raw_line.split()
                    if len(parts) >= 2 and int(parts[1]) >= 0:
                        avail_gib = int(parts[1]) / kib_per_gib
                if total_gib is not None and avail_gib is not None:
                    return (total_gib, avail_gib)

    sysconf_fn = getattr(os, "sysconf", None)
    page_size = 0
    if callable(sysconf_fn):
        with suppress(OSError, ValueError, KeyError):
            page_size = int(sysconf_fn("SC_PAGE_SIZE"))
            phys_pages = int(sysconf_fn("SC_PHYS_PAGES"))
            if total_gib is None and page_size > 0 and phys_pages > 0:
                total_gib = (page_size * phys_pages) / gib

    if (
        sys.platform == "darwin"
        and avail_gib is None
        and page_size > 0
        and _DARWIN_LIBC is not None
    ):
        with suppress(OSError, AttributeError, ValueError, TypeError):
            host_port = int(_DARWIN_LIBC.mach_host_self())
            if host_port:
                try:
                    vm_stat = _DarwinVmStatistics64()
                    word_count = ctypes.c_uint32(
                        ctypes.sizeof(_DarwinVmStatistics64) // ctypes.sizeof(ctypes.c_uint32)
                    )
                    if (
                        _DARWIN_LIBC.host_statistics64(
                            host_port,
                            _DARWIN_HOST_VM_INFO64,
                            ctypes.byref(vm_stat),
                            ctypes.byref(word_count),
                        )
                        == 0
                    ):
                        reclaimable = max(
                            0,
                            int(vm_stat.free_count)
                            + int(vm_stat.inactive_count)
                            + int(vm_stat.purgeable_count),
                        )
                        if reclaimable > 0:
                            cand_avail = (reclaimable * page_size) / gib
                            avail_gib = (
                                min(total_gib, cand_avail) if total_gib is not None else cand_avail
                            )
                finally:
                    if _DARWIN_TASK_SELF:
                        _DARWIN_LIBC.mach_port_deallocate(_DARWIN_TASK_SELF, host_port)

    if sys.platform == "win32":
        with suppress(OSError, AttributeError, ValueError, TypeError):

            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            mem_stat = _MemoryStatusEx()
            mem_stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            windll = getattr(ctypes, "windll", None)
            if (
                windll is not None
                and windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem_stat))
                and mem_stat.ullTotalPhys > 0
            ):
                total_gib = float(mem_stat.ullTotalPhys) / gib
                avail_gib = float(mem_stat.ullAvailPhys) / gib
    return (total_gib, avail_gib)


def _detect_host_gpus() -> str:
    """Detect installed NVIDIA or AMD Instinct GPUs from `/proc` or `/sys` without subprocesses."""
    models: list[str] = []
    nvidia_dir = Path("/proc/driver/nvidia/gpus")
    if nvidia_dir.is_dir():
        with suppress(OSError):
            for entry in sorted(nvidia_dir.iterdir()):
                info_file = entry / "information"
                if not info_file.is_file():
                    continue
                for raw_line in info_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if raw_line.startswith("Model:"):
                        model = " ".join(raw_line.partition(":")[2].split())
                        if model:
                            models.append(model)
                        break
    if not models:
        kfd_nodes = Path("/sys/class/kfd/kfd/topology/nodes")
        if kfd_nodes.is_dir():
            with suppress(OSError):
                for node_dir in sorted(kfd_nodes.iterdir()):
                    props_file = node_dir / "properties"
                    if not props_file.is_file():
                        continue
                    simd_count = 0
                    mkt_name = ""
                    for raw_line in props_file.read_text(
                        encoding="utf-8", errors="ignore"
                    ).splitlines():
                        parts = raw_line.split(None, 1)
                        if len(parts) != 2:
                            continue
                        if parts[0] == "simd_count":
                            with suppress(ValueError):
                                simd_count = int(parts[1].strip())
                        elif parts[0] == "marketing_name":
                            mkt_name = " ".join(parts[1].split())
                    if simd_count > 0:
                        models.append(mkt_name or "AMD GPU")
    if not models:
        return ""
    counts: dict[str, int] = {}
    for name in models:
        counts[name] = counts.get(name, 0) + 1
    return ", ".join(f"{cnt}× {name}" for name, cnt in counts.items())


def _read_linux_boot_time_seconds() -> float | None:
    """Parse `btime` epoch seconds from `/proc/stat` on Linux hosts."""
    proc_global_stat = Path("/proc/stat")
    if not proc_global_stat.is_file():
        return None
    with suppress(OSError, ValueError):
        for raw_line in proc_global_stat.read_text(encoding="utf-8", errors="replace").splitlines():
            if raw_line.startswith("btime "):
                tokens = raw_line.split()
                if len(tokens) >= 2:
                    return float(tokens[1])
    return None


def _remote_uv_forersi_bin_dirs() -> list[Path]:
    """Return candidate `uv/tools/forersi/<bin|Scripts>` directories on this remote host."""
    tool_bin_subdir = "Scripts" if os.name == "nt" else "bin"
    home_dir = safe_home_directory()
    directories: list[Path] = []
    if uv_tool_dir := os.environ.get("UV_TOOL_DIR"):
        directories.append(Path(uv_tool_dir) / "forersi" / tool_bin_subdir)
    if os.name == "nt":
        if appdata := os.environ.get("APPDATA"):
            directories.append(Path(appdata) / "uv" / "tools" / "forersi" / "Scripts")
        if home_dir is not None:
            directories.append(
                home_dir / "AppData" / "Roaming" / "uv" / "tools" / "forersi" / "Scripts"
            )
    else:
        if xdg_data_home := os.environ.get("XDG_DATA_HOME"):
            directories.append(Path(xdg_data_home) / "uv" / "tools" / "forersi" / "bin")
        if home_dir is not None:
            directories.append(home_dir / ".local" / "share" / "uv" / "tools" / "forersi" / "bin")
    return directories


def _discover_remote_forersi_python_uncached() -> str:
    """Locate the Python interpreter for remote `forersi` across `uv` tool dirs and `$PATH`."""
    cli_path = _discover_remote_forersi_executable()
    python_name = "python.exe" if os.name == "nt" else "python"
    if os.name == "nt":
        windows_candidates: list[Path] = []
        if cli_path is not None:
            windows_candidates.append(cli_path.with_name(python_name))
            windows_candidates.append(cli_path.parent.parent / "Scripts" / python_name)
        windows_candidates.extend(
            bin_dir / python_name for bin_dir in _remote_uv_forersi_bin_dirs()
        )
        for candidate in windows_candidates:
            if candidate.is_file():
                return str(candidate)
        return sys.executable

    if cli_path is not None:
        with suppress(OSError):
            with cli_path.open("rb") as handle:
                header_bytes = handle.read(1024)
            interpreter = _extract_shebang_python_interpreter(header_bytes)
            if interpreter is not None and Path(interpreter).is_file():
                return interpreter
        for sibling_name in ("python", "python3"):
            sibling_python = cli_path.with_name(sibling_name)
            if sibling_python.is_file():
                return str(sibling_python)
    for bin_dir in _remote_uv_forersi_bin_dirs():
        candidate = bin_dir / python_name
        if candidate.is_file():
            return str(candidate)
    return sys.executable


def _extract_shebang_python_interpreter(header_bytes: bytes) -> str | None:
    """Extract a Python executable path from a POSIX `#!` line or `#!/bin/sh` `exec` trampoline."""
    if not header_bytes.startswith(b"#!"):
        return None
    lines = header_bytes.decode("utf-8", errors="replace").splitlines()
    if not lines:
        return None
    shebang_line = lines[0][2:].strip()
    try:
        shebang_tokens = shlex.split(shebang_line)
    except ValueError:
        shebang_tokens = shebang_line.split()
    if not shebang_tokens:
        return None

    candidate: str | None = None
    first_name = Path(shebang_tokens[0]).name.lower()
    if first_name == "env":
        for token in shebang_tokens[1:]:
            if not token.startswith("-") and "=" not in token:
                candidate = token
                break
    elif first_name in ("sh", "dash", "bash"):
        for raw_line in lines[1:6]:
            stripped = raw_line.strip()
            if "exec" not in stripped:
                continue
            try:
                exec_tokens = shlex.split(stripped)
            except ValueError:
                continue
            if len(exec_tokens) >= 2 and exec_tokens[0] == "exec":
                candidate = exec_tokens[1]
                break
    else:
        candidate = shebang_tokens[0]

    if candidate and "python" in Path(candidate).name.lower():
        return candidate
    return None
