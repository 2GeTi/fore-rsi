# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Zero-subprocess host OS, CPU, RAM, GPU, load, and disk telemetry sampler.

Single stdlib-only source of truth shared by local TUI views and the remote SSH responder
(bundled inline into stdin when streaming over `ssh -T`), avoiding subprocess forks on
Linux, macOS, and Windows.
"""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import sys
from contextlib import suppress
from pathlib import Path
from typing import Any

__all__ = ["sample_host_resources"]

_DARWIN_HOST_VM_INFO64 = 4
_DARWIN_LIBC: Any = None
_DARWIN_TASK_SELF: int = 0


class _DarwinVmStatistics64(ctypes.Structure):
    """XNU `<mach/vm_statistics.h>` `struct vm_statistics64` rev1 layout (38 uint32 words)."""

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


def sample_host_resources(target_path: Path) -> dict[str, object]:
    """Sample OS, CPU cores, 1-minute load, RAM, GPUs, and disk headroom without subprocesses."""
    sys_name = platform.system()
    os_label = "macOS" if sys_name == "Darwin" else (sys_name or "Host")
    os_arch = f"{os_label} {platform.machine() or ''}".strip()
    cpu_cores = max(1, os.cpu_count() or 1)

    load_1m: float | None = None
    getloadavg_fn = getattr(os, "getloadavg", None)
    if callable(getloadavg_fn):
        with suppress(OSError):
            load_tuple = getloadavg_fn()
            if isinstance(load_tuple, tuple) and load_tuple:
                load_1m = round(float(load_tuple[0]), 1)

    ram_total_raw, ram_avail_raw = _detect_ram_gib()
    disk_free_gib = disk_total_gib = disk_used_pct = 0.0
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
        "ram_total_gib": round(ram_total_raw, 1) if ram_total_raw is not None else None,
        "ram_available_gib": round(ram_avail_raw, 1) if ram_avail_raw is not None else None,
        "gpu_summary": _detect_host_gpus(),
        "disk_free_gib": disk_free_gib,
        "disk_total_gib": disk_total_gib,
        "disk_used_pct": disk_used_pct,
    }


def _detect_ram_gib() -> tuple[float | None, float | None]:
    """Detect `(total_gib, available_gib)` physical RAM via `/proc`, Mach VM, or Win32."""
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
    """Detect NVIDIA or AMD Instinct GPUs from `/proc` or `/sys` without spawning tools."""
    models: list[str] = []
    nvidia_dir = Path("/proc/driver/nvidia/gpus")
    if nvidia_dir.is_dir():
        with suppress(OSError):
            for entry in sorted(nvidia_dir.iterdir()):
                info_file = entry / "information"
                if not info_file.is_file():
                    continue
                for line in info_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.startswith("Model:"):
                        model = " ".join(line.partition(":")[2].split())
                        if model:
                            models.append(model)
                        break
    if not models:
        kfd_nodes = Path("/sys/class/kfd/kfd/topology/nodes")
        if kfd_nodes.is_dir():
            with suppress(OSError):
                for node_dir in sorted(kfd_nodes.iterdir()):
                    props = node_dir / "properties"
                    if not props.is_file():
                        continue
                    simd_count = 0
                    mkt_name = ""
                    for line in props.read_text(encoding="utf-8", errors="ignore").splitlines():
                        parts = line.split(None, 1)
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
