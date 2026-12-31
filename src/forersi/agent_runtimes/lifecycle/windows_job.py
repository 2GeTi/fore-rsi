# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Win32 process containment for headless CLI runs."""

import ctypes
import sys
from collections.abc import Generator
from contextlib import contextmanager, suppress
from ctypes import wintypes
from typing import Any

import psutil

__all__ = ["CREATE_SUSPENDED", "WindowsProcessJob"]

CREATE_SUSPENDED = 0x00000004
PROCESS_TERMINATE = 0x0001
PROCESS_SET_QUOTA = 0x0100
THREAD_SUSPEND_RESUME = 0x0002
JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
JOB_OBJECT_LIMIT_BREAKAWAY_OK = 0x00000800
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
RESUME_THREAD_FAILED = 0xFFFFFFFF


class JobBasicLimits(ctypes.Structure):
    """Win32 JOBOBJECT_BASIC_LIMIT_INFORMATION layout."""

    _fields_ = [
        ("process_time_limit", ctypes.c_int64),
        ("job_time_limit", ctypes.c_int64),
        ("flags", wintypes.DWORD),
        ("min_working_set", ctypes.c_size_t),
        ("max_working_set", ctypes.c_size_t),
        ("active_process_limit", wintypes.DWORD),
        ("affinity", ctypes.c_size_t),
        ("priority_class", wintypes.DWORD),
        ("scheduling_class", wintypes.DWORD),
    ]


class JobExtendedLimits(ctypes.Structure):
    """Win32 JOBOBJECT_EXTENDED_LIMIT_INFORMATION layout, including IO_COUNTERS."""

    _fields_ = [
        ("basic_limits", JobBasicLimits),
        ("io_counters", ctypes.c_uint64 * 6),
        ("process_memory_limit", ctypes.c_size_t),
        ("job_memory_limit", ctypes.c_size_t),
        ("peak_process_memory", ctypes.c_size_t),
        ("peak_job_memory", ctypes.c_size_t),
    ]


class WindowsProcessJob:
    """Own a kill-on-close job for one headless invocation and its descendants."""

    handle: int | None = None

    def __init__(self) -> None:
        """Create a Win32 kill-on-close Job Object that allows explicit breakaway eval workers."""
        self.handle = None
        if sys.platform != "win32":
            raise OSError("WindowsProcessJob is only supported on Windows.")
        limits = JobExtendedLimits()
        limits.basic_limits.flags = (
            JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_BREAKAWAY_OK
        )
        self.handle = kernel32.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        if not kernel32.SetInformationJobObject(
            self.handle,
            JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(limits),
            ctypes.sizeof(limits),
        ):
            error = ctypes.WinError(ctypes.get_last_error())
            self.close()
            raise error

    def assign_and_resume(self, pid: int) -> None:
        """Release the suspended CLI only after its process tree is contained in the job."""
        if sys.platform != "win32":
            raise OSError("WindowsProcessJob is only supported on Windows.")
        with owned_handle(
            kernel32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, False, pid)
        ) as process:
            if not kernel32.AssignProcessToJobObject(self.handle, process):
                raise ctypes.WinError(ctypes.get_last_error())
            threads = psutil.Process(pid).threads()
            if len(threads) != 1:
                raise OSError(
                    f"Expected one primary thread in suspended headless CLI process {pid}."
                )
            with owned_handle(
                kernel32.OpenThread(THREAD_SUSPEND_RESUME, False, threads[0].id)
            ) as thread:
                if kernel32.ResumeThread(thread) == RESUME_THREAD_FAILED:
                    raise ctypes.WinError(ctypes.get_last_error())

    def close(self) -> None:
        """Release the job handle and terminate any members still running."""
        if sys.platform != "win32":
            return
        handle = self.handle
        self.handle = None
        if handle and not kernel32.CloseHandle(handle):
            raise ctypes.WinError(ctypes.get_last_error())

    def __del__(self) -> None:
        """Best-effort fallback releasing a leaked Win32 job handle on garbage collection."""
        if sys.platform != "win32":
            return
        handle = getattr(self, "handle", None)
        self.handle = None
        if handle and kernel32 is not None and suppress is not None:
            with suppress(OSError, AttributeError, TypeError):
                kernel32.CloseHandle(handle)


@contextmanager
def owned_handle(handle: int | None) -> Generator[int]:
    """Check a Win32 handle returned by a process or thread open and release it on exit."""
    if sys.platform != "win32":
        raise OSError("WindowsProcessJob is only supported on Windows.")
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        yield handle
    finally:
        kernel32.CloseHandle(handle)


kernel32: Any = None
if sys.platform == "win32":
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = (
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    )
    kernel32.SetInformationJobObject.restype = wintypes.BOOL
    kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel32.OpenThread.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel32.OpenThread.restype = wintypes.HANDLE
    kernel32.ResumeThread.argtypes = (wintypes.HANDLE,)
    kernel32.ResumeThread.restype = wintypes.DWORD
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel32.CloseHandle.restype = wintypes.BOOL
