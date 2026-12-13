# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Cross-platform background process flags and sleep-invariant PID creation timestamps."""

import os
import subprocess
import sys

import psutil

__all__ = ["BACKGROUND_PROCESS_FLAGS", "process_create_time"]

BACKGROUND_PROCESS_FLAGS = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def process_create_time(process: psutil.Process) -> float:
    """Return a sleep-invariant creation timestamp for `process`.

    On macOS, Darwin's `kinfo_proc` creation timestamp (`p_starttime`) is fixed at fork time,
    whereas `sysctl kern.boottime` advances across laptop sleep/wake cycles. `psutil` captures
    `INIT_BOOT_TIME` once at import time and adds `boot_time() - INIT_BOOT_TIME` inside
    `Process.create_time()`, causing long-lived viewers or hosts started before sleep to compute a
    shifted timestamp that mismatches `runtime/workflow.json`. Reading `_proc.create_time(monotonic=True)`
    on Darwin returns the unadjusted kernel `p_starttime` directly.
    """
    if sys.platform == "darwin":
        raw_proc = getattr(process, "_proc", None)
        raw_create_time = getattr(raw_proc, "create_time", None)
        if callable(raw_create_time):
            try:
                return float(raw_create_time(monotonic=True))
            except TypeError:
                pass
    return float(process.create_time())
