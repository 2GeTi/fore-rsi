# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Cross-platform background process flags, drift-free PID timestamps, and unbounded line reads."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys

import psutil

__all__ = ["BACKGROUND_PROCESS_FLAGS", "process_create_time", "read_stream_line"]

BACKGROUND_PROCESS_FLAGS = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def process_create_time(process: psutil.Process) -> float:
    """Return an NTP- and sleep-invariant creation timestamp for `process`.

    On macOS, Darwin's `kinfo_proc` creation timestamp (`p_starttime`) is fixed at fork time,
    whereas `sysctl kern.boottime` shifts across background NTP clock adjustments (`timed`) and
    sleep/wake cycles. `psutil` captures `INIT_BOOT_TIME` once at import time and adds
    `boot_time() - INIT_BOOT_TIME` inside `Process.create_time()` whenever `abs(diff) >= 1`,
    causing long-lived viewers or hosts started before a `kern.boottime` shift to compute an
    offset timestamp that mismatches `runtime/workflow.json`. Reading
    `_proc.create_time(monotonic=True)` on Darwin returns the unadjusted kernel `p_starttime`
    directly.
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


async def read_stream_line(
    stream: asyncio.StreamReader,
    *,
    max_line_bytes: int | None = None,
) -> bytes:
    """Read one newline-terminated line from `stream` without `StreamReader.readline`'s 64 KiB cap.

    Drains `LimitOverrunError.consumed` prefix slices directly from `stream`'s internal buffer so
    arbitrarily large JSON-RPC / SSH sync lines succeed without discarding pipelined follow-up
    lines already buffered in `stream`.

    Read flow:
        loop `stream.readuntil(b"\\n")`
            +-- delimiter matched    --> enforce optional `max_line_bytes` --> return complete line
            +-- `LimitOverrunError`  --> `stream.read(consumed)` prefix --> accumulate & continue
            +-- `IncompleteReadError`--> return `b""` on clean EOF or final unterminated tail
    """
    chunks: list[bytes] = []
    accumulated_bytes = 0
    while True:
        try:
            tail_chunk = await stream.readuntil(b"\n")
            accumulated_bytes += len(tail_chunk)
            if max_line_bytes is not None and accumulated_bytes > max_line_bytes:
                raise RuntimeError(
                    f"Stream line exceeded {max_line_bytes} bytes without newline terminator."
                )
            if not chunks:
                return tail_chunk
            chunks.append(tail_chunk)
            return b"".join(chunks)
        except asyncio.IncompleteReadError as incomplete_error:
            if not chunks and not incomplete_error.partial:
                return b""
            chunks.append(incomplete_error.partial)
            accumulated_bytes += len(incomplete_error.partial)
            if max_line_bytes is not None and accumulated_bytes > max_line_bytes:
                raise RuntimeError(
                    f"Stream line exceeded {max_line_bytes} bytes before stream EOF."
                ) from None
            return b"".join(chunks)
        except asyncio.LimitOverrunError as overrun_error:
            prefix_chunk = await stream.read(overrun_error.consumed)
            if not prefix_chunk:
                return b"".join(chunks)
            chunks.append(prefix_chunk)
            accumulated_bytes += len(prefix_chunk)
            if max_line_bytes is not None and accumulated_bytes > max_line_bytes:
                raise RuntimeError(
                    f"Stream line exceeded {max_line_bytes} bytes without newline terminator."
                ) from None
