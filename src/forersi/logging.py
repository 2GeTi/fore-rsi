# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Configure Loguru process diagnostics and bridge standard-library `logging` records."""

from __future__ import annotations

import inspect
import logging as stdlib_logging
import os
import sys
from contextlib import suppress
from pathlib import Path
from typing import Any

from loguru import logger

from forersi.config import LoggingConfig
from forersi.utils.paths import safe_expanduser

__all__ = [
    "setup_logging",
]


class InterceptHandler(stdlib_logging.Handler):
    """Forward standard-library `logging` records (Uvicorn, httpx, MCP) into Loguru."""

    def emit(self, record: stdlib_logging.LogRecord) -> None:
        """Unwind standard `logging` wrapper frames and emit the record with its caller location."""
        try:
            level: str | int = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno

        frame, depth = inspect.currentframe(), 0
        while frame is not None:
            filename = frame.f_code.co_filename
            is_logging = filename == stdlib_logging.__file__
            is_import = "importlib" in filename and "_bootstrap" in filename
            if depth > 0 and not (is_logging or is_import):
                break
            frame = frame.f_back
            depth += 1

        logger.patch(lambda event: event.update(name=record.name)).opt(
            depth=depth,
            exception=record.exc_info,
        ).log(level, record.getMessage())


def _private_log_opener(path: str, flags: int) -> int:
    """Open log files with owner-only `0o600` permissions on POSIX."""
    fd = os.open(path, flags, 0o600)
    fchmod = getattr(os, "fchmod", None)
    if fchmod is not None:
        with suppress(OSError):
            fchmod(fd, 0o600)
    return fd


def setup_logging(config: LoggingConfig, *, interactive_log: Path | None = None) -> None:
    """Configure Loguru sinks and standard-library logging forwarding for the current process.

    Called once at startup by `main` (foreground commands) or `sessions.host` (detached
    workflow host). When `interactive_log` is supplied, diagnostics go only to the session
    log file rather than stderr so background host logs never write over the TUI screen.
    """
    settings = {
        "level": config.level,
        "format": (
            "{time:YYYY-MM-DD HH:mm:ss.SSS Z} | {level: <8} | "
            "{process.id} | {name}:{line} | {message}"
        ),
        "serialize": config.format == "json",
        "colorize": False,
        "backtrace": False,
        "diagnose": False,
        "enqueue": False,
    }
    handlers: list[Any] = [{**settings, "sink": sys.stderr}] if interactive_log is None else []
    log_file = config.file or interactive_log
    if log_file is not None:
        # Escape braces so literal directory names are not parsed as Loguru format tokens.
        filename = str(safe_expanduser(log_file)).replace("{", "{{").replace("}", "}}")
        handlers.append(
            {
                **settings,
                "sink": filename,
                "encoding": "utf-8",
                "opener": _private_log_opener,
                "rotation": "64 MB",
                "retention": 5,
            }
        )

    logger.configure(handlers=handlers)
    stdlib_logging.basicConfig(
        handlers=[InterceptHandler()],
        level=logger.level(config.level).no,
        force=True,
    )
