# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Terminal-pane registration and embedded entry point for the `Work progress` viewer."""

import os
import sys
from pathlib import Path

from fore_rsi.config import Config
from fore_rsi.sessions.manager import get_workflow_session_directory
from fore_rsi.utils.terminal import ensure_terminal_pane


async def ensure_work_progress_pane(session_name: str, archive: Path | None) -> str:
    """Create or reuse the session's `Work progress` pane and return its `workspace_id`.

    Called by `TuiRunner.prepare()`. Runs Python with `-P` (`sys.flags.safe_path`) so user-site
    packages remain importable without prepending the project's working directory to `sys.path`,
    using `archive` (`.pyz`) on macOS when provided by `prepare_progress_runtime()`.
    """
    entry = [str(archive)] if archive is not None else ["-m", __name__]
    pane = await ensure_terminal_pane(
        session_name,
        key=Config.WORK_PROGRESS_PANE_KEY,
        working_directory=Path.cwd(),
        label=Config.WORK_PROGRESS_LABEL,
        tokens={"fore_rsi_view": "progress"},
        command=[sys.executable, "-P", *entry, session_name],
    )
    return pane["workspace_id"]


def run_embedded_page() -> None:
    """Resolve `session_name`'s workflow directory and run `WorkProgressApp` inside the pane.

    Invoked either via `python -P -m fore_rsi.ui.tui.work_progress.work_progress_runner <session>`
    or from the macOS `work-progress-pane.pyz` `__main__.py` bootstrap. Clears
    `TEXTUAL_ALLOW_SIGNALS` so `Ctrl+C` is handled by the enclosing ForeRSI terminal client.
    """
    from fore_rsi.ui.tui.work_progress.app import WorkProgressApp

    (session_name,) = sys.argv[1:]
    os.environ.pop("TEXTUAL_ALLOW_SIGNALS", None)
    WorkProgressApp(get_workflow_session_directory(session_name)).run()


if __name__ == "__main__":
    run_embedded_page()
