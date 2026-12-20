# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Terminal-pane registration and embedded entry point for the `Work progress` viewer."""

import os
import sys
import time
import zipfile
from pathlib import Path

from loguru import logger

from forersi.config import Config
from forersi.sessions.manager import get_workflow_session_directory
from forersi.utils.terminal import ensure_terminal_pane

__all__ = [
    "RESUMABLE_STATES",
    "ensure_work_progress_pane",
    "run_embedded_page",
]

RESUMABLE_STATES = frozenset({"stopped", "completed", "failed", "interrupted"})


async def ensure_work_progress_pane(session_name: str, archive: Path | None) -> str:
    """Create or reuse the session's `Work progress` pane and return its `workspace_id`.

    Called by `TuiRunner.prepare()`. Runs Python with `-P` (`sys.flags.safe_path`) so user-site
    packages remain importable without prepending the project's working directory to `sys.path`,
    using `archive` (`work-progress-runtime/`) on macOS when provided by `prepare_progress_runtime()`.
    """
    from forersi.workflow_runtimes.task_state import read_task_stop
    from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

    entry = [str(archive)] if archive is not None else ["-m", __name__]
    cwd = archive.parent if archive is not None else Path.cwd()
    session_dir = get_workflow_session_directory(session_name)
    workflow = WorkflowRunner.read_workflow_session(session_dir)
    state = str(workflow.get("state")) if workflow is not None else ""
    task_stop = read_task_stop(session_dir)
    has_task_stop = task_stop is not None
    can_resume = state in RESUMABLE_STATES
    can_pause = state == "running" and not has_task_stop
    can_finish = (task_stop is None or task_stop.is_budget_limit) and state in {
        "running",
        "stopped",
        "failed",
        "interrupted",
    }
    pane = await ensure_terminal_pane(
        session_name,
        key=Config.WORK_PROGRESS_PANE_KEY,
        working_directory=cwd,
        label=Config.WORK_PROGRESS_LABEL,
        tokens={
            "forersi_view": "progress",
            "forersi_session_dir": str(session_dir),
            "forersi_can_resume": "1" if can_resume else "0",
            "forersi_can_pause": "1" if can_pause else "0",
            "forersi_can_finish": "1" if can_finish else "0",
        },
        command=[sys.executable, "-P", *entry, session_name],
        environment={"PYTHONPATH": str(archive)} if archive is not None else None,
    )
    return pane["workspace_id"]


def run_embedded_page() -> None:
    """Run `WorkProgressApp` inside a ForeRSI terminal pane.

    Invoked either via `python -P -m forersi.ui.tui.work_progress.work_progress_runner ...`
    or from the macOS `work-progress-runtime` `__main__.py` bootstrap. Clears
    `TEXTUAL_ALLOW_SIGNALS` so `Ctrl+C` is handled by the enclosing ForeRSI terminal client.
    """
    import sqlite3

    from pydantic import ValidationError

    from forersi.__main__ import configure_utf8_stdio
    from forersi.ui.tui.work_progress.app import WorkProgressApp
    from forersi.ui.tui.work_progress.work_progress_runtime import resolve_active_progress_runtime

    configure_utf8_stdio()
    (session_name,) = sys.argv[1:]
    os.environ.pop("TEXTUAL_ALLOW_SIGNALS", None)
    session_dir = get_workflow_session_directory(session_name)
    entry_path = resolve_active_progress_runtime()
    while True:
        try:
            app = WorkProgressApp(session_dir)
            result = app.run()
        except (ValidationError, sqlite3.Error, ValueError, KeyError, IndexError):
            logger.exception(
                "Session {!r} uses an incompatible or corrupted format; stopping viewer.",
                session_name,
            )
            break
        except Exception:
            logger.exception("Work progress viewer crashed; restarting in place.")
            time.sleep(1.0)
            if is_valid_runtime_entry(entry_path):
                ensure_runtime_entry_pythonpath(entry_path)
                os.execv(sys.executable, [sys.executable, "-P", *sys.argv])
            continue
        if result == "reload" or app.return_code not in (None, 0):
            if app.return_code not in (None, 0):
                logger.warning(
                    "Work progress viewer exited with return_code={}; restarting in place.",
                    app.return_code,
                )
                time.sleep(0.5)
            if entry_path is None or is_valid_runtime_entry(entry_path):
                ensure_runtime_entry_pythonpath(entry_path)
                os.execv(sys.executable, [sys.executable, "-P", *sys.argv])
            time.sleep(0.3)
            continue
        break


def is_valid_runtime_entry(entry_path: Path | None) -> bool:
    """Return `True` when `entry_path` is a runnable `work-progress-runtime` directory or `.pyz`."""
    if entry_path is None:
        return False
    if entry_path.is_dir():
        return (entry_path / "__main__.py").is_file()
    return entry_path.is_file() and zipfile.is_zipfile(entry_path)


def ensure_runtime_entry_pythonpath(entry_path: Path | None) -> None:
    """Prepend `entry_path` onto `PYTHONPATH` so `sitecustomize.py` strips editable roots before `site.main()`."""
    if entry_path is None or not entry_path.is_dir():
        return
    entry_str = str(entry_path.resolve())
    existing = [
        item
        for item in os.environ.get("PYTHONPATH", "").split(os.pathsep)
        if item and item != entry_str and not item.endswith(".pyz")
    ]
    os.environ["PYTHONPATH"] = os.pathsep.join([entry_str, *existing])


if __name__ == "__main__":
    run_embedded_page()
