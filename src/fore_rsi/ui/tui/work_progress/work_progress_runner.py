# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Terminal-pane registration and embedded entry point for the `Work progress` viewer."""

import os
import sys
import time
import zipfile
from pathlib import Path

from loguru import logger

from fore_rsi.config import Config
from fore_rsi.sessions.manager import get_workflow_session_directory
from fore_rsi.utils.terminal import ensure_terminal_pane

RESUMABLE_STATES = frozenset({"stopped", "completed", "failed", "interrupted"})


async def ensure_work_progress_pane(session_name: str, archive: Path | None) -> str:
    """Create or reuse the session's `Work progress` pane and return its `workspace_id`.

    Called by `TuiRunner.prepare()`. Runs Python with `-P` (`sys.flags.safe_path`) so user-site
    packages remain importable without prepending the project's working directory to `sys.path`,
    using `archive` (`.pyz`) on macOS when provided by `prepare_progress_runtime()`.
    """
    from fore_rsi.workflow_runtimes.task import read_task_stop
    from fore_rsi.workflow_runtimes.workflow_runner import WorkflowRunner

    entry = [str(archive)] if archive is not None else ["-m", __name__]
    cwd = archive.parent if archive is not None else Path.cwd()
    session_dir = get_workflow_session_directory(session_name)
    workflow = WorkflowRunner.read_workflow_session(session_dir)
    state = str(workflow.get("state")) if workflow is not None else ""
    task_stop = read_task_stop(session_dir)
    has_task_stop = task_stop is not None
    can_resume = state in RESUMABLE_STATES
    can_pause = state == "running" and not has_task_stop
    can_finish = (
        task_stop is None or task_stop.is_budget_limit
    ) and state in {"running", "stopped", "failed", "interrupted"}
    pane = await ensure_terminal_pane(
        session_name,
        key=Config.WORK_PROGRESS_PANE_KEY,
        working_directory=cwd,
        label=Config.WORK_PROGRESS_LABEL,
        tokens={
            "fore_rsi_view": "progress",
            "fore_rsi_session_dir": str(session_dir),
            "fore_rsi_can_resume": "1" if can_resume else "0",
            "fore_rsi_can_pause": "1" if can_pause else "0",
            "fore_rsi_can_finish": "1" if can_finish else "0",
        },
        command=[sys.executable, "-P", *entry, session_name],
    )
    return pane["workspace_id"]


def run_embedded_page() -> None:
    """Run `WorkProgressApp` or a read-only `--transcript` member viewer inside a terminal pane.

    Invoked either via `python -P -m fore_rsi.ui.tui.work_progress.work_progress_runner ...`
    or from the macOS `work-progress-pane.pyz` `__main__.py` bootstrap. Clears
    `TEXTUAL_ALLOW_SIGNALS` so `Ctrl+C` is handled by the enclosing ForeRSI terminal client.
    """
    if len(sys.argv) == 5 and sys.argv[1] == "--transcript":
        from fore_rsi.agent_runtimes.saved_transcript import run_saved_transcript_pane

        _, _, session_name, workgroup_name, agent_name = sys.argv
        run_saved_transcript_pane(session_name, workgroup_name, agent_name)
        return

    from fore_rsi.ui.tui.work_progress.app import WorkProgressApp

    (session_name,) = sys.argv[1:]
    os.environ.pop("TEXTUAL_ALLOW_SIGNALS", None)
    session_dir = get_workflow_session_directory(session_name)
    entry_path = Path(sys.argv[0]) if sys.argv and sys.argv[0].endswith(".pyz") else None
    while True:
        try:
            result = WorkProgressApp(session_dir).run()
        except Exception:  # noqa: BLE001
            logger.exception("Work progress viewer crashed; restarting in place.")
            time.sleep(1.0)
            if entry_path is not None and entry_path.is_file() and zipfile.is_zipfile(entry_path):
                os.execv(sys.executable, [sys.executable, "-P", *sys.argv])
            continue
        if result == "reload":
            if entry_path is None or (entry_path.is_file() and zipfile.is_zipfile(entry_path)):
                os.execv(sys.executable, [sys.executable, "-P", *sys.argv])
            time.sleep(0.3)
            continue
        break


if __name__ == "__main__":
    run_embedded_page()
