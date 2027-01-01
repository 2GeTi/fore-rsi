# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Terminal-pane registration and embedded entry point for the `Work progress` viewer."""

from __future__ import annotations

import atexit
import os
import signal
import sys
import time
from contextlib import suppress
from pathlib import Path

import psutil
from loguru import logger

from forersi.config import Config, user_state_dir
from forersi.sessions.manager import get_workflow_session_directory
from forersi.utils.paths import write_private_text
from forersi.utils.process import process_create_time
from forersi.utils.terminal import ensure_terminal_pane, terminal_socket_path

__all__ = [
    "enclosing_viewer_pane_alive",
    "ensure_work_progress_pane",
    "run_embedded_page",
]

RESUMABLE_STATES = frozenset({"stopped", "completed", "failed", "interrupted"})
_VIEWER_INSTANCE_FILENAME = ".work-progress-viewer.pid"
_SHUTDOWN_SIGNAL_RECEIVED = False


async def ensure_work_progress_pane(session_name: str, archive: Path | None) -> str:
    """Create or reuse the session's `Work progress` pane and return its `workspace_id`."""
    from forersi.config import read_ui_language, ui_language_path
    from forersi.ui.tui.work_progress.panels.sidebar_controls import format_sidebar_workflow_status
    from forersi.ui.tui.work_progress.session.pause_recovery import (
        diagnose_session_pause,
        resolve_sidebar_budget_attention,
    )
    from forersi.workflow_runtimes.exploration_pool.task_state import read_task_stop
    from forersi.workflow_runtimes.types import WorkflowState
    from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

    entry = [str(archive)] if archive is not None else ["-m", __name__]
    session_dir = get_workflow_session_directory(session_name).resolve()
    wf = WorkflowRunner.read_workflow_session(session_dir)
    state = str(wf.get("state")) if wf is not None else ""
    wf_state = WorkflowState(state) if state in {s.value for s in WorkflowState} else None
    stop_reason = str(wf.get("stop_reason")) if wf and wf.get("stop_reason") else None
    raw_stopping = wf.get("stopping_mode") if wf else None
    stopping_mode: str | None = (
        raw_stopping
        if wf_state == WorkflowState.RUNNING
        and isinstance(raw_stopping, str)
        and raw_stopping in ("pause", "finish")
        else None
    )
    stop = read_task_stop(session_dir)
    diag = diagnose_session_pause(
        session_dir,
        state_value=state or None,
        stop_reason=stop_reason,
        task_stop=stop,
        language=read_ui_language(ui_language_path()),
    )
    workflow_status = format_sidebar_workflow_status(
        workflow_state=wf_state,
        task_stop=stop,
        stopping_mode=stopping_mode,
        pause_diagnostic=diag,
    )
    budget_attention = resolve_sidebar_budget_attention(
        root_diag=diag,
        child_diag=None,
        quota_notices=(),
    )
    can_resume = stopping_mode is None and (
        state in RESUMABLE_STATES
        or (state == "running" and stop is not None and stop.is_budget_limit)
    )
    can_pause = state == "running" and stop is None and stopping_mode is None
    can_finish = (
        stopping_mode is None
        and (stop is None or stop.is_budget_limit)
        and state in {"running", "stopped", "failed", "interrupted"}
    )
    pane_env: dict[str, str | None] = {
        "HERDR_SESSION": session_name,
        **({"PYTHONPATH": str(archive)} if archive is not None else {}),
    }
    pane = await ensure_terminal_pane(
        session_name,
        key=Config.WORK_PROGRESS_PANE_KEY,
        working_directory=(archive.parent if archive is not None else Path.cwd()),
        label=Config.WORK_PROGRESS_LABEL,
        tokens={
            "forersi_view": "progress",
            "forersi_session_dir": str(session_dir),
            "forersi_root_session_dir": str(session_dir),
            "forersi_workflow_status": workflow_status,
            "forersi_budget_attention": budget_attention,
            "forersi_can_resume": "1" if can_resume else "0",
            "forersi_can_pause": "1" if can_pause else "0",
            "forersi_can_finish": "1" if can_finish else "0",
        },
        command=[sys.executable, "-P", *entry, session_name],
        environment=pane_env,
    )
    return pane["workspace_id"]


def enclosing_viewer_pane_alive(
    session_name: str, initial_ppid: int, *, in_managed_pane: bool = True, require_tty: bool = False
) -> bool:
    """Return `True` while the owning terminal server, PTY, and single-viewer lock stay valid."""
    from forersi.ui.tui.tui_runner import active_terminal_session_name

    if require_tty and not (os.isatty(0) and os.isatty(1)):
        return False
    if not in_managed_pane:
        return True
    if initial_ppid > 1 and os.getppid() != initial_ppid:
        return False
    hs = active_terminal_session_name(session_name)
    if os.name != "nt" and not terminal_socket_path(hs).exists():
        return False
    owner = _read_viewer_owner(user_state_dir() / "sessions" / hs / _VIEWER_INSTANCE_FILENAME)
    return owner is None or owner[0] == os.getpid()


def run_embedded_page() -> None:
    """Run `WorkProgressApp` inside a ForeRSI terminal pane with strict single-instance lifecycle."""
    import sqlite3

    from pydantic import ValidationError

    from forersi.__main__ import configure_utf8_stdio
    from forersi.ui.tui.tui_runner import active_terminal_session_name, inside_forersi_pane
    from forersi.ui.tui.work_progress.app import WorkProgressApp
    from forersi.ui.tui.work_progress.runtime import resolve_active_progress_runtime

    configure_utf8_stdio()
    (session_name,) = sys.argv[1:]
    os.environ.pop("TEXTUAL_ALLOW_SIGNALS", None)

    def _on_shutdown(_signum: int, _frame: object) -> None:
        global _SHUTDOWN_SIGNAL_RECEIVED
        _SHUTDOWN_SIGNAL_RECEIVED = True
        raise SystemExit(0)

    for sig in (signal.SIGTERM, *([signal.SIGHUP] if hasattr(signal, "SIGHUP") else [])):
        with suppress(OSError, ValueError):
            signal.signal(sig, _on_shutdown)

    initial_ppid, had_tty, in_pane = (
        os.getppid(),
        (os.isatty(0) and os.isatty(1)),
        inside_forersi_pane(),
    )
    if in_pane:
        pid_file = _claim_viewer_instance(active_terminal_session_name(session_name))
        atexit.register(
            lambda: (
                pid_file.unlink(missing_ok=True)
                if (_read_viewer_owner(pid_file) or (os.getpid(),))[0] == os.getpid()
                else None
            )
        )

    def _alive() -> bool:
        return not _SHUTDOWN_SIGNAL_RECEIVED and enclosing_viewer_pane_alive(
            session_name, initial_ppid, in_managed_pane=in_pane, require_tty=had_tty
        )

    session_dir, entry = (
        get_workflow_session_directory(session_name),
        resolve_active_progress_runtime(),
    )
    while _alive():
        try:
            app = WorkProgressApp(session_dir)
            result = app.run()
        except SystemExit:
            break
        except (ValidationError, sqlite3.Error, ValueError, KeyError, IndexError):
            logger.exception(
                "Session {!r} uses an incompatible or corrupted format; stopping viewer.",
                session_name,
            )
            break
        except Exception:
            if not _alive():
                break
            logger.exception("Work progress viewer crashed; restarting in place.")
            time.sleep(1.0)
            if _alive() and is_valid_runtime_entry(entry):
                ensure_runtime_entry_pythonpath(entry)
                os.execv(sys.executable, [sys.executable, "-P", *sys.argv])
            continue
        if not _alive():
            break
        if result == "reload" or app.return_code not in (None, 0):
            if app.return_code not in (None, 0):
                logger.warning(
                    "Work progress viewer exited with return_code={}; restarting in place.",
                    app.return_code,
                )
                time.sleep(0.5)
                if not _alive():
                    break
            if entry is None or is_valid_runtime_entry(entry):
                ensure_runtime_entry_pythonpath(entry)
                os.execv(sys.executable, [sys.executable, "-P", *sys.argv])
            time.sleep(0.3)
            continue
        break


def _read_viewer_owner(record_path: Path) -> tuple[int, float] | None:
    with suppress(OSError, ValueError, IndexError):
        parts = record_path.read_text(encoding="utf-8").split()
        if (pid := int(parts[0])) > 0:
            return (pid, float(parts[1]) if len(parts) > 1 else 0.0)
    return None


def _is_viewer_process(proc: psutil.Process) -> bool:
    with suppress(psutil.Error, OSError):
        return any(
            (
                "work-progress-runtime" in a
                or "work_progress.runner" in a
                or "work_progress_runner" in a
            )
            for a in proc.cmdline()
        )
    return False


def _claim_viewer_instance(herdr_session: str) -> Path:
    record_path = user_state_dir() / "sessions" / herdr_session / _VIEWER_INSTANCE_FILENAME
    my_pid = os.getpid()
    if (prior := _read_viewer_owner(record_path)) is not None and prior[0] != my_pid:
        with suppress(psutil.Error, OSError):
            proc = psutil.Process(prior[0])
            if _is_viewer_process(proc) and (
                prior[1] <= 0.0 or abs(process_create_time(proc) - prior[1]) <= 2.0
            ):
                proc.terminate()
                _, alive = psutil.wait_procs([proc], timeout=0.3)
                for p in alive:
                    p.kill()
    my_ctime = 0.0
    with suppress(psutil.Error, OSError):
        my_ctime = process_create_time(psutil.Process(my_pid))
    with suppress(OSError):
        record_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        write_private_text(record_path, f"{my_pid} {my_ctime:.6f}\n")
    return record_path


def is_valid_runtime_entry(entry_path: Path | None) -> bool:
    return entry_path is not None and entry_path.is_dir() and (entry_path / "__main__.py").is_file()


def ensure_runtime_entry_pythonpath(entry_path: Path | None) -> None:
    if entry_path is None or not entry_path.is_dir():
        return
    es = str(entry_path.resolve())
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [es, *(x for x in os.environ.get("PYTHONPATH", "").split(os.pathsep) if x and x != es)]
    )


if __name__ == "__main__":
    run_embedded_page()
