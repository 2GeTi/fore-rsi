# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Terminal-pane registration and embedded entry point for the `Work progress` viewer."""

from __future__ import annotations

import atexit
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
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
    "RESUMABLE_STATES",
    "enclosing_viewer_pane_alive",
    "ensure_work_progress_pane",
    "run_embedded_page",
]

RESUMABLE_STATES = frozenset({"stopped", "completed", "failed", "interrupted"})
_VIEWER_INSTANCE_FILENAME = ".work-progress-viewer.pid"
_WINDOWS_SUPERVISED_ENV = "FORERSI_VIEWER_SUPERVISED"
_WINDOWS_RELOAD_EXIT_CODE = 75
_SHUTDOWN_SIGNAL_RECEIVED = False
_PARENT_CREATE_TIMES: dict[int, float] = {}


async def ensure_work_progress_pane(session_name: str, archive: Path | None) -> str:
    """Create or reuse the session's `Work progress` pane and return its `workspace_id`."""
    from forersi.workflow_runtimes.exploration_pool.task_state import read_task_stop
    from forersi.workflow_runtimes.runtime.workflow_runner import WorkflowRunner

    entry = [str(archive)] if archive is not None else ["-m", __name__]
    cwd = archive.parent if archive is not None else Path.cwd()
    session_dir = get_workflow_session_directory(session_name).resolve()
    workflow = WorkflowRunner.read_workflow_session(session_dir)
    state = str(workflow.get("state")) if workflow is not None else ""
    task_stop = read_task_stop(session_dir)
    can_resume = state in RESUMABLE_STATES
    can_pause = state == "running" and task_stop is None
    can_finish = (task_stop is None or task_stop.is_budget_limit) and state in {
        "running",
        "stopped",
        "failed",
        "interrupted",
    }
    pane_env: dict[str, str | None] = {"HERDR_SESSION": session_name}
    if archive is not None:
        pane_env["PYTHONPATH"] = str(archive)
    pane = await ensure_terminal_pane(
        session_name,
        key=Config.WORK_PROGRESS_PANE_KEY,
        working_directory=cwd,
        label=Config.WORK_PROGRESS_LABEL,
        tokens={
            "forersi_view": "progress",
            "forersi_session_dir": str(session_dir),
            "forersi_root_session_dir": str(session_dir),
            "forersi_can_resume": "1" if can_resume else "0",
            "forersi_can_pause": "1" if can_pause else "0",
            "forersi_can_finish": "1" if can_finish else "0",
        },
        command=[sys.executable, "-P", *entry, session_name],
        environment=pane_env,
    )
    return pane["workspace_id"]


def _record_parent_create_time(ppid: int) -> float | None:
    """Cache the initial creation timestamp of `ppid` so Windows PID reuse cannot mask parent exit."""
    if ppid <= 1:
        return None
    if ppid in _PARENT_CREATE_TIMES:
        return _PARENT_CREATE_TIMES[ppid]
    with suppress(psutil.Error, OSError):
        ctime = process_create_time(psutil.Process(ppid))
        _PARENT_CREATE_TIMES[ppid] = ctime
        return ctime
    return None


def _windows_parent_alive(initial_ppid: int) -> bool:
    """Verify `initial_ppid` is still running with its original creation timestamp on Windows."""
    if initial_ppid <= 1:
        return True
    if os.getppid() != initial_ppid:
        return False
    expected_ctime = _record_parent_create_time(initial_ppid)
    try:
        parent = psutil.Process(initial_ppid)
        if not parent.is_running():
            return False
        return expected_ctime is None or abs(process_create_time(parent) - expected_ctime) <= 2.0
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        return False
    except (psutil.AccessDenied, OSError):
        return True


def enclosing_viewer_pane_alive(
    session_name: str,
    initial_ppid: int,
    *,
    in_managed_pane: bool = True,
    require_tty: bool = False,
    check_owner: bool = True,
) -> bool:
    """Return `True` while the owning terminal server, PTY, and single-viewer lock stay valid."""
    from forersi.ui.tui.tui_runner import active_terminal_session_name

    if require_tty and not (os.isatty(0) and os.isatty(1)):
        return False
    if not in_managed_pane:
        return True
    if os.name == "nt":
        if not _windows_parent_alive(initial_ppid):
            return False
    elif initial_ppid > 1 and os.getppid() != initial_ppid:
        return False
    herdr_session = active_terminal_session_name(session_name)
    if not terminal_socket_path(herdr_session).exists():
        return False
    if not check_owner:
        return True
    owner = _read_viewer_owner(
        user_state_dir() / "sessions" / herdr_session / _VIEWER_INSTANCE_FILENAME
    )
    return owner is None or owner[0] == os.getpid()


def run_embedded_page() -> None:
    """Run `WorkProgressApp` inside a ForeRSI terminal pane with strict single-instance lifecycle."""
    os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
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

    initial_ppid = os.getppid()
    _record_parent_create_time(initial_ppid)
    had_tty = os.isatty(0) and os.isatty(1)
    in_managed_pane = inside_forersi_pane()
    herdr_session = active_terminal_session_name(session_name)
    pid_file: Path | None = None
    if in_managed_pane:
        pid_file = _claim_viewer_instance(herdr_session)
        atexit.register(
            lambda: (
                pid_file.unlink(missing_ok=True)
                if pid_file is not None
                and (_read_viewer_owner(pid_file) or (os.getpid(),))[0] == os.getpid()
                else None
            )
        )

    def host_alive(*, check_owner: bool = True) -> bool:
        return not _SHUTDOWN_SIGNAL_RECEIVED and enclosing_viewer_pane_alive(
            session_name,
            initial_ppid,
            in_managed_pane=in_managed_pane,
            require_tty=had_tty,
            check_owner=check_owner,
        )

    def restart_viewer_in_place(target_entry: Path | None) -> None:
        if os.name != "nt":
            ensure_runtime_entry_pythonpath(target_entry)
            os.execv(sys.executable, [sys.executable, "-P", *sys.argv])
        if os.environ.get(_WINDOWS_SUPERVISED_ENV) == "1":
            raise SystemExit(_WINDOWS_RELOAD_EXIT_CODE)
        # Windows CRT `os.execv` exits the parent immediately, closing the ConPTY pane. Keep the
        # root pane process alive as a single-level supervisor and loop child reloads instead.
        if (
            pid_file is not None
            and (_read_viewer_owner(pid_file) or (os.getpid(),))[0] == os.getpid()
        ):
            with suppress(OSError):
                pid_file.unlink(missing_ok=True)
        exit_code = _run_windows_reload_supervisor(host_alive=lambda: host_alive(check_owner=False))
        raise SystemExit(exit_code)

    session_dir = get_workflow_session_directory(session_name)
    entry_path = resolve_active_progress_runtime()
    while host_alive():
        try:
            app = WorkProgressApp(session_dir)
            result = app.run()
        except SystemExit as exc:
            if exc.code not in (None, 0):
                raise
            break
        except (ValidationError, sqlite3.Error, ValueError, KeyError, IndexError):
            logger.exception(
                "Session {!r} uses an incompatible or corrupted format; stopping viewer.",
                session_name,
            )
            break
        except Exception:
            if not host_alive():
                break
            logger.exception("Work progress viewer crashed; restarting in place.")
            time.sleep(1.0)
            if host_alive() and is_valid_runtime_entry(entry_path):
                restart_viewer_in_place(entry_path)
            continue
        if not host_alive():
            break
        if result == "reload" or app.return_code not in (None, 0):
            if app.return_code not in (None, 0):
                logger.warning(
                    "Work progress viewer exited with return_code={}; restarting in place.",
                    app.return_code,
                )
                time.sleep(0.5)
                if not host_alive():
                    break
            if entry_path is None or is_valid_runtime_entry(entry_path):
                restart_viewer_in_place(entry_path)
            time.sleep(0.3)
            continue
        break


def _run_windows_reload_supervisor(*, host_alive: Callable[[], bool]) -> int:
    """Keep the Windows ConPTY pane alive across viewer crashes and reloads without process nesting."""
    from forersi.ui.tui.work_progress.runtime import resolve_active_progress_runtime

    while host_alive():
        next_entry = resolve_active_progress_runtime()
        ensure_runtime_entry_pythonpath(next_entry)
        child_env = {**os.environ, _WINDOWS_SUPERVISED_ENV: "1"}
        child = subprocess.Popen([sys.executable, "-P", *sys.argv], env=child_env)
        try:
            returncode = child.wait()
        except BaseException:
            if child.poll() is None:
                with suppress(OSError):
                    child.terminate()
                try:
                    child.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    with suppress(OSError):
                        child.kill()
                    with suppress(OSError):
                        child.wait()
            raise
        if returncode != _WINDOWS_RELOAD_EXIT_CODE:
            return returncode
        time.sleep(0.2)
    return 0


def _read_viewer_owner(record_path: Path) -> tuple[int, float] | None:
    with suppress(OSError, ValueError, IndexError):
        parts = record_path.read_text(encoding="utf-8").split()
        if (pid := int(parts[0])) > 0:
            return (pid, float(parts[1]) if len(parts) > 1 else 0.0)
    return None


def _is_viewer_process(proc: psutil.Process) -> bool:
    """Return `True` when `proc` is an embedded `Work progress` viewer process."""
    with suppress(psutil.Error, OSError):
        return any(
            "work-progress-runtime" in arg
            or "work_progress.runner" in arg
            or "work_progress_runner" in arg
            for arg in proc.cmdline()
        )
    return False


def _claim_viewer_instance(herdr_session: str) -> Path:
    record_path = user_state_dir() / "sessions" / herdr_session / _VIEWER_INSTANCE_FILENAME
    my_pid = os.getpid()
    parent_pid = os.getppid()
    if (
        (prior := _read_viewer_owner(record_path)) is not None
        and prior[0] != my_pid
        and prior[0] != parent_pid
    ):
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
    """Return `True` when `entry_path` is a runnable `work-progress-runtime` directory."""
    return entry_path is not None and entry_path.is_dir() and (entry_path / "__main__.py").is_file()


def ensure_runtime_entry_pythonpath(entry_path: Path | None) -> None:
    """Prepend `entry_path` onto `PYTHONPATH` so `sitecustomize.py` strips editable roots before `site.main()`."""
    if entry_path is None or not entry_path.is_dir():
        return
    entry_str = str(entry_path.resolve())
    existing = [
        item
        for item in os.environ.get("PYTHONPATH", "").split(os.pathsep)
        if item and item != entry_str
    ]
    os.environ["PYTHONPATH"] = os.pathsep.join([entry_str, *existing])


if __name__ == "__main__":
    run_embedded_page()
