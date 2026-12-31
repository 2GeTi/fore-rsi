# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Replay-safe stdlib launcher starting or resuming a native `agy` TUI conversation."""

import errno
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Generator
from contextlib import contextmanager, suppress
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import UUID

__all__ = [
    "SHUTDOWN_GRACE_SECONDS",
    "apply_session_api_key_override",
    "main",
    "read_conversation_args",
    "run_without_controlling_tty",
    "spawn_parent_death_reaper",
    "terminate_child_process_group",
]

SHUTDOWN_GRACE_SECONDS = 1.5


def main() -> None:
    """Prepend `--conversation <uuid>` when `<member>.id` exists, then run native `agy`.

    Invoked inside Antigravity terminal panes via
    `python -I -S agy_launch.py <member.id|""> <agy_executable> <options...>`.

    Launch flow:
        read `<member>.id` (if valid UUID) --> build `agy` argv
            +-- Windows (`nt`)    --> prepend `FORERSI_AGY_RUNNER_DIR` to `PATH`, ignore `SIGINT`,
            |                         & `subprocess.call(argv)`
            +-- macOS (`darwin`)  --> enable `CLOCAL` on PTY slave & `run_without_controlling_tty`
            |                         (`setsid` without `TIOCSCTTY`, paired with a pipe-EOF
            |                         parent-death reaper and bounded `SIGTERM` -> `SIGKILL`
            |                         process-group teardown so detached children never leak)
            +-- Other POSIX       --> `os.execv(executable, argv)`
    """
    id_path_arg, executable, *options = sys.argv[1:]
    apply_session_api_key_override()
    conversation_args = read_conversation_args(Path(id_path_arg)) if id_path_arg else []
    argv = [executable, *conversation_args, *options]
    if os.name == "nt":
        runner_dir = os.environ.get("FORERSI_AGY_RUNNER_DIR") or str(
            Path(__file__).resolve().parent
        )
        current_path = os.environ.get("PATH", "")
        existing_entries = {
            os.path.normcase(entry) for entry in current_path.split(os.pathsep) if entry
        }
        if os.path.normcase(runner_dir) not in existing_entries:
            os.environ["PATH"] = (
                f"{runner_dir}{os.pathsep}{current_path}" if current_path else runner_dir
            )
        signal.signal(signal.SIGINT, lambda *_: None)
        sys.exit(subprocess.call(argv))
    if sys.platform == "darwin":
        sys.exit(run_without_controlling_tty(argv))
    os.execv(executable, argv)


def run_without_controlling_tty(argv: list[str]) -> int:
    """Run `argv` in a detached POSIX session sharing a `CLOCAL` PTY slave without `TIOCSCTTY`.

    On macOS, `antigravity` opens `/dev/tty` (falling back to `ttyname(0)`) during TUI startup
    before entering raw mode. Enabling `termios.CLOCAL` on inherited `stdin` (`fd 0`) prevents
    XNU's `ttyopen` from sleeping on `!TS_CARR_ON`, while `start_new_session=True` without
    `TIOCSCTTY` clears `P_CONTROLT` so `/dev/tty` returns `ENXIO` immediately without touching
    wedged host ctty locks.

    Detached child lifecycle:
        open non-inheritable pipe --> spawn `antigravity` (`start_new_session=True`)
            --> spawn pipe-EOF reaper watching `write_fd`
            +-- `SIGHUP`/`SIGTERM`/`SIGQUIT` --> forward + `SIGTERM` pgid --> bound wait --> `SIGKILL`
            +-- launcher `SIGKILL`ed         --> kernel closes `write_fd` --> reaper terminates pgid
            +-- normal exit                  --> terminate pgid --> close `write_fd` --> reap reaper
    """
    if sys.platform == "win32":
        raise OSError("Detached POSIX PTY launch is not used on Windows.")
    import termios

    termination_signals = frozenset({signal.SIGHUP, signal.SIGTERM, signal.SIGQUIT})
    with suppress(OSError, termios.error):
        attrs = termios.tcgetattr(0)
        if not (attrs[2] & termios.CLOCAL):
            attrs[2] |= termios.CLOCAL
            termios.tcsetattr(0, termios.TCSANOW, attrs)

    child_env = {key: value for key, value in os.environ.items() if key != "HERDR_AGENT"}
    proc: subprocess.Popen[bytes] | None = None
    reaper: subprocess.Popen[bytes] | None = None
    pending_signals: list[int] = []
    shutdown_deadline: float | None = None

    def deliver_to_child_group(signum: int) -> None:
        nonlocal shutdown_deadline
        assert proc is not None
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signum)
        if signum in termination_signals:
            # Detached children have no controlling TTY and may ignore `SIGHUP`; pair it with `SIGTERM`.
            if signum == signal.SIGHUP:
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGTERM)
            if shutdown_deadline is None:
                shutdown_deadline = time.monotonic() + SHUTDOWN_GRACE_SECONDS

    def forward_signal(signum: int, frame: object) -> None:
        del frame
        if proc is None:
            pending_signals.append(signum)
            return
        deliver_to_child_group(signum)

    for sig in (
        signal.SIGHUP,
        signal.SIGINT,
        signal.SIGTERM,
        signal.SIGQUIT,
        signal.SIGWINCH,
    ):
        signal.signal(sig, forward_signal)

    read_fd, write_fd = os.pipe()
    try:
        proc = subprocess.Popen(argv, env=child_env, start_new_session=True)
        reaper = spawn_parent_death_reaper(proc.pid, read_fd)
        os.close(read_fd)
        read_fd = -1

        for queued_sig in pending_signals:
            deliver_to_child_group(queued_sig)
        pending_signals.clear()

        while True:
            try:
                if shutdown_deadline is None:
                    return proc.wait()
                remaining = max(0.05, shutdown_deadline - time.monotonic())
                return proc.wait(timeout=remaining)
            except InterruptedError:
                continue
            except subprocess.TimeoutExpired:
                if shutdown_deadline is not None and time.monotonic() >= shutdown_deadline:
                    with suppress(ProcessLookupError):
                        os.killpg(proc.pid, signal.SIGKILL)
                    return proc.wait()
    finally:
        if read_fd >= 0:
            with suppress(OSError):
                os.close(read_fd)
        if proc is not None:
            terminate_child_process_group(proc)
        if reaper is not None:
            if reaper.poll() is None:
                with suppress(ProcessLookupError, OSError):
                    reaper.kill()
            with suppress(OSError):
                reaper.wait()
        if write_fd >= 0:
            with suppress(OSError):
                os.close(write_fd)


def spawn_parent_death_reaper(target_pgid: int, pipe_read_fd: int) -> subprocess.Popen[bytes]:
    """Spawn a zero-PTY pipe-EOF guard that terminates `-target_pgid` if this launcher is `SIGKILL`ed."""
    script = (
        'IFS= read -r _ <&"$1" || true; '
        'kill -0 -"$2" 2>/dev/null || exit 0; '
        'kill -TERM -"$2" 2>/dev/null || exit 0; '
        "step=0; "
        'while [ "$step" -lt 15 ]; do '
        'kill -0 -"$2" 2>/dev/null || exit 0; '
        "sleep 0.1; "
        "step=$((step + 1)); "
        "done; "
        'kill -KILL -"$2" 2>/dev/null || true'
    )
    return subprocess.Popen(
        ["/bin/sh", "-c", script, "forersi-agy-reaper", str(pipe_read_fd), str(target_pgid)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        cwd="/",
        pass_fds=(pipe_read_fd,),
        start_new_session=True,
    )


def terminate_child_process_group(proc: subprocess.Popen[bytes]) -> None:
    """Terminate `-proc.pid` with `SIGTERM` and escalate to `SIGKILL` if any member survives grace."""
    if sys.platform == "win32":
        return
    group_id = proc.pid
    has_group_member = proc.poll() is None
    if not has_group_member:
        try:
            os.killpg(group_id, 0)
            has_group_member = True
        except ProcessLookupError:
            return
        except PermissionError:
            has_group_member = True

    with suppress(ProcessLookupError):
        os.killpg(group_id, signal.SIGTERM)
    deadline = time.monotonic() + SHUTDOWN_GRACE_SECONDS
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            try:
                os.killpg(group_id, 0)
            except ProcessLookupError:
                return
            except PermissionError:
                pass
        time.sleep(0.05)
    with suppress(ProcessLookupError):
        os.killpg(group_id, signal.SIGKILL)
    if proc.poll() is None:
        with suppress(OSError):
            proc.wait()


@contextmanager
def _exclusive_file_lock(lock_path: Path, *, timeout_seconds: float = 5.0) -> Generator[None]:
    """Acquire a cross-process exclusive OS lock on `lock_path` using stdlib only (`python -I -S`)."""
    lock_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0)
    fd = os.open(str(lock_path), flags, 0o600)
    try:
        handle = os.fdopen(fd, "r+b", buffering=0)
    except BaseException:
        with suppress(OSError):
            os.close(fd)
        raise
    locked = False
    try:
        deadline = time.monotonic() + max(0.05, timeout_seconds)
        backoff = 0.02
        while True:
            try:
                if os.name == "nt":
                    import msvcrt

                    os.lseek(handle.fileno(), 0, os.SEEK_SET)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)  # type: ignore[attr-defined]
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
                break
            except OSError as error:
                if os.name != "nt" and error.errno not in (
                    errno.EACCES,
                    errno.EAGAIN,
                    errno.EDEADLK,
                ):
                    raise
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out waiting for file lock on {lock_path}") from None
                time.sleep(backoff)
                backoff = min(0.2, backoff * 1.5)
        yield
    finally:
        if locked:
            with suppress(OSError):
                if os.name == "nt":
                    import msvcrt

                    os.lseek(handle.fileno(), 0, os.SEEK_SET)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)  # type: ignore[attr-defined]
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def _atomic_write_private_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 `text` (`0o600`) with Windows sharing-lock replace retries."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
        ) as handle:
            tmp_path = Path(handle.name)
            if os.name != "nt":
                with suppress(OSError):
                    os.chmod(tmp_path, 0o600)
            handle.write(text)
        for delay in (0.01, 0.02, 0.04, 0.08, 0.15, 0.25, None):
            try:
                tmp_path.replace(path)
                tmp_path = None
                return
            except OSError as error:
                if (
                    os.name != "nt"
                    or getattr(error, "winerror", None) not in {5, 32}
                    or delay is None
                ):
                    raise
                time.sleep(delay)
    finally:
        if tmp_path is not None:
            with suppress(OSError):
                tmp_path.unlink(missing_ok=True)


def apply_session_api_key_override() -> None:
    """Drop stray `GOOGLE_API_KEY` and align `modelProvider='gemini'` when `GEMINI_API_KEY` is active."""
    os.environ.pop("GOOGLE_API_KEY", None)
    adc_enabled = os.environ.get("AGY_ADC_AUTH", "").strip().lower() == "true"
    effective_key = os.environ.get("GEMINI_API_KEY", "").strip()
    raw_settings = os.environ.get("FORERSI_AGY_SETTINGS_FILE", "").strip()
    if effective_key and not adc_enabled and raw_settings:
        settings_path = Path(raw_settings)
        lock_path = settings_path.parent / f".{settings_path.name}.lock"
        with suppress(OSError, TimeoutError, UnicodeError, ValueError):
            if settings_path.is_file():
                with _exclusive_file_lock(lock_path):
                    if settings_path.is_file():
                        parsed = json.loads(settings_path.read_text(encoding="utf-8"))
                        if isinstance(parsed, dict) and parsed.get("modelProvider") != "gemini":
                            parsed["modelProvider"] = "gemini"
                            _atomic_write_private_text(
                                settings_path,
                                json.dumps(parsed, ensure_ascii=False) + "\n",
                            )


def read_conversation_args(id_file: Path) -> list[str]:
    """Return `['--conversation', '<uuid>']` if `id_file` holds a valid UUID, else `[]`."""
    if not id_file.is_file():
        return []
    try:
        conversation_id = str(UUID(id_file.read_text(encoding="utf-8").strip()))
    except (OSError, ValueError):
        return []
    return ["--conversation", conversation_id]


if __name__ == "__main__":
    main()
