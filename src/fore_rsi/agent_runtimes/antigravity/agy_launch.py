# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Replay-safe stdlib launcher starting or resuming a native `agy` TUI conversation."""

import os
import signal
import subprocess
import sys
from pathlib import Path
from uuid import UUID


def main() -> None:
    """Prepend `--conversation <uuid>` when `<member>.id` exists, then run native `agy`.

    Invoked inside Antigravity terminal panes and `/fork` PTYs via
    `python -I -S agy_launch.py <member.id|""> <agy_executable> <options...>`.

    Launch flow:
        read `<member>.id` (if valid UUID) --> build `agy` argv
            +-- Windows (`nt`)    --> prepend `FORE_RSI_AGY_RUNNER_DIR` to `PATH`, ignore `SIGINT`,
            |                         & `subprocess.call(argv)`
            +-- macOS (`darwin`)  --> enable `CLOCAL` on PTY slave & `run_without_controlling_tty`
            |                         (`setsid` without `TIOCSCTTY` so neither `open("/dev/tty")`
            |                         nor `open(ttyname(0))` blocks in XNU `ttyopen` while
            |                         `agy_launch.py` holds `fg_pgid` and forwards PTY signals)
            +-- Other POSIX       --> `os.execv(executable, argv)`
    """
    id_path_arg, executable, *options = sys.argv[1:]
    conversation_args = read_conversation_args(Path(id_path_arg)) if id_path_arg else []
    argv = [executable, *conversation_args, *options]
    if os.name == "nt":
        runner_dir = os.environ.get("FORE_RSI_AGY_RUNNER_DIR") or str(Path(__file__).resolve().parent)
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
    wedged host ctty locks. This wrapper stays in the pane's foreground process group and
    forwards PTY lifecycle and resize signals to the child process group.
    """
    import termios

    try:
        attrs = termios.tcgetattr(0)
        if not (attrs[2] & termios.CLOCAL):
            attrs[2] |= termios.CLOCAL
            termios.tcsetattr(0, termios.TCSANOW, attrs)
    except (OSError, termios.error):
        pass

    child_env = {key: value for key, value in os.environ.items() if key != "HERDR_AGENT"}
    proc: subprocess.Popen[bytes] | None = None
    pending_signals: list[int] = []

    def forward_signal(signum: int, frame: object) -> None:
        del frame
        if proc is None:
            pending_signals.append(signum)
            return
        try:
            os.killpg(proc.pid, signum)
        except ProcessLookupError:
            pass

    for sig in (
        signal.SIGHUP,
        signal.SIGINT,
        signal.SIGTERM,
        signal.SIGQUIT,
        signal.SIGWINCH,
    ):
        signal.signal(sig, forward_signal)

    proc = subprocess.Popen(argv, env=child_env, start_new_session=True)
    try:
        for queued_sig in pending_signals:
            try:
                os.killpg(proc.pid, queued_sig)
            except ProcessLookupError:
                pass
        pending_signals.clear()
        while True:
            try:
                return proc.wait()
            except InterruptedError:
                continue
    finally:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass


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
