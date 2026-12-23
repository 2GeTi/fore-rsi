# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Replay-safe stdlib launcher starting or resuming a native `agy` TUI conversation."""

import json
import os
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path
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


def apply_session_api_key_override() -> None:
    """Overlay manual `<session>/runtime/harnesses/agy/api_key` onto `os.environ` and `--settings`."""
    raw_key_file = os.environ.get("FORERSI_AGY_API_KEY_FILE", "").strip()
    candidate_files: list[Path] = []
    if raw_key_file:
        key_path = Path(raw_key_file)
        candidate_files.append(key_path)
        # Walk `<root>/subworkflows/<name>/runtime/harnesses/agy/api_key` up to `<root>/runtime/harnesses/agy/api_key`.
        current_session = key_path.parent.parent.parent.parent
        for _ in range(3):
            if current_session.parent.name != "subworkflows":
                break
            current_session = current_session.parent.parent
            parent_key = current_session / "runtime" / "harnesses" / "agy" / "api_key"
            if parent_key not in candidate_files:
                candidate_files.append(parent_key)

    resolved_file_key = ""
    for candidate in candidate_files:
        if candidate.with_name("api_keys.json").is_file():
            break
        if not candidate.is_file():
            continue
        if os.name != "nt":
            with suppress(OSError):
                if (candidate.stat().st_mode & 0o777) != 0o600:
                    os.chmod(candidate, 0o600)
        with suppress(OSError, UnicodeError):
            for raw_line in candidate.read_text(encoding="utf-8").splitlines():
                cleaned = raw_line.strip()
                if cleaned and not cleaned.startswith("#"):
                    resolved_file_key = cleaned
                    break
        if resolved_file_key:
            break

    adc_enabled = os.environ.get("AGY_ADC_AUTH", "").strip().lower() == "true"
    if resolved_file_key and not adc_enabled:
        os.environ["GEMINI_API_KEY"] = resolved_file_key

    effective_key = os.environ.get("GEMINI_API_KEY", "").strip()
    raw_settings = os.environ.get("FORERSI_AGY_SETTINGS_FILE", "").strip()
    if effective_key and not adc_enabled and raw_settings:
        settings_path = Path(raw_settings)
        if settings_path.is_file():
            with suppress(OSError, UnicodeError, ValueError):
                parsed = json.loads(settings_path.read_text(encoding="utf-8"))
                if isinstance(parsed, dict) and parsed.get("modelProvider") != "gemini":
                    parsed["modelProvider"] = "gemini"
                    settings_path.write_text(
                        json.dumps(parsed, ensure_ascii=False) + "\n",
                        encoding="utf-8",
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
