# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Replay-safe stdlib wrapper launching a forked Pi conversation once and resuming thereafter."""

import json
import os
import signal
import subprocess
import sys
from pathlib import Path


def main() -> None:
    """Resolve fork-or-resume CLI arguments from `fork.json` and exec the native `pi` binary.

    Invoked by the terminal server via `python -I -S pi_fork.py <fork.json> <pi> <options...>`
    for forked `PiAgentRuntime` panes. Replaces the Python process via `os.execv` on POSIX, or
    forwards console exit status on Windows where npm `.cmd` shims cannot be `execv`-ed directly.
    """
    binding, executable, *options = sys.argv[1:]
    argv = [executable, *session_arguments(Path(binding)), *options]
    if os.name == "nt":
        # Ignore Ctrl+C in the wrapper so `pi.cmd` handles console interrupts directly.
        signal.signal(signal.SIGINT, lambda *_: None)
        sys.exit(subprocess.call(argv))
    os.execv(executable, argv)


def session_arguments(binding_file: Path) -> list[str]:
    """Build `--session-dir` and fork/resume arguments from `binding_file` (`fork.json`).

    Called by `main()`. Ensures terminal pane restarts never create duplicate forks:

        read fork.json
            +-- "record_file" recorded --> `--session <child.jsonl>` (normal resume)
            +-- any `*.jsonl` present  --> `--session <binding["id"]>` (crash before IPC bind)
            +-- directory still empty  --> `--fork <seed> --session-id <binding["id"]>` (first run)
    """
    binding = json.loads(binding_file.read_bytes())
    directory = binding_file.parent
    if "record_file" in binding:
        record = (directory / binding["record_file"]).resolve(strict=True)
        selection = ["--session", str(record)]
    elif any(directory.glob("*.jsonl")):
        # Pi materialized the forked file, but the previous launch exited before IPC bound its path.
        selection = ["--session", binding["id"]]
    else:
        selection = ["--fork", binding["seed"], "--session-id", binding["id"]]
    return ["--session-dir", str(directory), *selection]


if __name__ == "__main__":
    main()
