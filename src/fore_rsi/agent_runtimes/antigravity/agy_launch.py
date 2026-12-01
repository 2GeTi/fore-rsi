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
    """Prepend `--conversation <uuid>` when `<member>.id` exists, then exec native `agy`.

    Invoked inside each Antigravity member's terminal pane via
    `python -I -S agy_launch.py <member.id> <agy_executable> <options...>`. Fresh members start
    without `--conversation` and persist their UUID via `native_status.py` on their first turn;
    forked, resumed, or restarted panes read `<member.id>` so terminal replays resume the exact
    member conversation.
    """
    id_path_arg, executable, *options = sys.argv[1:]
    conversation_args = read_conversation_args(Path(id_path_arg))
    argv = [executable, *conversation_args, *options]
    if os.name == "nt":
        signal.signal(signal.SIGINT, lambda *_: None)
        sys.exit(subprocess.call(argv))
    os.execv(executable, argv)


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
