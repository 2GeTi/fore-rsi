# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Stdlib-only `agy` status-line hook reporting active conversation ID and idle readiness."""

import json
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

FORK_FOOTER_ENV = "FORE_RSI_AGY_FORK_FOOTER"


def status_line_settings() -> dict[str, object]:
    """Return `--settings` JSON configuring `agy` to run this module as its status-line command.

    Called by `native_fork.fork_conversation()`. Expands interpreter and script paths from
    environment variables (`$FORE_RSI_AGY_PYTHON` / `%FORE_RSI_AGY_PYTHON%`) rather than interpolating
    raw paths into the shell string so directories with spaces or shell metacharacters stay safe.
    """
    command = (
        '@"%FORE_RSI_AGY_PYTHON%" -I -S "%FORE_RSI_AGY_STATUSLINE%"'
        if os.name == "nt"
        else 'exec "$FORE_RSI_AGY_PYTHON" -I -S "$FORE_RSI_AGY_STATUSLINE"'
    )
    return {
        "statusLine": {
            "type": "command",
            "command": command,
            "enabled": True,
            "stack_with_default": False,
        }
    }


def status_line_environment(path: Path) -> dict[str, str]:
    """Return environment variables binding `status_line_settings()` to output file `path`.

    Called by `native_fork.fork_conversation()` to scope status snapshots to one private PTY
    without touching the user's global `~/.gemini/antigravity-cli/settings.json`.
    """
    return {
        "FORE_RSI_AGY_PYTHON": sys.executable,
        "FORE_RSI_AGY_STATUSLINE": str(Path(__file__).resolve()),
        "FORE_RSI_AGY_STATUS_FILE": str(path.resolve()),
    }


def report_status() -> None:
    """Read `agy`'s status JSON from `stdin`, atomically update `status.json`, and print footer.

    Executed via `python -I -S native_status.py` whenever `agy` refreshes its status bar. Drops
    account/credential fields, writes only conversation identity and readiness flags atomically,
    and prints `<nonce>:<conversation_id>` when `FORE_RSI_AGY_FORK_FOOTER` is set so `ForkTerminal`
    can verify which conversation owns the rendered screen.
    """
    state = json.load(sys.stdin.buffer)
    if not state.get("conversation_id"):
        return  # Early TUI startup frames have no bound conversation yet.
    path = Path(os.environ["FORE_RSI_AGY_STATUS_FILE"])
    snapshot = {
        "conversation_id": state["conversation_id"],
        "transcript_path": state.get("transcript_path", ""),
        "agent_state": state["agent_state"],
        "tool_confirmation_pending": state.get("tool_confirmation_pending", False),
        "pending_input_count": state.get("pending_input_count", 0),
    }
    with NamedTemporaryFile(
        dir=path.parent, mode="w", encoding="utf-8", delete_on_close=False
    ) as output:
        json.dump(snapshot, output)
        output.close()
        os.replace(output.name, path)
    if footer := os.environ.get(FORK_FOOTER_ENV):
        print(f"{footer}:{state['conversation_id']}")


if __name__ == "__main__":
    report_status()
