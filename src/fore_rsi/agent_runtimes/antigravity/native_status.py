# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Bind a native Antigravity TUI to its own active conversation through its status line."""

import json
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

FORK_FOOTER_ENV = "FORE_RSI_AGY_FORK_FOOTER"


def status_line_settings(*, stack_with_default: bool = True) -> dict[str, object]:
    """Configure an agy status reporter, keeping the built-in display unless this is a private fork terminal."""
    # agy runs the command with sh or cmd. Expand paths from the process environment,
    # not as shell source: installation and session directories can contain metacharacters.
    command = (
        '@"%FORE_RSI_AGY_PYTHON%" -I -S "%FORE_RSI_AGY_STATUSLINE%"'
        if os.name == "nt" else 'exec "$FORE_RSI_AGY_PYTHON" -I -S "$FORE_RSI_AGY_STATUSLINE"'
    )
    return {"statusLine": {"type": "command", "command": command, "enabled": True, "stack_with_default": stack_with_default}}


def status_line_environment(path: Path) -> dict[str, str]:
    """Give a single TUI's reporter its destination without modifying the user's Antigravity settings."""
    return {
        "FORE_RSI_AGY_PYTHON": sys.executable,
        "FORE_RSI_AGY_STATUSLINE": str(Path(__file__).resolve()),
        "FORE_RSI_AGY_STATUS_FILE": str(path.resolve()),
    }


def report_status() -> None:
    """Publish only conversation identity and input readiness, not the native payload's account metadata."""
    state = json.load(sys.stdin)
    if not state.get("conversation_id"):
        return  # Initializing the TUI does not replace its previously bound conversation.
    path = Path(os.environ["FORE_RSI_AGY_STATUS_FILE"])
    snapshot = {
        "conversation_id": state["conversation_id"],
        "transcript_path": state.get("transcript_path", ""),
        "agent_state": state["agent_state"],
        "tool_confirmation_pending": state.get("tool_confirmation_pending", False),
        "pending_input_count": state.get("pending_input_count", 0),
    }
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete_on_close=False) as output:
        json.dump(snapshot, output)
        output.close()
        os.replace(output.name, path)
    if footer := os.environ.get(FORK_FOOTER_ENV):
        print(f"{footer}:{state['conversation_id']}")


if __name__ == "__main__":
    report_status()
