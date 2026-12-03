# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Bundled native terminal binary discovery and asynchronous control-command helpers."""

import asyncio
import json
import subprocess
from collections.abc import Mapping, Sequence
from functools import cache
from importlib.metadata import distribution
from pathlib import Path
from typing import Literal, NotRequired, TypedDict

from fore_rsi.config import Config
from fore_rsi.utils.process import BACKGROUND_PROCESS_FLAGS


class PaneLocation(TypedDict):
    """Pane, workspace, and terminal identifiers returned by `pane ensure` JSON responses."""

    pane_id: str
    workspace_id: str
    terminal_id: str
    created: NotRequired[bool]


async def run_terminal(
    arguments: list[str],
    session: str | None = None,
    *,
    capture_output: bool = False,
    env: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Execute a non-interactive ForeRSI terminal control command and verify exit status `0`.

    Called across `sessions`, `workflow_runtimes`, `agent_runtimes`, and `ui.tui` to manage
    sessions, workspaces, panes, and agents without opening a transient console window on Windows
    (interactive client attachment runs separately via `TuiRunner.run`). Kills and drains the child
    on cancellation and raises `subprocess.CalledProcessError` on non-zero exit codes.
    """
    command = terminal_command(arguments, session)
    stdout_stream = asyncio.subprocess.PIPE if capture_output else asyncio.subprocess.DEVNULL
    stderr_stream = asyncio.subprocess.PIPE if capture_output else asyncio.subprocess.DEVNULL
    process = await asyncio.create_subprocess_exec(
        *command,
        env=env,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=stdout_stream,
        stderr=stderr_stream,
        creationflags=BACKGROUND_PROCESS_FLAGS,
    )
    try:
        stdout, stderr = await process.communicate()
    except BaseException:
        # Control subcommands never own interactive TTY state; kill and drain pipes before propagating.
        if process.returncode is None:
            process.kill()
        await process.communicate()
        raise

    result = subprocess.CompletedProcess(
        command,
        await process.wait(),
        stdout.decode("utf-8", errors="replace") if stdout is not None else None,
        stderr.decode("utf-8", errors="replace") if stderr is not None else None,
    )
    result.check_returncode()
    return result


async def ensure_terminal_pane(
    terminal_session_name: str,
    *,
    key: str,
    working_directory: Path,
    label: str,
    workspace_id: str | None = None,
    command: Sequence[str] = (),
    tokens: Mapping[str, str] | None = None,
    environment: Mapping[str, str] | None = None,
) -> PaneLocation:
    """Create or reuse the terminal pane identified by `key` and publish optional `tokens`.

    Called by `AgentRuntime.get_pane()` and `work_progress_runner.ensure_work_progress_pane()`.
    Sorts `environment` keys deterministically and attaches sidebar metadata `tokens` once the
    pane exists.
    """
    arguments = [
        "pane",
        "ensure",
        "--key",
        key,
        "--cwd",
        str(working_directory),
        "--label",
        label,
    ]
    if workspace_id is not None:
        arguments.extend(["--workspace", workspace_id])
    if environment:
        for name, value in sorted(environment.items()):
            arguments.extend(["--env", f"{name}={value}"])
    if command:
        arguments.extend(["--", *command])
    result = await run_terminal(arguments, terminal_session_name, capture_output=True)
    pane: PaneLocation = json.loads(result.stdout)["result"]["pane"]
    if tokens:
        await report_terminal_metadata(terminal_session_name, "pane", pane["pane_id"], tokens)
    return pane


async def report_terminal_metadata(
    session: str,
    resource: Literal["pane", "workspace"],
    resource_id: str,
    tokens: Mapping[str, str],
) -> None:
    """Attach `fore-rsi`-scoped `key=value` metadata tokens to a terminal `pane` or `workspace`.

    Called by `ensure_terminal_pane()` and `AgentRuntime` (`publish_agent_state_to_pane`,
    `start_agent_in_pane`) to update sidebar grouping, entry focus, and badge states without
    modifying the terminal server's native agent-readiness state.
    """
    arguments = [resource, "report-metadata", resource_id, "--source", "fore-rsi"]
    for key, value in tokens.items():
        arguments.extend(["--token", f"{key}={value}"])
    await run_terminal(arguments, session, capture_output=True)


def terminal_command(arguments: list[str], session: str | None = None) -> list[str]:
    """Build the full argv list invoking `terminal_executable()` (optionally scoped to `session`).

    Called by `run_terminal()` and `TuiRunner.run()`.
    """
    command = [str(terminal_executable())]
    if session is not None:
        command.extend(["--session", session])
    command.extend(arguments)
    return command


@cache
def terminal_executable() -> Path:
    """Locate the bundled `libexec/fore-rsi/<terminal>` binary inside the installed distribution.

    Also used by `AgentRuntime.tool_stdio_server()` and `PiAgentRuntime.build_launch_command()` to
    locate companion scripts (`tool_stdio.py`, `herdr-agent-state.ts`) installed in `libexec/fore-rsi/`.
    """
    package = distribution("fore-rsi")
    for record in package.files or ():
        if record.parts[-3:] == ("libexec", "fore-rsi", Config.TERMINAL_EXECUTABLE_NAME):
            installed = Path(package.locate_file(record))
            return installed.parent.resolve() / installed.name
    raise FileNotFoundError(
        "The ForeRSI installation does not include its terminal executable. Reinstall ForeRSI."
    )
