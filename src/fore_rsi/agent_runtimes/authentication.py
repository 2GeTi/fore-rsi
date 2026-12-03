# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Pre-session credential probes and foreground interactive sign-in helpers for agent CLIs."""

import asyncio
import getpass
import os
import sys
from collections.abc import Mapping, Sequence
from contextlib import suppress

from fore_rsi.utils.process import BACKGROUND_PROCESS_FLAGS

CANCELLED_SIGN_IN = "fore-rsi: Sign-in was not completed; session was not started."


async def run_auth_probe(
    command: Sequence[str],
    *,
    environment: Mapping[str, str] | None = None,
    timeout_seconds: float = 15.0,
) -> tuple[int, str, str]:
    """Execute a non-interactive CLI status probe and return `(returncode, stdout, stderr)`.

    Called by `AgentRuntime.ensure_authenticated` implementations before opening a workflow
    session. Detaches `stdin` (`DEVNULL`) so an unauthenticated CLI cannot hang waiting for input,
    and terminates and reaps the child process if `timeout_seconds` expires or the task is cancelled.
    """
    merged_environment = None if environment is None else {**os.environ, **environment}
    process = await asyncio.create_subprocess_exec(
        *command,
        env=merged_environment,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        creationflags=BACKGROUND_PROCESS_FLAGS,
    )
    try:
        async with asyncio.timeout(timeout_seconds):
            stdout, stderr = await process.communicate()
    except BaseException:
        if process.returncode is None:
            with suppress(ProcessLookupError):
                process.terminate()
            await process.wait()
        raise
    assert process.returncode is not None
    return (
        process.returncode,
        stdout.decode("utf-8", errors="replace"),
        stderr.decode("utf-8", errors="replace"),
    )


async def run_interactive_login(
    command: Sequence[str],
    *,
    environment: Mapping[str, str] | None = None,
    stdin_text: str | None = None,
) -> int:
    """Run a backend's native login or trust command attached to the operator's terminal.

    Called by `AgentRuntime.ensure_authenticated` implementations when `run_auth_probe` reports
    missing credentials. Inherits the foreground TTY unless `stdin_text` supplies a one-shot secret
    over a pipe (e.g., `codex login --with-api-key`), and terminates the subprocess on cancellation.
    """
    merged_environment = None if environment is None else {**os.environ, **environment}
    process = await asyncio.create_subprocess_exec(
        *command,
        env=merged_environment,
        stdin=asyncio.subprocess.PIPE if stdin_text is not None else None,
    )
    try:
        if stdin_text is not None:
            assert process.stdin is not None
            process.stdin.write(stdin_text.encode("utf-8"))
            await process.stdin.drain()
            process.stdin.close()
        return await process.wait()
    except BaseException:
        if process.returncode is None:
            with suppress(ProcessLookupError):
                process.terminate()
            await process.wait()
        raise


async def prompt_login_choice(heading: str, options: Sequence[str]) -> int:
    """Display a numbered authentication menu on `stderr` and return the zero-based selection.

    Called by `ensure_authenticated` in Codex, Claude Code, and Antigravity runtimes. Pressing
    Enter selects option `1` (`0`); `EOF` or `Ctrl+C` aborts session startup cleanly via
    `SystemExit(CANCELLED_SIGN_IN)`.
    """
    if not options:
        raise ValueError("At least one login option is required.")
    print(heading, file=sys.stderr)
    for index, label in enumerate(options, start=1):
        print(f"  {index}. {label}", file=sys.stderr)

    def read_selection() -> int:
        while True:
            sys.stderr.write(f"Select 1-{len(options)} [1]: ")
            sys.stderr.flush()
            answer = sys.stdin.readline()
            if not answer:
                raise EOFError
            stripped = answer.strip()
            if not stripped:
                return 0
            if stripped.isdigit() and 1 <= (choice := int(stripped)) <= len(options):
                return choice - 1
            print(f"Enter a number from 1 to {len(options)}.", file=sys.stderr)

    try:
        return await asyncio.to_thread(read_selection)
    except (EOFError, KeyboardInterrupt):
        print(file=sys.stderr)
        raise SystemExit(CANCELLED_SIGN_IN) from None


async def prompt_secret(prompt: str) -> str:
    """Read a non-empty API key from the operator's terminal without echoing or writing to disk.

    Called by `ensure_authenticated` in Codex and Antigravity runtimes. Empty input, `EOF`, or
    `Ctrl+C` raises `SystemExit(CANCELLED_SIGN_IN)` before any session state is created.
    """
    try:
        value = (await asyncio.to_thread(getpass.getpass, prompt, sys.stderr)).strip()
    except (EOFError, KeyboardInterrupt):
        print(file=sys.stderr)
        raise SystemExit(CANCELLED_SIGN_IN) from None
    if not value:
        raise SystemExit(CANCELLED_SIGN_IN)
    return value
