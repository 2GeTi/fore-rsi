# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""CLI `--ssh` command dispatch and local `TuiRunner` workspace orchestration over `RemoteSessionMirror`."""

from __future__ import annotations

import asyncio
import os
import sqlite3
import subprocess
import sys
from collections.abc import Sequence
from contextlib import suppress

from forersi.config import Config
from forersi.logging import setup_logging
from forersi.sessions.host import reset_stopped_terminal_session
from forersi.sessions.manager import (
    SessionLockedError,
    bind_session_storage,
    find_terminal_session,
    session_startup,
    unbind_session_storage,
)
from forersi.sessions.remote_mirror import (
    RemoteSessionMirror,
    prune_stale_remote_mirrors,
    run_oneshot_remote_query,
)
from forersi.ui.tui.host_terminal import maybe_handoff_to_gpu_terminal
from forersi.ui.tui.tui_runner import TuiRunner, nested_forersi_blocked
from forersi.utils.terminal import run_terminal, terminal_attached_clients

__all__ = ["dispatch_remote_ssh_command"]


async def dispatch_remote_ssh_command(config: Config, arguments: Sequence[str]) -> None:
    """Route `forersi [list|stop|resume] --ssh <host>` CLI commands."""
    assert config.ssh is not None
    session_name = config.session if config.session is not None else Config.DEFAULT_SESSION_NAME
    explicit_out = _extract_explicit_remote_output_dir(arguments)

    if config.session_action == "list":
        setup_logging(config.logging)
        await _list_remote_ssh_sessions(config.ssh, explicit_output_dir=explicit_out)
        return
    if config.session_action == "stop" or (config.session_action == "resume" and config.detach):
        setup_logging(config.logging)
        await _control_remote_ssh_session(
            config.ssh, session_name, action=config.session_action, explicit_output_dir=explicit_out
        )
        return

    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        print(
            "forersi: Viewing a remote ForeRSI session requires an interactive terminal.",
            file=sys.stderr,
        )
        raise SystemExit(2)
    if nested_forersi_blocked():
        raise SystemExit("forersi: Nested ForeRSI sessions are disabled by default.")
    if handed_off := maybe_handoff_to_gpu_terminal(session_name, tuple(arguments)):
        print(handed_off)
        return

    setup_logging(config.logging)
    await _view_remote_ssh_session(
        config, explicit_output_dir=explicit_out, resume_remote=(config.session_action == "resume")
    )


async def _view_remote_ssh_session(
    config: Config, *, explicit_output_dir: str | None, resume_remote: bool
) -> None:
    assert config.ssh is not None
    remote_name = config.session or Config.DEFAULT_SESSION_NAME
    mirror = RemoteSessionMirror(config.ssh, remote_name, remote_output_dir=explicit_output_dir)
    terminal = TuiRunner(mirror.local_session_name)
    sync_task: asyncio.Task[None] | None = None
    storage_bound = False
    try:
        with session_startup(mirror.local_session_name):
            existing_terminal = await find_terminal_session(mirror.local_session_name)
            if (
                existing_terminal is not None
                and bool(existing_terminal.get("running"))
                and existing_terminal.get("connection_error") is None
                and (attached := await terminal_attached_clients(mirror.local_session_name))
                is not None
                and attached > 0
            ):
                raise SystemExit(
                    f"forersi: Remote session {remote_name!r} on {config.ssh} is already open in "
                    f"another local viewer ({attached} attached client(s)); close it first."
                )
            print(f"Syncing {remote_name} from {config.ssh}...", file=sys.stderr, flush=True)
            await mirror.start(resume_remote=resume_remote)
            await reset_stopped_terminal_session(mirror.local_session_name)
            bind_session_storage(mirror.local_session_name, mirror.mirror_output_dir)
            storage_bound = True
            await terminal.start_server(saved=True)
            mirror.mounted_workspace_id = await terminal.prepare()
            mirror.entry_archive_path = terminal.progress_archive
        sync_task = asyncio.create_task(mirror.run_sync_loop())
        await terminal.run(progress=True, live=False)
    except SessionLockedError as error:
        raise SystemExit(f"forersi: {error}") from None
    finally:

        async def _cleanup_viewer() -> None:
            if sync_task is not None:
                sync_task.cancel()
                with suppress(asyncio.CancelledError):
                    await sync_task
            await mirror.close()
            if storage_bound:
                with (
                    suppress(
                        OSError,
                        SessionLockedError,
                        subprocess.CalledProcessError,
                        sqlite3.Error,
                        RuntimeError,
                    ),
                    session_startup(mirror.local_session_name),
                ):
                    if await terminal_attached_clients(mirror.local_session_name) in (0, None):
                        with suppress(OSError, subprocess.CalledProcessError, RuntimeError):
                            await run_terminal(
                                ["session", "stop", "--", mirror.local_session_name],
                                capture_output=True,
                            )
                        with suppress(OSError, subprocess.CalledProcessError, RuntimeError):
                            await run_terminal(
                                ["session", "delete", "--", mirror.local_session_name],
                                capture_output=True,
                            )
                        with suppress(OSError, sqlite3.Error, RuntimeError):
                            unbind_session_storage(
                                mirror.local_session_name, mirror.mirror_output_dir
                            )
                            if mirror.mirror_directory.is_dir():
                                os.utime(mirror.mirror_directory, None)
                            await asyncio.to_thread(
                                prune_stale_remote_mirrors,
                                keep_directory=mirror.mirror_directory,
                            )

        cleanup_task = asyncio.create_task(_cleanup_viewer())
        try:
            await asyncio.shield(cleanup_task)
        except asyncio.CancelledError:
            with suppress(Exception):
                await cleanup_task
            raise


async def _list_remote_ssh_sessions(ssh_target: str, *, explicit_output_dir: str | None) -> None:
    frame = await run_oneshot_remote_query(
        ssh_target, {"mode": "list", "output_dir": explicit_output_dir}
    )
    if frame.get("type") != "list":
        raise RuntimeError(f"Unexpected remote list response from {ssh_target}.")
    table: list[tuple[str, str, str, str]] = [
        ("SESSION", "WORKFLOW", "WORKFLOW_STATE", "REMOTE_STATUS")
    ]
    if isinstance(raw_rows := frame.get("rows"), list):
        for item in raw_rows:
            if isinstance(item, list) and len(item) == 4:
                table.append((str(item[0]), str(item[1]), str(item[2]), str(item[3])))
    widths = [max(len(v) for v in col) for col in zip(*table, strict=True)]
    for row in table:
        print("  ".join(v.ljust(w) for v, w in zip(row, widths, strict=True)).rstrip())


async def _control_remote_ssh_session(
    ssh_target: str, session_name: str, *, action: str, explicit_output_dir: str | None
) -> None:
    mode = "stop" if action == "stop" else "resume_detach"
    frame = await run_oneshot_remote_query(
        ssh_target, {"mode": mode, "session": session_name, "output_dir": explicit_output_dir}
    )
    if frame.get("type") != "control_result":
        raise RuntimeError(f"Unexpected remote {action} response from {ssh_target}.")
    raw_rc = frame.get("returncode")
    rc = raw_rc if isinstance(raw_rc, int) and not isinstance(raw_rc, bool) else 0
    stdout_text = str(frame.get("stdout") or "").strip()
    stderr_text = str(frame.get("stderr") or "").strip()
    if rc != 0:
        raise RuntimeError(stderr_text or stdout_text or f"remote {action} exited with status {rc}")
    if stdout_text:
        print(stdout_text)
    elif action == "stop":
        print(f"stopped session {session_name} ({ssh_target})")
    else:
        print(f"Resumed detached session {session_name!r} on {ssh_target}.")


def _extract_explicit_remote_output_dir(arguments: Sequence[str]) -> str | None:
    idx, limit, found = 0, len(arguments), None
    while idx < limit and arguments[idx] != "--":
        opt, has_eq, val = arguments[idx].partition("=")
        if opt.replace("_", "-") == "--output-dir":
            if has_eq and val:
                found = val
            elif not has_eq and idx + 1 < limit:
                found = arguments[idx + 1]
                idx += 1
        idx += 1
    return found
