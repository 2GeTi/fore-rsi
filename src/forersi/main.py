# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Top-level command dispatch for the `forersi` CLI."""

import asyncio
import sys
from collections.abc import Sequence
from typing import NoReturn

from forersi.cli.parser import parse_args
from forersi.cli.validation import supplied_option_names
from forersi.config import Config
from forersi.utils.paths import resolve_project_path

__all__ = [
    "main",
    "usage_error",
]


async def main(args: Sequence[str] | None = None) -> None:
    """Parse CLI arguments and dispatch session management or interactive workspace startup.

    Called by `forersi.__main__.cli`.

    Execution flow:
        parse_args --> config.ssh is set                       --> stream remote deltas & render locally --> END
                   +-> session_action == "list"                --> print session inventory --> END
                   +-> session_action in ("stop", "delete")    --> lock session --> stop/delete --> END
                   +-> session_action in ("export", "import")  --> export archive / import & rebase --> END
                   +-> session route (`--detach` skips TTY & nested-pane checks)
                           +-- session_action == "resume"   --> resume_existing_workflow(standby=False)
                           +-- saved workflow record exists --> resume_existing_workflow(standby=True)
                           +-- new session name             --> run_new_workflow (detached host)
                       +-- config.detach                    --> print session directory --> END
                       +-> attach terminal client
                           +-- user detaches (Ctrl+B, q)    --> keep RUNNING host alive; stop if inactive --> END
                           +-- user interrupts (Ctrl+C)     --> stop_session --> END
    """
    arguments = args if args is not None else sys.argv[1:]
    config = parse_args(arguments)
    name = config.session if config.session is not None else Config.DEFAULT_SESSION_NAME

    from forersi.logging import setup_logging

    if config.ssh is not None:
        from forersi.sessions.remote_sync import (
            control_remote_ssh_session,
            extract_explicit_remote_output_dir,
            list_remote_ssh_sessions,
            view_remote_ssh_session,
        )
        from forersi.ui.tui.tui_runner import (
            maybe_handoff_to_gpu_terminal,
            nested_forersi_blocked,
        )

        explicit_remote_out = extract_explicit_remote_output_dir(arguments)
        try:
            if config.session_action == "list":
                setup_logging(config.logging)
                await list_remote_ssh_sessions(
                    config.ssh,
                    explicit_output_dir=explicit_remote_out,
                )
                return
            if config.session_action == "stop":
                setup_logging(config.logging)
                await control_remote_ssh_session(
                    config.ssh,
                    name,
                    action="stop",
                    explicit_output_dir=explicit_remote_out,
                )
                return
            if config.session_action == "resume" and config.detach:
                setup_logging(config.logging)
                await control_remote_ssh_session(
                    config.ssh,
                    name,
                    action="resume",
                    explicit_output_dir=explicit_remote_out,
                )
                return
            if not (sys.stdin.isatty() and sys.stdout.isatty()):
                usage_error("Viewing a remote ForeRSI session requires an interactive terminal.")
            if nested_forersi_blocked():
                raise SystemExit("forersi: Nested ForeRSI sessions are disabled by default.")
            if handed_off := maybe_handoff_to_gpu_terminal(name, tuple(arguments)):
                print(handed_off)
                return
            setup_logging(config.logging)
            await view_remote_ssh_session(
                config,
                explicit_output_dir=explicit_remote_out,
                resume_remote=(config.session_action == "resume"),
            )
        except (OSError, ValueError, RuntimeError) as error:
            raise SystemExit(f"forersi: {error}") from None
        return

    config.output_dir = resolve_project_path(config.output_dir)
    config.cache_dir = resolve_project_path(config.cache_dir)
    from forersi.sessions.manager import (
        delete_session,
        list_sessions,
        resolve_session_storage,
        session_startup,
        stop_inactive_session,
        stop_session,
    )

    # Route 1: non-interactive session inventory and lifecycle commands.
    if config.session_action == "list":
        setup_logging(config.logging)
        await list_sessions(config.output_dir)
        return
    if config.session_action in ("stop", "delete"):
        setup_logging(config.logging)
        try:
            with session_startup(name):
                command = stop_session if config.session_action == "stop" else delete_session
                await command(name, config.output_dir)
        except (ValueError, RuntimeError) as error:
            raise SystemExit(f"forersi: {error}") from None
        return
    if config.session_action in ("export", "import"):
        from forersi.workflow_runtimes.session_portability import (
            export_session_archive,
            import_session_archive,
        )

        setup_logging(config.logging)
        try:
            if config.session_action == "export":
                archive_dest = await asyncio.to_thread(
                    export_session_archive,
                    name,
                    config.output_dir,
                    archive_path=config.archive,
                )
                print(f"exported session {name} -> {archive_dest}")
            else:
                assert config.archive is not None
                imported_name, imported_dir = await asyncio.to_thread(
                    import_session_archive,
                    config.archive,
                    config.output_dir,
                    session_name=config.session,
                    cache_dir=config.cache_dir,
                )
                print(
                    f"imported session {imported_name} -> {imported_dir} "
                    f"(continue with 'forersi resume --session {imported_name}')"
                )
        except (OSError, ValueError, RuntimeError) as error:
            raise SystemExit(f"forersi: {error}") from None
        return

    from forersi.sessions.host import resume_existing_workflow, run_new_workflow
    from forersi.ui.tui.tui_runner import (
        TuiRunner,
        maybe_handoff_to_gpu_terminal,
        nested_forersi_blocked,
    )
    from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

    # Route 2: foreground sessions require an interactive TTY; `--detach` runs headlessly.
    if not config.detach:
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            usage_error("Starting or opening a ForeRSI session requires an interactive terminal.")
        if nested_forersi_blocked():
            raise SystemExit("forersi: Nested ForeRSI sessions are disabled by default.")

    config.session = name
    config.output_dir = resolve_session_storage(name, config.output_dir)
    record = WorkflowRunner.session_record_path(config.output_dir, name)
    saved = record.is_file()
    if saved and (
        config.session_action == "run" or (config.detach and config.session_action is None)
    ):
        resume_hint = (
            f"forersi resume --detach --session {name}"
            if config.detach
            else f"forersi resume --session {name}"
        )
        usage_error(
            f"Session {name!r} already exists; use '{resume_hint}' or choose a new session name."
        )
    if saved and config.session_action is None:
        try:
            conflicts = WorkflowRunner.conflicting_new_session_options(
                record, config.workflow, supplied_option_names(arguments)
            )
        except (OSError, ValueError, KeyError, TypeError) as error:
            usage_error(str(error))
        if conflicts:
            flags = ", ".join(conflicts)
            usage_error(
                f"Session {name!r} already exists with different {flags}; "
                f"omit {flags} to open it or choose a new session name."
            )
    if not saved and config.session_action == "resume":
        usage_error(f"Session {name!r} does not exist.")

    if not config.detach and (handed_off := maybe_handoff_to_gpu_terminal(name, tuple(arguments))):
        print(handed_off)
        return

    terminal = TuiRunner(name)
    if config.session_action == "resume":
        try:
            live = await resume_existing_workflow(config, terminal, arguments, standby=False)
        except ValueError as error:
            usage_error(str(error))
        except RuntimeError as error:
            raise SystemExit(f"forersi: {error}") from None
        focus_progress = False
    elif saved:
        try:
            live = await resume_existing_workflow(config, terminal, arguments, standby=True)
        except ValueError as error:
            usage_error(str(error))
        except RuntimeError as error:
            raise SystemExit(f"forersi: {error}") from None
        focus_progress = True
    else:
        try:
            await run_new_workflow(config, terminal, arguments)
        except ValueError as error:
            usage_error(str(error))
        except RuntimeError as error:
            raise SystemExit(f"forersi: {error}") from None
        live = True
        focus_progress = False

    if config.detach:
        session_dir = WorkflowRunner.session_directory(config.output_dir, name)
        verb = "Resumed" if config.session_action == "resume" else "Started"
        print(f"{verb} detached session {name!r} ({session_dir}).")
        return

    # Attach the foreground client; `terminal.run` returns True when exited via Ctrl+C.
    # Detaching or closing an unresumed standby/archived view tears down its idle background daemons.
    stop_requested = False
    try:
        stop_requested = await terminal.run(progress=focus_progress, live=live)
    finally:
        try:
            with session_startup(name):
                stopping = asyncio.create_task(
                    stop_session(name, config.output_dir)
                    if stop_requested
                    else stop_inactive_session(name, config.output_dir)
                )
                try:
                    await asyncio.shield(stopping)
                except asyncio.CancelledError:
                    await stopping
                    raise
        except SystemExit:
            if stop_requested:
                raise


def usage_error(message: str) -> NoReturn:
    """Print a CLI usage error to stderr and exit with status 2 before mutating state."""
    print(f"forersi: {message}", file=sys.stderr)
    raise SystemExit(2)
