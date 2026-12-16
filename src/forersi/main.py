# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Top-level command dispatch for the `forersi` CLI."""

import asyncio
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

from forersi.cli.parser import parse_args
from forersi.cli.validation import supplied_option_names
from forersi.config import Config
from forersi.utils.paths import resolve_project_path

__all__ = [
    "main",
]


async def main(args: Sequence[str] | None = None) -> None:
    """Parse CLI arguments and dispatch session management or interactive workspace startup.

    Called by `forersi.__main__.cli`.

    Execution flow:
        parse_args --> config.ssh is set                       --> stream remote deltas & render locally --> END
                   +-> non-interactive session_action          --> dispatch_local_session_action --> END
                   +-> session route (`--detach` skips TTY & nested-pane checks)
                           +-- session_action == "resume"      --> resume_existing_workflow(standby=False)
                           +-- saved workflow record exists    --> resume_existing_workflow(standby=True)
                           +-- new session name                --> run_new_workflow (detached host)
                       +-- config.detach                       --> print session directory --> END
                       +-> attach terminal client
                           +-- user detaches (Ctrl+B, q)       --> keep RUNNING host alive; stop if inactive --> END
                           +-- user interrupts (Ctrl+C)        --> stop_session --> END
    """
    arguments = args if args is not None else sys.argv[1:]
    config = parse_args(arguments)
    name = config.session if config.session is not None else Config.DEFAULT_SESSION_NAME

    # Defer heavy runtime/TUI/SQLite imports until after `parse_args` so `--help` and `--version` exit immediately.
    if config.ssh is not None:
        from forersi.sessions.remote_ssh import dispatch_remote_ssh_command

        try:
            await dispatch_remote_ssh_command(config, arguments)
        except (OSError, ValueError, RuntimeError) as error:
            raise SystemExit(f"forersi: {error}") from None
        return

    config.output_dir = resolve_project_path(config.output_dir)
    config.cache_dir = resolve_project_path(config.cache_dir)

    if config.session_action in ("list", "stop", "delete", "export", "import"):
        await dispatch_local_session_action(config, name)
        return

    # Import session host and TUI modules only on the interactive/detached workflow launch route.
    from forersi.sessions.host import resume_existing_workflow, run_new_workflow
    from forersi.sessions.manager import (
        resolve_session_storage,
        session_startup,
        stop_inactive_session,
        stop_session,
    )
    from forersi.ui.tui.tui_runner import (
        TuiRunner,
        maybe_handoff_to_gpu_terminal,
        nested_forersi_blocked,
    )
    from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

    if not config.detach:
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            usage_error("Starting or opening a ForeRSI session requires an interactive terminal.")
        if nested_forersi_blocked():
            raise SystemExit("forersi: Nested ForeRSI sessions are disabled by default.")

    config.session = name
    config.output_dir = resolve_session_storage(name, config.output_dir)
    record = WorkflowRunner.session_record_path(config.output_dir, name)
    saved = record.is_file()
    validate_session_launch_state(config, arguments, name=name, record=record, saved=saved)

    if not config.detach and (handed_off := maybe_handoff_to_gpu_terminal(name, tuple(arguments))):
        print(handed_off)
        return

    terminal = TuiRunner(name)
    try:
        if config.session_action == "resume":
            live = await resume_existing_workflow(config, terminal, arguments, standby=False)
            focus_progress = False
        elif saved:
            live = await resume_existing_workflow(config, terminal, arguments, standby=True)
            focus_progress = True
        else:
            await run_new_workflow(config, terminal, arguments)
            live = True
            focus_progress = False
    except ValueError as error:
        usage_error(str(error))
    except RuntimeError as error:
        raise SystemExit(f"forersi: {error}") from None

    if config.detach:
        session_dir = WorkflowRunner.session_directory(config.output_dir, name)
        verb = "Resumed" if config.session_action == "resume" else "Started"
        print(f"{verb} detached session {name!r} ({session_dir}).")
        return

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


async def dispatch_local_session_action(config: Config, name: str) -> None:
    """Execute non-interactive local `list`, `stop`, `delete`, `export`, or `import` commands."""
    # Lazy-import session storage and archive modules so non-session flags avoid loading SQLite/tarfile.
    from forersi.logging import setup_logging
    from forersi.sessions.manager import (
        delete_session,
        list_sessions,
        session_startup,
        stop_session,
    )

    setup_logging(config.logging)
    if config.session_action == "list":
        await list_sessions(config.output_dir)
        return
    if config.session_action in ("stop", "delete"):
        try:
            with session_startup(name):
                command = stop_session if config.session_action == "stop" else delete_session
                await command(name, config.output_dir)
        except (ValueError, RuntimeError) as error:
            raise SystemExit(f"forersi: {error}") from None
        return

    # Import archive portability helpers only when executing `export` or `import`.
    from forersi.workflow_runtimes.session_portability import (
        export_session_archive,
        import_session_archive,
    )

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


def validate_session_launch_state(
    config: Config,
    arguments: Sequence[str],
    *,
    name: str,
    record: Path,
    saved: bool,
) -> None:
    """Verify existing vs new session invariants before allocating terminal or host processes."""
    # Lazy-import `WorkflowRunner` after `parse_args` fast-exit paths.
    from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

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


def usage_error(message: str) -> NoReturn:
    """Print a CLI usage error to stderr and exit with status 2 before mutating state."""
    print(f"forersi: {message}", file=sys.stderr)
    raise SystemExit(2)
