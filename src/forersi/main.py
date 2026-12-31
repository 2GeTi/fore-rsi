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
                   +-> session_action == "check"               --> dispatch_workflow_check --> END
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
    supplied_options = supplied_option_names(arguments)
    explicit_output_dir = "--output-dir" in supplied_options
    explicit_cache_dir = config.cache_dir if "--cache-dir" in supplied_options else None

    if config.session_action == "check":
        await dispatch_workflow_check(
            config,
            explicit_output_dir=explicit_output_dir,
        )
        return

    if config.session_action in ("list", "stop", "delete"):
        await dispatch_local_session_action(
            config,
            explicit_output_dir=explicit_output_dir,
        )
        return

    # Import session host and TUI modules only on the interactive/detached workflow launch route.
    from forersi.sessions.host import (
        cancel_lazy_pane_hydration,
        resume_existing_workflow,
        run_new_workflow,
        strip_pause_after_cost_args,
    )
    from forersi.ui.tui.work_progress.runtime import (
        consume_staged_runtime_pythonpath,
    )

    consume_staged_runtime_pythonpath()
    from forersi.sessions.manager import (
        SessionLockedError,
        resolve_session_storage,
        session_startup,
        stop_inactive_session,
        stop_session,
    )
    from forersi.sessions.portability import (
        ResolvedSessionTarget,
        inspect_cli_session_target,
        materialize_cli_session_target,
    )
    from forersi.ui.tui.host_terminal import maybe_handoff_to_gpu_terminal
    from forersi.ui.tui.tui_runner import (
        TuiRunner,
        nested_forersi_blocked,
    )
    from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

    if not config.detach:
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            usage_error("Starting or opening a ForeRSI session requires an interactive terminal.")
        if nested_forersi_blocked():
            raise SystemExit("forersi: Nested ForeRSI sessions are disabled by default.")

    project_output_dir = config.output_dir
    try:
        inspected_target: ResolvedSessionTarget = await asyncio.to_thread(
            inspect_cli_session_target,
            config.session,
            project_output_dir,
            explicit_output_dir=explicit_output_dir,
            allow_new_directory=config.session_action in (None, "run"),
        )
    except (OSError, ValueError, RuntimeError) as error:
        usage_error(str(error))

    if not inspected_target.saved_record_exists and config.workflow.harness is None:
        from forersi.agent_runtimes.authentication import detect_default_harness

        if (detected_harness := await asyncio.to_thread(detect_default_harness)) is not None:
            config.workflow.harness = detected_harness

    validate_session_launch_state(
        config,
        arguments,
        name=inspected_target.session_name,
        record=WorkflowRunner.session_record_path(
            inspected_target.output_dir,
            inspected_target.session_name,
        ),
        saved=inspected_target.saved_record_exists,
        reference_output_dir=project_output_dir,
        explicit_output_dir=explicit_output_dir,
    )

    if not config.detach:
        handoff_args = tuple(strip_pause_after_cost_args(arguments))
        prearmed_pause_path: Path | None = None
        prior_pause_bytes: bytes | None = None
        if config.pause_after_cost is not None and (
            not inspected_target.saved_record_exists or config.session_action == "resume"
        ):
            from forersi.workflow_runtimes.monitoring.budget_pacing import (
                arm_operator_pause_after_cost,
                collect_richer_session_usage,
                operator_pause_state_path,
            )

            target_session_dir = WorkflowRunner.session_directory(
                inspected_target.output_dir,
                inspected_target.session_name,
            )
            prearmed_pause_path = operator_pause_state_path(target_session_dir)
            if prearmed_pause_path.is_file():
                prior_pause_bytes = prearmed_pause_path.read_bytes()
            initial_cost: float | None = None
            if not inspected_target.saved_record_exists:
                if config.workflow.attach_inner and Path(config.workflow.attach_inner).is_dir():
                    initial_cost = collect_richer_session_usage(
                        Path(config.workflow.attach_inner)
                    ).total.cost_usd
                else:
                    initial_cost = 0.0
            arm_operator_pause_after_cost(
                target_session_dir,
                config.pause_after_cost,
                current_cost_usd=initial_cost,
            )
        if handed_off := maybe_handoff_to_gpu_terminal(
            inspected_target.session_name,
            handoff_args,
        ):
            print(handed_off)
            return
        if prearmed_pause_path is not None:
            if prior_pause_bytes is not None:
                from forersi.utils.paths import write_private_bytes

                write_private_bytes(prearmed_pause_path, prior_pause_bytes)
            else:
                prearmed_pause_path.unlink(missing_ok=True)

    try:
        with session_startup(inspected_target.session_name):
            name, config.output_dir = await asyncio.to_thread(
                materialize_cli_session_target,
                inspected_target,
                cache_dir=explicit_cache_dir,
            )
        if not inspected_target.saved_record_exists and config.workflow.references:
            resolved_references = await asyncio.to_thread(
                WorkflowRunner.resolve_reference_sessions,
                config.workflow.references,
                project_output_dir,
                cache_dir=explicit_cache_dir,
                explicit_output_dir=explicit_output_dir,
            )
            config.workflow.references = tuple(
                str(reference.directory) for reference in resolved_references
            )
    except SessionLockedError as error:
        raise SystemExit(f"forersi: {error}") from None
    except (OSError, ValueError, RuntimeError) as error:
        usage_error(str(error))
    config.session = name
    config.output_dir = resolve_session_storage(name, config.output_dir)
    record = WorkflowRunner.session_record_path(config.output_dir, name)
    saved = record.is_file()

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
        await cancel_lazy_pane_hydration(name)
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
        except SessionLockedError as error:
            if stop_requested:
                raise SystemExit(f"forersi: {error}") from None


async def dispatch_workflow_check(
    config: Config,
    *,
    explicit_output_dir: bool = False,
) -> None:
    """Execute `forersi check`: Layer-1 physical static check followed by read-only LLM walkthrough.

    Dispatch flow:
        resolve `--reference` dirs --> run Layer-1 `verify_workflow_contracts` (0 tokens)
          +-- violations present       --> print static report to stderr (exit 1)
          +-- `--static-only`          --> print static report (exit 0)
          +-- full pre-flight check    --> print static report --> run zero-history read-only
                                           source walkthrough --> print report + usage
                                           (exit 0 READY, 3 RISK or 0 with `--allow-risk`, 1 BLOCKED)
    """
    from forersi.logging import setup_logging
    from forersi.sessions.manager import read_session_bindings
    from forersi.sessions.portability import inspect_cli_session_target
    from forersi.workflow_runtimes.loader import detect_active_session_workflow_spec
    from forersi.workflow_runtimes.workflow_check import (
        format_walkthrough_terminal_report,
        run_workflow_cognitive_check,
        verify_workflow_contracts,
    )

    setup_logging(config.logging)
    reference_dirs: tuple[Path, ...] = ()
    if config.workflow.references:
        try:
            bindings = await asyncio.to_thread(read_session_bindings)
            resolved_list: list[Path] = []
            for ref_name in config.workflow.references:
                inspected_ref = await asyncio.to_thread(
                    inspect_cli_session_target,
                    ref_name,
                    config.output_dir,
                    bindings=bindings,
                    explicit_output_dir=explicit_output_dir,
                    allow_new_directory=False,
                    bind_storage=False,
                    allow_bound_fallback=True,
                )
                if not inspected_ref.saved_record_exists:
                    raise ValueError(f"Referenced session {ref_name!r} does not exist.")
                ref_path = inspected_ref.session_directory.resolve()
                if ref_path not in resolved_list:
                    resolved_list.append(ref_path)
            reference_dirs = tuple(resolved_list)
        except (OSError, ValueError, RuntimeError) as error:
            usage_error(str(error))

    reference_workflow_specs = tuple(
        dict.fromkeys(
            spec
            for ref_dir in reference_dirs
            if (spec := detect_active_session_workflow_spec(ref_dir))
        )
    )
    try:
        bundle = await asyncio.to_thread(
            verify_workflow_contracts,
            config.workflow.workflow_name,
            task_file=config.workflow.task,
            skills=config.workflow.skills,
            knowledge=config.workflow.knowledge,
            reference_workflow_specs=reference_workflow_specs,
        )
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(f"forersi: {error}") from None

    static_report = bundle.format_static_report()
    if bundle.violations:
        print(static_report, file=sys.stderr)
        raise SystemExit(1)

    print(static_report)
    if config.static_only:
        return

    try:
        cognitive = await run_workflow_cognitive_check(
            bundle,
            config=config,
            reference_directories=reference_dirs,
        )
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(f"forersi: {error}") from None

    print(format_walkthrough_terminal_report(cognitive))
    gate_code = cognitive.exit_code(allow_risk=config.allow_risk)
    if gate_code:
        raise SystemExit(gate_code)


async def dispatch_local_session_action(
    config: Config,
    *,
    explicit_output_dir: bool = False,
) -> None:
    """Execute non-interactive local `list`, `stop`, or `delete` commands."""
    # Lazy-import session storage modules so non-session flags avoid loading SQLite.
    from forersi.logging import setup_logging
    from forersi.sessions.manager import (
        delete_session,
        list_sessions,
        session_startup,
        stop_session,
        unbind_session_storage,
    )
    from forersi.sessions.portability import inspect_cli_session_target

    setup_logging(config.logging)
    if config.session_action == "list":
        await list_sessions(config.output_dir)
        return
    try:
        inspected_action_target = await asyncio.to_thread(
            inspect_cli_session_target,
            config.session,
            config.output_dir,
            explicit_output_dir=explicit_output_dir,
            bind_storage=False,
        )
        name = inspected_action_target.session_name
        config.output_dir = inspected_action_target.output_dir
        config.session = name
        honor_binding = (
            not explicit_output_dir
            and not inspected_action_target.explicit_directory
            and not (
                inspected_action_target.saved_record_exists
                and inspected_action_target.stale_bound_output is not None
            )
        )
        with session_startup(name):
            command = stop_session if config.session_action == "stop" else delete_session
            await command(name, config.output_dir, honor_binding=honor_binding)
            if (
                config.session_action == "delete"
                and not explicit_output_dir
                and inspected_action_target.stale_bound_output is not None
            ):
                unbind_session_storage(name, inspected_action_target.stale_bound_output)
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(f"forersi: {error}") from None


def validate_session_launch_state(
    config: Config,
    arguments: Sequence[str],
    *,
    name: str,
    record: Path,
    saved: bool,
    reference_output_dir: Path | None = None,
    explicit_output_dir: bool = False,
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
    if not saved and config.session_action == "resume":
        usage_error(f"Session {name!r} does not exist.")
    if config.workflow.account_profiles or config.workflow.entry_effort is not None:
        import json

        effective_harness = config.workflow.harness_or_default
        if saved and config.workflow.harness is None:
            try:
                raw_record = json.loads(record.read_text(encoding="utf-8"))
            except (OSError, ValueError) as error:
                usage_error(str(error))
            if isinstance(raw_record, dict) and isinstance(
                saved_harness := raw_record.get("harness"), str
            ):
                cleaned_harness = saved_harness.strip()
                if cleaned_harness:
                    effective_harness = cleaned_harness
        if config.workflow.entry_effort is not None:
            from forersi.agent_runtimes import canonical_harness_name
            from forersi.agent_runtimes.authentication import HARNESS_SUPPORTED_EFFORTS

            try:
                resolved_harness = canonical_harness_name(effective_harness)
            except ValueError as error:
                usage_error(str(error))
            supported_efforts = HARNESS_SUPPORTED_EFFORTS[resolved_harness]
            if config.workflow.entry_effort not in supported_efforts:
                supported_list = ", ".join(sorted(supported_efforts))
                usage_error(
                    f"Harness {resolved_harness!r} does not support --effort "
                    f"{config.workflow.entry_effort!r} (supported: {supported_list})."
                )
        if config.workflow.account_profiles:
            from forersi.agent_runtimes.account_profiles import validate_cli_account_profile_specs

            try:
                validate_cli_account_profile_specs(
                    config.workflow.account_profiles,
                    default_harness=effective_harness,
                )
            except ValueError as error:
                usage_error(str(error))
    if saved and config.session_action is None:
        try:
            conflicts = WorkflowRunner.conflicting_new_session_options(
                record,
                config.workflow,
                supplied_option_names(arguments),
                reference_output_dir=reference_output_dir,
                explicit_output_dir=explicit_output_dir,
            )
        except (OSError, ValueError, KeyError, TypeError) as error:
            usage_error(str(error))
        if conflicts:
            flags = ", ".join(conflicts)
            usage_error(
                f"Session {name!r} already exists with different {flags}; "
                f"omit {flags} to open it or choose a new session name."
            )


def usage_error(message: str) -> NoReturn:
    """Print a CLI usage error to stderr and exit with status 2 before mutating state."""
    print(f"forersi: {message}", file=sys.stderr)
    raise SystemExit(2)
