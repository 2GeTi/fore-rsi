# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Prepare a new ForeRSI session and spawn its detached workflow host process."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from contextlib import ExitStack, suppress
from dataclasses import asdict, replace
from pathlib import Path
from threading import Thread
from time import monotonic
from typing import TYPE_CHECKING, cast

import psutil
from loguru import logger

from forersi.cli.validation import RESUME_OVERRIDE_OPTIONS, supplied_option_names
from forersi.config import Config, LoggingConfig, WorkflowConfig
from forersi.logging import setup_logging
from forersi.sessions.location import (
    cleanup_session_agent_working_directories,
    ensure_saved_session_agent_working_directory,
    resolve_local_workflow_spec_dir,
    split_workflow_spec_class_suffix,
)
from forersi.sessions.manager import (
    bind_session_storage,
    find_terminal_session,
    resolve_session_storage,
    session_startup,
    stop_workflow_and_terminal,
    unbind_session_storage,
)
from forersi.sessions.portability import rebase_relocated_session_directory
from forersi.utils.paths import resolve_project_path, safe_expanduser, write_private_text
from forersi.utils.process import process_create_time, terminate_local_pid_tree
from forersi.utils.terminal import run_terminal, terminal_attached_clients
from forersi.workflow_runtimes.runtime.workflow_runner import WorkflowRunner
from forersi.workflow_runtimes.types import WorkflowState

if TYPE_CHECKING:
    from forersi.ui.tui.tui_runner import TuiRunner

__all__ = [
    "HOST_STARTUP_TIMEOUT_SECONDS",
    "reset_stopped_terminal_session",
    "resume_existing_workflow",
    "run_new_workflow",
    "start_interactive_host",
]

HOST_CONFIG_ENV_VAR = "FORERSI_HOST_CONFIG"
HOST_STARTUP_TIMEOUT_SECONDS = 60.0
STANDBY_RESUME_TIMEOUT_SECONDS = 10.0


async def run_new_workflow(config: Config, terminal: TuiRunner, arguments: Sequence[str]) -> None:
    """Validate a new session, prepare CLI credentials, and start the detached workflow host.

    Called by `forersi.main.main` when launching a brand-new workflow session.

    Startup flow:
        lock session name --> validate workflow & unused session/terminal records
                          --> ensure CLI installed
                          --> [parallel] non-interactive auth check + start terminal server
                              +-- not signed in --> run interactive login on foreground TTY
                          --> bind storage --> prepare Work progress pane
                          --> spawn detached host --> wait for runtime/workflow.json --> release lock
        [any startup error] --> stop newly started terminal & unbind storage (rollback_failed_launch)
    """
    from forersi.agent_runtimes import get_agent_runtime_class
    from forersi.workflow_runtimes.runtime.loader import (
        validate_workflow_spec,
        workflow_requires_agent_runtime,
    )

    name = cast(str, config.session)
    with ExitStack() as startup:
        # Stage 1: serialize startup for `name` and reject existing workflow or terminal records.
        startup.enter_context(session_startup(name))
        anchor_cwd = False
        if config.workflow.task is not None:
            from forersi.workflow_runtimes.exploration_pool.starter_tasks import (
                builtin_task_name_for_path,
            )

            anchor_cwd = builtin_task_name_for_path(config.workflow.task) is not None
        config.output_dir = resolve_session_storage(name, config.output_dir)
        config.cache_dir = resolve_project_path(config.cache_dir, anchor_to_cwd=anchor_cwd)
        if config.logging.file is not None:
            config.logging.file = resolve_project_path(
                config.logging.file, anchor_to_cwd=anchor_cwd
            )
        record = WorkflowRunner.session_record_path(config.output_dir, name)
        if record.exists():
            raise ValueError(
                f"Session {name!r} already exists; use 'forersi resume' or choose a new session name."
            )
        validate_workflow_spec(config.workflow.workflow_name)
        supplied_options = supplied_option_names(arguments)
        WorkflowRunner.resolve_reference_sessions(
            config.workflow.references,
            config.output_dir,
            cache_dir=config.cache_dir if "--cache-dir" in supplied_options else None,
        )
        snapshot = await ensure_unused_terminal_session(name)

        # Stage 2: verify CLI installation when the workflow declares agent roles.
        setup_logging(replace(config.logging, file=None))
        needs_runtime = workflow_requires_agent_runtime(config.workflow.workflow_name)
        runtime_class = get_agent_runtime_class(config.workflow.harness_or_default)
        executable = await runtime_class.ensure_installed() if needs_runtime else Path()
        if (task := config.workflow.task) is not None:
            from forersi.workflow_runtimes.exploration_pool.starter_tasks import (
                builtin_task_name_for_path,
                resolve_task_path,
            )

            resolved_task = resolve_task_path(task) or task.resolve()
            config.workflow.task = resolved_task
            if builtin_task_name_for_path(resolved_task) is not None:
                config.workflow.workflow_name = resolve_local_workflow_spec_for_host(
                    config.workflow.workflow_name
                )
                config.workflow.references = tuple(
                    str(expanded_ref.resolve())
                    if (expanded_ref := safe_expanduser(reference)) is not None
                    and expanded_ref.is_dir()
                    else reference
                    for reference in config.workflow.references
                )

        # Stage 3: launch the terminal workspace and hand off execution to the detached host.
        started = False
        bound = False
        session_dir = WorkflowRunner.session_directory(config.output_dir, name)
        try:
            if config.workflow.account_profiles:
                from forersi.agent_runtimes.account_profiles import (
                    apply_cli_session_account_profiles,
                )

                apply_cli_session_account_profiles(
                    session_dir,
                    config.workflow.account_profiles,
                    default_harness=config.workflow.harness_or_default,
                )
            if needs_runtime:
                ready, _ = await asyncio.gather(
                    runtime_class.can_open_standby(
                        model=config.workflow.entry_model,
                        session_dir=session_dir,
                    ),
                    start_terminal_server_shielded(terminal),
                )
                if not ready:
                    if config.detach:
                        raise RuntimeError(
                            f"Detached startup requires pre-authenticated {runtime_class.harness_name!r} "
                            "credentials; sign in interactively first."
                        )
                    await runtime_class.ensure_authenticated(
                        executable,
                        model=config.workflow.entry_model,
                        session_dir=session_dir,
                    )
            else:
                await start_terminal_server_shielded(terminal)
            bound = bind_session_storage(name, config.output_dir)
            workspace_id = await terminal.prepare()
            await start_interactive_host(config, record, workspace_id, arguments, mode="run")
            started = True
            startup.close()
        finally:
            if not started:
                await rollback_failed_launch(
                    name,
                    config.output_dir,
                    record=record,
                    snapshot=snapshot,
                    bound=bound,
                )


async def resume_existing_workflow(
    config: Config,
    terminal: TuiRunner,
    arguments: Sequence[str],
    *,
    standby: bool = False,
) -> bool:
    """Attach to, open in standby, or actively resume an existing workflow session.

    Called by `forersi.main.main` for both `forersi resume` (`standby=False`) and plain
    `forersi [--session NAME]` on a saved session (`standby=True`). Returns `True` when a
    live or standby workflow host is attached, or `False` when falling back to the offline
    read-only `Work progress` viewer (`--archived`).

    Resume and standby routing:
        lock session name --> read runtime/workflow.json
            +-- observed RUNNING  --> attach existing terminal server --> return True
            +-- standby_live      --> standby=True: attach
                                      standby=False & no overrides: write runtime/.resume-request
                                          --> wait until the standby host reports RUNNING --> attach
                                          +-- standby host exited instead --> continue below
                                      standby=False & overrides: stop standby host & restart below
            +-- stopped / finished
                +-- standby=True & (workflow lacks standby or backend unavailable)
                |                                      --> start saved terminal viewer --> return False
                +-- otherwise                          --> verify CLI/auth (if resume)
                                                       --> reset stopped terminal snapshot
                                                       --> start terminal & spawn host(mode="standby"|"resume")
                                                       --> return True
    """
    from forersi.agent_runtimes import get_agent_runtime_class
    from forersi.workflow_runtimes.runtime.loader import (
        validate_saved_workflow_session,
        validate_workflow_spec,
        workflow_requires_agent_runtime,
        workflow_supports_standby,
    )

    name = cast(str, config.session)
    supplied_options = supplied_option_names(arguments)
    has_cli_overrides = bool(supplied_options & RESUME_OVERRIDE_OPTIONS)

    with session_startup(name):
        config.output_dir = resolve_session_storage(name, config.output_dir)
        session_dir = WorkflowRunner.session_directory(config.output_dir, name)
        rebase_relocated_session_directory(
            session_dir,
            output_dir=config.output_dir,
            cache_dir=config.cache_dir if "--cache-dir" in supplied_options else None,
        )
        record = WorkflowRunner.session_record_path(config.output_dir, name)
        session = WorkflowRunner.read_workflow_session(session_dir)
        if session is None:
            raise ValueError(f"Session {name!r} does not exist.")
        if session["session_name"] != name:
            raise ValueError(f"The saved workflow record does not belong to session {name!r}.")
        observed_state = WorkflowState(str(session.get("state", WorkflowState.UNKNOWN)))
        if observed_state == WorkflowState.UNKNOWN:
            raise ValueError(f"Session {name!r} has no known workflow state.")

        if (
            not standby
            and "--account-profile" in supplied_options
            and config.workflow.account_profiles
        ):
            from forersi.agent_runtimes.account_profiles import apply_cli_session_account_profiles

            apply_cli_session_account_profiles(
                session_dir,
                config.workflow.account_profiles,
                default_harness=str(session.get("harness") or config.workflow.harness_or_default),
            )

        # Already running: attach directly without restarting the host or terminal panes.
        if observed_state == WorkflowState.RUNNING:
            if (
                "--pause-after-cost" in supplied_options
                and config.workflow.pause_after_cost is not None
            ):
                from forersi.workflow_runtimes.runtime.workflow_runner import (
                    arm_operator_pause_from_delta,
                )

                arm_operator_pause_from_delta(
                    session_dir,
                    config.workflow.pause_after_cost,
                    armed_for_next_resume=False,
                    preserve_triggered=False,
                )
            setup_logging(config.logging)
            await terminal.start_server(saved=True)
            bind_session_storage(name, config.output_dir)
            await terminal.prepare()
            return True

        if not standby:
            from forersi.workflow_runtimes.handoffs.quota_recovery import activate_due_quota_profile

            activate_due_quota_profile(session_dir)

        if session.get("standby_live") and standby:
            if (
                "--pause-after-cost" in supplied_options
                and config.workflow.pause_after_cost is not None
            ):
                from forersi.workflow_runtimes.runtime.workflow_runner import (
                    arm_operator_pause_from_delta,
                )

                arm_operator_pause_from_delta(
                    session_dir,
                    config.workflow.pause_after_cost,
                    armed_for_next_resume=True,
                    preserve_triggered=True,
                )
            setup_logging(config.logging)
            await terminal.start_server()
            bind_session_storage(name, config.output_dir)
            await terminal.prepare()
            return True

        _, workflow_spec, merged_workflow, resolved_cache = WorkflowRunner.resolve_saved_config(
            record,
            config.workflow,
            supplied_options,
            default_cache_dir=config.cache_dir if "--cache-dir" in supplied_options else None,
        )
        config.workflow = merged_workflow
        config.cache_dir = resolved_cache
        if (
            isinstance(saved_wd := session.get("working_directory"), str)
            and Path(saved_wd).is_dir()
        ):
            os.chdir(saved_wd)
        ensure_saved_session_agent_working_directory(session_dir, materialize=False)
        validate_workflow_spec(workflow_spec)
        validate_saved_workflow_session(workflow_spec, session_dir)
        runtime_class = get_agent_runtime_class(merged_workflow.harness_or_default)

        setup_logging(replace(config.logging, file=None))
        server_ready = False
        if standby:
            if not workflow_supports_standby(workflow_spec):
                can_standby = False
            else:
                await reset_stopped_terminal_session(name)
                can_standby, _ = await asyncio.gather(
                    runtime_class.can_open_standby(
                        model=merged_workflow.entry_model,
                        session_dir=session_dir,
                    ),
                    start_terminal_server_shielded(terminal),
                )
                server_ready = True
            if not can_standby:
                from forersi.agent_runtimes.usage.saved_transcript import (
                    discover_saved_members,
                    mount_saved_member_panes,
                )
                from forersi.workflow_runtimes.handoffs.roster import (
                    resolve_external_session_member_roster,
                )

                if not server_ready:
                    await reset_stopped_terminal_session(name)
                    await terminal.start_server(saved=True)
                bind_session_storage(name, config.output_dir)
                workspace_id = await terminal.prepare()

                def _load_offline_roster() -> list[tuple[str, str, str, str, str, int]]:
                    pairs = discover_saved_members(session_dir)
                    return resolve_external_session_member_roster(
                        session_dir,
                        workflow_state=observed_state.value,
                        session_live=False,
                        saved_pairs=pairs,
                    )

                roster = await asyncio.to_thread(_load_offline_roster)
                await mount_saved_member_panes(
                    name,
                    session_dir,
                    workspace_id,
                    member_states={(wg, ag): st for wg, ag, st, _, _, _ in roster},
                    member_tool_calls={(wg, ag): tc for wg, ag, _, _, _, tc in roster},
                )
                if (
                    "--pause-after-cost" in supplied_options
                    and config.workflow.pause_after_cost is not None
                ):
                    from forersi.workflow_runtimes.runtime.workflow_runner import (
                        arm_operator_pause_from_delta,
                    )

                    arm_operator_pause_from_delta(
                        session_dir,
                        config.workflow.pause_after_cost,
                        armed_for_next_resume=True,
                        preserve_triggered=True,
                    )
                return False
        else:
            from forersi.agent_runtimes import canonical_harness_name
            from forersi.agent_runtimes.account_profiles import has_explicit_env_credentials
            from forersi.workflow_runtimes.exploration_pool.task import Task

            needs_runtime = workflow_requires_agent_runtime(workflow_spec)
            default_harness = canonical_harness_name(merged_workflow.harness_or_default)
            first_model = merged_workflow.entry_model if default_harness == "pi" else None
            targets: list[tuple[str, str | None]] = (
                [(default_harness, first_model)] if needs_runtime else []
            )
            if (
                needs_runtime
                and (saved_revision := Task(session_dir, auto_start_clock=False).current_task)
                is not None
            ):
                for (
                    role_name,
                    allocations,
                ) in saved_revision.task_submission.agent_team.roles.items():
                    if role_name == "Coordinator":
                        continue
                    for allocation in allocations:
                        if allocation.quota != 0:
                            role_harness = (
                                canonical_harness_name(allocation.harness)
                                if allocation.harness is not None
                                else default_harness
                            )
                            model_check = allocation.model if role_harness == "pi" else None
                            pair = (role_harness, model_check)
                            if pair not in targets:
                                targets.append(pair)
            env_before = dict(os.environ)
            resolved_targets = [
                (
                    target_runtime := get_agent_runtime_class(target_harness),
                    await target_runtime.ensure_installed(),
                    target_model,
                )
                for target_harness, target_model in targets
            ]
            standby_live = bool(session.get("standby_live"))
            if not standby_live:
                await reset_stopped_terminal_session(name)
                *auth_ok, _ = await asyncio.gather(
                    *(
                        rt.can_open_standby(model=tm, session_dir=session_dir)
                        for rt, _, tm in resolved_targets
                    ),
                    start_terminal_server_shielded(terminal),
                )
                server_ready = True
            else:
                auth_ok = list(
                    await asyncio.gather(
                        *(
                            rt.can_open_standby(model=tm, session_dir=session_dir)
                            for rt, _, tm in resolved_targets
                        )
                    )
                )
            for (target_runtime, executable, target_model), ok in zip(
                resolved_targets, auth_ok, strict=True
            ):
                if not ok:
                    if config.detach:
                        raise RuntimeError(
                            f"Detached resume requires pre-authenticated {target_runtime.harness_name!r} "
                            "credentials; sign in interactively first."
                        )
                    await target_runtime.ensure_authenticated(
                        executable,
                        model=target_model,
                        session_dir=session_dir,
                    )
            env_changed = dict(os.environ) != env_before
            explicit_env_supplied = any(
                has_explicit_env_credentials(rt.harness_name) for rt, _, _ in resolved_targets
            )

            # Wake an already-open standby host once foreground CLI/auth checks pass, or respawn
            # the workflow host in place (keeping a healthy `forersi-terminal` server live) when
            # new credentials or CLI overrides were supplied.
            if standby_live:
                if not has_cli_overrides and not env_changed and not explicit_env_supplied:
                    from forersi.workflow_runtimes.handoffs.quota_recovery import (
                        PRESERVE_PAUSE_AT_COST_ENV_VAR,
                    )

                    setup_logging(config.logging)
                    if await request_standby_resume(
                        session_dir,
                        preserve_pause_at_cost=(
                            os.environ.get(PRESERVE_PAUSE_AT_COST_ENV_VAR) == "1"
                        ),
                    ):
                        await terminal.start_server()
                        bind_session_storage(name, config.output_dir)
                        await terminal.prepare()
                        return True
                else:
                    existing_terminal = await find_terminal_session(name)
                    if (
                        not has_cli_overrides
                        and existing_terminal is not None
                        and bool(existing_terminal.get("running"))
                        and existing_terminal.get("connection_error") is None
                    ):
                        await WorkflowRunner.stop_workflow_session(
                            name,
                            config.output_dir,
                            teardown_leases=False,
                        )
                        server_ready = True
                    else:
                        await stop_workflow_and_terminal(
                            name,
                            config.output_dir,
                            existing_terminal,
                            teardown_leases=False,
                        )

        if not server_ready:
            await reset_stopped_terminal_session(name)
        started = False
        try:
            if not server_ready:
                await start_terminal_server_shielded(terminal)
            bind_session_storage(name, config.output_dir)
            workspace_id = await terminal.prepare()
            await start_interactive_host(
                config,
                record,
                workspace_id,
                arguments,
                mode="standby" if standby else "resume",
            )
            started = True
        finally:
            if not started:
                try:
                    current = await find_terminal_session(name)
                    if current and (
                        current["running"] or current.get("connection_error") is not None
                    ):
                        await run_terminal(["session", "stop", "--", name], capture_output=True)
                except (OSError, subprocess.CalledProcessError):
                    logger.exception(
                        "Could not stop the terminal after resume failed for session {}", name
                    )
        return True


async def start_interactive_host(
    config: Config,
    record: Path,
    workspace_id: str,
    arguments: Sequence[str],
    *,
    mode: str = "run",
    preserve_pause_at_cost: bool = False,
) -> None:
    """Spawn the detached workflow host subprocess and wait until it publishes its PID in `runtime/workflow.json`.

    Called by `run_new_workflow` (`mode="run"`) and `resume_existing_workflow` (`mode="resume"` or
    `mode="standby"`). Reaps and terminates `host` if cancelled or if startup exceeds
    `HOST_STARTUP_TIMEOUT_SECONDS`.

    Host handshake:
        spawn `python -P -m forersi.sessions.host <mode> <workspace_id> ...`
            --> poll `runtime/workflow.json` up to `HOST_STARTUP_TIMEOUT_SECONDS`
                +-- CancelledError --> stop/terminate child and wait before re-raising
                +-- startup deadline exceeded --> terminate/kill & reap child --> raise RuntimeError
                +-- child exited early without publishing --> raise RuntimeError pointing to `runtime/workflow.log`
                +-- published --> spawn daemon reaper thread --> return
    """
    session_dir = WorkflowRunner.session_directory(config.output_dir, cast(str, config.session))
    raw_log = config.logging.file or WorkflowRunner.host_log_path(session_dir)
    log_path = safe_expanduser(raw_log)
    if log_path is None:
        raise ValueError(f"Invalid --log-file path: {str(raw_log)!r}.")
    log_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    boot_log_path = log_path.with_name(".workflow-boot.log")
    from forersi.workflow_runtimes.handoffs.quota_recovery import (
        PRESERVE_PAUSE_AT_COST_ENV_VAR,
        detached_recovery_process_env,
    )

    preserve_pause = preserve_pause_at_cost or (
        os.environ.get(PRESERVE_PAUSE_AT_COST_ENV_VAR) == "1"
    )
    extra_env = {HOST_CONFIG_ENV_VAR: serialize_host_config(config)}
    if preserve_pause:
        extra_env[PRESERVE_PAUSE_AT_COST_ENV_VAR] = "1"
    host_env = detached_recovery_process_env(extra=extra_env)
    with boot_log_path.open("wb") as boot_diagnostics:
        host = subprocess.Popen(
            [sys.executable, "-P", "-m", __name__, mode, workspace_id, *arguments],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=boot_diagnostics,
            env=host_env,
            start_new_session=os.name != "nt",
            creationflags=subprocess.DETACHED_PROCESS if os.name == "nt" else 0,
        )

    try:
        expected_created_at: float | None = process_create_time(psutil.Process(host.pid))
    except psutil.Error:
        expected_created_at = None

    pid_key = "standby_pid" if mode == "standby" else "pid"
    created_at_key = "standby_created_at" if mode == "standby" else "process_created_at"

    def record_published() -> bool:
        if not record.is_file():
            return False
        try:
            data = json.loads(record.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        published_pid = data.get(pid_key)
        if published_pid == host.pid:
            if expected_created_at is not None and data.get(created_at_key) != expected_created_at:
                return False
        elif os.name == "nt" and isinstance(published_pid, int) and published_pid > 0:
            # Windows venv python.exe redirects to a child interpreter that publishes its own PID.
            try:
                published = psutil.Process(published_pid)
                if process_create_time(published) != data.get(created_at_key) or not any(
                    parent.pid == host.pid
                    and (
                        expected_created_at is None
                        or process_create_time(parent) == expected_created_at
                    )
                    for parent in published.parents()
                ):
                    return False
            except psutil.Error:
                return False
        else:
            return False
        return mode == "standby" or data.get("state") in (
            WorkflowState.RUNNING.value,
            WorkflowState.COMPLETED.value,
            WorkflowState.STOPPED.value,
        )

    async def wait_for_record(*, deadline: float | None) -> bool:
        poll_interval = 0.015
        while not record_published() and host.poll() is None:
            if deadline is not None and monotonic() >= deadline:
                return False
            await asyncio.sleep(poll_interval)
            poll_interval = min(WorkflowConfig.STOP_POLL_INTERVAL_SECONDS, poll_interval * 1.8)
        return record_published()

    async def terminate_unstarted_host() -> None:
        if host.poll() is None:
            await terminate_local_pid_tree(host.pid, grace_seconds=1.5)
        with suppress(OSError):
            await asyncio.to_thread(host.wait)

    startup_deadline = monotonic() + HOST_STARTUP_TIMEOUT_SECONDS
    published = False
    timed_out = False
    try:
        published = await wait_for_record(deadline=startup_deadline)
        if not published and host.poll() is None:
            timed_out = True
            await terminate_unstarted_host()
    except asyncio.CancelledError:
        if os.name == "nt":
            await wait_for_record(deadline=monotonic() + 2.0)
            if record_published():
                await WorkflowRunner.stop_workflow_session(
                    cast(str, config.session),
                    config.output_dir,
                )
        await terminate_unstarted_host()
        raise

    status = host.poll()
    if timed_out or not published or (status is not None and status != 0):
        with suppress(OSError):
            if boot_log_path.is_file() and (boot_bytes := boot_log_path.read_bytes()):
                with log_path.open("ab") as log_stream:
                    log_stream.write(boot_bytes)
            boot_log_path.unlink(missing_ok=True)
        if timed_out:
            raise RuntimeError(
                f"Workflow host did not publish startup state within {HOST_STARTUP_TIMEOUT_SECONDS:.0f}s; "
                f"see {log_path}."
            )
        raise RuntimeError(
            f"Workflow host exited with status {status} before startup finished; see {log_path}."
        )
    with suppress(OSError):
        boot_log_path.unlink(missing_ok=True)
    # Reap the child process if it finishes while the launcher process is still attached.
    Thread(target=host.wait, daemon=True).start()


async def reset_stopped_terminal_session(name: str) -> None:
    """Stop any lingering terminal server for `name` and clear stale pane snapshots before resume."""
    result = await run_terminal(["session", "info", "--json"], name, capture_output=True)
    existing = json.loads(result.stdout)
    if existing["running"] or existing.get("connection_error") is not None:
        await run_terminal(["session", "stop", "--", name], capture_output=True)
    session_dir = Path(existing["session_dir"])
    raw_snapshot_files = existing.get("snapshot_files")
    snapshot_files = (
        [str(entry) for entry in raw_snapshot_files if isinstance(entry, str) and entry]
        if isinstance(raw_snapshot_files, list) and raw_snapshot_files
        else ["session.json", "session-history.json"]
    )
    for filename in snapshot_files:
        (session_dir / filename).unlink(missing_ok=True)


async def run_interactive_host(
    mode: str,
    workspace_id: str,
    arguments: Sequence[str],
) -> None:
    """Run or resume the selected workflow inside `workspace_id` from the detached host subprocess."""
    from forersi.ui.tui.work_progress.runtime import (
        consume_staged_runtime_pythonpath,
    )
    from forersi.workflow_runtimes.runtime.loader import create_workflow_runner

    consume_staged_runtime_pythonpath()
    serialized_config = os.environ.pop(HOST_CONFIG_ENV_VAR, None)
    if not serialized_config:
        raise RuntimeError(f"Missing {HOST_CONFIG_ENV_VAR} in detached workflow host.")
    config = deserialize_host_config(serialized_config)
    if config.session is None:
        config.session = Config.DEFAULT_SESSION_NAME
    anchor_cwd = False
    if config.workflow.task is not None:
        from forersi.workflow_runtimes.exploration_pool.starter_tasks import (
            builtin_task_name_for_path,
        )

        anchor_cwd = builtin_task_name_for_path(config.workflow.task) is not None
    config.output_dir = resolve_session_storage(
        config.session,
        resolve_project_path(config.output_dir, anchor_to_cwd=anchor_cwd),
    )
    config.cache_dir = resolve_project_path(config.cache_dir, anchor_to_cwd=anchor_cwd)
    session_dir = WorkflowRunner.session_directory(config.output_dir, config.session)
    record = WorkflowRunner.session_record_path(config.output_dir, config.session)
    with suppress(OSError), open(os.devnull, "wb") as null_stream:
        os.dup2(null_stream.fileno(), 2)
    setup_logging(config.logging, interactive_log=WorkflowRunner.host_log_path(session_dir))
    supplied_options = supplied_option_names(arguments)
    explicit_auto_resume = bool(
        {"--auto-resume-on-quota-reset", "--no-auto-resume-on-quota-reset"} & supplied_options
    )
    explicit_elastic_slots = bool({"--elastic-slots", "--no-elastic-slots"} & supplied_options)
    from forersi.workflow_runtimes.handoffs.quota_recovery import PRESERVE_PAUSE_AT_COST_ENV_VAR

    preserve_pause_at_cost = os.environ.pop(PRESERVE_PAUSE_AT_COST_ENV_VAR, None) == "1"
    resume = mode in ("resume", "standby")
    if mode == "resume":
        from forersi.workflow_runtimes.handoffs.quota_recovery import activate_due_quota_profile

        activate_due_quota_profile(session_dir)
    if resume:
        if (saved_session := WorkflowRunner.read_workflow_session(session_dir)) is not None:
            saved_wd = saved_session.get("working_directory")
            if isinstance(saved_wd, str) and Path(saved_wd).is_dir():
                os.chdir(saved_wd)
        ensure_saved_session_agent_working_directory(session_dir)
        _, _, config.workflow, config.cache_dir = WorkflowRunner.resolve_saved_config(
            record,
            config.workflow,
            supplied_options,
            default_cache_dir=config.cache_dir if "--cache-dir" in supplied_options else None,
        )
    elif (task := config.workflow.task) is not None:
        from forersi.workflow_runtimes.exploration_pool.starter_tasks import (
            builtin_task_name_for_path,
            resolve_task_path,
        )

        resolved_task = resolve_task_path(task) or task.resolve()
        config.workflow.task = resolved_task
        if builtin_task_name_for_path(resolved_task) is not None:
            config.workflow.workflow_name = resolve_local_workflow_spec_for_host(
                config.workflow.workflow_name
            )
    if not resume and (
        config.workflow.cost_budget is not None or config.workflow.time_budget is not None
    ):
        caps_payload = {
            "cost_budget": config.workflow.cost_budget,
            "time_budget": config.workflow.time_budget,
        }
        write_private_text(
            session_dir / WorkflowConfig.RUNTIME_DIR_NAME / "task" / "cli_budget_caps.json",
            json.dumps(caps_payload, indent=2) + "\n",
        )
    current_resume = resume
    current_standby = mode == "standby"
    try:
        while True:
            runner = create_workflow_runner(
                config,
                resume=current_resume,
                standby=current_standby,
                auto_resume_configured=explicit_auto_resume,
                elastic_slots_configured=explicit_elastic_slots,
                preserve_pause_at_cost=preserve_pause_at_cost,
            )
            outcome = await runner.run(workspace_id)
            if (
                runner.workflow.host_cancelled
                or runner.workflow.standby
                or runner.workflow.storage_abandoned
                or outcome not in (WorkflowState.STOPPED, WorkflowState.COMPLETED)
                or (await terminal_attached_clients(config.session) or 0) <= 0
            ):
                break
            _, workflow_spec, config.workflow, config.cache_dir = (
                WorkflowRunner.resolve_saved_config(
                    record,
                    config.workflow,
                    set(),
                    default_cache_dir=config.cache_dir,
                )
            )
            if not await can_enter_standby_after_stop(
                workflow_spec,
                config.workflow,
                session_dir=session_dir,
            ):
                break
            current_resume = True
            current_standby = True
            explicit_auto_resume = False
            explicit_elastic_slots = False
            preserve_pause_at_cost = False
    except asyncio.CancelledError:
        raise
    except BaseException:
        logger.exception("Unhandled exception in detached workflow host for {!r}", config.session)
        raise
    finally:
        await stop_unattached_terminal_on_host_exit(config.session, session_dir)
        if await terminal_attached_clients(config.session) in (0, None):
            from forersi.workflow_runtimes.handoffs.quota_recovery import (
                spawn_detached_quota_resume_watcher,
            )

            spawn_detached_quota_resume_watcher(config.session, session_dir)


async def can_enter_standby_after_stop(
    workflow_spec: str,
    workflow_config: WorkflowConfig,
    *,
    session_dir: Path | None = None,
) -> bool:
    """Return whether a stopped/completed interactive run can transition in-process into `standby`."""
    from forersi.agent_runtimes import get_agent_runtime_class
    from forersi.workflow_runtimes.runtime.loader import (
        workflow_requires_agent_runtime,
        workflow_supports_standby,
    )

    if not workflow_supports_standby(workflow_spec):
        return False
    if not workflow_requires_agent_runtime(workflow_spec):
        return True
    runtime_class = get_agent_runtime_class(workflow_config.harness_or_default)
    return await runtime_class.can_open_standby(
        model=workflow_config.entry_model,
        session_dir=session_dir,
    )


# ------------------------------------------------------------------
# Standby handshake, terminal startup, and rollback helpers
# ------------------------------------------------------------------


async def request_standby_resume(
    session_dir: Path,
    *,
    preserve_pause_at_cost: bool = False,
) -> bool:
    """Ask the live standby host of `session_dir` to activate and wait for its answer.

    Called by `resume_existing_workflow` for `forersi resume` while a standby host is open.
    Returns True once the host consumes `runtime/.resume-request` (either promoting
    `runtime/workflow.json` to `RUNNING` when auto-runnable, or unpausing and focusing the
    Coordinator when a completed or stopped task awaits user instructions), or False when the
    standby host exits without consuming the request so the caller can spawn a fresh resume host.
    """
    request = WorkflowRunner.resume_request_path(session_dir)
    payload = "resume_preserve_pause\n" if preserve_pause_at_cost else "resume\n"
    write_private_text(request, payload)
    deadline = monotonic() + STANDBY_RESUME_TIMEOUT_SECONDS
    poll_interval = 0.015
    while (
        request.is_file()
        and (session := WorkflowRunner.read_workflow_session(session_dir)) is not None
        and session.get("standby_live")
    ):
        if monotonic() >= deadline:
            request.unlink(missing_ok=True)
            raise ValueError(
                f"The standby workflow host did not resume within {STANDBY_RESUME_TIMEOUT_SECONDS:.0f}s; "
                f"see {WorkflowRunner.host_log_path(session_dir)}."
            )
        await asyncio.sleep(poll_interval)
        poll_interval = min(WorkflowConfig.STOP_POLL_INTERVAL_SECONDS, poll_interval * 1.8)
    session = WorkflowRunner.read_workflow_session(session_dir)
    if session is not None and (
        session.get("state") == WorkflowState.RUNNING.value or session.get("standby_live")
    ):
        return True
    request.unlink(missing_ok=True)
    return False


async def ensure_unused_terminal_session(name: str) -> Path:
    """Verify no running or saved terminal session already owns `name`; return its snapshot path."""
    result = await run_terminal(["session", "info", "--json"], name, capture_output=True)
    existing = json.loads(result.stdout)
    snapshot = Path(existing["session_dir"]) / "session.json"
    if (
        existing["running"]
        or existing.get("connection_error") is not None
        or snapshot.exists()
        or snapshot.is_symlink()
    ):
        raise SystemExit(
            f"forersi: A terminal session named {name!r} already exists; choose a new session name."
        )
    return snapshot


async def start_terminal_server_shielded(terminal: TuiRunner) -> None:
    """Start the terminal server, waiting for spawning to settle before propagating cancellation."""
    server = asyncio.create_task(terminal.start_server())
    try:
        await asyncio.shield(server)
    except asyncio.CancelledError:
        await asyncio.gather(server, return_exceptions=True)
        raise


def serialize_host_config(config: Config) -> str:
    """Encode a validated `Config` into JSON for direct handoff to the detached host subprocess."""
    raw = asdict(config)
    raw["output_dir"] = str(config.output_dir)
    raw["cache_dir"] = str(config.cache_dir)
    raw["workflow"]["task"] = (
        str(config.workflow.task) if config.workflow.task is not None else None
    )
    raw["workflow"]["references"] = list(config.workflow.references)
    raw["workflow"]["skills"] = list(config.workflow.skills)
    raw["workflow"]["knowledge"] = list(config.workflow.knowledge)
    raw["workflow"]["account_profiles"] = list(config.workflow.account_profiles)
    raw["logging"]["file"] = str(config.logging.file) if config.logging.file is not None else None
    return json.dumps(raw)


def deserialize_host_config(payload: str) -> Config:
    """Reconstruct `Config` inside `run_interactive_host` without re-importing `tyro`."""
    raw = json.loads(payload)
    workflow_payload = raw["workflow"]
    logging_payload = raw["logging"]
    return Config(
        session_action=raw.get("session_action"),
        session=raw.get("session"),
        ssh=raw.get("ssh"),
        output_dir=Path(raw["output_dir"]),
        cache_dir=Path(raw["cache_dir"]),
        detach=bool(raw.get("detach", False)),
        timeout=(
            float(raw_timeout)
            if (raw_timeout := raw.get("timeout")) is not None
            else None
        ),
        budget=(
            float(raw_budget)
            if (raw_budget := raw.get("budget")) is not None
            else None
        ),
        workflow=WorkflowConfig(
            workflow_name=workflow_payload["workflow_name"],
            task=(
                Path(workflow_payload["task"]) if workflow_payload.get("task") is not None else None
            ),
            references=tuple(workflow_payload.get("references") or ()),
            skills=tuple(workflow_payload.get("skills") or ()),
            knowledge=tuple(workflow_payload.get("knowledge") or ()),
            account_profiles=tuple(workflow_payload.get("account_profiles") or ()),
            harness=workflow_payload.get("harness"),
            entry_model=workflow_payload.get("entry_model"),
            entry_effort=workflow_payload.get("entry_effort"),
            max_attempts=int(workflow_payload["max_attempts"]),
            elastic_slots=bool(workflow_payload.get("elastic_slots", False)),
            auto_resume_on_quota_reset=bool(
                workflow_payload.get("auto_resume_on_quota_reset", False)
            ),
            pause_after_cost=(
                float(raw_pause_after)
                if (raw_pause_after := workflow_payload.get("pause_after_cost")) is not None
                else None
            ),
            cost_budget=(
                float(raw_cost_budget)
                if (raw_cost_budget := workflow_payload.get("cost_budget")) is not None
                else (
                    float(raw_budget_fb)
                    if (raw_budget_fb := raw.get("budget")) is not None
                    else None
                )
            ),
            time_budget=(
                float(raw_time_budget)
                if (raw_time_budget := workflow_payload.get("time_budget")) is not None
                else (
                    float(raw_timeout_fb)
                    if (raw_timeout_fb := raw.get("timeout")) is not None
                    else None
                )
            ),
        ),
        logging=LoggingConfig(
            level=logging_payload["level"],
            file=(
                Path(logging_payload["file"]) if logging_payload.get("file") is not None else None
            ),
            format=logging_payload["format"],
        ),
    )


def resolve_local_workflow_spec_for_host(workflow_spec: str) -> str:
    """Resolve a relative local `--workflow` directory before switching `cwd` to a starter boundary."""
    local_dir = resolve_local_workflow_spec_dir(workflow_spec)
    if local_dir is None:
        return workflow_spec
    _, class_suffix = split_workflow_spec_class_suffix(workflow_spec)
    if class_suffix:
        return f"{(local_dir / 'workflow.py').resolve()}{class_suffix}"
    return str(local_dir)


async def rollback_failed_launch(
    name: str,
    output_dir: Path,
    *,
    record: Path,
    snapshot: Path,
    bound: bool,
) -> None:
    """Stop a terminal started by this failed launch and release any unpopulated storage binding."""
    try:
        current = await find_terminal_session(name)
        if current and (current["running"] or current.get("connection_error") is not None):
            await run_terminal(["session", "stop", "--", name], capture_output=True)
        if not record.exists():
            snapshot.unlink(missing_ok=True)
            cleanup_session_agent_working_directories(
                WorkflowRunner.session_directory(output_dir, name)
            )
            if bound:
                unbind_session_storage(name, output_dir)
    except (OSError, subprocess.CalledProcessError):
        logger.exception("Could not stop the terminal after startup failed for session {}", name)


async def stop_unattached_terminal_on_host_exit(session_name: str, session_dir: Path) -> None:
    """Stop `session_name`'s terminal server when its host exits with zero attached clients."""
    with suppress(OSError, ValueError, TypeError, KeyError):
        current = WorkflowRunner.read_workflow_session(session_dir)
        if current is not None and (
            current.get("state") == WorkflowState.RUNNING.value or current.get("standby_live")
        ):
            return
    if await terminal_attached_clients(session_name) == 0:
        with suppress(OSError, subprocess.CalledProcessError):
            await run_terminal(["session", "stop", "--", session_name], capture_output=True)


if __name__ == "__main__":
    from forersi.__main__ import run_with_shutdown_signals

    raise SystemExit(
        asyncio.run(
            run_with_shutdown_signals(
                lambda: run_interactive_host(sys.argv[1], sys.argv[2], sys.argv[3:])
            )
        )
    )
