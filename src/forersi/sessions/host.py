# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Prepare a new ForeRSI session, spawn detached hosts, and lazily hydrate retired member panes."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from contextlib import ExitStack, suppress
from dataclasses import asdict, replace
from pathlib import Path
from threading import Thread
from time import monotonic
from typing import IO, TYPE_CHECKING, cast

import psutil
from loguru import logger

from forersi.agent_runtimes.usage.saved_transcript import (
    MAX_HYDRATED_MEMBER_PANES,
    cancel_lazy_pane_hydration,
)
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
from forersi.utils.process import process_create_time, terminate_local_pid_tree_sync
from forersi.utils.terminal import (
    run_terminal,
    terminal_attached_clients,
)
from forersi.workflow_runtimes.types import WorkflowState
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

if TYPE_CHECKING:
    from forersi.ui.tui.tui_runner import TuiRunner

__all__ = [
    "HOST_STARTUP_TIMEOUT_SECONDS",
    "MAX_HYDRATED_MEMBER_PANES",
    "cancel_lazy_pane_hydration",
    "mount_saved_member_panes",
    "reset_stopped_terminal_session",
    "resume_existing_workflow",
    "run_new_workflow",
    "start_interactive_host",
    "strip_pause_after_cost_args",
]

HOST_CONFIG_ENV_VAR = "FORERSI_HOST_CONFIG"
HOST_STARTUP_TIMEOUT_SECONDS = 60.0
STANDBY_RESUME_TIMEOUT_SECONDS = 10.0


async def run_new_workflow(config: Config, terminal: TuiRunner, arguments: Sequence[str]) -> None:
    """Validate a new session, prepare CLI credentials, and start the detached workflow host.

    Startup flow:
        lock session name --> validate workflow & unused session/terminal records
                          --> ensure CLI installed --> auth check || start terminal server
                          --> bind storage --> prepare Work progress pane
                          --> spawn detached host --> wait for runtime/workflow.json
        [any startup error] --> rollback_failed_launch
    """
    from forersi.agent_runtimes import get_agent_runtime_class
    from forersi.workflow_runtimes.loader import (
        validate_workflow_spec,
        workflow_requires_agent_runtime,
    )

    name = cast(str, config.session)
    with ExitStack() as startup:
        startup.enter_context(session_startup(name))
        config.output_dir = resolve_session_storage(name, config.output_dir)
        config.cache_dir = resolve_project_path(config.cache_dir)
        if config.logging.file is not None:
            config.logging.file = resolve_project_path(config.logging.file)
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
        snapshot = await _ensure_unused_terminal_session(name)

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
                config.workflow.workflow_name = _resolve_local_workflow_spec_for_host(
                    config.workflow.workflow_name
                )
                config.workflow.references = tuple(
                    str(safe_expanduser(ref).resolve()) if safe_expanduser(ref).is_dir() else ref
                    for ref in config.workflow.references
                )

        started = bound = False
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
                    _start_terminal_server_shielded(terminal),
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
                await _start_terminal_server_shielded(terminal)
            bound = bind_session_storage(name, config.output_dir)
            workspace_id = await terminal.prepare()
            if config.pause_after_cost is not None:
                from forersi.workflow_runtimes.monitoring.budget_pacing import (
                    arm_operator_pause_after_cost,
                    collect_richer_session_usage,
                )

                initial_cost = (
                    collect_richer_session_usage(Path(config.workflow.attach_inner)).total.cost_usd
                    if config.workflow.attach_inner and Path(config.workflow.attach_inner).is_dir()
                    else 0.0
                )
                arm_operator_pause_after_cost(
                    session_dir,
                    config.pause_after_cost,
                    current_cost_usd=initial_cost,
                )
            await start_interactive_host(config, record, workspace_id, arguments, mode="run")
            started = True
            startup.close()
        finally:
            if not started:
                await _rollback_failed_launch(
                    name, config.output_dir, record=record, snapshot=snapshot, bound=bound
                )


async def resume_existing_workflow(
    config: Config,
    terminal: TuiRunner,
    arguments: Sequence[str],
    *,
    standby: bool = False,
) -> bool:
    """Attach to, open in standby, or actively resume an existing workflow session.

    Returns `True` when a live or standby workflow host is attached, or `False` when falling back
    to the offline read-only `Work progress` viewer with 100% lazy retired-member stubs (#109).
    """
    from forersi.agent_runtimes import get_agent_runtime_class
    from forersi.workflow_runtimes.loader import (
        validate_saved_workflow_session,
        validate_workflow_spec,
        workflow_supports_standby,
    )

    name = cast(str, config.session)
    supplied_options = supplied_option_names(arguments)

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

        if not standby:
            _apply_saved_session_budget_and_pause_state(config, session_dir)

        # Already running: attach directly without restarting the host or terminal panes.
        if observed_state == WorkflowState.RUNNING:
            setup_logging(config.logging)
            await terminal.start_server(saved=True)
            bind_session_storage(name, config.output_dir)
            await terminal.prepare()
            return True

        if not standby:
            from forersi.workflow_runtimes.handoffs.quota_recovery import activate_due_quota_profile

            activate_due_quota_profile(session_dir)

        if session.get("standby_live") and standby:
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
        ensure_saved_session_agent_working_directory(session_dir)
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
                    _start_terminal_server_shielded(terminal),
                )
                server_ready = True
            if not can_standby:
                if not server_ready:
                    await reset_stopped_terminal_session(name)
                    await terminal.start_server(saved=True)
                bind_session_storage(name, config.output_dir)
                workspace_id = await terminal.prepare()
                await mount_saved_member_panes(
                    name,
                    session_dir,
                    workspace_id,
                    workflow_state=observed_state.value,
                )
                return False
        else:
            server_ready = await _prepare_resume_runtimes_and_standby(
                name,
                config,
                terminal,
                session_dir,
                session,
                workflow_spec=workflow_spec,
                merged_workflow=merged_workflow,
                supplied_options=supplied_options,
            )
            if server_ready is None:
                return True

        if not server_ready:
            await reset_stopped_terminal_session(name)
        started = False
        try:
            if not server_ready:
                await _start_terminal_server_shielded(terminal)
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
                    logger.exception("Could not stop terminal after resume failed for {}", name)
        return True


async def mount_saved_member_panes(
    terminal_session_name: str,
    session_directory: Path,
    workspace_id: str,
    *,
    workflow_state: str = WorkflowState.STOPPED.value,
    max_hydrated: int = MAX_HYDRATED_MEMBER_PANES,
) -> None:
    """Delegate offline saved-member mounting to the single lazy + LRU `saved_transcript` channel (#109)."""
    from forersi.agent_runtimes.usage.saved_transcript import (
        discover_saved_members,
    )
    from forersi.agent_runtimes.usage.saved_transcript import (
        mount_saved_member_panes as mount_lazy_saved_member_panes,
    )
    from forersi.workflow_runtimes.handoffs.roster import resolve_external_session_member_roster

    def _load_roster() -> list[tuple[str, str, str, str, str, int]]:
        pairs = discover_saved_members(session_directory)
        return resolve_external_session_member_roster(
            session_directory,
            workflow_state=workflow_state,
            session_live=False,
            saved_pairs=pairs,
        )

    roster = await asyncio.to_thread(_load_roster)
    if not roster:
        return
    member_states = {(wg, ag): state for wg, ag, state, _badge, _tp, _steps in roster}
    member_models = {(wg, ag): badge for wg, ag, _state, badge, _tp, _steps in roster}
    member_steps = {(wg, ag): max(0, int(steps)) for wg, ag, _state, _badge, _tp, steps in roster}
    await mount_lazy_saved_member_panes(
        terminal_session_name,
        session_directory,
        workspace_id,
        member_states=member_states,
        member_models=member_models,
        member_tool_calls=member_steps,
        max_hydrated=max_hydrated,
    )


def _open_private_binary_log(path: Path, *, append: bool) -> IO[bytes]:
    """Open a binary host log file with `0o600` permissions on POSIX."""
    flags = os.O_WRONLY | os.O_CREAT | (os.O_APPEND if append else os.O_TRUNC)
    flags |= int(getattr(os, "O_BINARY", 0))
    fd = os.open(path, flags, 0o600)
    try:
        if os.name != "nt":
            with suppress(OSError):
                os.chmod(path, 0o600)
        return os.fdopen(fd, "ab" if append else "wb")
    except BaseException:
        os.close(fd)
        raise


async def start_interactive_host(
    config: Config,
    record: Path,
    workspace_id: str,
    arguments: Sequence[str],
    *,
    mode: str = "run",
) -> None:
    """Spawn the detached workflow host subprocess and wait until it publishes `runtime/workflow.json`."""
    session_dir = WorkflowRunner.session_directory(config.output_dir, cast(str, config.session))
    log_path = safe_expanduser(config.logging.file or WorkflowRunner.host_log_path(session_dir))
    log_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    boot_log_path = log_path.with_name(".workflow-boot.log")
    from forersi.workflow_runtimes.handoffs.quota_recovery import detached_recovery_process_env

    host_env = detached_recovery_process_env(
        extra={HOST_CONFIG_ENV_VAR: _serialize_host_config(config)}
    )
    sanitized_args = strip_pause_after_cost_args(arguments)
    with _open_private_binary_log(boot_log_path, append=False) as boot_diagnostics:
        host = subprocess.Popen(
            [sys.executable, "-P", "-m", __name__, mode, workspace_id, *sanitized_args],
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
        interval = 0.015
        while not record_published() and host.poll() is None:
            if deadline is not None and monotonic() >= deadline:
                return False
            await asyncio.sleep(interval)
            interval = min(WorkflowConfig.STOP_POLL_INTERVAL_SECONDS, interval * 1.8)
        return record_published()

    async def terminate_unstarted_host() -> None:
        if host.poll() is None:
            await asyncio.to_thread(terminate_local_pid_tree_sync, host.pid, grace_seconds=2.0)
        with suppress(OSError):
            await asyncio.to_thread(host.wait)

    published = timed_out = False
    try:
        published = await wait_for_record(deadline=monotonic() + HOST_STARTUP_TIMEOUT_SECONDS)
        if not published and host.poll() is None:
            timed_out = True
            await terminate_unstarted_host()
    except asyncio.CancelledError:
        if os.name == "nt":
            await wait_for_record(deadline=monotonic() + 2.0)
            if record_published():
                await WorkflowRunner.stop_workflow_session(
                    cast(str, config.session), config.output_dir
                )
        await terminate_unstarted_host()
        raise

    status = host.poll()
    if timed_out or not published or (status is not None and status != 0):
        with suppress(OSError):
            if boot_log_path.is_file() and (boot_bytes := boot_log_path.read_bytes()):
                with _open_private_binary_log(log_path, append=True) as log_stream:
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
    Thread(target=host.wait, daemon=True).start()


async def reset_stopped_terminal_session(name: str) -> None:
    """Stop any lingering terminal server for `name` and remove stale session/history snapshots (#64)."""
    result = await run_terminal(["session", "info", "--json"], name, capture_output=True)
    existing = json.loads(result.stdout)
    if existing["running"] or existing.get("connection_error") is not None:
        await run_terminal(["session", "stop", "--", name], capture_output=True)
    session_dir = Path(existing["session_dir"])
    (session_dir / "session.json").unlink(missing_ok=True)
    # `forersi-terminal` persists pane screen history at `session-history.json`, not `history.json`.
    (session_dir / "session-history.json").unlink(missing_ok=True)


async def _run_interactive_host(mode: str, workspace_id: str, arguments: Sequence[str]) -> None:
    """Run or resume the selected workflow inside `workspace_id` from the detached host subprocess."""
    from forersi.ui.tui.work_progress.runtime import consume_staged_runtime_pythonpath
    from forersi.workflow_runtimes.loader import create_workflow_runner

    consume_staged_runtime_pythonpath()
    serialized = os.environ.pop(HOST_CONFIG_ENV_VAR, None)
    if not serialized:
        raise RuntimeError(f"Missing {HOST_CONFIG_ENV_VAR} in detached workflow host.")
    config = _deserialize_host_config(serialized)
    if config.session is None:
        config.session = Config.DEFAULT_SESSION_NAME
    config.output_dir = resolve_session_storage(
        config.session, resolve_project_path(config.output_dir)
    )
    config.cache_dir = resolve_project_path(config.cache_dir)
    session_dir = WorkflowRunner.session_directory(config.output_dir, config.session)
    record = WorkflowRunner.session_record_path(config.output_dir, config.session)
    with suppress(OSError), open(os.devnull, "wb") as null_stream:
        os.dup2(null_stream.fileno(), 2)
    setup_logging(config.logging, interactive_log=WorkflowRunner.host_log_path(session_dir))
    supplied = supplied_option_names(arguments)
    explicit_auto_resume = bool(
        {"--auto-resume-on-quota-reset", "--no-auto-resume-on-quota-reset"} & supplied
    )
    explicit_elastic_slots = bool({"--elastic-slots", "--no-elastic-slots"} & supplied)
    resume = mode in ("resume", "standby")
    if mode == "resume":
        from forersi.workflow_runtimes.handoffs.quota_recovery import activate_due_quota_profile
        from forersi.workflow_runtimes.monitoring.budget_pacing import (
            clear_triggered_operator_pause_state,
        )

        activate_due_quota_profile(session_dir)
        clear_triggered_operator_pause_state(session_dir)
    if resume:
        if (saved := WorkflowRunner.read_workflow_session(session_dir)) is not None:
            saved_wd = saved.get("working_directory")
            if isinstance(saved_wd, str) and Path(saved_wd).is_dir():
                os.chdir(saved_wd)
        ensure_saved_session_agent_working_directory(session_dir)
        _, _, config.workflow, config.cache_dir = WorkflowRunner.resolve_saved_config(
            record,
            config.workflow,
            supplied,
            default_cache_dir=config.cache_dir if "--cache-dir" in supplied else None,
        )
    elif (task := config.workflow.task) is not None:
        from forersi.workflow_runtimes.exploration_pool.starter_tasks import (
            builtin_task_name_for_path,
            resolve_task_path,
        )

        resolved_task = resolve_task_path(task) or task.resolve()
        config.workflow.task = resolved_task
        if builtin_task_name_for_path(resolved_task) is not None:
            config.workflow.workflow_name = _resolve_local_workflow_spec_for_host(
                config.workflow.workflow_name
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
                    record, config.workflow, set(), default_cache_dir=config.cache_dir
                )
            )
            if not await _can_enter_standby_after_stop(
                workflow_spec, config.workflow, session_dir=session_dir
            ):
                break
            current_resume = current_standby = True
            explicit_auto_resume = explicit_elastic_slots = False
    except asyncio.CancelledError:
        raise
    except BaseException:
        logger.exception("Unhandled exception in detached workflow host for {!r}", config.session)
        raise
    finally:
        await cancel_lazy_pane_hydration(config.session)
        await _stop_unattached_terminal_on_host_exit(config.session, session_dir)
        if await terminal_attached_clients(config.session) in (0, None):
            from forersi.workflow_runtimes.handoffs.quota_recovery import (
                spawn_detached_quota_resume_watcher,
            )

            spawn_detached_quota_resume_watcher(config.session, session_dir)


async def _prepare_resume_runtimes_and_standby(
    name: str,
    config: Config,
    terminal: TuiRunner,
    session_dir: Path,
    session: Mapping[str, object],
    *,
    workflow_spec: str,
    merged_workflow: WorkflowConfig,
    supplied_options: set[str],
) -> bool | None:
    """Validate CLI runtimes/auth for resume; return `None` if already woke live standby host."""
    from forersi.agent_runtimes import canonical_harness_name, get_agent_runtime_class
    from forersi.agent_runtimes.account_profiles import has_explicit_env_credentials
    from forersi.workflow_runtimes.exploration_pool.task import Task
    from forersi.workflow_runtimes.loader import workflow_requires_agent_runtime

    needs_runtime = workflow_requires_agent_runtime(workflow_spec)
    default_harness = canonical_harness_name(merged_workflow.harness_or_default)
    targets: list[tuple[str, str | None]] = (
        [(default_harness, merged_workflow.entry_model if default_harness == "pi" else None)]
        if needs_runtime
        else []
    )
    saved_rev = Task(session_dir, auto_start_clock=False).current_task if needs_runtime else None
    if needs_runtime and saved_rev is not None:
        for role_name, allocations in saved_rev.task_submission.agent_team.roles.items():
            if role_name == "Coordinator":
                continue
            for alloc in allocations:
                if alloc.quota != 0:
                    role_h = (
                        canonical_harness_name(alloc.harness)
                        if alloc.harness is not None
                        else default_harness
                    )
                    pair = (role_h, alloc.model if role_h == "pi" else None)
                    if pair not in targets:
                        targets.append(pair)

    env_before = dict(os.environ)
    resolved_targets = [
        (rt := get_agent_runtime_class(h), await rt.ensure_installed(), tm) for h, tm in targets
    ]
    standby_live = bool(session.get("standby_live"))
    server_ready = False
    if not standby_live:
        await reset_stopped_terminal_session(name)
        *auth_ok, _ = await asyncio.gather(
            *(
                rt.can_open_standby(model=tm, session_dir=session_dir)
                for rt, _, tm in resolved_targets
            ),
            _start_terminal_server_shielded(terminal),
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
    for (rt, executable, tm), ok in zip(resolved_targets, auth_ok, strict=True):
        if not ok:
            if config.detach:
                raise RuntimeError(
                    f"Detached resume requires pre-authenticated {rt.harness_name!r} "
                    "credentials; sign in interactively first."
                )
            await rt.ensure_authenticated(executable, model=tm, session_dir=session_dir)

    env_changed = dict(os.environ) != env_before
    explicit_env = any(
        has_explicit_env_credentials(rt.harness_name) for rt, _, _ in resolved_targets
    )
    if standby_live:
        disk_applied_options = (
            frozenset({"--pause-after-cost", "--budget", "--timeout"})
            if saved_rev is not None
            else frozenset({"--pause-after-cost"})
        )
        requires_host_restart = bool(
            supplied_options & (RESUME_OVERRIDE_OPTIONS - disk_applied_options)
        )
        if not requires_host_restart and not env_changed and not explicit_env:
            setup_logging(config.logging)
            if await _request_standby_resume(session_dir):
                await terminal.start_server()
                bind_session_storage(name, config.output_dir)
                await terminal.prepare()
                return None
        else:
            existing_terminal = await find_terminal_session(name)
            if (
                not requires_host_restart
                and existing_terminal is not None
                and bool(existing_terminal.get("running"))
                and existing_terminal.get("connection_error") is None
            ):
                await WorkflowRunner.stop_workflow_session(
                    name, config.output_dir, teardown_leases=False
                )
                server_ready = True
            else:
                await stop_workflow_and_terminal(
                    name, config.output_dir, existing_terminal, teardown_leases=False
                )
    return server_ready


async def _can_enter_standby_after_stop(
    workflow_spec: str,
    workflow_config: WorkflowConfig,
    *,
    session_dir: Path | None = None,
) -> bool:
    from forersi.agent_runtimes import get_agent_runtime_class
    from forersi.workflow_runtimes.loader import (
        workflow_requires_agent_runtime,
        workflow_supports_standby,
    )

    if not workflow_supports_standby(workflow_spec):
        return False
    if not workflow_requires_agent_runtime(workflow_spec):
        return True
    rt = get_agent_runtime_class(workflow_config.harness_or_default)
    return await rt.can_open_standby(model=workflow_config.entry_model, session_dir=session_dir)


async def _request_standby_resume(session_dir: Path) -> bool:
    request = WorkflowRunner.resume_request_path(session_dir)
    write_private_text(request, "resume\n")
    deadline = monotonic() + STANDBY_RESUME_TIMEOUT_SECONDS
    interval = 0.015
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
        await asyncio.sleep(interval)
        interval = min(WorkflowConfig.STOP_POLL_INTERVAL_SECONDS, interval * 1.8)
    session = WorkflowRunner.read_workflow_session(session_dir)
    if session is not None and (
        session.get("state") == WorkflowState.RUNNING.value or session.get("standby_live")
    ):
        return True
    request.unlink(missing_ok=True)
    return False


async def _ensure_unused_terminal_session(name: str) -> Path:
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


async def _start_terminal_server_shielded(terminal: TuiRunner) -> None:
    server = asyncio.create_task(terminal.start_server())
    try:
        await asyncio.shield(server)
    except asyncio.CancelledError:
        await asyncio.gather(server, return_exceptions=True)
        raise


def strip_pause_after_cost_args(arguments: Sequence[str]) -> list[str]:
    """Strip `--pause-after-cost` from argv before spawning detached or GPU-terminal child processes."""
    stripped: list[str] = []
    skip_next = False
    for token in arguments:
        if skip_next:
            skip_next = False
            continue
        opt, has_eq, _ = token.partition("=")
        if opt.replace("_", "-") == "--pause-after-cost":
            skip_next = not has_eq
            continue
        stripped.append(token)
    return stripped


def _serialize_host_config(config: Config) -> str:
    raw = asdict(config)
    # Operator-only spend pause state is already persisted outside `<session>/`; never expose in env.
    raw["pause_after_cost"] = None
    raw["output_dir"] = str(config.output_dir)
    raw["cache_dir"] = str(config.cache_dir)
    raw["workflow"]["task"] = (
        str(config.workflow.task) if config.workflow.task is not None else None
    )
    for key in ("references", "skills", "knowledge", "account_profiles"):
        raw["workflow"][key] = list(getattr(config.workflow, key))
    raw["logging"]["file"] = str(config.logging.file) if config.logging.file is not None else None
    return json.dumps(raw)


def _deserialize_host_config(payload: str) -> Config:
    raw = json.loads(payload)
    wf, lg = raw["workflow"], raw["logging"]
    return Config(
        session_action=raw.get("session_action"),
        session=raw.get("session"),
        ssh=raw.get("ssh"),
        output_dir=Path(raw["output_dir"]),
        cache_dir=Path(raw["cache_dir"]),
        detach=bool(raw.get("detach", False)),
        timeout=raw.get("timeout"),
        budget=raw.get("budget"),
        pause_after_cost=raw.get("pause_after_cost"),
        workflow=WorkflowConfig(
            workflow_name=wf["workflow_name"],
            task=Path(wf["task"]) if wf.get("task") is not None else None,
            references=tuple(wf.get("references") or ()),
            attach_inner=wf.get("attach_inner"),
            skills=tuple(wf.get("skills") or ()),
            knowledge=tuple(wf.get("knowledge") or ()),
            account_profiles=tuple(wf.get("account_profiles") or ()),
            harness=wf.get("harness"),
            entry_model=wf.get("entry_model"),
            entry_effort=wf.get("entry_effort"),
            max_attempts=int(wf["max_attempts"]),
            elastic_slots=bool(wf.get("elastic_slots", False)),
            auto_resume_on_quota_reset=bool(wf.get("auto_resume_on_quota_reset", False)),
        ),
        logging=LoggingConfig(
            level=lg["level"],
            file=Path(lg["file"]) if lg.get("file") is not None else None,
            format=lg["format"],
        ),
    )


def _resolve_local_workflow_spec_for_host(workflow_spec: str) -> str:
    local_dir = resolve_local_workflow_spec_dir(workflow_spec)
    if local_dir is None:
        return workflow_spec
    _, class_suffix = split_workflow_spec_class_suffix(workflow_spec)
    return (
        f"{(local_dir / 'workflow.py').resolve()}{class_suffix}" if class_suffix else str(local_dir)
    )


async def _rollback_failed_launch(
    name: str,
    output_dir: Path,
    *,
    record: Path,
    snapshot: Path,
    bound: bool,
) -> None:
    try:
        current = await find_terminal_session(name)
        if current and (current["running"] or current.get("connection_error") is not None):
            await run_terminal(["session", "stop", "--", name], capture_output=True)
        if not record.exists():
            from forersi.workflow_runtimes.monitoring.budget_pacing import (
                operator_pause_state_path,
            )

            snapshot.unlink(missing_ok=True)
            session_dir = WorkflowRunner.session_directory(output_dir, name)
            operator_pause_state_path(session_dir).unlink(missing_ok=True)
            cleanup_session_agent_working_directories(session_dir)
            if bound:
                unbind_session_storage(name, output_dir)
    except (OSError, subprocess.CalledProcessError):
        logger.exception("Could not stop terminal after startup failed for {}", name)


def _apply_saved_session_budget_and_pause_state(config: Config, session_dir: Path) -> None:
    """Validate and apply `--budget`, `--timeout`, and `--pause-after-cost` under `session_startup`."""
    from forersi.workflow_runtimes.monitoring.budget_pacing import (
        arm_operator_pause_after_cost,
        clear_triggered_operator_pause_state,
        resolve_effective_session_budget_and_usage,
    )

    if config.budget is not None or config.timeout is not None:
        from forersi.workflow_runtimes.exploration_pool.task import Task

        task_store = Task(session_dir, auto_start_clock=False)
        effective = resolve_effective_session_budget_and_usage(session_dir)
        used_cost = max(task_store.used_cost_usd, effective.combined_usage.total.cost_usd)
        used_elapsed = max(task_store.elapsed_seconds, effective.effective_elapsed_seconds)
        if config.budget is not None and config.budget <= used_cost:
            raise ValueError(
                f"--budget (${config.budget:g}) must exceed current session spend (${used_cost:.2f})."
            )
        if config.timeout is not None and config.timeout <= used_elapsed:
            raise ValueError(
                f"--timeout ({config.timeout:g}s) must exceed active runtime ({used_elapsed:.1f}s)."
            )
        if (current_rev := task_store.current_task) is not None and (
            task_store.recorded_stop is None or task_store.recorded_stop.is_budget_limit
        ):
            updates = {
                **({"cost_budget": config.budget} if config.budget is not None else {}),
                **({"time_budget": config.timeout} if config.timeout is not None else {}),
            }
            sub = current_rev.task_submission
            task_store.publish_task(
                sub.model_copy(update={"constraints": sub.constraints.model_copy(update=updates)}),
                allow_clear_stop=True,
            )

    if config.pause_after_cost is not None:
        arm_operator_pause_after_cost(session_dir, config.pause_after_cost)
    elif config.session_action == "resume":
        clear_triggered_operator_pause_state(session_dir)


async def _stop_unattached_terminal_on_host_exit(session_name: str, session_dir: Path) -> None:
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
                lambda: _run_interactive_host(sys.argv[1], sys.argv[2], sys.argv[3:])
            )
        )
    )
