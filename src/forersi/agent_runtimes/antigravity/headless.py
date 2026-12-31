# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sticky warm 0-PTY `agy --no-server --input-format stream-json --output-format stream-json` runner."""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.agent_runtimes.ephemeral import (
    spawn_headless_tree,
    stop_headless_runner,
    terminate_ephemeral_tree,
    wait_for_leader_exit,
)
from forersi.utils.paths import write_private_text

from .auth_gate import (
    ensure_agy_headless_auth,
    invalidate_agy_headless_auth,
    is_agy_session_auth_error,
    write_agy_auth_stamp,
)
from .customizations import resolve_agy_model_args, sanitize_composer_prompt
from .ephemeral import format_agy_stream_user_input
from .native_status import RUNNER_DIR_ENV

if TYPE_CHECKING:
    from forersi.agent_runtimes.base_runtime import MessageDeliveryMode

    from .runtime import AntigravityAgentRuntime

__all__ = [
    "build_agy_headless_command",
    "run_agy_headless_turn_loop",
    "stop_agy_headless_turn",
]


@dataclass(slots=True)
class _ParkWakeResult:
    """Outcome of parking or continuing a warm `agy --input-format stream-json` daemon."""

    continued: bool
    exited_from_park: bool
    dispatched_prompt: str | None = None
    dispatched_mode: MessageDeliveryMode | None = None


@dataclass(slots=True)
class _HeadlessStreamOutcome:
    """Summary returned when a warm `agy` stream-json subprocess stops yielding events."""

    result_error: str | None
    exited_from_park: bool
    active_prompt: str
    active_mode: MessageDeliveryMode | None


async def run_agy_headless_turn_loop(runtime: AntigravityAgentRuntime) -> None:
    """Drain queued and steered workflow turns via a sticky warm `agy --no-server` stream-json daemon.

    Called by `AntigravityAgentRuntime.send_message` when `runtime.headless_active` is `True`.
    Keeps one `agy --no-server --input-format stream-json --output-format stream-json` process
    parked at 0 CPU across turns until config/profile reload, idle reaping, or pane attach closes
    `stdin` and releases `<uuid>.db`.

    Headless turn loop:
        select `queue` or `steers` --> `build_agy_headless_command` (`--conversation=<id>` if bound)
            --> `spawn_headless_tree` (0 PTYs, loads `.agents/mcp_config.json` & `hooks.json`)
            --> stream NDJSON (`init`, `step_update`, `result`) & park between turns on warm `stdin`
            --> `wait_for_leader_exit` + `terminate_ephemeral_tree` when respawn/shutdown needed
            --> settle `workflow_turn_active` once queues drain (or latch `runtime.failure`)
    """
    current_task = asyncio.current_task()
    try:
        while not runtime.closed:
            async with runtime.changed:
                if runtime.failure is not None or (
                    not runtime.has_ready_steers and not runtime.queue
                ):
                    runtime.pending_delivery = None
                    runtime.awaiting_turn_start = False
                    runtime.awaiting_start_deadline = None
                    runtime.active_turn = False
                    runtime.workflow_turn_active = False
                    runtime.completed_step_cancelled = False
                    runtime.headless_steer_preempted = False
                    if runtime.headless_runner_task is current_task:
                        runtime.headless_runner_task = None
                    runtime.changed.notify_all()
                    return
                dispatched_mode: MessageDeliveryMode = "queue" if runtime.queue else "steer"
                prompt = runtime.begin_prompt(dispatched_mode)
                runtime.active_turn = True
                runtime.workflow_turn_active = True
                runtime.awaiting_turn_start = False
                runtime.awaiting_start_deadline = None
                runtime.completed_step_cancelled = False
                runtime.headless_steer_preempted = False
                runtime.headless_awaiting_background = False
                runtime.headless_stop_received = False
                runtime.headless_stop_error = None
                runtime.headless_in_flight_steps.clear()
                runtime.changed.notify_all()

            executable = runtime.headless_executable or await runtime.ensure_installed()
            runtime.headless_executable = executable
            command, env, stdin_payload = await asyncio.to_thread(
                build_agy_headless_command,
                runtime,
                executable,
                prompt,
            )
            await asyncio.wait_for(
                ensure_agy_headless_auth(
                    executable,
                    env,
                    cancel_check=lambda: runtime.closed or runtime.completed_step_cancelled,
                    on_auth_state_change=lambda ok: runtime.notify_auth_required(not ok),
                ),
                timeout=HEADLESS_AUTH_TIMEOUT_SECONDS,
            )
            runtime.active_process_started_wall = time.time()
            process, job = await spawn_headless_tree(
                command,
                cwd=runtime.effective_working_directory(),
                env=env,
                stdin_mode=asyncio.subprocess.PIPE,
                stdout_mode=asyncio.subprocess.PIPE,
                stderr_mode=asyncio.subprocess.PIPE,
            )
            runtime.headless_process = process
            runtime.headless_job = job
            assert process.stdout is not None and process.stderr is not None
            stderr_task = asyncio.create_task(process.stderr.read())
            outcome = _HeadlessStreamOutcome(
                result_error=None,
                exited_from_park=False,
                active_prompt=prompt,
                active_mode=dispatched_mode,
            )
            err_bytes = b""
            body_aborted = False
            try:
                try:
                    await _write_headless_stream_line(process, stdin_payload)
                except (BrokenPipeError, ConnectionResetError, OSError, TimeoutError):
                    _close_headless_stdin(process)
                outcome = await consume_agy_headless_stdout(
                    runtime,
                    process,
                    executable=executable,
                    env=env,
                    initial_prompt=prompt,
                    initial_mode=dispatched_mode,
                )
            except BaseException:
                body_aborted = True
                raise
            finally:
                # Close stdin and reap the process group with bounded timeouts so `<conv>.db` unlocks without hanging.
                cleanup_cancelled = False
                _close_headless_stdin(process)
                if not body_aborted:
                    try:
                        await asyncio.wait_for(
                            wait_for_leader_exit(process),
                            timeout=HEADLESS_LEADER_EXIT_TIMEOUT_SECONDS,
                        )
                    except TimeoutError:
                        pass
                    except asyncio.CancelledError:
                        cleanup_cancelled = True
                try:
                    await terminate_ephemeral_tree(process, job)
                except asyncio.CancelledError:
                    cleanup_cancelled = True
                if not body_aborted and not cleanup_cancelled:
                    try:
                        err_bytes = await asyncio.wait_for(
                            stderr_task,
                            timeout=HEADLESS_STDERR_DRAIN_TIMEOUT_SECONDS,
                        )
                    except (TimeoutError, OSError):
                        err_bytes = b""
                    except asyncio.CancelledError:
                        cleanup_cancelled = True
                        err_bytes = b""
                if not stderr_task.done():
                    stderr_task.cancel()
                with suppress(asyncio.CancelledError, OSError):
                    await stderr_task
                if process.returncode is None and not cleanup_cancelled:
                    try:
                        await asyncio.wait_for(
                            process.wait(),
                            timeout=HEADLESS_PROCESS_WAIT_TIMEOUT_SECONDS,
                        )
                    except (TimeoutError, OSError):
                        pass
                    except asyncio.CancelledError:
                        cleanup_cancelled = True
                runtime.headless_process = None
                runtime.headless_job = None
                runtime.headless_awaiting_background = False
                runtime.headless_in_flight_steps.clear()
                runtime.subagents.pending_step_spawns = 0
                if not cleanup_cancelled:
                    try:
                        await asyncio.to_thread(runtime.sync_owned_conversations)
                    except asyncio.CancelledError:
                        cleanup_cancelled = True
                if cleanup_cancelled:
                    raise asyncio.CancelledError

            rc = process.returncode if process.returncode is not None else -1
            invalidate_auth = False
            stamp_auth_ok = False
            async with runtime.changed:
                runtime.active_turn = False
                was_cancelled = runtime.completed_step_cancelled or runtime.headless_steer_preempted
                was_steer_preempted = runtime.headless_steer_preempted
                stop_error = runtime.pop_headless_stop_error()
                runtime.completed_step_cancelled = False
                runtime.headless_steer_preempted = False
                if (
                    not outcome.exited_from_park
                    and was_steer_preempted
                    and runtime.pending_delivery is not None
                ):
                    if outcome.active_mode == "queue":
                        steered_notes = "\n\n".join(
                            entry["message"] for entry in runtime.steers if entry.get("message")
                        )
                        runtime.clear_steers()
                        runtime.pending_delivery = None
                        runtime.queue.appendleft(
                            f"{outcome.active_prompt}\n\n{steered_notes}"
                            if steered_notes
                            else outcome.active_prompt
                        )
                    else:
                        runtime.pending_delivery = None
                if not outcome.exited_from_park and not was_cancelled and not runtime.closed:
                    if outcome.result_error:
                        runtime.failure = outcome.result_error
                    elif stop_error:
                        runtime.failure = stop_error
                    elif rc != 0:
                        err_tail = err_bytes.decode("utf-8", errors="replace").strip()[-800:]
                        runtime.failure = (
                            f"Antigravity headless turn failed: {err_tail}"
                            if err_tail
                            else f"Antigravity headless turn exited with status {rc}"
                        )
                    elif runtime.pending_delivery is not None:
                        runtime.failure = "Antigravity exited before starting the turn."
                    if is_agy_session_auth_error(runtime.failure):
                        invalidate_auth = True
                    elif runtime.failure is None and rc == 0:
                        stamp_auth_ok = True
                if runtime.failure is not None or (
                    not runtime.has_ready_steers and not runtime.queue
                ):
                    runtime.workflow_turn_active = False
                runtime.changed.notify_all()
            if invalidate_auth:
                await asyncio.to_thread(
                    invalidate_agy_headless_auth,
                    executable,
                    environment=env,
                )
                runtime.notify_auth_required(True)
            elif stamp_auth_ok:
                await asyncio.to_thread(
                    write_agy_auth_stamp,
                    executable,
                    status="ok",
                    environment=env,
                )
            if runtime.on_model_selection_changed is not None:
                runtime.on_model_selection_changed()
    except Exception as error:
        await asyncio.to_thread(runtime.sync_owned_conversations)
        async with runtime.changed:
            if not runtime.closed and runtime.failure is None:
                runtime.failure = str(error) or type(error).__name__
            runtime.awaiting_turn_start = False
            runtime.awaiting_start_deadline = None
            runtime.active_turn = False
            runtime.workflow_turn_active = False
            runtime.completed_step_cancelled = False
            runtime.headless_steer_preempted = False
            runtime.headless_awaiting_background = False
            runtime.headless_stop_error = None
            runtime.changed.notify_all()
        if runtime.on_model_selection_changed is not None:
            runtime.on_model_selection_changed()
    finally:
        async with runtime.changed:
            if runtime.headless_runner_task is current_task:
                runtime.headless_runner_task = None
                runtime.pending_delivery = None
                if (
                    not runtime.closed
                    and runtime.headless_active
                    and runtime.failure is None
                    and (runtime.queue or runtime.has_ready_steers)
                ):
                    runtime.awaiting_turn_start = True
                    runtime.awaiting_start_deadline = (
                        time.monotonic() + runtime.START_ACK_TIMEOUT_SECONDS
                    )
                    runtime.headless_runner_task = asyncio.create_task(
                        run_agy_headless_turn_loop(runtime)
                    )
            runtime.changed.notify_all()


async def stop_agy_headless_turn(runtime: AntigravityAgentRuntime) -> None:
    """Cancel any active headless `agy` turn runner and reap its subprocess tree."""
    task, runtime.headless_runner_task = runtime.headless_runner_task, None
    process, runtime.headless_process = runtime.headless_process, None
    job, runtime.headless_job = runtime.headless_job, None
    await stop_headless_runner(task, process, job)
    await asyncio.to_thread(runtime.sync_owned_conversations)
    async with runtime.changed:
        runtime.headless_in_flight_steps.clear()
        runtime.headless_awaiting_background = False
        runtime.headless_steer_preempted = False
        runtime.headless_stop_error = None
        runtime.subagents.pending_step_spawns = 0
        if runtime.headless_active:
            runtime.queue.clear()
            runtime.awaiting_turn_start = False
            runtime.awaiting_start_deadline = None
            runtime.active_turn = False
            runtime.workflow_turn_active = False
            runtime.completed_step_cancelled = False
            runtime.changed.notify_all()


def build_agy_headless_command(
    runtime: AntigravityAgentRuntime,
    executable: Path,
    prompt: str,
) -> tuple[list[str], dict[str, str], str]:
    """Build `agy --input-format stream-json --output-format stream-json`, env, and `stdin` payload.

    Preserves KV-cache prefix bytes (`cr > 0`) on existing conversations by freezing
    `.agents/rules/forersi-role.md` byte-for-byte and skipping redundant `.agents/` rewrites
    when the member workspace is already materialized and unchanged.
    """
    conv_id = runtime.native_session_id()
    agents_root = runtime.member_workspace / ".agents"
    role_rule_path = agents_root / "rules" / "forersi-role.md"
    frozen_rule_bytes: bytes | None = None
    if conv_id and role_rule_path.is_file():
        with suppress(OSError):
            frozen_rule_bytes = role_rule_path.read_bytes()

    workspace_materialized = (
        bool(conv_id)
        and agents_root.is_dir()
        and (agents_root / "hooks.json").is_file()
        and runtime.settings_file.is_file()
        and (not runtime.tools or (agents_root / "mcp_config.json").is_file())
        and runtime.skill_directories == runtime.launched_skill_directories
        and not runtime.profile_reload_pending
        and not runtime.config_restart_pending
    )
    if workspace_materialized:
        has_mounted_skills = (
            bool(runtime.skill_directories) and (agents_root / "skills.json").is_file()
        )
    else:
        has_mounted_skills = runtime.prepare_member_customizations(
            system_prompt=runtime.effective_system_prompt()
        )
        # Strictly freeze `forersi-role.md` bytes on existing conversations so KV prefix never invalidates.
        if frozen_rule_bytes is not None:
            current_bytes: bytes | None = None
            with suppress(OSError):
                if role_rule_path.is_file():
                    current_bytes = role_rule_path.read_bytes()
            if current_bytes != frozen_rule_bytes:
                with suppress(OSError):
                    write_private_text(
                        role_rule_path,
                        frozen_rule_bytes.decode("utf-8", errors="replace"),
                    )
    runtime.launched_directories = runtime.accessible_directories()
    runtime.launched_skill_directories = runtime.skill_directories
    runtime.acknowledge_profile_reload()
    safe_prompt = sanitize_composer_prompt(prompt)
    add_dir_args: list[str] = []
    for directory in dict.fromkeys(
        (
            *runtime.accessible_directories(),
            runtime.agent_working_directory,
            runtime.member_workspace.resolve(),
        )
    ):
        add_dir_args.extend(["--add-dir", str(directory)])
    command = [
        str(executable),
        "--no-server",
        *([f"--conversation={conv_id}"] if conv_id else []),
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
        "--dangerously-skip-permissions",
        *([] if has_mounted_skills else ["--disable-slash-commands"]),
        *add_dir_args,
        "--settings",
        str(runtime.settings_file.resolve()),
        *resolve_agy_model_args(runtime.agent_config.model, runtime.agent_config.effort),
    ]
    env = runtime.agy_environment(
        model=runtime.agent_config.model,
        auto_compact_tokens=runtime.agent_config.auto_compact_tokens,
    )
    for env_key, env_value in runtime.launch_environment().items():
        if env_value is None:
            env.pop(env_key, None)
        else:
            env[env_key] = env_value
    if os.name == "nt" and (runner_dir := env.get(RUNNER_DIR_ENV, "").strip()):
        current_path = env.get("PATH", "")
        existing = {os.path.normcase(entry) for entry in current_path.split(os.pathsep) if entry}
        if os.path.normcase(runner_dir) not in existing:
            env["PATH"] = f"{runner_dir}{os.pathsep}{current_path}" if current_path else runner_dir
    return command, env, format_agy_stream_user_input(safe_prompt)


HEADLESS_IDLE_STALL_TIMEOUT_SECONDS = 360.0
HEADLESS_TOOL_STALL_TIMEOUT_SECONDS = 1_800.0
HEADLESS_BACKGROUND_STALL_TIMEOUT_SECONDS = 3_600.0
HEADLESS_STDIN_WRITE_TIMEOUT_SECONDS = 15.0
HEADLESS_AUTH_TIMEOUT_SECONDS = 120.0
HEADLESS_LEADER_EXIT_TIMEOUT_SECONDS = 3.0
HEADLESS_STDERR_DRAIN_TIMEOUT_SECONDS = 2.0
HEADLESS_PROCESS_WAIT_TIMEOUT_SECONDS = 2.0


async def _write_headless_stream_line(
    process: asyncio.subprocess.Process,
    payload: str,
) -> None:
    """Write one NDJSON line to an open `agy --input-format stream-json` `stdin` pipe and flush."""
    if process.stdin is None:
        return
    encoded = (payload.rstrip("\r\n") + "\n").encode("utf-8")
    process.stdin.write(encoded)
    await asyncio.wait_for(process.stdin.drain(), timeout=HEADLESS_STDIN_WRITE_TIMEOUT_SECONDS)


def _close_headless_stdin(process: asyncio.subprocess.Process) -> None:
    """Close `process.stdin` idempotently so `agy --input-format stream-json` exits cleanly."""
    if process.stdin is None:
        return
    with suppress(OSError):
        if not process.stdin.is_closing():
            process.stdin.close()


async def _handle_headless_turn_result_stdin(
    runtime: AntigravityAgentRuntime,
    process: asyncio.subprocess.Process,
    *,
    executable: Path,
    env: Mapping[str, str],
    result_error: str | None,
) -> _ParkWakeResult:
    """Keep the sticky warm `agy` daemon alive between turns, or close `stdin` when restart/exit is needed.

    Returns `_ParkWakeResult(continued=True, ...)` when a follow-up steer or next workflow turn
    NDJSON line was written onto the warm `agy` process so `consume_agy_headless_stdout` keeps
    reading its next `result`. Sets `exited_from_park=True` once the completed turn has already
    settled cleanly and synced its auth stamp so a subsequent intentional shutdown or dead-pipe
    exit never poisons `runtime.failure` or double-writes the auth stamp.
    """
    if (
        result_error
        or runtime.headless_stop_error
        or runtime.closed
        or not runtime.headless_active
        or runtime.completed_step_cancelled
        or runtime.headless_steer_preempted
        or process.stdin is None
        or process.stdin.is_closing()
        or process.returncode is not None
    ):
        _close_headless_stdin(process)
        return _ParkWakeResult(continued=False, exited_from_park=False)

    # 1. Immediately flush any pending in-turn gentle steer onto the warm stream.
    steered_entries: list[dict[str, str]] = []
    async with runtime.changed:
        if runtime.has_ready_steers:
            if runtime.pending_delivery == "steer":
                runtime.pending_delivery = None
            steered_entries = [
                {
                    "sender": str(entry.get("sender") or "workflow"),
                    "message": str(entry.get("message") or ""),
                }
                for entry in runtime.steers
            ]
            runtime.clear_steers()
            runtime.headless_stop_received = False
            runtime.headless_stop_error = None
            runtime.headless_awaiting_background = False
            runtime.headless_in_flight_steps.clear()
            runtime.changed.notify_all()
    if steered_entries:
        merged_steer = "\n\n".join(
            text for entry in steered_entries if (text := str(entry.get("message") or "").strip())
        )
        if merged_steer:
            steer_payload = format_agy_stream_user_input(sanitize_composer_prompt(merged_steer))
            try:
                await _write_headless_stream_line(process, steer_payload)
                return _ParkWakeResult(
                    continued=True,
                    exited_from_park=False,
                    dispatched_prompt=merged_steer,
                    dispatched_mode="steer",
                )
            except (BrokenPipeError, ConnectionResetError, OSError, TimeoutError):
                await asyncio.to_thread(runtime.sync_owned_conversations)
                await asyncio.to_thread(
                    write_agy_auth_stamp, executable, status="ok", environment=env
                )
                async with runtime.changed:
                    for entry in reversed(steered_entries):
                        runtime.steers.appendleft(
                            {
                                "sender": str(entry.get("sender") or "workflow"),
                                "message": str(entry.get("message") or ""),
                            }
                        )
                    runtime.pending_delivery = None
                    runtime.active_turn = False
                    runtime.changed.notify_all()
                _close_headless_stdin(process)
                return _ParkWakeResult(continued=False, exited_from_park=True)

    # 2. Current turn settled cleanly: release `wait_for_settle()` and park the warm daemon at 0 CPU.
    await asyncio.to_thread(runtime.sync_owned_conversations)
    await asyncio.to_thread(write_agy_auth_stamp, executable, status="ok", environment=env)
    async with runtime.changed:
        runtime.active_turn = False
        runtime.pending_delivery = None
        runtime.awaiting_turn_start = False
        runtime.awaiting_start_deadline = None
        runtime.headless_awaiting_background = False
        runtime.headless_in_flight_steps.clear()
        runtime.subagents.pending_step_spawns = 0
        if not runtime.queue and not runtime.has_ready_steers:
            runtime.workflow_turn_active = False
        runtime.changed.notify_all()
    if runtime.on_model_selection_changed is not None:
        runtime.on_model_selection_changed()

    # 3. Park until the next turn arrives, config/account reload requires respawn, or the process exits.
    while True:
        runtime.sync_profile_reload_if_needed()
        next_prompt: str | None = None
        next_mode: MessageDeliveryMode | None = None
        wait_needed = False
        async with runtime.changed:
            if (
                runtime.closed
                or not runtime.headless_active
                or runtime.failure is not None
                or runtime.config_restart_pending
                or runtime.profile_reload_pending
                or runtime.completed_step_cancelled
                or runtime.headless_steer_preempted
                or process.returncode is not None
                or process.stdin is None
                or process.stdin.is_closing()
            ):
                _close_headless_stdin(process)
                return _ParkWakeResult(continued=False, exited_from_park=True)
            if runtime.queue or runtime.has_ready_steers:
                next_mode = "queue" if runtime.queue else "steer"
                next_prompt = runtime.begin_prompt(next_mode)
                runtime.active_turn = True
                runtime.workflow_turn_active = True
                runtime.awaiting_turn_start = False
                runtime.awaiting_start_deadline = None
                runtime.completed_step_cancelled = False
                runtime.headless_steer_preempted = False
                runtime.headless_awaiting_background = False
                runtime.headless_stop_received = False
                runtime.headless_stop_error = None
                runtime.headless_in_flight_steps.clear()
                runtime.active_process_started_wall = time.time()
                runtime.changed.notify_all()
            else:
                wait_needed = True

        if wait_needed:

            async def _wait_for_state_change() -> None:
                async with runtime.changed:
                    if (
                        runtime.closed
                        or not runtime.headless_active
                        or runtime.failure is not None
                        or runtime.config_restart_pending
                        or runtime.profile_reload_pending
                        or runtime.completed_step_cancelled
                        or runtime.headless_steer_preempted
                        or runtime.queue
                        or runtime.has_ready_steers
                    ):
                        return
                    await runtime.changed.wait()

            change_task = asyncio.create_task(_wait_for_state_change())
            exit_task = asyncio.create_task(process.wait())
            try:
                await asyncio.wait(
                    (change_task, exit_task),
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                for task in (change_task, exit_task):
                    if not task.done():
                        task.cancel()
                await asyncio.gather(change_task, exit_task, return_exceptions=True)
            continue
        if next_prompt is not None:
            payload = format_agy_stream_user_input(sanitize_composer_prompt(next_prompt))
            try:
                await _write_headless_stream_line(process, payload)
                return _ParkWakeResult(
                    continued=True,
                    exited_from_park=False,
                    dispatched_prompt=next_prompt,
                    dispatched_mode=next_mode,
                )
            except (BrokenPipeError, ConnectionResetError, OSError, TimeoutError):
                async with runtime.changed:
                    if next_mode == "queue":
                        runtime.queue.appendleft(next_prompt)
                    runtime.pending_delivery = None
                    runtime.active_turn = False
                    runtime.changed.notify_all()
                _close_headless_stdin(process)
                return _ParkWakeResult(continued=False, exited_from_park=True)


def _is_result_stream_line(raw_line: str) -> bool:
    """Return `True` when `raw_line` parses as an Antigravity `stream-json` `result` event."""
    stripped = raw_line.strip()
    if not stripped.startswith("{") or '"result"' not in stripped:
        return False
    try:
        event = json.loads(stripped)
    except ValueError:
        return False
    return isinstance(event, dict) and event.get("event") == "result"


async def consume_agy_headless_stdout(
    runtime: AntigravityAgentRuntime,
    process: asyncio.subprocess.Process,
    *,
    executable: Path,
    env: Mapping[str, str],
    initial_prompt: str,
    initial_mode: MessageDeliveryMode | None,
) -> _HeadlessStreamOutcome:
    """Parse NDJSON lines from a sticky warm `agy --no-server --input-format stream-json` daemon.

    Keeps `process.stdin` open across turns so follow-up steers and subsequent workflow turns write
    directly onto the warm process without cold starts; closes `process.stdin` and returns once a
    turn errors or the parked daemon needs shutdown/restart.
    """
    stdout = process.stdout
    assert stdout is not None
    result_error: str | None = None
    active_prompt = initial_prompt
    active_mode = initial_mode
    buffer = bytearray()
    last_activity_mono = time.monotonic()
    last_stdout_mono = last_activity_mono
    while True:
        try:
            chunk = await asyncio.wait_for(stdout.read(16384), timeout=30.0)
        except TimeoutError:
            now = time.monotonic()
            latest_activity = max(last_stdout_mono, runtime.last_stream_activity_at)
            if runtime.headless_awaiting_background:
                bg_silent = now - latest_activity
                if bg_silent >= HEADLESS_BACKGROUND_STALL_TIMEOUT_SECONDS:
                    raise TimeoutError(
                        f"Antigravity headless turn stalled waiting on background task/timer "
                        f"for {bg_silent:.0f}s."
                    ) from None
                last_activity_mono = now
                continue
            if runtime.headless_in_flight_steps or runtime.native_active_subagents() > 0:
                tool_silent = now - latest_activity
                if tool_silent >= HEADLESS_TOOL_STALL_TIMEOUT_SECONDS:
                    raise TimeoutError(
                        f"Antigravity headless turn stalled with silent in-flight tool/subagent "
                        f"for {tool_silent:.0f}s."
                    ) from None
                last_activity_mono = now
                continue
            idle_elapsed = now - max(last_activity_mono, runtime.last_stream_activity_at)
            if idle_elapsed >= HEADLESS_IDLE_STALL_TIMEOUT_SECONDS:
                raise TimeoutError(
                    f"Antigravity headless turn stalled with no stream or tool activity for {idle_elapsed:.0f}s."
                ) from None
            continue
        if not chunk:
            if buffer:
                tail_line = buffer.decode("utf-8", errors="replace")
                err = await apply_agy_headless_stream_line(runtime, tail_line)
                if err:
                    result_error = err
            return _HeadlessStreamOutcome(
                result_error=result_error,
                exited_from_park=False,
                active_prompt=active_prompt,
                active_mode=active_mode,
            )
        now = time.monotonic()
        last_activity_mono = now
        last_stdout_mono = now
        buffer.extend(chunk)
        while (nl := buffer.find(b"\n")) != -1:
            raw_line = bytes(buffer[:nl]).decode("utf-8", errors="replace")
            del buffer[: nl + 1]
            err = await apply_agy_headless_stream_line(runtime, raw_line)
            if err:
                result_error = err
            if _is_result_stream_line(raw_line):
                wake = await _handle_headless_turn_result_stdin(
                    runtime,
                    process,
                    executable=executable,
                    env=env,
                    result_error=result_error,
                )
                if wake.continued:
                    woke_mono = time.monotonic()
                    last_activity_mono = woke_mono
                    last_stdout_mono = woke_mono
                    runtime.record_stream_activity(assistant_output=False)
                    if wake.dispatched_prompt is not None:
                        active_prompt = wake.dispatched_prompt
                        active_mode = wake.dispatched_mode
                    result_error = None
                    continue
                return _HeadlessStreamOutcome(
                    result_error=result_error,
                    exited_from_park=wake.exited_from_park,
                    active_prompt=active_prompt,
                    active_mode=active_mode,
                )


async def apply_agy_headless_stream_line(
    runtime: AntigravityAgentRuntime,
    raw_line: str,
) -> str | None:
    """Update conversation binding, model selection, stream activity, and tool state from one event."""
    stripped = raw_line.strip()
    if not stripped.startswith("{"):
        return None
    try:
        event = json.loads(stripped)
    except ValueError:
        return None
    if not isinstance(event, dict):
        return None

    bind_stream_conversation_id(runtime, event.get("conversation_id"))
    kind = event.get("event")
    if kind == "init":
        async with runtime.changed:
            runtime.headless_stop_received = False
            runtime.headless_stop_error = None
            runtime.accept_prompt()
            runtime.changed.notify_all()
        init_obj = event.get("init")
        if isinstance(init_obj, dict) and isinstance(model := init_obj.get("model"), str) and model:
            runtime.record_model_selection(model, runtime.agent_config.effort)
        runtime.record_stream_activity(assistant_output=False)
        return None

    if kind == "step_update":
        step = event.get("step_update")
        if not isinstance(step, dict):
            return None
        if runtime.pending_delivery is not None:
            async with runtime.changed:
                if runtime.pending_delivery is not None:
                    runtime.accept_prompt()
                    runtime.changed.notify_all()
        step_conv_id = step.get("conversation_id")
        if step_conv_id and step_conv_id != event.get("conversation_id"):
            bind_stream_conversation_id(runtime, step_conv_id)
        step_type = str(step.get("step_type") or "")
        state = str(step.get("state") or "").upper()
        if step_type in {"tool", "subagent"} or "subagent_info" in step:
            step_key = str(
                step["step_index"]
                if "step_index" in step
                else (step.get("tool_name") or step_type or "tool")
            )
            if state == "ACTIVE":
                runtime.headless_in_flight_steps.add(step_key)
            else:
                runtime.headless_in_flight_steps.discard(step_key)
            runtime.record_stream_activity(assistant_output=False)
        else:
            runtime.record_stream_activity(assistant_output=(step_type == "agent_response"))
        return None

    if kind == "result":
        res = event.get("result")
        if not isinstance(res, dict):
            return None
        bind_stream_conversation_id(runtime, res.get("conversation_id"))
        if runtime.pending_delivery is not None:
            async with runtime.changed:
                if runtime.pending_delivery is not None:
                    runtime.accept_prompt()
                    runtime.changed.notify_all()
        runtime.headless_in_flight_steps.clear()
        runtime.record_stream_activity(assistant_output=True)
        status = str(res.get("status") or "").strip().upper()
        if res.get("is_error") is True or (status and status != "SUCCESS") or res.get("error"):
            return str(
                res.get("error")
                or res.get("response")
                or f"Antigravity headless turn ended: {status or 'ERROR'}"
            ).strip()
    return None


def bind_stream_conversation_id(runtime: AntigravityAgentRuntime, raw_id: object) -> None:
    """Persist and own a newly reported `conversation_id` UUID from `stream-json` onto `runtime`."""
    runtime.bind_conversation_id(raw_id)
