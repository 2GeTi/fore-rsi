# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""PTY-less `agy --print --output-format stream-json` background turn runner for Antigravity."""

from __future__ import annotations

import asyncio
import json
import os
import time
from contextlib import suppress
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
    from .runtime import AntigravityAgentRuntime

__all__ = [
    "build_agy_headless_command",
    "run_agy_headless_turn_loop",
    "stop_agy_headless_turn",
]


async def run_agy_headless_turn_loop(runtime: AntigravityAgentRuntime) -> None:
    """Drain queued and steered workflow turns via `agy --print --output-format stream-json`.

    Called by `AntigravityAgentRuntime.send_message` when `runtime.headless_active` is `True`.
    Holds `workflow_turn_active` across the full subprocess exit so `<uuid>.db` in
    `~/.gemini/antigravity*/conversations/` is released before the next turn or live TUI attach.

    Headless turn loop:
        select `queue` or `steers` --> `build_agy_headless_command` (`--conversation=<id>` if bound)
            --> `spawn_headless_tree` (0 PTYs, loads `.agents/mcp_config.json` & `hooks.json`)
            --> stream NDJSON (`init`, `step_update`, `result`) & persist `<member>.id`
            --> `wait_for_leader_exit` + `terminate_ephemeral_tree`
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
                    if runtime.headless_runner_task is current_task:
                        runtime.headless_runner_task = None
                    runtime.changed.notify_all()
                    return
                prompt = runtime.begin_prompt("queue" if runtime.queue else "steer")
                dispatched_mode = runtime.pending_delivery
                runtime.active_turn = True
                runtime.workflow_turn_active = True
                runtime.awaiting_turn_start = False
                runtime.awaiting_start_deadline = None
                runtime.completed_step_cancelled = False
                runtime.headless_steer_preempted = False
                runtime.headless_awaiting_background = False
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
            result_error: str | None = None
            err_bytes = b""
            try:
                try:
                    await _write_headless_stream_line(process, stdin_payload)
                except (BrokenPipeError, ConnectionResetError, OSError, TimeoutError):
                    _close_headless_stdin(process)
                result_error = await consume_agy_headless_stdout(runtime, process)
            except BaseException:
                await terminate_ephemeral_tree(process, job)
                raise
            finally:
                # Close stdin and reap the process group with bounded timeouts so `<conv>.db` unlocks without hanging.
                _close_headless_stdin(process)
                with suppress(TimeoutError):
                    await asyncio.wait_for(
                        wait_for_leader_exit(process),
                        timeout=HEADLESS_LEADER_EXIT_TIMEOUT_SECONDS,
                    )
                await terminate_ephemeral_tree(process, job)
                try:
                    err_bytes = await asyncio.wait_for(
                        stderr_task,
                        timeout=HEADLESS_STDERR_DRAIN_TIMEOUT_SECONDS,
                    )
                except BaseException:
                    stderr_task.cancel()
                    with suppress(BaseException):
                        await stderr_task
                    err_bytes = b""
                with suppress(BaseException):
                    await asyncio.wait_for(
                        process.wait(),
                        timeout=HEADLESS_PROCESS_WAIT_TIMEOUT_SECONDS,
                    )
                runtime.headless_process = None
                runtime.headless_job = None
                runtime.headless_awaiting_background = False
                runtime.headless_in_flight_steps.clear()
                runtime.subagents.pending_step_spawns = 0
                await asyncio.to_thread(runtime.sync_owned_conversations)

            rc = process.returncode or 0
            async with runtime.changed:
                runtime.active_turn = False
                was_cancelled = runtime.completed_step_cancelled or runtime.headless_steer_preempted
                was_steer_preempted = runtime.headless_steer_preempted
                stop_error = runtime.pop_headless_stop_error()
                runtime.completed_step_cancelled = False
                runtime.headless_steer_preempted = False
                if was_steer_preempted and runtime.pending_delivery is not None:
                    if dispatched_mode == "queue":
                        steered_notes = "\n\n".join(
                            entry["message"] for entry in runtime.steers if entry.get("message")
                        )
                        runtime.clear_steers()
                        runtime.pending_delivery = None
                        runtime.queue.appendleft(
                            f"{prompt}\n\n{steered_notes}" if steered_notes else prompt
                        )
                    else:
                        runtime.pending_delivery = None
                if not was_cancelled and not runtime.closed:
                    if result_error:
                        runtime.failure = result_error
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
                        await asyncio.to_thread(
                            invalidate_agy_headless_auth,
                            executable,
                            environment=env,
                        )
                        runtime.notify_auth_required(True)
                    elif runtime.failure is None and rc == 0:
                        await asyncio.to_thread(
                            write_agy_auth_stamp,
                            executable,
                            status="ok",
                            environment=env,
                        )
                if runtime.failure is not None or (
                    not runtime.has_ready_steers and not runtime.queue
                ):
                    runtime.workflow_turn_active = False
                runtime.changed.notify_all()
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
    result_error: str | None,
) -> bool:
    """Feed any pending gentle steer onto the open `stdin` stream or close `stdin` to finish cleanly.

    Returns `True` when a follow-up steer NDJSON turn was written onto the warm `agy` process so
    `consume_agy_headless_stdout` should continue reading its `result` event.
    """
    if (
        result_error
        or runtime.headless_stop_error
        or runtime.closed
        or runtime.step_completed
        or runtime.completed_step_cancelled
        or runtime.headless_steer_preempted
        or process.stdin is None
        or process.stdin.is_closing()
    ):
        _close_headless_stdin(process)
        return False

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
            runtime.changed.notify_all()
    if not steered_entries:
        _close_headless_stdin(process)
        return False

    merged_steer = "\n\n".join(
        text for entry in steered_entries if (text := str(entry.get("message") or "").strip())
    )
    if not merged_steer:
        _close_headless_stdin(process)
        return False
    steer_payload = format_agy_stream_user_input(sanitize_composer_prompt(merged_steer))
    try:
        await _write_headless_stream_line(process, steer_payload)
        return True
    except (BrokenPipeError, ConnectionResetError, OSError):
        async with runtime.changed:
            for entry in reversed(steered_entries):
                runtime.steers.appendleft(
                    {
                        "sender": str(entry.get("sender") or "workflow"),
                        "message": str(entry.get("message") or ""),
                    }
                )
            runtime.changed.notify_all()
        _close_headless_stdin(process)
        return False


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
) -> str | None:
    """Parse NDJSON lines from `agy --input-format stream-json --output-format stream-json`.

    Keeps `process.stdin` open across the turn so any gentle steer queued around turn settlement
    can be written directly as a follow-up NDJSON line onto the warm `agy` process without a cold
    subprocess restart; closes `process.stdin` as soon as a `result` arrives with no pending steers.
    """
    stdout = process.stdout
    assert stdout is not None
    result_error: str | None = None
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
            return result_error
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
                continued = await _handle_headless_turn_result_stdin(
                    runtime,
                    process,
                    result_error=result_error,
                )
                if continued:
                    last_activity_mono = time.monotonic()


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
        bind_stream_conversation_id(runtime, step.get("conversation_id"))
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
