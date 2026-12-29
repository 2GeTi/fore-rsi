# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Starlette `/status` and `/turn` loopback webhook protocol ingestion for Antigravity (`agy`)."""

from __future__ import annotations

import json
import time
from typing import TYPE_CHECKING

from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, Response

if TYPE_CHECKING:
    from forersi.agent_runtimes.antigravity.runtime import AntigravityAgentRuntime

__all__ = [
    "ACTIVE_TURN_STATES",
    "SETTLED_COMPOSER_STATES",
    "apply_agy_status_snapshot",
    "handle_agy_status_event",
    "handle_agy_turn_event",
    "mount_agy_webhook_routes",
    "sync_agy_status_from_disk",
]

ACTIVE_TURN_STATES = frozenset({"working", "tool_use", "reviewing"})
SETTLED_COMPOSER_STATES = frozenset({"idle", "error"})


def mount_agy_webhook_routes(runtime: AntigravityAgentRuntime) -> None:
    """Register `/status` (`native_status.py`) and `/turn` (`turn_events.py`) routes on `runtime.tool_mcp`."""

    async def status_route(request: Request) -> Response:
        return await handle_agy_status_event(runtime, request)

    async def turn_route(request: Request) -> Response:
        return await handle_agy_turn_event(runtime, request)

    runtime.tool_mcp.custom_route("/status", methods=["POST"])(status_route)
    runtime.tool_mcp.custom_route("/turn", methods=["POST"])(turn_route)


async def handle_agy_status_event(runtime: AntigravityAgentRuntime, request: Request) -> Response:
    """Ingest a live status-line snapshot posted by `native_status.py` (`POST /status`)."""
    try:
        snapshot = await request.json()
    except (ClientDisconnect, ValueError):
        return Response(status_code=204)
    if isinstance(snapshot, dict):
        async with runtime.changed:
            apply_agy_status_snapshot(runtime, snapshot)
            runtime.changed.notify_all()
    return Response(status_code=204)


def sync_agy_status_from_disk(runtime: AntigravityAgentRuntime) -> None:
    """Read `<member>.status.json` so readiness/settle checks never miss an early startup frame."""
    if not runtime.status_file.is_file():
        return
    try:
        snapshot = json.loads(runtime.status_file.read_bytes())
    except (OSError, json.JSONDecodeError):
        return
    if isinstance(snapshot, dict):
        apply_agy_status_snapshot(runtime, snapshot)


def apply_agy_status_snapshot(
    runtime: AntigravityAgentRuntime,
    snapshot: dict[str, object],
) -> None:
    """Reconcile `snapshot` from `native_status.py` into member readiness, turn, and cost state."""
    runtime.bind_conversation_id(snapshot.get("conversation_id"))

    new_state = str(snapshot.get("agent_state") or "").strip()
    if not new_state:
        return
    prior_state = runtime.agent_state
    runtime.agent_state = new_state
    raw_pending = snapshot.get("pending_input_count", 0)
    runtime.pending_input_count = (
        int(raw_pending) if isinstance(raw_pending, int | float | str) and raw_pending != "" else 0
    )
    runtime.tool_confirmation_pending = bool(snapshot.get("tool_confirmation_pending", False))
    runtime.record_model_selection(snapshot.get("model"), snapshot.get("effort"))

    cost_val = snapshot.get("cost_usd")
    if isinstance(cost_val, int | float) and cost_val > 0:
        runtime.record_status_cost(float(cost_val))

    if new_state == "idle" and (
        runtime.expected_launch_id is None or runtime.conversation_id == runtime.expected_launch_id
    ):
        runtime.status_ready = True

    if new_state in ACTIVE_TURN_STATES:
        runtime.idle_since = None
        runtime.error_since = None
        if runtime.awaiting_background_tasks and prior_state == "idle":
            runtime.active_turn = True
            runtime.awaiting_background_tasks = False
            runtime.background_wait_deadline = None
        runtime.record_stream_activity(assistant_output=(new_state == "working"))
        if runtime.awaiting_turn_start:
            runtime.acknowledge_turn_start()
    elif new_state == "idle":
        runtime.error_since = None
        now = time.monotonic()
        if prior_state in ACTIVE_TURN_STATES and runtime.idle_since is None:
            runtime.idle_since = now
        # Prefer `Stop` hook when `PreInvocation` fired so `terminationReason` errors and
        # `fullyIdle: false` background-task waits are never swallowed; fall back to `idle`
        # settling only for slash commands or after a 2s grace.
        grace_elapsed = not runtime.pre_invocation_seen or (
            runtime.idle_since is not None and (now - runtime.idle_since) >= 2.0
        )
        if (
            not runtime.awaiting_turn_start
            and not runtime.awaiting_background_tasks
            and runtime.pending_input_count == 0
            and (prior_state in ACTIVE_TURN_STATES or runtime.active_turn)
            and grace_elapsed
        ):
            runtime.active_turn = False
            runtime.pre_invocation_seen = False
            if runtime.workflow_turn_active and not runtime.has_ready_steers:
                runtime.workflow_turn_active = False
                runtime.completed_step_cancelled = False
            runtime.sync_owned_conversations()
            if runtime.on_model_selection_changed is not None:
                runtime.on_model_selection_changed()
    elif new_state == "error" and runtime.workflow_turn_active:
        now = time.monotonic()
        if runtime.error_since is None:
            runtime.error_since = now
        # Prefer `Stop` hook for 1.5s when `PreInvocation` ran so upstream HTTP/gRPC error
        # details (e.g. `NOT_FOUND (code 404)` or quota limits) are not replaced by a generic string.
        if not runtime.pre_invocation_seen or (now - runtime.error_since) >= 1.5:
            if runtime.failure is None:
                runtime.failure = (
                    "Antigravity reported an execution error during the workflow turn."
                )
            runtime.awaiting_turn_start = False
            runtime.awaiting_start_deadline = None
            runtime.awaiting_background_tasks = False
            runtime.background_wait_deadline = None
            runtime.active_turn = False
            runtime.pre_invocation_seen = False
            runtime.error_since = None
            runtime.workflow_turn_active = False
            runtime.sync_owned_conversations()
            if runtime.on_model_selection_changed is not None:
                runtime.on_model_selection_changed()

    if (
        runtime.tool_confirmation_pending
        and runtime.workflow_turn_active
        and not runtime.is_entry_pane
    ):
        runtime.failure = (
            "Antigravity paused on an interactive tool confirmation during an unattended step."
        )
        runtime.awaiting_turn_start = False
        runtime.awaiting_start_deadline = None
        runtime.awaiting_background_tasks = False
        runtime.background_wait_deadline = None
        runtime.background_wait_started_wall = 0.0
        runtime.background_wait_started_mono = 0.0
        runtime.subagents.pending_step_spawns = 0
        runtime.active_turn = False
        runtime.workflow_turn_active = False
        runtime.sync_owned_conversations()
        if runtime.on_model_selection_changed is not None:
            runtime.on_model_selection_changed()


async def handle_agy_turn_event(runtime: AntigravityAgentRuntime, request: Request) -> Response:
    """Process `PreInvocation`, `PreToolUse`, and `Stop` hook payloads (`POST /turn`).

    Hook event transitions:
        `PreInvocation` --> `active_turn = True`, clear `awaiting_turn_start` & `awaiting_background_tasks`
        `PreToolUse`    --> deny interactive question tools during unattended turns, allow all else
        `Stop`          --> `active_turn = False`
                            +-- rejected reason --> latch `runtime.failure` & clear `workflow_turn_active`
                            +-- `!fullyIdle` & `!step_completed` --> arm `awaiting_background_tasks`
                            +-- settled / `step_completed` --> `workflow_turn_active = False`
    """
    payload = await request.json()
    if not isinstance(payload, dict):
        return JSONResponse({})
    event_name = str(payload.get("hookEventName") or "")
    async with runtime.changed:
        runtime.bind_conversation_id(payload.get("conversationId"))

        if event_name == "PreInvocation":
            runtime.acknowledge_turn_start()
            runtime.subagents.pending_step_spawns = 0
            runtime.record_stream_activity(assistant_output=False)
            if runtime.headless_active:
                runtime.headless_awaiting_background = False
                runtime.headless_in_flight_steps.clear()
                runtime.headless_stop_settled_at = None
                runtime.headless_stop_fully_idle = False
                runtime.headless_stop_event.clear()
                injected: list[dict[str, object]] = []
                if (
                    not runtime.completed_step_cancelled
                    and not runtime.headless_steer_preempted
                    and runtime.has_ready_steers
                ):
                    injected = [
                        {"systemMessage": {"systemMessage": text.strip()}}
                        for text in runtime.drain_unconsumed_steers()
                    ]
                    runtime.changed.notify_all()
                if runtime.on_model_selection_changed is not None:
                    runtime.on_model_selection_changed()
                if injected:
                    return JSONResponse({"injectSteps": injected})
                return JSONResponse({})
            runtime.active_turn = True
            runtime.pre_invocation_seen = True
            runtime.awaiting_background_tasks = False
            runtime.background_wait_deadline = None
            runtime.idle_since = None
            runtime.error_since = None
            runtime.changed.notify_all()
            if runtime.on_model_selection_changed is not None:
                runtime.on_model_selection_changed()
            return JSONResponse({})

        if event_name == "PreToolUse":
            tool_call = payload.get("toolCall")
            tool_name = str(tool_call.get("name") or "") if isinstance(tool_call, dict) else ""
            runtime.record_stream_activity(assistant_output=False)
            if runtime.server_name and tool_name.startswith(
                (
                    f"mcp_{runtime.server_name}_",
                    f"mcp__{runtime.server_name}__",
                    f"{runtime.server_name}:",
                    f"{runtime.server_name}/",
                )
            ):
                return JSONResponse({"decision": "allow"})
            if (
                tool_name in {"invoke_subagent", "browser_subagent"}
                and (max_sub := runtime.agent_config.max_subagents) is not None
            ):
                if max_sub <= 0:
                    return JSONResponse(
                        {
                            "decision": "deny",
                            "reason": (
                                "Subagents are disabled for this role (`max_subagents=0`); "
                                "complete the work directly in this session."
                            ),
                        }
                    )
                _, active_on_disk, _ = runtime.subagents.inspect(
                    runtime.conversation_files(),
                    id_file=runtime.id_file,
                    include_child_mtime=False,
                )
                if (
                    runtime.subagents.latest_planner_step_index
                    != runtime.subagents.pending_step_anchor
                ):
                    runtime.subagents.pending_step_spawns = 0
                    runtime.subagents.pending_step_anchor = (
                        runtime.subagents.latest_planner_step_index
                    )
                ephemeral_active = (
                    runtime.ephemeral_subagent_count()
                    if runtime.ephemeral_subagent_count is not None
                    else 0
                )
                active_total = (
                    active_on_disk + runtime.subagents.pending_step_spawns + ephemeral_active
                )
                if active_total >= max_sub:
                    return JSONResponse(
                        {
                            "decision": "deny",
                            "reason": (
                                f"Role subagent limit reached ({active_total}/{max_sub} active "
                                f"subagents; `max_subagents={max_sub}`). Wait for an active "
                                "subagent to finish before invoking another."
                            ),
                        }
                    )
                runtime.subagents.pending_step_spawns += 1
                if runtime.on_model_selection_changed is not None:
                    runtime.on_model_selection_changed()
                return JSONResponse({"decision": "allow"})
            if runtime.workflow_turn_active and tool_name in {
                "ask_question",
                "ask_permission",
                "ask_custom_permission",
                "ask_user",
                "ask_user_question",
            }:
                return JSONResponse(
                    {
                        "decision": "deny",
                        "reason": (
                            "Interactive question and permission forms are unavailable during "
                            "automated workflow turns; proceed autonomously or use team tools."
                        ),
                    }
                )
            return JSONResponse({"decision": "allow"})

        if event_name == "Stop":
            reason = str(payload.get("terminationReason") or "")
            error_detail = str(payload.get("error") or "").strip()
            fully_idle = payload.get("fullyIdle") is not False
            accepted = reason in {
                "",
                "NO_TOOL_CALL",
                "INJECTED_RESPONSE",
                "MAX_INVOCATIONS",
            } or (
                (
                    runtime.completed_step_cancelled
                    or runtime.tui_preempt_cancelled
                    or runtime.headless_steer_preempted
                )
                and reason == "USER_CANCELED"
            )
            runtime.subagents.pending_step_spawns = 0
            runtime.record_stream_activity(assistant_output=True)
            if runtime.headless_active:
                # Stage: `Stop` marks the end of the foreground model invocation (any remaining
                # `ACTIVE` tool steps are backgrounded `run_command`/`schedule` tasks), while
                # `run_agy_headless_turn_loop` owns `active_turn` and `workflow_turn_active`
                # until the `agy --print` subprocess exits and unlocks `<conversation_id>.db`.
                runtime.headless_in_flight_steps.clear()
                if (
                    accepted
                    and reason in {"", "NO_TOOL_CALL", "INJECTED_RESPONSE"}
                    and not runtime.completed_step_cancelled
                    and not runtime.headless_steer_preempted
                    and runtime.has_ready_steers
                ):
                    steered_msgs = [text.strip() for text in runtime.drain_unconsumed_steers()]
                    runtime.headless_awaiting_background = False
                    runtime.changed.notify_all()
                    if runtime.on_model_selection_changed is not None:
                        runtime.on_model_selection_changed()
                    return JSONResponse(
                        {"decision": "continue", "reason": "\n\n".join(steered_msgs)}
                    )
                runtime.headless_awaiting_background = bool(
                    accepted
                    and not fully_idle
                    and not runtime.step_completed
                    and not runtime.completed_step_cancelled
                    and not runtime.headless_steer_preempted
                )
                if (
                    accepted
                    and runtime.step_completed
                    and not runtime.completed_step_cancelled
                    and not runtime.headless_steer_preempted
                ):
                    runtime.headless_stop_settled_at = time.monotonic()
                    runtime.headless_stop_fully_idle = fully_idle
                    runtime.headless_stop_event.set()
                if (
                    not accepted
                    and not runtime.headless_steer_preempted
                    and runtime.headless_process is not None
                ):
                    runtime.headless_stop_error = (
                        error_detail or f"Antigravity turn ended: {reason}."
                    )
                if runtime.on_model_selection_changed is not None:
                    runtime.on_model_selection_changed()
                return JSONResponse({})
            runtime.active_turn = False
            runtime.pre_invocation_seen = False
            runtime.idle_since = None
            runtime.error_since = None
            if accepted:
                runtime.acknowledge_turn_start()
            else:
                runtime.awaiting_turn_start = False
                runtime.awaiting_start_deadline = None
            if fully_idle:
                runtime.sync_owned_conversations()
            if runtime.workflow_turn_active:
                if not accepted:
                    runtime.failure = error_detail or f"Antigravity turn ended: {reason}."
                    runtime.awaiting_background_tasks = False
                    runtime.background_wait_deadline = None
                    runtime.workflow_turn_active = False
                    runtime.completed_step_cancelled = False
                elif (
                    runtime.awaiting_turn_start
                    or runtime.has_ready_steers
                    or runtime.tui_preempt_cancelled
                    or runtime.pending_delivery == "steer"
                    or runtime.pending_input_count > 0
                ):
                    runtime.awaiting_background_tasks = False
                    runtime.background_wait_deadline = None
                elif (
                    not fully_idle
                    and not runtime.step_completed
                    and not runtime.completed_step_cancelled
                ):
                    # Stage: `agy` backgrounds commands exceeding `WaitMsBeforeAsync` (10s) and
                    # prompts the model to pause its invocation until reactive task wakeup.
                    now_mono = time.monotonic()
                    runtime.awaiting_background_tasks = True
                    runtime.background_wait_started_wall = time.time()
                    runtime.background_wait_started_mono = now_mono
                    runtime.background_wait_deadline = (
                        now_mono + runtime.BACKGROUND_TASK_WAIT_TIMEOUT_SECONDS
                    )
                else:
                    runtime.awaiting_background_tasks = False
                    runtime.background_wait_deadline = None
                    runtime.workflow_turn_active = False
                    runtime.completed_step_cancelled = False
            runtime.changed.notify_all()
            if runtime.on_model_selection_changed is not None:
                runtime.on_model_selection_changed()
            return JSONResponse({})

    return JSONResponse({})
