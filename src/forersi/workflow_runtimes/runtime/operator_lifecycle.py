# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Operator chat lifecycle polling, idle entry-account reconciliation, and tool-call count refresh.

Owns host-loop polling of operator-owned entry/Coordinator conversations, courtesy human-typing
deferral before in-place account reloads or Turn-1 handoffs, TUI-triggered coordinator rotation
requests, and off-loop `member_tool_call_counts` seeding and synchronization.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.agent_runtimes.usage.store import stat_sig
from forersi.config import WorkflowConfig
from forersi.workflow_runtimes.handoffs.briefing import has_pending_turn1_briefing
from forersi.workflow_runtimes.monitoring.sidebar_panes import sync_workflow_sidebar_panes

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_agent import BaseAgent
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow

COORDINATOR_ROTATE_REQUEST_NAME = "coordinator_rotate.request"
COURTESY_OPERATOR_TYPING_QUIET_MS = 12_000.0

__all__ = [
    "COORDINATOR_ROTATE_REQUEST_NAME",
    "COURTESY_OPERATOR_TYPING_QUIET_MS",
    "coordinator_rotate_request_path",
    "load_persisted_member_tool_calls",
    "poll_workflow_operator_chat_lifecycle",
    "reconcile_idle_entry_or_coordinator_account",
    "refresh_workflow_member_tool_calls",
]


def coordinator_rotate_request_path(session_directory: Path) -> Path:
    """Return `<session>/runtime/workflow/coordinator_rotate.request` written by TUI refresh."""
    return (
        session_directory
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / COORDINATOR_ROTATE_REQUEST_NAME
    )


def load_persisted_member_tool_calls(runtime_directory: Path) -> dict[str, int]:
    """Seed in-memory `member_tool_call_counts` from existing `<runtime_directory>/agent_states.json`."""
    states_file = runtime_directory / "agent_states.json"
    if not states_file.is_file():
        return {}
    seeded: dict[str, int] = {}
    with suppress(OSError, UnicodeError, json.JSONDecodeError):
        parsed = json.loads(states_file.read_text(encoding="utf-8"))
        raw_members = parsed.get("members") if isinstance(parsed, Mapping) else None
        if isinstance(raw_members, list):
            for entry in raw_members:
                if not isinstance(entry, Mapping):
                    continue
                wg = str(entry.get("workgroup") or "").strip()
                ag = str(entry.get("agent") or "").strip()
                raw_tc = entry.get("tool_calls")
                if wg and ag and isinstance(raw_tc, int) and not isinstance(raw_tc, bool):
                    seeded[f"{wg}/{ag}"] = max(0, int(raw_tc))
    return seeded


async def refresh_workflow_member_tool_calls(
    workflow: BaseWorkflow,
    *,
    include_saved: bool = False,
    force_pairs: Sequence[tuple[str, str]] = (),
) -> bool:
    """Refresh `workflow.member_tool_call_counts` off the `asyncio` event loop for team and header views."""
    from forersi.agent_runtimes.usage.saved_transcript import discover_saved_members
    from forersi.workflow_runtimes.monitoring.member_tool_counts import count_member_tool_calls

    live_targets: list[tuple[str, str, BaseAgent, tuple[Path, ...]]] = []
    for group in tuple(workflow.workgroups.values()):
        for agent in tuple(group.agents.values()):
            runtime = agent.agent_runtime
            if runtime.closed:
                continue
            if workflow.standby and not include_saved and runtime.dormant:
                continue
            live_targets.append(
                (
                    group.workgroup_name,
                    agent.agent_name,
                    agent,
                    runtime.conversation_files(),
                )
            )

    forced_pairs: set[tuple[str, str]] = {
        (wg_name.strip(), ag_name.strip())
        for wg_name, ag_name in force_pairs
        if wg_name.strip() and ag_name.strip()
    }
    known_saved_pairs: set[tuple[str, str]] = set()
    if include_saved:
        known_saved_pairs.update(workflow.paused_checkpoint_members())
        known_saved_pairs.update(workflow.saved_live_member_states())
        for group in tuple(workflow.workgroups.values()):
            for full_key in tuple(group.retired_records):
                wg_part, sep, ag_part = full_key.partition("/")
                wg_name = wg_part.strip() if sep and wg_part.strip() else group.workgroup_name
                ag_name = ag_part.strip() if sep else full_key.strip()
                if wg_name and ag_name:
                    known_saved_pairs.add((wg_name, ag_name))

    session_dir = workflow.session_directory
    persisted_counts = dict(workflow.member_tool_call_counts)
    already_warmed = workflow.saved_tool_calls_warmed

    def _compute_off_loop() -> dict[tuple[str, str], int]:
        computed: dict[tuple[str, str], int] = {}
        live_pairs: set[tuple[str, str]] = set()
        for wg_name, ag_name, _agent, active_files in live_targets:
            pair = (wg_name, ag_name)
            live_pairs.add(pair)
            computed[pair] = count_member_tool_calls(
                session_dir,
                wg_name,
                ag_name,
                active_files=active_files,
            )
        for wg_name, ag_name in forced_pairs - live_pairs:
            computed[wg_name, ag_name] = count_member_tool_calls(
                session_dir,
                wg_name,
                ag_name,
            )
        if include_saved:
            all_saved = known_saved_pairs | discover_saved_members(session_dir)
            for wg_name, ag_name in all_saved - live_pairs - forced_pairs:
                member_key = f"{wg_name}/{ag_name}"
                if already_warmed and member_key in persisted_counts:
                    continue
                if persisted_counts.get(member_key, 0) > 0:
                    continue
                computed[wg_name, ag_name] = count_member_tool_calls(
                    session_dir,
                    wg_name,
                    ag_name,
                )
        return computed

    if not live_targets and not forced_pairs and not include_saved:
        return False

    computed_counts = await asyncio.to_thread(_compute_off_loop)
    snapshot_dirty = False
    live_agent_by_pair = {(wg, ag): agent for wg, ag, agent, _ in live_targets}
    for (wg_name, ag_name), steps in computed_counts.items():
        member_key = f"{wg_name}/{ag_name}"
        if workflow.member_tool_call_counts.get(member_key) != steps:
            workflow.member_tool_call_counts[member_key] = steps
            snapshot_dirty = True
        live_agent = live_agent_by_pair.get((wg_name, ag_name))
        if live_agent is not None:
            live_agent.agent_runtime.desired_pane_tool_calls = steps
    if include_saved:
        workflow.saved_tool_calls_warmed = True
    return snapshot_dirty


async def reconcile_idle_entry_or_coordinator_account(
    workflow: BaseWorkflow,
    agent: BaseAgent,
) -> bool:
    """Switch or refresh an idle `Coordinator`/entry account in place while preserving conversation ID."""
    runtime = agent.agent_runtime
    if (
        runtime.closed
        or (workflow.standby and runtime.dormant)
        or agent.foreground_turn_lock.locked()
        or runtime.turn_active
        or runtime.is_operator_turn_busy()
        or bool(getattr(agent, "operator_rotation_in_flight", False))
        or bool(getattr(agent, "_entry_handoff_in_flight", False))
    ):
        return False

    pane_live = not runtime.dormant and runtime.has_live_pane_process()
    if pane_live and (
        has_pending_turn1_briefing(agent)
        or getattr(runtime, "pending_missing_session_briefing_reason", None) is not None
    ):
        if await _is_operator_typing_active(agent):
            return False
        return await agent.dispatch_pending_entry_handoff_if_needed()

    if agent.needs_boundary_seat_account_switch():
        if await _is_operator_typing_active(agent):
            return False
        if await agent.apply_pending_seat_account_switch():
            return True

    if runtime.sync_profile_reload_if_needed():
        if await _is_operator_typing_active(agent):
            return False
        return await agent.refresh_tools_if_needed()
    return False


async def poll_workflow_operator_chat_lifecycle(workflow: BaseWorkflow) -> None:
    """Sync operator chat watermarks, live member tool-call step badges, and confirmed rotations."""
    if workflow.storage_abandoned or workflow.shutting_down:
        return
    has_woken_standby_agent = any(
        not agent.agent_runtime.closed and not agent.agent_runtime.dormant
        for group in tuple(workflow.workgroups.values())
        for agent in tuple(group.agents.values())
    )
    if workflow.standby and not has_woken_standby_agent and workflow.saved_tool_calls_warmed:
        return
    rotate_req = coordinator_rotate_request_path(workflow.session_directory)
    ui_requested = rotate_req.is_file()
    states_dirty = False
    for group in tuple(workflow.workgroups.values()):
        for agent in tuple(group.agents.values()):
            if agent.agent_runtime.closed or (workflow.standby and agent.agent_runtime.dormant):
                continue
            if agent.agent_runtime.operator_chat_owned or agent.role_name == "Coordinator":
                with suppress(OSError, ValueError, RuntimeError):
                    if await reconcile_idle_entry_or_coordinator_account(workflow, agent):
                        states_dirty = True
            if not agent.agent_runtime.operator_chat_owned:
                continue
            files = agent.agent_runtime.conversation_files()
            sig = tuple(
                (str(path), st[0], st[1]) for path in files if (st := stat_sig(path)) is not None
            )
            member_key = agent.get_full_name()
            if sig and sig != workflow.operator_transcript_sigs.get(member_key):
                workflow.operator_transcript_sigs[member_key] = sig
                prior_compactions = agent.observed_compaction_events
                prior_tokens = agent.last_observed_prompt_tokens
                prior_calls = agent.observed_call_count
                with suppress(OSError, ValueError, sqlite3.Error):
                    await workflow.record_member_turn_usage_async(agent)
                if (
                    agent.observed_compaction_events != prior_compactions
                    or agent.last_observed_prompt_tokens != prior_tokens
                    or agent.observed_call_count != prior_calls
                ):
                    states_dirty = True
            execute_rot = getattr(agent, "poll_operator_confirmed_rotation", None)
            if callable(execute_rot):
                if ui_requested:
                    request_fn = getattr(agent, "request_operator_confirmed_rotation", None)
                    if callable(request_fn):
                        request_fn(from_ui=True)
                    with suppress(OSError):
                        rotate_req.unlink(missing_ok=True)
                    ui_requested = False
                await execute_rot()
    need_saved_backfill = not workflow.saved_tool_calls_warmed
    steps_dirty = await refresh_workflow_member_tool_calls(
        workflow,
        include_saved=need_saved_backfill,
    )
    if states_dirty or steps_dirty:
        workflow.publish_agent_states()
    if need_saved_backfill and steps_dirty and workflow.standby:
        await sync_workflow_sidebar_panes(workflow, include_live_panes=True)


# ------------------------------------------------------------------
# Private operator-typing guard
# ------------------------------------------------------------------


async def _is_operator_typing_active(agent: BaseAgent) -> bool:
    """Return `True` when a human operator typed in `agent`'s live pane within the quiet window."""
    runtime = agent.agent_runtime
    if runtime.closed or runtime.dormant or runtime.headless_active:
        return False
    latest_in_ms = await runtime.latest_operator_input_unix_ms()
    editor_ms = getattr(runtime, "last_editor_change_unix_ms", None)
    if isinstance(editor_ms, int | float) and not isinstance(editor_ms, bool) and editor_ms > 0:
        latest_in_ms = (
            max(int(latest_in_ms), int(editor_ms)) if latest_in_ms is not None else int(editor_ms)
        )
    if latest_in_ms is None or latest_in_ms <= 0:
        return False
    now_ms = time.time() * 1000.0
    if (now_ms - float(latest_in_ms)) >= COURTESY_OPERATOR_TYPING_QUIET_MS:
        return False
    latest_transcript_ms = 0.0
    for path in runtime.conversation_files():
        with suppress(OSError):
            latest_transcript_ms = max(latest_transcript_ms, path.stat().st_mtime * 1000.0)
    return not (
        latest_transcript_ms > 0.0 and float(latest_in_ms) <= (latest_transcript_ms - 250.0)
    )
