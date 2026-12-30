# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner terminal sidebar badge and zero-PTY dormant seat pane synchronization."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from contextlib import suppress
from subprocess import CalledProcessError
from typing import TYPE_CHECKING

from forersi.agent_runtimes.base_runtime import (
    AGENT_SEAT_TOOL_CALLS_METADATA_KEY,
    AGENT_STATE_METADATA_KEY,
    AGENT_TOOL_CALLS_METADATA_KEY,
    AGENT_WAIT_TARGET_METADATA_KEY,
    member_pane_key,
)
from forersi.agent_runtimes.usage.saved_transcript import (
    discover_saved_members,
    normalize_transcript_model_label,
    sync_dormant_member_pane,
    workgroup_order,
)
from forersi.utils.terminal import (
    list_terminal_panes,
    remove_terminal_pane,
    report_terminal_metadata,
)
from forersi.workflow_runtimes.monitoring.member_snapshot import (
    read_preserved_pause_member_states,
    resolve_effective_member_state,
)
from forersi.workflow_runtimes.monitoring.session_snapshot import count_member_tool_calls

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow

__all__ = [
    "evict_inner_subworkflow_panes",
    "sync_workflow_sidebar_panes",
]


async def sync_workflow_sidebar_panes(
    workflow: BaseWorkflow,
    *,
    include_live_panes: bool = False,
) -> None:
    """Synchronize terminal sidebar `forersi_state` badges and zero-PTY dormant seat panes.

    Called by `BaseWorkflow`, `TaskPoolWorkflow`, `LeadCheckerPoolWorkflow`, and attached companion
    sidecars on activation, standby/resume, and quota updates. Mounts `<0.1ms` zero-PTY dormant
    placeholder panes for uninstantiated active seats (formatting `model · effort` identically to
    `saved_transcript.py`), updates badges on existing dormant panes, marks zero-quota historical
    transcript panes as `retired`, and removes unused zero-transcript placeholder panes when a
    role's quota shrinks to `0` before Turn 1.
    """
    if include_live_panes:
        for group in tuple(workflow.workgroups.values()):
            for agent in tuple(group.agents.values()):
                if agent.agent_runtime.pane_id is None or workflow.shutting_down:
                    continue
                live_steps = await asyncio.to_thread(
                    count_member_tool_calls,
                    workflow.session_directory,
                    group.workgroup_name,
                    agent.agent_name,
                    active_files=agent.agent_runtime.conversation_files(),
                )
                workflow.member_tool_call_counts[agent.get_full_name()] = live_steps
                eff_state = resolve_effective_member_state(workflow, agent)
                await agent.agent_runtime.publish_agent_state_to_pane(
                    eff_state,
                    tool_calls=live_steps,
                    seat_tool_calls=workflow.accumulated_seat_tool_calls(
                        group.workgroup_name,
                        agent.agent_name,
                    ),
                    wait_target=workflow.effective_sidebar_wait_target(agent, eff_state),
                )

    if not workflow.active_workspace_id or workflow.shutting_down:
        return
    if workflow.standby:
        if workflow.prior_state is not None and workflow.prior_state.value == "completed":
            saved_standby_pairs = await asyncio.to_thread(
                discover_saved_members,
                workflow.session_directory,
            )
            raw_states = {pair: "retired" for pair in saved_standby_pairs}
            for pair, st in read_preserved_pause_member_states(workflow.runtime_directory).items():
                if st == "failed":
                    raw_states[pair] = "failed"
        else:
            active_paused = workflow.paused_checkpoint_members()
            raw_states = {pair: "paused" for pair in active_paused}
            raw_states.update(
                read_preserved_pause_member_states(
                    workflow.runtime_directory,
                    active_paused_members=active_paused,
                )
            )
    else:
        raw_states = dict(workflow.saved_live_member_states())

    inner_prefix = workflow.subworkflow_pane_prefix or ""
    uninstantiated_by_pair: dict[tuple[str, str], Mapping[str, object]] = {
        (str(entry.get("workgroup") or ""), str(entry.get("agent") or "")): entry
        for entry in workflow.uninstantiated_member_state_entries(paused_all=workflow.standby)
        if entry.get("workgroup") and entry.get("agent")
    }
    desired_by_key: dict[str, tuple[str, str, str]] = {}
    for (wg_name, ag_name), desired_state in raw_states.items():
        group = workflow.workgroups.workgroups_by_name.get(wg_name)
        if group is not None and ag_name in group.agents:
            continue
        base_key = member_pane_key(wg_name, ag_name)
        pane_key = f"forersi.inner.{inner_prefix}.{base_key}" if inner_prefix else base_key
        desired_by_key[pane_key] = (wg_name, ag_name, desired_state)

    with suppress(OSError, ValueError, RuntimeError, CalledProcessError):
        panes = await list_terminal_panes(workflow.terminal_session_name)
        if panes is None:
            return
        panes_by_key: dict[str, Mapping[str, object]] = {}
        for pane in panes:
            managed_key = pane.get("managed_key")
            if isinstance(managed_key, str) and managed_key:
                panes_by_key[managed_key] = pane

        needs_saved_scan = any(
            pane_key not in panes_by_key and target_state != "retired"
            for pane_key, (_, _, target_state) in desired_by_key.items()
        )
        stale_candidates: list[tuple[str, str, str, str, str | None, str | None]] = []
        for managed_key, pane in panes_by_key.items():
            if managed_key in desired_by_key or pane.get("dormant") is not True:
                continue
            tokens = pane.get("tokens")
            if not isinstance(tokens, Mapping):
                continue
            pane_inner = str(tokens.get("forersi_inner_session") or "").strip()
            if pane_inner != inner_prefix:
                continue
            wg_name = str(tokens.get("forersi_group") or "").strip()
            ag_name = str(tokens.get("forersi_member") or "").strip()
            terminal_id = str(pane.get("terminal_id") or "").strip()
            if not wg_name or not ag_name or not terminal_id:
                continue
            group = workflow.workgroups.workgroups_by_name.get(wg_name)
            if group is not None and ag_name in group.agents:
                continue
            pane_id = str(pane.get("pane_id") or "").strip() or None
            current_state = str(tokens.get(AGENT_STATE_METADATA_KEY) or "").strip() or None
            stale_candidates.append(
                (managed_key, terminal_id, wg_name, ag_name, pane_id, current_state)
            )
        if stale_candidates:
            needs_saved_scan = True

        saved_pairs: set[tuple[str, str]] = (
            await asyncio.to_thread(discover_saved_members, workflow.session_directory)
            if needs_saved_scan
            else set()
        )

        def _resolve_saved_step_tokens() -> dict[tuple[str, str], str]:
            pairs = {(wg_name, ag_name) for _, (wg_name, ag_name, _) in desired_by_key.items()} | {
                (wg_name, ag_name) for _, _, wg_name, ag_name, _, _ in stale_candidates
            }
            return {
                pair: str(count_member_tool_calls(workflow.session_directory, pair[0], pair[1]))
                for pair in pairs
            }

        step_tokens_by_pair = (
            await asyncio.to_thread(_resolve_saved_step_tokens)
            if (desired_by_key or stale_candidates)
            else {}
        )
        for (wg_name, ag_name), step_tok in step_tokens_by_pair.items():
            if step_tok.isdecimal():
                workflow.member_tool_call_counts[f"{wg_name}/{ag_name}"] = int(step_tok)

        updates = []
        for pane_key, (wg_name, ag_name, target_state) in desired_by_key.items():
            target_steps = step_tokens_by_pair.get((wg_name, ag_name), "0")
            target_seat_steps = str(workflow.accumulated_seat_tool_calls(wg_name, ag_name))
            existing = panes_by_key.get(pane_key)
            if existing is not None:
                pane_id = existing.get("pane_id")
                if not isinstance(pane_id, str) or not pane_id:
                    continue
                tokens = existing.get("tokens")
                current_state = (
                    tokens.get(AGENT_STATE_METADATA_KEY) if isinstance(tokens, Mapping) else None
                )
                current_steps = (
                    tokens.get(AGENT_TOOL_CALLS_METADATA_KEY)
                    if isinstance(tokens, Mapping)
                    else None
                )
                current_seat_steps = (
                    tokens.get(AGENT_SEAT_TOOL_CALLS_METADATA_KEY)
                    if isinstance(tokens, Mapping)
                    else None
                )
                if (
                    current_state != target_state
                    or current_steps != target_steps
                    or current_seat_steps != target_seat_steps
                ):
                    updates.append(
                        report_terminal_metadata(
                            workflow.terminal_session_name,
                            "pane",
                            pane_id,
                            {
                                AGENT_STATE_METADATA_KEY: target_state,
                                AGENT_TOOL_CALLS_METADATA_KEY: target_steps,
                                AGENT_SEAT_TOOL_CALLS_METADATA_KEY: target_seat_steps,
                                AGENT_WAIT_TARGET_METADATA_KEY: "",
                            },
                        )
                    )
                continue

            if target_state == "retired":
                continue
            entry_meta = uninstantiated_by_pair.get((wg_name, ag_name), {})
            model_val = str(entry_meta.get("model") or "").strip()
            effort_val = str(entry_meta.get("effort") or "").strip()
            model_label = (
                normalize_transcript_model_label(model_val, effort_val)
                if (model_val or effort_val)
                else ""
            )
            pane_label = (
                f"{inner_prefix}:{wg_name}/{ag_name}" if inner_prefix else f"{wg_name}/{ag_name}"
            )
            pane_tokens: dict[str, str] = {
                "forersi_group": wg_name,
                "forersi_group_order": workgroup_order(wg_name),
                "forersi_member": ag_name,
                AGENT_STATE_METADATA_KEY: target_state,
                AGENT_TOOL_CALLS_METADATA_KEY: target_steps,
                AGENT_SEAT_TOOL_CALLS_METADATA_KEY: target_seat_steps,
            }
            if inner_prefix:
                pane_tokens["forersi_inner_session"] = inner_prefix
            updates.append(
                sync_dormant_member_pane(
                    workflow.terminal_session_name,
                    pane_key=pane_key,
                    working_directory=workflow.session_directory,
                    workspace_id=workflow.active_workspace_id,
                    label=pane_label,
                    tokens=pane_tokens,
                    session_directory=workflow.session_directory,
                    workgroup_name=wg_name,
                    agent_name=ag_name,
                    model_label=model_label,
                    live_headless=False,
                    hydrate_full=((wg_name, ag_name) in saved_pairs),
                )
            )

        for (
            managed_key,
            terminal_id,
            wg_name,
            ag_name,
            pane_id,
            current_state,
        ) in stale_candidates:
            group = workflow.workgroups.workgroups_by_name.get(wg_name)
            has_retired_record = (
                group is not None and f"{wg_name}/{ag_name}" in group.retired_records
            )
            if (wg_name, ag_name) in saved_pairs or has_retired_record:
                if pane_id and current_state != "retired":
                    updates.append(
                        report_terminal_metadata(
                            workflow.terminal_session_name,
                            "pane",
                            pane_id,
                            {
                                AGENT_STATE_METADATA_KEY: "retired",
                                AGENT_TOOL_CALLS_METADATA_KEY: step_tokens_by_pair.get(
                                    (wg_name, ag_name), "0"
                                ),
                            },
                        )
                    )
                continue
            updates.append(
                remove_terminal_pane(
                    workflow.terminal_session_name,
                    key=managed_key,
                    terminal_id=terminal_id,
                )
            )

        if updates:
            await asyncio.gather(*updates, return_exceptions=True)


async def evict_inner_subworkflow_panes(
    terminal_session_name: str,
    subworkflow_name: str,
) -> None:
    """Remove all `forersi.inner.<subworkflow_name>.*` panes when an unused sidecar is reclaimed."""
    clean_name = subworkflow_name.strip()
    if not terminal_session_name or not clean_name:
        return
    prefix = f"forersi.inner.{clean_name}."
    with suppress(OSError, ValueError, RuntimeError, CalledProcessError):
        panes = await list_terminal_panes(terminal_session_name)
        if not panes:
            return
        removals = []
        for pane in panes:
            managed_key = str(pane.get("managed_key") or pane.get("key") or "").strip()
            terminal_id = str(pane.get("terminal_id") or "").strip()
            tokens = pane.get("tokens")
            token_inner = (
                str(tokens.get("forersi_inner_session") or "").strip()
                if isinstance(tokens, Mapping)
                else ""
            )
            if terminal_id and (managed_key.startswith(prefix) or token_inner == clean_name):
                removals.append(
                    remove_terminal_pane(
                        terminal_session_name,
                        key=managed_key,
                        terminal_id=terminal_id,
                    )
                )
        if removals:
            await asyncio.gather(*removals, return_exceptions=True)
