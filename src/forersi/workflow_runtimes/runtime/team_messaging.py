# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Cross-workgroup and cross-subworkflow team messaging and point-to-point inbox delivery.

Owns Stigmergy Gate 1 visibility rules, workgroup/member/canonical-seat target resolution across
the root workflow and attached sidecars, static `shared/messages/` board writes, and direct live
or saved-inbox notice delivery.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from loguru import logger

from forersi.agent_runtimes.usage.store import resolve_canonical_member_target
from forersi.workflow_runtimes.knowledge.shared_docs import (
    SharedVisibilityScope,
    normalize_team_message_newlines,
)
from forersi.workflow_runtimes.monitoring.member_snapshot import list_workflow_team_members
from forersi.workflow_runtimes.types import AgentState

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_agent import BaseAgent
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow
    from forersi.workflow_runtimes.workgroup import Workgroup

__all__ = [
    "deliver_workflow_agent_notice",
    "send_workflow_team_message",
]


async def deliver_workflow_agent_notice(
    workflow: BaseWorkflow,
    agent: BaseAgent,
    message: str,
    *,
    sender: BaseAgent | str | None = None,
    steer: bool = False,
    coalesce_key: str | None = None,
    recipient: str | None = None,
) -> bool:
    """Queue `message` into `agent`'s inbox by default, or steer mid-turn only when `steer=True`.

    Called by `BaseWorkflow.deliver_agent_notice` and `send_workflow_team_message`. Falls back to
    inbox queueing when a mid-turn steer times out or hits a transient runtime error, and saves the
    workflow checkpoint once queued.
    """
    from forersi.workflow_runtimes.base_agent import BaseAgent
    from forersi.workflow_runtimes.handoffs.turn_errors import TURN_RUNTIME_EXCEPTIONS
    from forersi.workflow_runtimes.state_graph import format_direct_speaker_note

    sender_label = BaseAgent.sender_label(sender)
    if steer and agent.state == AgentState.RUNNING:
        steered_msg = format_direct_speaker_note(sender_label, message, multi_speaker=False)
        try:
            async with asyncio.timeout(5.0):
                if await agent.send_message(steered_msg, mode="steer", sender=sender):
                    return True
        except (TimeoutError, *TURN_RUNTIME_EXCEPTIONS) as error:
            logger.warning(
                "Could not steer {} immediately; queued notice for next turn: {}",
                agent.get_full_name(),
                error,
            )
    can_queue = (
        agent.state != AgentState.FAILED
        and not agent.agent_runtime.closed
        and agent.state != AgentState.RETIRED
    )
    if can_queue:
        agent.add_to_inbox(
            message,
            sender=sender,
            coalesce_key=coalesce_key,
            recipient=recipient,
        )
        workflow.save_checkpoint()
        return True
    return False


async def send_workflow_team_message(
    workflow: BaseWorkflow,
    *,
    sender: BaseAgent,
    scope: SharedVisibilityScope = "member",
    message: str,
    target: str | None = None,
    urgent: bool = False,
) -> dict[str, object]:
    """Persist a scoped message and deliver point-to-point `scope="member"` notices.

    Called by `BaseWorkflow.send_team_message` (invoked from loopback MCP `send_team_message`).

    Routing flow:
        validate scope & message size (<= 4000 chars)
            +-- execution role with `scope != "member"` --> decline with Stigmergy disk guidance
            +-- `scope == "global"`                     --> append `shared/messages/global.md`
            +-- `scope == "workgroup"`                  --> resolve group -> append workgroup log
            +-- `scope == "member"`                     --> resolve live/saved/canonical seat
                +-- live member  --> append direct log + `deliver_workflow_agent_notice` + wakeup
                +-- saved member --> append direct log + `stash_saved_inbox` + checkpoint + wakeup
    """
    if scope not in ("global", "workgroup", "member"):
        raise ValueError("scope must be one of: 'global', 'workgroup', 'member'.")
    clean_msg = normalize_team_message_newlines(message).strip()
    if not clean_msg:
        raise ValueError("message must be non-empty.")
    if len(clean_msg) > 4000:
        raise ValueError(
            "message exceeds 4000 characters; write detailed artifacts under `<session>/shared/` "
            "and reference the file path in your message."
        )

    sender_id = sender.get_full_name()
    team_workflows = workflow.iter_team_workflows()
    root_wf = team_workflows[0]

    if scope != "member" and not _is_orchestration_or_oversight(sender):
        return {
            "delivered": False,
            "scope": scope,
            "delivered_to": [],
            "guidance": (
                "Execution roles only use 1-to-1 `scope='member'` with a specific "
                "`target='<workgroup>/<member>'` when that single teammate must take concrete "
                "action. Record shared findings, falsifications, and harness updates on disk "
                "in `record.md`, `shared/target_profile.md`, or `shared/experiment_runbook.md`."
            ),
        }

    if scope == "global":
        if target is not None and target.strip() and target.strip().lower() != "global":
            raise ValueError("Omit `target` (or pass 'global') when scope='global'.")
        channel_path = root_wf.shared_docs.append_message(
            sender=sender_id,
            scope="global",
            audience="global",
            message=clean_msg,
        )
        return {
            "scope": scope,
            "audience": "global",
            "delivered_to": [],
            "channel_path": str(channel_path),
        }

    searchable_groups = _iter_searchable_workgroups(team_workflows)

    if scope == "workgroup":
        raw_workgroup = (
            target.strip() if target and target.strip() else sender.workgroup.workgroup_name
        )
        matched_wf, matched_group = _resolve_workgroup_target(
            workflow,
            searchable_groups,
            raw_workgroup,
        )
        if matched_group.workgroup_name == "checkers" or any(
            a.role_name == "Checker" for a in tuple(matched_group.agents.values())
        ):
            raise ValueError("Independent Checker workgroups do not accept team messages.")
        if (
            matched_group.workgroup_name == matched_wf.config.GLOBAL_WORKGROUP_NAME
            and all(_is_entry_or_coordinator(a) for a in tuple(matched_group.agents.values()))
            and not matched_wf.saved_workgroup_member_names(matched_group.workgroup_name)
        ):
            raise ValueError(
                "Use scope='global' to log a session-wide note rather than targeting the Coordinator workgroup."
            )
        resolved_audience = matched_group.workgroup_name
        channel_path = root_wf.shared_docs.append_message(
            sender=sender_id,
            scope="workgroup",
            audience=resolved_audience,
            message=clean_msg,
        )
        return {
            "scope": scope,
            "audience": resolved_audience,
            "delivered_to": [],
            "channel_path": str(channel_path),
        }

    raw_member = target.strip() if target and target.strip() else ""
    if not raw_member:
        raise ValueError(
            "Pass `target='<workgroup>/<agent>'` (or unambiguous `'<agent>'`) when scope='member'."
        )
    target_pair, saved_target = _resolve_member_target(searchable_groups, raw_member)
    if target_pair is not None:
        return await _deliver_to_live_member(
            root_wf=root_wf,
            target_wf=target_pair[0],
            target_agent=target_pair[1],
            sender=sender,
            sender_id=sender_id,
            clean_msg=clean_msg,
            urgent=urgent,
        )
    if saved_target is not None:
        return _deliver_to_saved_member(
            root_wf=root_wf,
            saved_wf=saved_target[0],
            saved_workgroup=saved_target[1],
            saved_name=saved_target[2],
            sender=sender,
            sender_id=sender_id,
            clean_msg=clean_msg,
            urgent=urgent,
        )

    known_members = [
        m["member"]
        for m in list_workflow_team_members(workflow, caller=sender, include_retired=True)
        if not m.get("is_self") and m.get("role") not in ("Coordinator", "Checker")
    ]
    raise ValueError(f"Unknown team member {raw_member!r} (eligible members: {known_members}).")


# ------------------------------------------------------------------
# Private role-permission, target-resolution, and delivery helpers
# ------------------------------------------------------------------


def _is_entry_or_coordinator(candidate: BaseAgent) -> bool:
    return candidate.agent_runtime.operator_chat_owned or candidate.role_name == "Coordinator"


def _is_orchestration_or_oversight(candidate: BaseAgent) -> bool:
    return _is_entry_or_coordinator(candidate) or candidate.activity_kind in (
        "coordinating",
        "supervising",
        "oversight",
    )


def _iter_searchable_workgroups(
    team_workflows: tuple[BaseWorkflow, ...],
) -> list[tuple[BaseWorkflow, Workgroup]]:
    root_wf = team_workflows[0]
    pairs: list[tuple[BaseWorkflow, Workgroup]] = []
    for owner_wf in team_workflows:
        seen_wgs: set[str] = set()
        for candidate_group in tuple(owner_wf.workgroups.values()):
            wg_name = candidate_group.workgroup_name
            seen_wgs.add(wg_name)
            if owner_wf is not root_wf and wg_name == owner_wf.config.GLOBAL_WORKGROUP_NAME:
                continue
            pairs.append((owner_wf, candidate_group))
        for cand_wg in owner_wf.logical_workgroup_names():
            if (
                not cand_wg
                or cand_wg in seen_wgs
                or cand_wg == "checkers"
                or (owner_wf is not root_wf and cand_wg == owner_wf.config.GLOBAL_WORKGROUP_NAME)
            ):
                continue
            if owner_wf.saved_workgroup_member_names(cand_wg):
                seen_wgs.add(cand_wg)
                pairs.append((owner_wf, owner_wf.workgroups.ensure(cand_wg)))
    return pairs


def _resolve_workgroup_target(
    workflow: BaseWorkflow,
    searchable_groups: list[tuple[BaseWorkflow, Workgroup]],
    raw_workgroup: str,
) -> tuple[BaseWorkflow, Workgroup]:
    matched_pair: tuple[BaseWorkflow, Workgroup] | None = next(
        (
            (owner_wf, candidate_group)
            for owner_wf, candidate_group in searchable_groups
            if candidate_group.workgroup_name == raw_workgroup
        ),
        None,
    )
    if matched_pair is None:
        lowered = raw_workgroup.lower()
        lowered_stem = lowered.rstrip("s")
        matched_workgroups = [
            (owner_wf, candidate_group)
            for owner_wf, candidate_group in searchable_groups
            if candidate_group.workgroup_name.lower() == lowered
            or (
                bool(lowered_stem)
                and candidate_group.workgroup_name.lower().rstrip("s") == lowered_stem
            )
            or any(a.role_name.lower() == lowered for a in tuple(candidate_group.agents.values()))
        ]
        if len(matched_workgroups) == 1:
            matched_pair = matched_workgroups[0]
    if matched_pair is None:
        known = sorted(
            {
                candidate_group.workgroup_name
                for owner_wf, candidate_group in searchable_groups
                if candidate_group.workgroup_name
                not in (owner_wf.config.GLOBAL_WORKGROUP_NAME, "checkers")
            }
        )
        raise ValueError(
            f"Unknown workgroup {raw_workgroup!r} (available workgroups: {known or list(workflow.workgroups)})."
        )
    return matched_pair


def _resolve_member_target(
    searchable_groups: list[tuple[BaseWorkflow, Workgroup]],
    raw_member: str,
) -> tuple[tuple[BaseWorkflow, BaseAgent] | None, tuple[BaseWorkflow, Workgroup, str] | None]:
    target_pair: tuple[BaseWorkflow, BaseAgent] | None = None
    saved_target: tuple[BaseWorkflow, Workgroup, str] | None = None
    if "/" in raw_member:
        workgroup_part, agent_part = raw_member.split("/", 1)
        wg_clean, ag_clean = workgroup_part.strip(), agent_part.strip()
        for owner_wf, matched_group in searchable_groups:
            if matched_group.workgroup_name != wg_clean:
                continue
            found_agent = matched_group.agents.get(ag_clean)
            if found_agent is not None:
                return (owner_wf, found_agent), None
            if ag_clean in owner_wf.saved_workgroup_member_names(matched_group.workgroup_name):
                return None, (owner_wf, matched_group, ag_clean)
    else:
        matches = [
            (owner_wf, member)
            for owner_wf, candidate_group in searchable_groups
            for member in tuple(candidate_group.agents.values())
            if member.agent_name == raw_member
        ]
        if len(matches) > 1:
            options = [m.get_full_name() for _, m in matches]
            raise ValueError(
                f"Ambiguous member name {raw_member!r}; qualify as `<workgroup>/<agent>` ({options})."
            )
        if len(matches) == 1:
            return matches[0], None
        saved_matches = [
            (owner_wf, candidate_group, raw_member)
            for owner_wf, candidate_group in searchable_groups
            if raw_member in owner_wf.saved_workgroup_member_names(candidate_group.workgroup_name)
        ]
        if len(saved_matches) == 1:
            return None, saved_matches[0]

    live_roster: dict[str, tuple[BaseWorkflow, BaseAgent]] = {}
    saved_roster: dict[str, tuple[BaseWorkflow, Workgroup, str]] = {}
    for owner_wf, candidate_group in searchable_groups:
        for member in tuple(candidate_group.agents.values()):
            live_roster[member.get_full_name()] = (owner_wf, member)
        for saved_name in owner_wf.saved_workgroup_member_names(candidate_group.workgroup_name):
            full_saved = f"{candidate_group.workgroup_name}/{saved_name}"
            if full_saved not in live_roster:
                saved_roster[full_saved] = (owner_wf, candidate_group, saved_name)
    resolved_seat = resolve_canonical_member_target(
        raw_member,
        (*live_roster, *saved_roster),
    )
    if resolved_seat is not None:
        if resolved_seat in live_roster:
            target_pair = live_roster[resolved_seat]
        elif resolved_seat in saved_roster:
            saved_target = saved_roster[resolved_seat]
    return target_pair, saved_target


async def _deliver_to_live_member(
    *,
    root_wf: BaseWorkflow,
    target_wf: BaseWorkflow,
    target_agent: BaseAgent,
    sender: BaseAgent,
    sender_id: str,
    clean_msg: str,
    urgent: bool,
) -> dict[str, object]:
    if target_agent is sender:
        raise ValueError("Cannot send a direct message to yourself.")
    if _is_entry_or_coordinator(target_agent):
        raise ValueError("The user-facing entry pane does not accept peer team messages.")
    if target_agent.role_name == "Checker":
        raise ValueError("Independent Checker agents do not accept team messages.")
    effective_urgent = bool(urgent) and _is_orchestration_or_oversight(sender)
    resolved_audience = target_agent.get_full_name()
    channel_path = root_wf.shared_docs.append_message(
        sender=sender_id,
        scope="member",
        audience=resolved_audience,
        message=clean_msg,
    )
    delivered_to: list[str] = []
    if await target_wf.deliver_agent_notice(
        target_agent,
        clean_msg,
        sender=sender,
        steer=effective_urgent,
        recipient=resolved_audience,
    ):
        delivered_to.append(resolved_audience)
        target_wf.notify_team_message_received(
            direct=True,
            urgent=effective_urgent,
            target=resolved_audience,
        )
    return {
        "scope": "member",
        "audience": resolved_audience,
        "delivered_to": delivered_to,
        "channel_path": str(channel_path),
    }


def _deliver_to_saved_member(
    *,
    root_wf: BaseWorkflow,
    saved_wf: BaseWorkflow,
    saved_workgroup: Workgroup,
    saved_name: str,
    sender: BaseAgent,
    sender_id: str,
    clean_msg: str,
    urgent: bool,
) -> dict[str, object]:
    if saved_workgroup.workgroup_name == "checkers":
        raise ValueError("Independent Checker agents do not accept team messages.")
    resolved_audience = f"{saved_workgroup.workgroup_name}/{saved_name}"
    if resolved_audience == sender_id:
        raise ValueError("Cannot send a direct message to yourself.")
    effective_urgent_saved = bool(urgent) and _is_orchestration_or_oversight(sender)
    channel_path = root_wf.shared_docs.append_message(
        sender=sender_id,
        scope="member",
        audience=resolved_audience,
        message=clean_msg,
    )
    saved_workgroup.stash_saved_inbox(
        saved_name,
        [{"sender": sender_id, "message": clean_msg, "recipient": resolved_audience}],
    )
    saved_wf.save_checkpoint()
    saved_wf.notify_team_message_received(
        direct=True,
        urgent=effective_urgent_saved,
        target=resolved_audience,
    )
    return {
        "scope": "member",
        "audience": resolved_audience,
        "delivered_to": [resolved_audience],
        "channel_path": str(channel_path),
    }
