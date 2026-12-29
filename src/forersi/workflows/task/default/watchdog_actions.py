# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Watchdog intervention execution, target resolution, and pool repair for `TaskDefaultWorkflow`.

Owns all Watchdog-initiated runtime mutations against `TaskDefaultWorkflow` pools:
  - Queued inbox guidance and `<1.5s` `preempt_and_steer` delivery across live & 0-token seats
  - `<1s` decentralized `kick_and_respawn` with clean parent patch archiving and lease teardown
  - Single-source kick-blocker checks protecting in-flight `BLIND_CHECK` and `#0 AWAIT_EXPERIMENT`
  - Measurement invalidation (with active lease teardown), `mature` demotion, and quota repairs
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from forersi.agent_runtimes.usage.store import (
    parse_member_seat_and_generation,
    resolve_canonical_member_target,
)
from forersi.reporting import BASELINE_ID
from forersi.sessions.location import read_session_workflow_record
from forersi.utils.paths import safe_expanduser
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.handoffs.briefing import (
    KickDirective,
    Turn1Briefing,
    VerifiedFact,
    retire_unspawned_member_onto_successor_seat,
)
from forersi.workflow_runtimes.handoffs.turn_errors import (
    archive_and_reset_git_workspace,
    snapshot_git_workspace_patch,
)
from forersi.workflow_runtimes.monitoring.sidebar_panes import sync_workflow_sidebar_panes
from forersi.workflow_runtimes.types import AgentState
from forersi.workflow_runtimes.workspaces.change_summary import (
    collect_workspace_numstat_lines,
    resolve_clean_parent_git_commit,
)
from forersi.workflow_runtimes.workspaces.provisioning import resolve_git_head

from .checkpoint import EXPERIMENTERS_WORKGROUP_NAME, EXPLORERS_WORKGROUP_NAME
from .lease_teardown import (
    teardown_invalidated_node_lease,
    teardown_kicked_explorer_slot_lease,
    teardown_owner_experiment_leases,
)
from .state_machine import ExplorerSlot, ExplorerStep

if TYPE_CHECKING:
    from .workflow import TaskDefaultWorkflow

__all__ = [
    "execute_watchdog_kick",
    "execute_watchdog_pool_repair",
    "execute_watchdog_steers",
    "watchdog_kick_block_reason",
]

_EXPLORER_ROLE_NAME = "Explorer"
_EXPERIMENTER_ROLE_NAME = "Experimenter"


def _slot_kick_block_reason(slot: ExplorerSlot, target_member: str) -> str | None:
    """Return a rejection reason when `slot` is in `BLIND_CHECK` or `#0 AWAIT_EXPERIMENT`."""
    if slot.state == ExplorerStep.BLIND_CHECK:
        return (
            f"`kick_target_member` `{target_member}` is currently awaiting `BLIND_CHECK` "
            "verification; use `action='queue_steer'` (or `action='repair_pool'` if settled "
            "measurements are invalid) instead of kicking mid-blind-check."
        )
    if slot.state == ExplorerStep.AWAIT_EXPERIMENT and slot.active_item_id == BASELINE_ID:
        return (
            f"`kick_target_member` `{target_member}` is waiting at 0 tokens on `#0` baseline "
            "measurement (`AWAIT_EXPERIMENT`); use `action='queue_steer'` to queue step-boundary "
            "guidance instead."
        )
    return None


def watchdog_kick_block_reason(
    workflow: TaskDefaultWorkflow,
    target_member: str,
) -> str | None:
    """Return a plain-English rejection reason when `target_member` cannot be kicked right now.

    Called by `sidecar-watchdog`'s `submit_watchdog_decision` tool before committing a
    `kick_respawn` decision so `BLIND_CHECK` and `#0` `AWAIT_EXPERIMENT` slots receive a same-turn
    `ToolError` instead of a no-op kick. Returns `None` when kicking is permitted.
    """
    slot = _match_watchdog_explorer_slot(workflow, target_member)
    if slot is None:
        return None
    return _slot_kick_block_reason(slot, target_member)


def _match_watchdog_explorer_slot(
    workflow: TaskDefaultWorkflow,
    target: str,
) -> ExplorerSlot | None:
    """Resolve an `ExplorerSlot` by live/saved seat, predecessor generation, slot alias, or `#<item_id>`."""
    if _EXPLORER_ROLE_NAME not in workflow.watchdog_preemptable_role_names:
        return None
    clean = target.strip().strip("\"'`").strip()
    if not clean:
        return None
    item_token = clean.lstrip("#") if clean.startswith("#") else ""
    slots = tuple(workflow.explorers.slots)
    slot_by_canonical: dict[str, ExplorerSlot] = {}
    for slot in slots:
        if slot.agent is not None and clean in (
            slot.agent.get_full_name(),
            slot.agent.agent_name,
        ):
            return slot
        default_short = (
            slot.agent.agent_name
            if slot.agent is not None
            and slot.agent.state not in (AgentState.RETIRED, AgentState.FAILED)
            else workflow.explorers.resolve_slot_seat_name(slot.slot_index, slot.saved_agent_name)
        )
        full_key = f"{EXPLORERS_WORKGROUP_NAME}/{default_short}"
        slot_by_canonical[full_key] = slot
        aliases = {
            default_short,
            full_key,
            f"slot-{slot.slot_index}",
            f"{EXPLORERS_WORKGROUP_NAME}/slot-{slot.slot_index}",
            f"explorer-{slot.slot_index + 1}",
            f"{EXPLORERS_WORKGROUP_NAME}/explorer-{slot.slot_index + 1}",
        }
        if clean in aliases:
            return slot
        if item_token and slot.active_item_id == item_token:
            return slot
    resolved_full = resolve_canonical_member_target(clean, tuple(slot_by_canonical))
    return slot_by_canonical.get(resolved_full) if resolved_full is not None else None


def _match_watchdog_experimenter_seat(
    workflow: TaskDefaultWorkflow,
    target: str,
) -> str | None:
    """Resolve a 0-token waiting `Experimenter` seat name across predecessor generations and `_`/`-`."""
    if _EXPERIMENTER_ROLE_NAME not in workflow.watchdog_preemptable_role_names:
        return None
    clean = target.strip().strip("\"'`").strip()
    if not clean:
        return None
    slot_names = workflow.experiments.seats.active_slot_agent_names()
    if not slot_names:
        return None
    canonical_by_full = {
        f"{EXPERIMENTERS_WORKGROUP_NAME}/{short_name}": short_name for short_name in slot_names
    }
    resolved_full = resolve_canonical_member_target(clean, tuple(canonical_by_full))
    return canonical_by_full.get(resolved_full) if resolved_full is not None else None


async def execute_watchdog_steers(
    workflow: TaskDefaultWorkflow,
    steers: Mapping[str, str],
    *,
    sender: str,
    preempt: bool = True,
) -> list[str]:
    """Deliver `Watchdog` guidance via queued `inbox` or urgent `preempt_and_steer`.

    Called by `TaskDefaultWorkflow.execute_watchdog_steers` from `sidecar-watchdog`. Delivers to
    live agents immediately or stashes queued notes onto unspawned 0-token `Explorer`/`Experimenter`
    seats, persists `checkpoint.json` when stashed, and wakes idle pools.
    """
    delivered: list[str] = []
    woke_explorer = False
    woke_experimenter = False
    eligible_members = _eligible_live_members(workflow)
    members_by_full = {m.get_full_name(): m for m in eligible_members}
    live_canonical = tuple(members_by_full)
    root_wf = workflow.team_root_workflow()

    for raw_target, text in steers.items():
        target = raw_target.strip().strip("\"'`").strip()
        matched_full = resolve_canonical_member_target(target, live_canonical)
        member = members_by_full.get(matched_full) if matched_full is not None else None
        if member is not None:
            full_name = member.get_full_name()
            if preempt:
                steered = await member.preempt_and_steer(text, sender=sender)
                if steered:
                    root_wf.shared_docs.append_message(
                        sender=sender,
                        scope="member",
                        audience=full_name,
                        message=text,
                    )
                    delivered.append(full_name)
                elif workflow.shutting_down:
                    continue
                elif not member.agent_runtime.closed and member.state not in (
                    AgentState.RETIRED,
                    AgentState.FAILED,
                ):
                    # `preempt_and_steer` degraded to `member.add_to_inbox(...)`; persist the
                    # queued notice in `checkpoint.json` and `shared/messages/` immediately.
                    root_wf.shared_docs.append_message(
                        sender=sender,
                        scope="member",
                        audience=full_name,
                        message=text,
                    )
                    workflow.save_checkpoint()
                    delivered.append(full_name)
                else:
                    # Member closed or retired mid-call without queuing; fall through to seat stash.
                    member = None
            else:
                root_wf.shared_docs.append_message(
                    sender=sender,
                    scope="member",
                    audience=full_name,
                    message=text,
                )
                if await workflow.deliver_agent_notice(
                    member,
                    text,
                    sender=sender,
                    steer=False,
                    recipient=full_name,
                ):
                    delivered.append(full_name)
            if member is not None:
                if member.role_name == _EXPLORER_ROLE_NAME:
                    woke_explorer = True
                elif member.role_name == _EXPERIMENTER_ROLE_NAME:
                    woke_experimenter = True
                continue

        slot = _match_watchdog_explorer_slot(workflow, target)
        if slot is not None:
            saved_short = workflow.explorers.resolve_slot_seat_name(
                slot.slot_index,
                slot.saved_agent_name,
            )
            slot.saved_agent_name = saved_short
            full_name = f"{EXPLORERS_WORKGROUP_NAME}/{saved_short}"
            root_wf.shared_docs.append_message(
                sender=sender,
                scope="member",
                audience=full_name,
                message=text,
            )
            exp_group = workflow.workgroups.ensure(EXPLORERS_WORKGROUP_NAME)
            exp_group.stash_saved_inbox(
                saved_short,
                [{"sender": sender, "message": text, "recipient": full_name}],
            )
            workflow.save_checkpoint()
            delivered.append(full_name)
            woke_explorer = True
            continue

        experimenter_short = _match_watchdog_experimenter_seat(workflow, target)
        if experimenter_short is not None:
            slot_names_now = workflow.experiments.seats.active_slot_agent_names()
            if experimenter_short in slot_names_now:
                workflow.experiments.seats.set_worker_saved_agent_name(
                    slot_names_now.index(experimenter_short),
                    experimenter_short,
                )
            full_name = f"{EXPERIMENTERS_WORKGROUP_NAME}/{experimenter_short}"
            root_wf.shared_docs.append_message(
                sender=sender,
                scope="member",
                audience=full_name,
                message=text,
            )
            exp_group = workflow.workgroups.ensure(EXPERIMENTERS_WORKGROUP_NAME)
            exp_group.stash_saved_inbox(
                experimenter_short,
                [{"sender": sender, "message": text, "recipient": full_name}],
            )
            workflow.save_checkpoint()
            delivered.append(full_name)
            woke_experimenter = True

    if woke_explorer:
        workflow.explorers.wake_all(reconsider_parked=False)
    if woke_experimenter:
        workflow.experiments.notify_queue()
    return delivered


async def execute_watchdog_kick(
    workflow: TaskDefaultWorkflow,
    target_member: str,
    *,
    briefing: Turn1Briefing,
    reason: str,
    requires_restudy: bool,
    preserve_node: bool = False,
    sender: str,
) -> bool:
    """Execute `<1s` decentralized `kick_and_respawn` on `target_member` and tear down held leases.

    Called by `TaskDefaultWorkflow.execute_watchdog_kick` from `sidecar-watchdog`.

    Kick flow:
        match ExplorerSlot (or live/0-token Experimenter)
            --> guard against BLIND_CHECK and #0 AWAIT_EXPERIMENT (re-checked after async patch lookup)
            --> resolve clean parent checkout/commit & archive attempt-<k>.patch
            --> tear down held experiment leases cleanly (requeueing Experimenter runs)
            --> live agent: kick_and_respawn(KickDirective) + resting transition if idle
            +-> 0-token seat: archive/reset workspace + retire onto successor seat + wake pool
    """
    target = target_member.strip().strip("\"'`").strip()
    slot = _match_watchdog_explorer_slot(workflow, target)
    if slot is not None:
        if _slot_kick_block_reason(slot, target) is not None:
            return False

        slot_short_name = (
            slot.agent.agent_name
            if slot.agent is not None
            else workflow.explorers.resolve_slot_seat_name(slot.slot_index, slot.saved_agent_name)
        )
        slot_member_name = (
            slot.agent.get_full_name()
            if slot.agent is not None
            else f"{EXPLORERS_WORKGROUP_NAME}/{slot_short_name}"
        )
        effective_preserve = (
            True
            if slot.active_item_id == BASELINE_ID
            else (preserve_node and slot.active_item_id is not None)
        )
        active_eid = slot.active_item_id
        reset_ws: str | None = None
        snapshot_ws: str | None = None
        archive_patch: str | None = None
        base_ws: str | None = None
        base_commit: str | None = None

        if active_eid:
            with suppress(FileNotFoundError):
                item = workflow.exploration_pool.get(active_eid)
                base_ws, base_commit = await asyncio.to_thread(
                    _resolve_item_patch_base,
                    workflow,
                    item,
                )
                if item.code_workspace_path and Path(item.code_workspace_path).is_dir():
                    attempts_dir = (
                        workflow.exploration_pool.item_directory(active_eid, item.name) / "attempts"
                    )
                    seq = (
                        len(list(attempts_dir.glob("attempt-*.patch"))) + 1
                        if attempts_dir.is_dir()
                        else 1
                    )
                    archive_patch = str(attempts_dir / f"attempt-{seq}.patch")
                    if effective_preserve:
                        snapshot_ws = item.code_workspace_path
                    else:
                        reset_ws = item.code_workspace_path

        if effective_preserve:
            briefing = await asyncio.to_thread(
                _enrich_preserved_node_briefing,
                workflow,
                slot,
                briefing,
                archive_patch=archive_patch,
            )

        # Re-check after all off-thread prep awaits and before any slot mutation, lease teardown,
        # or kick so a slot that entered `BLIND_CHECK` or `#0 AWAIT_EXPERIMENT` is never disturbed.
        if _slot_kick_block_reason(slot, target) is not None:
            return False

        if effective_preserve:
            slot.kick_preserve_node = True
            slot.kick_reset_target = (
                slot.state
                if active_eid == BASELINE_ID
                else (
                    ExplorerStep.CONCLUDE_EXPLORATION
                    if slot.state == ExplorerStep.CONCLUDE_EXPLORATION
                    else ExplorerStep.IMPLEMENT_AND_PROBE
                )
            )
        else:
            slot.kick_preserve_node = False
            if requires_restudy or (preserve_node and slot.state == ExplorerStep.STUDY_PRIMARY):
                reset_target = (
                    ExplorerStep.STUDY_PRIMARY
                    if workflow.explorers.primary_study_owner_slot in (None, slot.slot_index)
                    else workflow.explorers.default_reset_origin()
                )
            elif not workflow.has_baseline_item():
                if preserve_node and slot.state in (
                    ExplorerStep.ADOPT_REFERENCE,
                    ExplorerStep.PREPARE_BASELINE,
                ):
                    reset_target = slot.state
                else:
                    reset_target = workflow.explorers.default_reset_origin()
            else:
                reset_target = ExplorerStep.SELECT_DIRECTION
            slot.kick_reset_target = reset_target

        if active_eid and active_eid != BASELINE_ID:
            await teardown_kicked_explorer_slot_lease(
                workflow.experiments,
                active_item_id=active_eid,
                explorer_member_name=slot_member_name,
                kick_reason=reason,
                preserve_node=effective_preserve,
                notify_waiters=False,
            )

        live_agent = slot.agent
        if live_agent is not None:
            directive = KickDirective(
                reason=reason,
                sender=sender,
                briefing=briefing,
                reset_workspace_path=reset_ws,
                snapshot_workspace_path=snapshot_ws,
                archive_patch_path=archive_patch,
                base_workspace_path=base_ws,
                base_git_commit=base_commit,
            )
            was_mid_turn = (
                live_agent.foreground_turn_lock.locked() or live_agent.agent_runtime.turn_active
            )
            kicked = await live_agent.kick_and_respawn(directive)
            if kicked or slot.agent is not None:
                if kicked and not was_mid_turn:
                    workflow.explorers.apply_resting_kick_transition(
                        slot,
                        effective_preserve=effective_preserve,
                        kick_reason=reason,
                    )
                    workflow.save_checkpoint()
                if active_eid and (ev := workflow.experiments.item_events.get(active_eid)):
                    ev.set()
                workflow.explorers.wake_all(reconsider_parked=False)
                return kicked
            slot_short_name = slot.saved_agent_name or live_agent.agent_name
            slot_member_name = f"{EXPLORERS_WORKGROUP_NAME}/{slot_short_name}"

        base_checkout = Path(base_ws) if base_ws else None
        if reset_ws:
            await asyncio.to_thread(
                archive_and_reset_git_workspace,
                Path(reset_ws),
                Path(archive_patch) if archive_patch else None,
                base_checkout=base_checkout,
                base_git_commit=base_commit,
            )
        elif snapshot_ws and archive_patch:
            await asyncio.to_thread(
                snapshot_git_workspace_patch,
                Path(snapshot_ws),
                Path(archive_patch),
                base_checkout=base_checkout,
                base_git_commit=base_commit,
            )

        exp_group = workflow.workgroups.ensure(EXPLORERS_WORKGROUP_NAME)
        next_short = await asyncio.to_thread(
            retire_unspawned_member_onto_successor_seat,
            workflow,
            exp_group,
            slot_short_name,
            role_name=_EXPLORER_ROLE_NAME,
            reason=reason,
            briefing=briefing,
            kind=briefing.kind,
            force_advance=(active_eid is not None),
        )
        slot.saved_agent_name = next_short
        workflow.explorers.apply_resting_kick_transition(
            slot,
            effective_preserve=effective_preserve,
            kick_reason=reason,
        )
        workflow.save_checkpoint()
        workflow.publish_agent_states()
        await sync_workflow_sidebar_panes(workflow)
        if active_eid and (ev := workflow.experiments.item_events.get(active_eid)):
            ev.set()
        workflow.explorers.wake_all(reconsider_parked=False)
        return True

    live_exp_members = _eligible_live_members(workflow, role_name=_EXPERIMENTER_ROLE_NAME)
    exp_by_full = {m.get_full_name(): m for m in live_exp_members}
    matched_exp_full = resolve_canonical_member_target(target, tuple(exp_by_full))
    exp_member = exp_by_full.get(matched_exp_full) if matched_exp_full is not None else None
    if exp_member is not None:
        await teardown_owner_experiment_leases(
            workflow.experiments,
            exp_member.agent_name,
            reason=f"Watchdog kick on {exp_member.get_full_name()}: {reason}",
            requeue=True,
        )
        kicked = await exp_member.kick_and_respawn(
            KickDirective(
                reason=reason,
                sender=sender,
                briefing=briefing,
            )
        )
        workflow.experiments.notify_queue()
        return kicked

    experimenter_short = _match_watchdog_experimenter_seat(workflow, target)
    if experimenter_short is None:
        return False

    prior_exp_full = f"{EXPERIMENTERS_WORKGROUP_NAME}/{experimenter_short}"
    await teardown_owner_experiment_leases(
        workflow.experiments,
        experimenter_short,
        reason=f"Watchdog kick on {prior_exp_full}: {reason}",
        requeue=True,
    )
    exp_group = workflow.workgroups.ensure(EXPERIMENTERS_WORKGROUP_NAME)
    slot_names_now = workflow.experiments.seats.active_slot_agent_names()
    if experimenter_short in workflow.experiments.seats.saved_agent_names:
        worker_idx = workflow.experiments.seats.saved_agent_names.index(experimenter_short)
    elif experimenter_short in slot_names_now:
        worker_idx = slot_names_now.index(experimenter_short)
    else:
        worker_idx = max(0, parse_member_seat_and_generation(experimenter_short)[1] - 1)
    next_exp_short = await asyncio.to_thread(
        retire_unspawned_member_onto_successor_seat,
        workflow,
        exp_group,
        experimenter_short,
        role_name=_EXPERIMENTER_ROLE_NAME,
        reason=reason,
        briefing=briefing,
        kind=briefing.kind,
    )
    workflow.experiments.seats.set_worker_saved_agent_name(worker_idx, next_exp_short)
    workflow.save_checkpoint()
    workflow.publish_agent_states()
    await sync_workflow_sidebar_panes(workflow)
    workflow.experiments.maintenance.mark_proactive_infra_dirty()
    workflow.experiments.notify_queue()
    return True


async def execute_watchdog_pool_repair(
    workflow: TaskDefaultWorkflow,
    *,
    invalidate_node_ids: Sequence[str],
    demote_mature_node_ids: Sequence[str],
    role_quotas: Mapping[str, int | Literal["unlimited"]],
    reason: str,
) -> dict[str, object]:
    """Apply verified measurement invalidation (with lease teardown), `mature` demotion, or quota repair.

    Called by `TaskDefaultWorkflow.execute_watchdog_pool_repair` from `sidecar-watchdog`. Returns
    a summary dict listing invalidated IDs, demoted IDs, and updated role quotas; refreshes
    `shared/codebase_hotspots.md` and wakes `sidecar-knowledge-live` whenever a `mature` node is
    demoted.
    """
    for raw_id in invalidate_node_ids:
        eid = raw_id.strip().lstrip("#")
        if eid and eid != BASELINE_ID:
            with suppress(FileNotFoundError):
                workflow.exploration_pool.get(eid)
                await teardown_invalidated_node_lease(
                    workflow.experiments,
                    eid,
                    invalidation_reason=reason,
                )
    invalidated, demoted = workflow.apply_watchdog_pool_mutations(
        invalidate_node_ids=invalidate_node_ids,
        demote_mature_node_ids=demote_mature_node_ids,
        reason=reason,
    )
    updated_quotas = await workflow.team_quotas.rebalance(
        role_quotas,
        required_role_names=workflow.required_team_role_names,
        persist_revision=False,
    )
    if updated_quotas:
        workflow.ensure_worker_pool_capacity()
        if rev := workflow.task.current_task:
            await workflow.checker_sidecar.ensure_ready_if_enabled(rev)
        workflow.notify_knowledge_curation_progress()
        workflow.watchdog_wake.set()
        await workflow.explorers.rotate_over_quota_idle_agents()
        await workflow.experiments.seats.rotate_over_quota_idle_agents()
        workflow.experiments.notify_queue()
    workflow.explorers.wake_all()
    if invalidated or demoted or updated_quotas:
        workflow.save_checkpoint()
    if demoted:
        await asyncio.to_thread(workflow.refresh_codebase_hotspots)
        workflow.notify_knowledge_curation_progress()
    return {
        "invalidated": invalidated,
        "demoted": demoted,
        "updated_role_quotas": updated_quotas,
    }


def _eligible_live_members(
    workflow: TaskDefaultWorkflow,
    *,
    role_name: str | None = None,
) -> tuple[BaseAgent, ...]:
    """Collect deduplicated live members eligible for Watchdog steer or kick."""
    workgroup_members = tuple(
        member for wg in tuple(workflow.workgroups.values()) for member in wg.agents.values()
    )
    return tuple(
        member
        for member in dict.fromkeys(
            (
                *tuple(workflow.agent_scheduler.active_agents),
                *workgroup_members,
            )
        )
        if not member.agent_runtime.closed
        and member.state not in (AgentState.RETIRED, AgentState.FAILED)
        and member.role_name in workflow.watchdog_preemptable_role_names
        and (role_name is None or member.role_name == role_name)
    )


def _resolve_item_patch_base(
    workflow: TaskDefaultWorkflow,
    item: ExplorationItem,
) -> tuple[str | None, str | None]:
    """Resolve `(base_workspace_path, base_git_commit)` from `item`'s clean parent node or root checkout."""
    item_ws = (
        Path(item.code_workspace_path).resolve()
        if item.code_workspace_path and Path(item.code_workspace_path).is_dir()
        else None
    )
    parent_ids: list[str] = []
    if item.provisioned_from_parent_id:
        parent_ids.append(item.provisioned_from_parent_id)
    for pid in item.parent_exploration_ids:
        if pid and pid not in parent_ids:
            parent_ids.append(pid)
    if item.exploration_id != BASELINE_ID and BASELINE_ID not in parent_ids:
        parent_ids.append(BASELINE_ID)
    for pid in parent_ids:
        with suppress(FileNotFoundError):
            parent_item = workflow.exploration_pool.get(pid)
            parent_ws_path = (
                Path(parent_item.code_workspace_path).resolve()
                if parent_item.code_workspace_path
                and Path(parent_item.code_workspace_path).is_dir()
                else None
            )
            parent_fp = (
                parent_item.verified_workspace_fingerprint
                or parent_item.submitted_workspace_fingerprint
            )
            parent_commit = (
                resolve_clean_parent_git_commit(
                    item_ws,
                    baseline_workspace_path=parent_ws_path,
                    baseline_fingerprint=parent_fp,
                )
                if item_ws is not None
                else (resolve_git_head(parent_ws_path) if parent_ws_path is not None else None)
            )
            if parent_ws_path is not None or parent_commit is not None:
                return (
                    str(parent_ws_path) if parent_ws_path is not None else None,
                    parent_commit,
                )
    record = read_session_workflow_record(workflow.session_directory) or {}
    raw_wd = record.get("working_directory")
    if isinstance(raw_wd, str) and raw_wd.strip():
        root_path = safe_expanduser(raw_wd.strip())
        if root_path is not None and root_path.is_dir():
            resolved_root = root_path.resolve()
            return str(resolved_root), resolve_git_head(resolved_root)
    return None, None


def _enrich_preserved_node_briefing(
    workflow: TaskDefaultWorkflow,
    slot: ExplorerSlot,
    briefing: Turn1Briefing,
    *,
    archive_patch: str | None,
) -> Turn1Briefing:
    """Append live workspace diff summary, safety patch path, and preserved slot drafts to `briefing`."""
    facts = list(briefing.verified_code_and_env_facts)
    if slot.active_item_id:
        with suppress(FileNotFoundError):
            item = workflow.exploration_pool.get(slot.active_item_id)
            item_dir = workflow.exploration_pool.item_directory(slot.active_item_id, item.name)
            ws_block = ""
            if item.code_workspace_path and Path(item.code_workspace_path).is_dir():
                ws_lines = collect_workspace_numstat_lines(Path(item.code_workspace_path))
                if ws_lines:
                    ws_block = "\n" + "\n".join(ws_lines)
            patch_note = f" | safety_patch=`{archive_patch}`" if archive_patch else ""
            facts.append(
                VerifiedFact(
                    source=str((item_dir / item.exploration_record_path).resolve()),
                    fact=(
                        f"Preserved candidate `#{slot.active_item_id}` (`{item.name}`) in step "
                        f"`{slot.state}` (workspace=`{item.code_workspace_path}`{patch_note}). "
                        f"Inspect existing edits before modifying or submitting.{ws_block}"
                    ),
                )
            )
    return briefing.model_copy(update={"verified_code_and_env_facts": tuple(facts)})
