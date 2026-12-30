# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Unified Turn-1 briefings, lossless raw-archive seat rotation, and compaction watermark tracking.

Replaces lossy predecessor handoff writers and repeated principle walls with direct raw-archive
pointers (latest 3 shifts' original files + `<= 8 KB` rolling directory index) while preserving
monotone generational naming and `predecessor_member` across account switches.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from forersi.utils.paths import read_json_object, replace_path, write_private_text

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_agent import BaseAgent
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow
    from forersi.workflow_runtimes.exploration_pool import ExplorationItem
    from forersi.workflow_runtimes.workgroup import Workgroup

BRIEFINGS_DIR_NAME = "briefings"
MAX_TURN1_BRIEFING_BYTES = 12_288
MAX_KICK_TURN1_BRIEFING_BYTES = 24_576
SAFE_BRIEFING_TOKEN_RE = re.compile(r"[^A-Za-z0-9._-]+")
FENCED_CODE_BLOCK_RE = re.compile(r"```")
TURN1_DISK_VERIFICATION_CONTRACT = (
    "Turn-1 disk reality check: read `operator_intent.md`, your seat working register, "
    "full target modules, and raw `artifacts/` directly on disk before editing."
)
CORE_HANDOFF_PRINCIPLES: tuple[str, ...] = (
    "Verify primary files, full modules, and raw `artifacts/` on disk beyond `git diff`.",
)

type HandoffSection = tuple[str, tuple[str, ...]]
type BriefingKind = Literal["boundary", "overflow", "kick"]
type AttributionCategory = Literal[
    "task_intent_ambiguity",
    "cross_role_handoff_gap",
    "workflow_contract_defect",
    "stochastic_worker_drift",
]

__all__ = [
    "BRIEFINGS_DIR_NAME",
    "CORE_HANDOFF_PRINCIPLES",
    "MAX_KICK_TURN1_BRIEFING_BYTES",
    "MAX_TURN1_BRIEFING_BYTES",
    "TURN1_DISK_VERIFICATION_CONTRACT",
    "AttributionCategory",
    "BriefingKind",
    "DeadEndAutopsy",
    "HandoffSection",
    "KickDirective",
    "Turn1Briefing",
    "VerifiedFact",
    "append_rotation_record",
    "archive_unspawned_member_retirement",
    "build_agent_compaction_note",
    "build_default_boundary_briefing",
    "check_boundary_rotation_due",
    "clear_pending_turn1_briefing",
    "collect_recent_dead_end_autopsies",
    "consume_pending_turn1_briefing",
    "finalize_quota_failover_handoff",
    "has_pending_turn1_briefing",
    "observe_agent_prompt_tokens",
    "prepare_quota_failover_successor",
    "read_kick_respawn_counts",
    "read_planned_rotation_counts",
    "render_turn1_briefing_markdown",
    "retire_agent_onto_successor_seat",
    "retire_unspawned_member_onto_successor_seat",
    "utf8_clip",
    "write_pending_turn1_briefing",
]


def _reject_code_fence(value: str, *, field_label: str) -> str:
    cleaned = value.strip()
    if FENCED_CODE_BLOCK_RE.search(cleaned):
        raise ValueError(
            f"`{field_label}` must state causal principles or objective facts without fenced code patches."
        )
    return cleaned


class VerifiedFact(BaseModel):
    """One verified primary code-map entry, interface signature, or environment fact."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: str
    fact: str

    @field_validator("source", "fact")
    @classmethod
    def validate_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("VerifiedFact `source` and `fact` must be non-empty.")
        return cleaned


class DeadEndAutopsy(BaseModel):
    """Objective physical autopsy of one falsified predecessor dead end."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    attempted_route: str
    physical_falsification: str
    archived_patch_path: str | None = None

    @field_validator("attempted_route")
    @classmethod
    def validate_route(cls, value: str) -> str:
        cleaned = _reject_code_fence(value, field_label="attempted_route")
        if not cleaned:
            raise ValueError("`attempted_route` must be non-empty.")
        return cleaned

    @field_validator("physical_falsification")
    @classmethod
    def validate_falsification(cls, value: str) -> str:
        cleaned = _reject_code_fence(value, field_label="physical_falsification")
        if not cleaned:
            raise ValueError("`physical_falsification` must be non-empty.")
        return cleaned


class Turn1Briefing(BaseModel):
    """Structured Turn-1 briefing for clean-boundary rotations and directional kick respawns."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: BriefingKind = "kick"
    attribution_categories: tuple[AttributionCategory, ...] = ()
    clarified_stage_goal: str = ""
    applicable_principles: tuple[str, ...] = ()
    observed_defect_phenomena: tuple[str, ...] = ()
    verified_code_and_env_facts: tuple[VerifiedFact, ...] = ()
    falsified_dead_ends: tuple[DeadEndAutopsy, ...] = ()
    invariants_and_acceptance: tuple[str, ...] = ()

    @field_validator("clarified_stage_goal")
    @classmethod
    def validate_goal(cls, value: str) -> str:
        return _reject_code_fence(value, field_label="clarified_stage_goal")

    @field_validator("applicable_principles")
    @classmethod
    def validate_principles(cls, items: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(
            cleaned
            for entry in items
            if (cleaned := _reject_code_fence(entry, field_label="applicable_principles"))
        )

    @field_validator("observed_defect_phenomena")
    @classmethod
    def validate_phenomena(cls, items: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(
            cleaned
            for entry in items
            if (cleaned := _reject_code_fence(entry, field_label="observed_defect_phenomena"))
        )

    @field_validator("invariants_and_acceptance")
    @classmethod
    def validate_invariants(cls, items: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(cleaned for entry in items if (cleaned := entry.strip()))

    @model_validator(mode="after")
    def validate_kick_requirements(self) -> Turn1Briefing:
        if self.kind == "kick":
            if not self.attribution_categories:
                raise ValueError(
                    "Directional `kick` Turn1Briefing requires at least one `attribution_categories` entry."
                )
            if not self.clarified_stage_goal:
                raise ValueError(
                    "Directional `kick` Turn1Briefing requires a non-empty `clarified_stage_goal`."
                )
        return self


class KickDirective(BaseModel):
    """Out-of-band mid-turn preemption and de-poisoned respawn specification for `BaseAgent`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    reason: str
    sender: str = "workflow"
    briefing: Turn1Briefing = Field(default_factory=Turn1Briefing)
    reset_workspace_path: str | None = None
    snapshot_workspace_path: str | None = None
    archive_patch_path: str | None = None
    base_workspace_path: str | None = None
    base_git_commit: str | None = None

    @field_validator("reason")
    @classmethod
    def validate_reason(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("KickDirective `reason` must be non-empty.")
        return cleaned


def utf8_clip(text: str, budget: int) -> str:
    """Clamp `text` to `budget` UTF-8 bytes at a clean line or whitespace boundary."""
    raw = text.encode("utf-8")
    if len(raw) <= budget:
        return text
    if budget < 4:
        return raw[: max(0, budget)].decode("utf-8", "ignore")
    prefix = raw[: budget - 3].decode("utf-8", "ignore")
    nl_pos = prefix.rfind("\n")
    if nl_pos >= max(16, int(len(prefix) * 0.55)):
        return prefix[:nl_pos].rstrip() + "\n..."
    ws_pos = max(prefix.rfind(" "), prefix.rfind("\t"))
    if ws_pos >= max(8, int(len(prefix) * 0.5)):
        return prefix[:ws_pos].rstrip() + "..."
    return prefix.rstrip() + "..."


def render_turn1_briefing_markdown(
    headline: str,
    sections: Sequence[tuple[str, Sequence[str]]],
    refs: Sequence[Path],
    *,
    briefing: Turn1Briefing | None = None,
    include_core_principles: bool = False,
    max_bytes: int | None = None,
) -> str:
    """Render a compact Turn-1 handoff pointing directly to raw on-disk archives (zero principle walls)."""
    _ = include_core_principles
    blocks: list[str] = [headline.strip()]

    if briefing is not None:
        goal_rows: list[str] = []
        if briefing.attribution_categories:
            goal_rows.append("- Attribution: " + ", ".join(briefing.attribution_categories))
        if briefing.clarified_stage_goal:
            goal_rows.append(f"- Stage goal: {briefing.clarified_stage_goal}")
        goal_rows.extend(f"- Principle: {p}" for p in briefing.applicable_principles)
        goal_rows.extend(f"- Observed defect: {d}" for d in briefing.observed_defect_phenomena)
        if goal_rows:
            blocks.append("### Stage Goal & Principles\n" + "\n".join(goal_rows))
        if briefing.verified_code_and_env_facts:
            blocks.append(
                "### Verified Code & Environment Facts\n"
                + "\n".join(
                    f"- `{e.source}`: {e.fact}" for e in briefing.verified_code_and_env_facts
                )
            )
        if briefing.falsified_dead_ends:
            dead_rows = [
                f"- {d.attempted_route}"
                + (f" (`{d.archived_patch_path}`)" if d.archived_patch_path else "")
                + f": {d.physical_falsification}"
                for d in briefing.falsified_dead_ends
            ]
            blocks.append("### Falsified Predecessor Dead-End Autopsy\n" + "\n".join(dead_rows))
        if briefing.invariants_and_acceptance:
            blocks.append(
                "### Invariants & Acceptance\n"
                + "\n".join(f"- {item}" for item in briefing.invariants_and_acceptance)
            )

    for raw_title, raw_lines in sections:
        title = raw_title.strip()
        rows = [row.rstrip() for row in raw_lines if row and row.strip()]
        if title and rows:
            blocks.append(f"### {title}\n" + "\n".join(rows))

    if refs:
        blocks.append("Reference files on disk: " + ", ".join(f"`{p}`" for p in refs))

    combined = "\n\n".join(b for b in blocks if b).strip()
    if max_bytes is not None and max_bytes > 0 and len(combined.encode("utf-8")) > max_bytes:
        return utf8_clip(combined, max_bytes)
    return combined


def build_agent_compaction_note(agent: BaseAgent, *, max_bytes: int | None = None) -> str:
    """Build a natural-language tail reminder to selectively re-ground via filtered text + raw transcript."""
    if agent.role_name == "Checker":
        return ""
    from forersi.workflow_runtimes.handoffs.history import build_compaction_heritage_lines

    msg = (
        "Your conversation just compacted at the 512K limit, so earlier messages were condensed "
        "into a lossy summary. Anchor first on the live on-disk files below, then use `read_file` "
        "selectively across the full arc of the filtered text transcript in as many passes as "
        "needed (never read only the tail), and open specific `[Lstart-Lend]` ranges in the "
        "complete raw transcript only for tool calls, outputs, or state you care about:"
    )
    rows = build_compaction_heritage_lines(agent)
    blocks = [_format_focus_headline(agent, msg)]
    if rows:
        blocks.append("\n".join(rows))
    combined = "\n\n".join(blocks)
    return utf8_clip(combined, max_bytes) if (max_bytes and max_bytes > 0) else combined


def observe_agent_prompt_tokens(
    agent: BaseAgent,
    current_prompt_tokens: int,
    *,
    compaction_events: int | None = None,
    call_count: int | None = None,
    conversation_key: str | None = None,
) -> bool:
    """Update prompt-token watermarks strictly from real native compaction events (zero 0.65 heuristics)."""
    if (
        current_prompt_tokens <= 0
        and not (compaction_events and compaction_events > 0)
        and not (call_count and call_count > 0)
    ):
        return False
    clamped_tokens = max(0, current_prompt_tokens)
    name = agent.get_full_name()
    if conversation_key and conversation_key != agent.observed_conversation_key:
        agent.observed_conversation_key = conversation_key
        if clamped_tokens > 0:
            agent.last_observed_prompt_tokens = agent.peak_prompt_tokens = clamped_tokens
        else:
            agent.last_observed_prompt_tokens = agent.peak_prompt_tokens = 0
        agent.observed_compaction_events = new_events = max(0, compaction_events or 0)
        agent.last_reanchored_compaction_events = 0
        agent.observed_call_count = max(0, call_count or 0)
        if new_events > 0:
            agent.compaction_detected_since_last_step = True
            logger.info("Detected compaction on {} (events={}).", name, new_events)
            return True
        return False

    if call_count is not None:
        agent.observed_call_count = max(agent.observed_call_count, max(0, call_count))
    prior = max(agent.peak_prompt_tokens, agent.last_observed_prompt_tokens)
    by_event = (
        compaction_events is not None and compaction_events > agent.observed_compaction_events
    )
    if compaction_events is not None:
        agent.observed_compaction_events = max(agent.observed_compaction_events, compaction_events)
    if by_event:
        agent.compaction_detected_since_last_step = True
        if clamped_tokens > 0:
            agent.last_observed_prompt_tokens = clamped_tokens
            agent.peak_prompt_tokens = clamped_tokens
            logger.info(
                "Detected compaction on {} (events={}, {} -> {} tokens).",
                name,
                agent.observed_compaction_events,
                prior,
                clamped_tokens,
            )
        else:
            # Transition state right after explicit compaction marker before next LLM call:
            # never overwrite watermarks with 0 or log a misleading `-> 0 tokens` drop.
            logger.info(
                "Detected compaction on {} (events={}, awaiting post-compaction prompt size).",
                name,
                agent.observed_compaction_events,
            )
        return True
    if clamped_tokens > 0:
        agent.last_observed_prompt_tokens = clamped_tokens
        agent.peak_prompt_tokens = max(prior, clamped_tokens)
    return False


def check_boundary_rotation_due(agent: BaseAgent) -> str | None:
    """Return the trigger reason when `agent` reaches the 2-compaction 55% watermark."""
    rt = agent.agent_runtime
    if (
        agent.role_name == "Checker"
        or rt.operator_chat_owned
        or rt.is_entry_pane
        or rt.closed
        or agent.base_workflow.shutting_down
        or agent.state.value in ("retired", "failed")
    ):
        return None
    decision = agent.evaluate_window_lifecycle_decision()
    return decision.reason if decision.should_recycle else None


async def retire_agent_onto_successor_seat(
    agent: BaseAgent,
    *,
    reason: str,
    briefing: Turn1Briefing | None = None,
    planned: bool = True,
) -> str:
    """Archive `agent` as `RETIRED` and arm a lossless raw-archive handoff onto its monotone successor seat.

    Logical-seat ownership invariant: retiring a generation (`explorer-1 -> explorer-1-2`,
    `experimenter-1 -> experimenter-1-2`) archives only the predecessor's conversation process.
    Active nodes, uncommitted Git worktrees, logical-seat worker directories
    (`runtime/eval/workers/<logical_seat>/`), and in-flight background experiments stay bound to
    the logical seat and are never reset, killed, or orphaned during shift rotation.
    """
    from forersi.agent_runtimes.account_profiles import release_member_session_oauth_lease
    from forersi.agent_runtimes.usage.saved_transcript import discover_saved_members
    from forersi.workflow_runtimes.handoffs.history import (
        _collect_agent_active_workspace_paths,
        persist_rotation_seat_heritage,
    )

    wg = agent.workgroup
    workflow = agent.base_workflow
    prior_short = agent.agent_name
    prior_full = agent.get_full_name()
    logical_seat_full = agent.logical_seat_full_name
    active_node_ids = tuple(nid for nid in agent.resolved_active_work_node_ids() if nid)
    active_workspaces = tuple(str(p) for p in _collect_agent_active_workspace_paths(agent))
    worker_dir = (
        str(agent.seat_eval_worker_directory()) if agent.role_name == "Experimenter" else None
    )
    role_name = agent.role_name
    is_non_blind = role_name != "Checker"
    runtime_dir = workflow.workflow_runtime_directory

    discovered = await asyncio.to_thread(discover_saved_members, workflow.session_directory)
    historical_wg_names = tuple(
        ag_name for wg_name, ag_name in discovered if wg_name == wg.workgroup_name
    )
    successor_name = wg.allocate_successor_member_name(
        prior_short,
        historical_names=historical_wg_names,
    )
    successor_full = f"{wg.workgroup_name}/{successor_name}"
    await wg.discard_member(agent, forget_saved_name=True)
    await asyncio.to_thread(
        release_member_session_oauth_lease,
        agent.agent_runtime.harness_name,
        workflow.session_directory,
        wg.workgroup_name,
        prior_short,
    )
    if (
        not workflow.owns_workgroup_member_names_externally(wg.workgroup_name)
        and successor_name not in wg.saved_member_names
    ):
        wg.saved_member_names.append(successor_name)

    if is_non_blind:
        if moved_inbox := wg.saved_inboxes.pop(prior_short, None):
            wg.stash_saved_inbox(successor_name, moved_inbox, prepend=True)
        await asyncio.to_thread(
            persist_rotation_seat_heritage,
            agent,
            predecessor_member=prior_full,
            target_agent_name=successor_name,
        )
        write_pending_turn1_briefing(
            runtime_dir,
            successor_full,
            kind="boundary",
            reason=reason,
            role=role_name,
            planned=planned,
            slot_reserved=True,
            briefing=briefing,
            predecessor_member=prior_full,
            ledger_member=prior_full,
            logical_seat=logical_seat_full,
            active_node_ids=active_node_ids,
            active_workspace_paths=active_workspaces,
            worker_directory=worker_dir,
        )
    else:
        append_rotation_record(
            runtime_dir,
            prior_full,
            kind="boundary",
            reason=reason,
            planned=planned,
            target_member=successor_full,
        )
    logger.info("Retired {} ({}) onto successor seat {}.", prior_full, reason, successor_full)
    return successor_name


def archive_unspawned_member_retirement(
    workflow: BaseWorkflow,
    workgroup_or_name: Workgroup | str,
    agent_name: str,
    *,
    explicit_files: Sequence[Path] | None = None,
) -> bool:
    """Move an unspawned member's saved transcript files into `retired_records`."""
    from forersi.agent_runtimes import find_saved_member_harnesses
    from forersi.agent_runtimes.usage.saved_transcript import list_saved_member_transcript_files

    wg_name = (
        workgroup_or_name.workgroup_name
        if not isinstance(workgroup_or_name, str)
        else workgroup_or_name.strip()
    )
    clean_agent = agent_name.strip()
    if not wg_name or not clean_agent:
        return False
    session_dir = workflow.session_directory
    files = (
        tuple(explicit_files)
        if explicit_files
        else tuple(list_saved_member_transcript_files(session_dir, wg_name, clean_agent))
    )
    has_history = bool(files) or bool(
        find_saved_member_harnesses(session_dir, wg_name, clean_agent)
    )
    group = (
        workgroup_or_name
        if not isinstance(workgroup_or_name, str)
        else workflow.workgroups.workgroups_by_name.get(wg_name)
    )
    if has_history:
        target_group = group or workflow.workgroups.ensure(wg_name)
        target_group.consume_saved_member_name(clean_agent)
        full_key = f"{wg_name}/{clean_agent}"
        merged_files = tuple(
            dict.fromkeys((*target_group.retired_records.get(full_key, ()), *files))
        )
        target_group.retired_records[full_key] = merged_files
        retired_map = getattr(getattr(workflow, "checkpoint", None), "retired_records", None)
        if isinstance(retired_map, dict):
            retired_map[full_key] = [str(p) for p in merged_files]
        return True
    if group is not None:
        group.consume_saved_member_name(clean_agent)
    return False


async def prepare_quota_failover_successor(
    workflow: BaseWorkflow,
    agent: BaseAgent,
    *,
    force_history: bool = False,
) -> tuple[bool, str]:
    """Purge zero-progress Turn-1 shells, or archive real work onto a monotone successor seat."""
    from forersi.agent_runtimes.usage.saved_transcript import (
        discover_saved_members,
        list_saved_member_transcript_files,
    )

    workgroup = agent.workgroup
    prior_short = agent.agent_name
    had_history = force_history or await asyncio.to_thread(agent.has_substantive_work_history)
    if not had_history:
        if prior_short not in workgroup.agents:
            await agent.discard_unsettled_conversation(rebind_entry_pane=False)
        return (False, prior_short)
    prior_files = agent.agent_runtime.conversation_files() or tuple(
        await asyncio.to_thread(
            list_saved_member_transcript_files,
            workflow.session_directory,
            workgroup.workgroup_name,
            prior_short,
        )
    )
    workgroup.consume_saved_member_name(prior_short)
    if prior_short not in workgroup.agents and prior_files:
        prior_full = agent.get_full_name()
        workgroup.retired_records[prior_full] = tuple(
            dict.fromkeys((*workgroup.retired_records.get(prior_full, ()), *prior_files))
        )
    discovered = await asyncio.to_thread(discover_saved_members, workflow.session_directory)
    historical_wg_names = tuple(
        ag_name for wg_name, ag_name in discovered if wg_name == workgroup.workgroup_name
    )
    return (
        True,
        workgroup.allocate_successor_member_name(
            prior_short,
            historical_names=historical_wg_names,
        ),
    )


async def finalize_quota_failover_handoff(
    workflow: BaseWorkflow,
    agent: BaseAgent,
    *,
    prior_short: str,
    prior_full: str,
    successor_short: str,
    error: BaseException,
    briefing: Turn1Briefing | None,
) -> None:
    """Transfer inbox, refresh raw shift index, and arm Turn-1 handoff preserving `predecessor_member`."""
    from forersi.workflow_runtimes.handoffs.history import persist_rotation_seat_heritage

    if not (prior_short and successor_short and successor_short != prior_short):
        return
    workgroup = agent.workgroup
    if moved_inbox := workgroup.saved_inboxes.pop(prior_short, None):
        workgroup.stash_saved_inbox(successor_short, moved_inbox, prepend=True)
    await asyncio.to_thread(
        persist_rotation_seat_heritage,
        agent,
        predecessor_member=prior_full,
        target_agent_name=successor_short,
    )
    write_pending_turn1_briefing(
        workflow.workflow_runtime_directory,
        f"{workgroup.workgroup_name}/{successor_short}",
        kind="boundary",
        reason=f"Quota failover from {prior_full}: {error}",
        role=agent.role_name,
        slot_reserved=True,
        briefing=briefing,
        predecessor_member=prior_full,
        ledger_member=prior_full,
    )
    workflow.save_checkpoint()


def retire_unspawned_member_onto_successor_seat(
    workflow: BaseWorkflow,
    workgroup: Workgroup,
    prior_short_name: str,
    *,
    role_name: str,
    reason: str,
    briefing: Turn1Briefing | None = None,
    kind: BriefingKind = "kick",
    force_advance: bool = False,
) -> str:
    """Archive an uninstantiated seat into `retired_records` and arm its monotone successor."""
    from forersi.agent_runtimes import find_saved_member_harnesses
    from forersi.agent_runtimes.usage.saved_transcript import (
        discover_saved_members,
        list_saved_member_transcript_files,
    )

    session_dir = workflow.session_directory
    wg_name = workgroup.workgroup_name
    prior_short = prior_short_name.strip()
    prior_full = f"{wg_name}/{prior_short}"
    files = tuple(list_saved_member_transcript_files(session_dir, wg_name, prior_short))
    has_history = bool(files) or bool(
        find_saved_member_harnesses(session_dir, wg_name, prior_short)
    )
    should_advance = force_advance or has_history or workgroup.is_member_retired(prior_short)

    if should_advance:
        archive_unspawned_member_retirement(workflow, workgroup, prior_short, explicit_files=files)
        if workgroup.saved_agent_names.get(role_name) == prior_short:
            workgroup.saved_agent_names.pop(role_name, None)
        historical_wg_names = tuple(
            ag_name
            for disc_wg, ag_name in discover_saved_members(session_dir)
            if disc_wg == wg_name
        )
        next_short = workgroup.allocate_successor_member_name(
            prior_short,
            historical_names=historical_wg_names,
        )
        if moved_inbox := workgroup.saved_inboxes.pop(prior_short, None):
            workgroup.stash_saved_inbox(next_short, moved_inbox, prepend=True)
    else:
        next_short = prior_short

    if not workflow.owns_workgroup_member_names_externally(wg_name):
        if next_short not in workgroup.saved_member_names:
            workgroup.saved_member_names.append(next_short)
        if workgroup.saved_agent_names.get(role_name) in (None, prior_short):
            workgroup.saved_agent_names[role_name] = next_short

    if kind == "kick":
        from forersi.workflow_runtimes.handoffs.register import archive_and_clear_seat_scratchpad

        archive_and_clear_seat_scratchpad(session_dir, prior_full, reason=reason)

    if role_name != "Checker":
        write_pending_turn1_briefing(
            workflow.workflow_runtime_directory,
            f"{wg_name}/{next_short}",
            kind=kind,
            reason=reason,
            role=role_name,
            planned=(kind == "kick"),
            slot_reserved=True,
            briefing=briefing,
            predecessor_member=prior_full if next_short != prior_short else None,
            ledger_member=prior_full,
        )
    else:
        append_rotation_record(
            workflow.workflow_runtime_directory,
            prior_full,
            kind=kind,
            reason=reason,
            planned=(kind == "kick"),
            target_member=f"{wg_name}/{next_short}",
        )
    return next_short


def append_rotation_record(
    runtime_dir: Path,
    member: str,
    *,
    kind: BriefingKind = "boundary",
    reason: str = "",
    planned: bool = False,
    target_member: str | None = None,
) -> None:
    """Append one rotation/kick event to `<runtime>/briefings/rotations.jsonl`."""
    briefings_dir = runtime_dir / BRIEFINGS_DIR_NAME
    briefings_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    ledger = briefings_dir / "rotations.jsonl"
    prior = ledger.read_text(encoding="utf-8") if ledger.is_file() else ""
    recorded_member = member.strip().strip("/")
    clean_target = (target_member or "").strip().strip("/")
    row: dict[str, object] = {
        "member": recorded_member,
        "kind": kind,
        "planned": bool(planned or kind == "kick"),
        "reason": reason,
    }
    if clean_target and clean_target != recorded_member:
        row["target_member"] = clean_target
    write_private_text(ledger, f"{prior}{json.dumps(row, ensure_ascii=False)}\n")


def write_pending_turn1_briefing(
    runtime_dir: Path,
    member: str,
    *,
    kind: BriefingKind = "boundary",
    reason: str = "",
    role: str = "",
    planned: bool = False,
    slot_reserved: bool = False,
    briefing: Turn1Briefing | None = None,
    predecessor_member: str | None = None,
    ledger_member: str | None = None,
    logical_seat: str | None = None,
    active_node_ids: Sequence[str] = (),
    active_workspace_paths: Sequence[str] = (),
    worker_directory: str | None = None,
) -> Path:
    """Persist a crash-safe pending Turn-1 marker preserving `predecessor_member` and logical seat bindings."""
    clean_member = member.strip().strip("/")
    recorded_member = (ledger_member or clean_member).strip().strip("/")
    stem = SAFE_BRIEFING_TOKEN_RE.sub("--", clean_member) or "member"
    briefings_dir = runtime_dir / BRIEFINGS_DIR_NAME
    briefings_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    marker = briefings_dir / f"{stem}.pending.json"

    already_logged = False
    inherited_predecessor = ""
    inherited_logical_seat = ""
    inherited_nodes: list[str] = []
    inherited_workspaces: list[str] = []
    inherited_worker_dir = ""
    if isinstance(existing := read_json_object(marker), dict):
        inherited_predecessor = str(existing.get("predecessor_member") or "").strip().strip("/")
        inherited_logical_seat = str(existing.get("logical_seat") or "").strip().strip("/")
        if isinstance(raw_nodes := existing.get("active_node_ids"), list):
            inherited_nodes = [str(n).strip() for n in raw_nodes if str(n).strip()]
        if isinstance(raw_ws := existing.get("active_workspace_paths"), list):
            inherited_workspaces = [str(p).strip() for p in raw_ws if str(p).strip()]
        inherited_worker_dir = str(existing.get("worker_directory") or "").strip()
        prev_ledger = str(existing.get("predecessor_member") or existing.get("member") or "").strip(
            "/"
        )
        already_logged = (
            existing.get("kind") == kind
            and str(existing.get("member") or "").strip("/") == clean_member
            and prev_ledger == recorded_member
        )

    effective_predecessor = (predecessor_member or "").strip().strip("/") or inherited_predecessor
    effective_logical_seat = (logical_seat or "").strip().strip("/") or inherited_logical_seat
    effective_nodes = [str(n).strip() for n in active_node_ids if str(n).strip()] or inherited_nodes
    effective_workspaces = [
        str(p).strip() for p in active_workspace_paths if str(p).strip()
    ] or inherited_workspaces
    effective_worker_dir = (worker_directory or "").strip() or inherited_worker_dir
    payload: dict[str, object] = {
        "kind": kind,
        "reason": reason,
        "member": clean_member,
        "role": role,
        "planned": bool(planned or kind == "kick"),
    }
    if slot_reserved:
        payload["slot_reserved"] = True
    if effective_predecessor and effective_predecessor != clean_member:
        payload["predecessor_member"] = effective_predecessor
    if effective_logical_seat:
        payload["logical_seat"] = effective_logical_seat
    if effective_nodes:
        payload["active_node_ids"] = effective_nodes
    if effective_workspaces:
        payload["active_workspace_paths"] = effective_workspaces
    if effective_worker_dir:
        payload["worker_directory"] = effective_worker_dir
    if briefing is not None:
        payload["briefing"] = briefing.model_dump(mode="json")
    write_private_text(marker, json.dumps(payload, ensure_ascii=False) + "\n")
    if not already_logged:
        append_rotation_record(
            runtime_dir,
            recorded_member,
            kind=kind,
            reason=reason,
            planned=planned,
            target_member=clean_member,
        )
    return marker


def _find_rebindable_pending_marker(
    agent: BaseAgent,
    briefings_dir: Path,
) -> tuple[Path, dict[str, object]] | None:
    """Find an unreserved `.pending.json` marker for a retired same-role seat in `agent.workgroup`."""
    wg = agent.workgroup
    wg_prefix = SAFE_BRIEFING_TOKEN_RE.sub("--", wg.workgroup_name.strip("/")) + "--"
    retained = {
        *wg.agents,
        *wg.saved_member_names,
        *wg.saved_agent_names.values(),
        *(
            name
            for grp, name in agent.base_workflow.paused_checkpoint_members()
            if grp == wg.workgroup_name
        ),
    }
    for cand in sorted(briefings_dir.glob("*.pending.json")):
        raw = read_json_object(cand)
        if not isinstance(raw, dict) or raw.get("slot_reserved"):
            continue
        old_member = str(raw.get("member") or "").strip("/")
        if "/" in old_member:
            old_wg, _, old_agent = old_member.partition("/")
        elif cand.name.startswith(wg_prefix):
            old_wg, old_agent = wg.workgroup_name, cand.name[len(wg_prefix) : -13]
        else:
            continue
        old_role = str(raw.get("role") or old_agent.split("-", 1)[0]).lower()
        if (
            old_wg == wg.workgroup_name
            and old_role == agent.role_name.lower()
            and old_agent not in retained
        ):
            return cand, raw
    return None


def has_pending_turn1_briefing(agent: BaseAgent) -> bool:
    """Return `True` when a `.pending.json` Turn-1 handoff marker is armed for `agent`."""
    if agent.role_name == "Checker":
        return False
    briefings_dir = agent.base_workflow.workflow_runtime_directory / BRIEFINGS_DIR_NAME
    if not briefings_dir.is_dir():
        return False
    stem = SAFE_BRIEFING_TOKEN_RE.sub("--", agent.get_full_name().strip().strip("/")) or "member"
    if (briefings_dir / f"{stem}.pending.json").is_file():
        return True
    if (
        agent.agent_runtime.operator_chat_owned
        or agent.model_verified
        or agent.last_observed_prompt_tokens > 0
        or agent.observed_compaction_events > 0
    ):
        return False
    return _find_rebindable_pending_marker(agent, briefings_dir) is not None


def consume_pending_turn1_briefing(
    agent: BaseAgent,
    *,
    include_core_principles: bool = False,
) -> str | None:
    """Render a Turn-1 handoff pointing directly to raw predecessor files when armed for `agent`."""
    runtime_dir = agent.base_workflow.workflow_runtime_directory
    briefings_dir = runtime_dir / BRIEFINGS_DIR_NAME
    clean_self = agent.get_full_name().strip().strip("/")
    stem = SAFE_BRIEFING_TOKEN_RE.sub("--", clean_self) or "member"
    marker = briefings_dir / f"{stem}.pending.json"

    is_fresh_non_blind = (
        not marker.is_file()
        and briefings_dir.is_dir()
        and agent.role_name != "Checker"
        and not agent.agent_runtime.operator_chat_owned
        and not agent.model_verified
        and agent.last_observed_prompt_tokens == 0
        and agent.observed_compaction_events == 0
    )
    if is_fresh_non_blind and agent.agent_runtime.has_saved_conversation():
        agent.base_workflow.hydrate_member_prompt_trace(agent)
        is_fresh_non_blind = (
            agent.last_observed_prompt_tokens == 0 and agent.observed_compaction_events == 0
        )
    if is_fresh_non_blind and (rebind_hit := _find_rebindable_pending_marker(agent, briefings_dir)):
        cand, raw = rebind_hit
        old_member = str(raw.get("member") or "").strip().strip("/")
        if old_member and old_member != clean_self and not raw.get("predecessor_member"):
            raw["predecessor_member"] = old_member
        raw["member"] = clean_self
        with suppress(OSError):
            write_private_text(cand, json.dumps(raw, ensure_ascii=False) + "\n")
            replace_path(cand, marker)
    if not marker.is_file():
        return None

    kind: BriefingKind = "boundary"
    reason = ""
    predecessor_member = ""
    logical_seat = ""
    active_node_ids: tuple[str, ...] = ()
    active_workspace_paths: tuple[str, ...] = ()
    worker_directory = ""
    parsed_briefing: Turn1Briefing | None = None
    if isinstance(payload := read_json_object(marker), dict):
        raw_kind = str(payload.get("kind") or "boundary")
        if raw_kind in ("boundary", "overflow", "kick"):
            kind = raw_kind
        reason = str(payload.get("reason") or "")
        predecessor_member = str(payload.get("predecessor_member") or "").strip().strip("/")
        logical_seat = str(payload.get("logical_seat") or "").strip().strip("/")
        if isinstance(raw_nodes := payload.get("active_node_ids"), list):
            active_node_ids = tuple(str(n).strip() for n in raw_nodes if str(n).strip())
        if isinstance(raw_ws := payload.get("active_workspace_paths"), list):
            active_workspace_paths = tuple(str(p).strip() for p in raw_ws if str(p).strip())
        worker_directory = str(payload.get("worker_directory") or "").strip()
        if isinstance(raw_briefing := payload.get("briefing"), dict):
            with suppress(ValueError):
                parsed_briefing = Turn1Briefing.model_validate(raw_briefing)

    if kind == "overflow":
        headline = (
            "Context overflow reset: anchor first on the live on-disk files below, then use "
            "`read_file` selectively across the full arc of the filtered text transcript in as "
            "many passes as needed (never read only the tail), and open specific `[Lstart-Lend]` "
            "ranges in the complete raw transcript only for tool calls, outputs, or state you "
            "care about."
        )
    elif kind == "kick":
        headline = (
            f"Fresh restart after a mid-turn reset ({reason or 'directional_reset'}): "
            "the previous turn was stopped to discard poisoned context."
        )
    else:
        headline = (
            f"Clean-boundary shift handoff ({reason or 'post_compaction_55pct_watermark'}): "
            "anchor first on the seat register and live workspace files below, then use "
            "`read_file` selectively across the full arc of the filtered text transcript views in "
            "as many passes as needed (never read only the tail), and open specific "
            "`[Lstart-Lend]` ranges in the complete raw transcripts only for tool calls, outputs, "
            "or state you care about before continuing."
        )

    seat_continuity_lines: list[str] = []
    if kind in ("boundary", "overflow"):
        eff_seat = logical_seat or agent.logical_seat_full_name
        seat_continuity_lines.append(
            f"- Logical seat `{eff_seat}` owns active nodes, uncommitted worktrees, worker "
            "directories, and any running background experiments continuously across shifts."
        )
        if active_node_ids:
            seat_continuity_lines.append(
                "- Carried active node(s): " + ", ".join(f"`#{nid}`" for nid in active_node_ids)
            )
        if active_workspace_paths:
            seat_continuity_lines.append(
                "- Carried worktree / workspace path(s) (intact on disk, never reset on rotation): "
                + ", ".join(f"`{p}`" for p in active_workspace_paths)
            )
        if worker_directory:
            seat_continuity_lines.append(
                f"- Carried logical-seat worker directory (in-flight experiments untouched): `{worker_directory}`"
            )

    rendered = _build_agent_turn1_briefing(
        agent,
        headline=headline,
        briefing=parsed_briefing,
        kind=kind,
        include_core_principles=include_core_principles,
        predecessor_member=predecessor_member or None,
        extra_sections=(
            (("Logical Seat Continuity", tuple(seat_continuity_lines)),)
            if seat_continuity_lines
            else ()
        ),
    )
    with suppress(OSError):
        write_private_text(briefings_dir / f"{stem}.md", rendered.rstrip() + "\n")
        if kind == "kick":
            kick_seq = len(list(briefings_dir.glob(f"{stem}-kick-*.md"))) + 1
            write_private_text(
                briefings_dir / f"{stem}-kick-{kick_seq}.md", rendered.rstrip() + "\n"
            )
    return rendered


def clear_pending_turn1_briefing(runtime_dir: Path, member: str) -> None:
    """Delete `<stem>.pending.json` after Turn 1 of the successor conversation settles cleanly."""
    stem = SAFE_BRIEFING_TOKEN_RE.sub("--", member.strip().strip("/")) or "member"
    with suppress(OSError):
        (runtime_dir / BRIEFINGS_DIR_NAME / f"{stem}.pending.json").unlink(missing_ok=True)


def read_planned_rotation_counts(runtime_dir: Path) -> dict[str, int]:
    """Return planned clean-boundary rotation counts keyed by `<workgroup>/<agent>`."""
    return _read_ledger_counts(runtime_dir, include_kinds={"boundary"}, planned_only=True)


def read_kick_respawn_counts(runtime_dir: Path) -> dict[str, int]:
    """Return directional `kick_and_respawn` counts keyed by `<workgroup>/<agent>`."""
    return _read_ledger_counts(runtime_dir, include_kinds={"kick"})


def build_default_boundary_briefing(
    agent: BaseAgent,
    *,
    kind: BriefingKind = "boundary",
) -> Turn1Briefing:
    """Build a minimal typed `Turn1Briefing` anchor for callers requesting a structured briefing."""
    session_dir = agent.base_workflow.session_directory.expanduser().resolve()
    goal_parts = [f"Role `{agent.role_name}` continuing session `{session_dir.name}`"]
    if agent.active_step_name:
        goal_parts.append(f"at step `{agent.active_step_name}`")
    if bound_nodes := tuple(nid for nid in agent.active_usage_node_ids() if nid):
        goal_parts.append("on " + ", ".join(f"`#{nid}`" for nid in bound_nodes))
    return Turn1Briefing(
        kind=kind,
        clarified_stage_goal=" ".join(goal_parts),
        applicable_principles=CORE_HANDOFF_PRINCIPLES,
        invariants_and_acceptance=(TURN1_DISK_VERIFICATION_CONTRACT,),
    )


def collect_recent_dead_end_autopsies(
    pool_items: Sequence[ExplorationItem],
    *,
    max_entries: int = 6,
    latest_autopsy: DeadEndAutopsy | None = None,
    latest_candidate_key: tuple[str, str] | None = None,
    patch_path_resolver: Callable[[ExplorationItem], Path | None] | None = None,
) -> tuple[DeadEndAutopsy, ...]:
    """Collect deduplicated recent `DeadEndAutopsy` entries directly from `ExplorationPool`."""
    dead_ends: list[DeadEndAutopsy] = []
    seen_keys: set[tuple[str, str]] = set()
    if latest_autopsy is not None:
        dead_ends.append(latest_autopsy)
        if latest_candidate_key is not None:
            seen_keys.add(
                (latest_candidate_key[0], " ".join(latest_candidate_key[1].split()).lower())
            )
    for item in reversed(pool_items):
        if len(dead_ends) >= max_entries:
            break
        if (
            item.exploration_id
            and item.exploration_id != "0"
            and item.status == "retired"
            and item.branch_stop_reason
        ):
            key = (item.exploration_id, " ".join(item.name.split()).lower())
            if key in seen_keys:
                continue
            seen_keys.add(key)
            patch_path = patch_path_resolver(item) if patch_path_resolver is not None else None
            route = " ".join(f"#{item.exploration_id} ({item.name})".replace("```", "`").split())[
                :220
            ]
            why = " ".join(item.branch_stop_reason.replace("```", "`").split())[:360]
            if route and why:
                dead_ends.append(
                    DeadEndAutopsy(
                        attempted_route=route,
                        physical_falsification=why,
                        archived_patch_path=str(patch_path)
                        if patch_path and patch_path.is_file()
                        else None,
                    )
                )
    return tuple(dead_ends)


def _build_agent_turn1_briefing(
    agent: BaseAgent,
    *,
    headline: str,
    briefing: Turn1Briefing | None,
    kind: BriefingKind,
    include_core_principles: bool,
    predecessor_member: str | None,
    extra_sections: Sequence[HandoffSection] = (),
) -> str:
    full_headline = _format_focus_headline(agent, headline)
    if agent.role_name == "Checker":
        return render_turn1_briefing_markdown(
            full_headline,
            (),
            (),
            briefing=briefing,
            include_core_principles=include_core_principles,
        )

    from forersi.workflow_runtimes.handoffs.history import (
        build_seat_heritage_handoff_lines,
        persist_rotation_seat_heritage,
    )

    sections: list[HandoffSection] = []
    refs: list[Path] = []
    if kind in ("boundary", "overflow"):
        bundle = persist_rotation_seat_heritage(agent, predecessor_member=predecessor_member)
        if handoff_lines := build_seat_heritage_handoff_lines(bundle, agent=agent):
            sections.append(("Lossless Raw Shift Archives & Index on Disk", handoff_lines))
        for cand in (bundle.lineage_file, bundle.register_file):
            if cand is not None and cand not in refs:
                refs.append(cand)

    sections.extend(extra_sections)
    sections.extend(agent.base_workflow.handoff_sections(agent))
    if role_lines := agent.handoff_state_lines():
        sections.append(("Live Role State", role_lines))
    for reanchor in agent.compaction_reanchor_paths():
        if reanchor not in refs:
            refs.append(reanchor)

    max_bytes = MAX_KICK_TURN1_BRIEFING_BYTES if kind == "kick" else MAX_TURN1_BRIEFING_BYTES
    return render_turn1_briefing_markdown(
        full_headline,
        sections,
        tuple(refs[:8]),
        briefing=briefing,
        include_core_principles=include_core_principles,
        max_bytes=max_bytes,
    )


def _read_ledger_counts(
    runtime_dir: Path,
    *,
    include_kinds: set[str],
    planned_only: bool = False,
) -> dict[str, int]:
    ledger = runtime_dir / BRIEFINGS_DIR_NAME / "rotations.jsonl"
    counts: dict[str, int] = {}
    if ledger.is_file():
        with suppress(OSError):
            for line in ledger.read_text(encoding="utf-8").splitlines():
                with suppress(json.JSONDecodeError, TypeError):
                    if isinstance(row := json.loads(line), dict) and (
                        name := str(row.get("member") or "").strip()
                    ):
                        if planned_only and row.get("planned", True) is False:
                            continue
                        if str(row.get("kind") or "boundary") in include_kinds:
                            counts[name] = counts.get(name, 0) + 1
    return counts


def _format_focus_headline(agent: BaseAgent, headline: str) -> str:
    bits: list[str] = []
    task_store = getattr(agent.base_workflow, "task", None)
    rev = getattr(getattr(task_store, "current_task", None), "revision_number", None)
    if rev is not None:
        bits.append(f"task revision r{rev}")
    if agent.active_step_name:
        bits.append(f"step `{agent.active_step_name}`")
    if nodes := tuple(nid for nid in agent.active_usage_node_ids() if nid):
        bits.append("active node(s) " + ", ".join(f"#{nid}" for nid in nodes[:4]))
    return f"{headline.strip()}\nCurrent focus: {'; '.join(bits)}." if bits else headline.strip()
