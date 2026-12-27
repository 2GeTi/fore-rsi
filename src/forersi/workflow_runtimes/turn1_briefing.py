# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Unified Turn-1 briefing models, anti-patch-recipe validation, and clean conversation rotation.

Replaces legacy `<= 3.5 KB` truncation cards with a single typed Turn-1 briefing owner across both
routine context-degradation rotations (`kind="boundary" | "overflow"`, `falsified_dead_ends=()`)
and mid-turn directional `kick_and_respawn` recoveries (`kind="kick"`, `16-24 KB` four-section
de-poisoned briefing).

Briefing lifecycle:
    routine boundary / overflow (`rotate_agent_conversation` / `try_recover_context_overflow`)
    OR directional kick (`BaseAgent.kick_and_respawn(KickDirective)`)
        --> archive native transcript & clear watermarks (`reset_conversation` / `kick_and_archive`)
        --> `write_pending_turn1_briefing(..., kind="boundary"|"overflow"|"kick")`
            (persists `<runtime>/briefings/<stem>.pending.json` & appends `rotations.jsonl`)
        --> Next `BaseAgent.send_message(..., mode="queue")` on fresh Turn 1
            --> `consume_pending_turn1_briefing(agent)` renders the Turn-1 briefing (`<= 24 KB`),
                snapshots `<stem>.md` (and `<stem>-kick-<seq>.md` on kick), keeping `.pending.json`
        --> `BaseAgent.wait_for_settle()`
            +-- settles cleanly & `last_prompt_accepted` --> `clear_pending_turn1_briefing(...)`
            +-- transient fault / quota failover         --> `.pending.json` transfers intact
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from forersi.agent_runtimes.usage_store import COMPACTION_DROP_RATIO, COMPACTION_PEAK_FLOOR_TOKENS
from forersi.utils.paths import replace_path, write_private_text
from forersi.workflow_runtimes.knowledge_store import (
    list_knowledge_companion_directories,
    list_knowledge_companion_files,
)
from forersi.workflows.principles import read_core_principles_text

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_agent import BaseAgent
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow
    from forersi.workflow_runtimes.workgroup import Workgroup

BRIEFINGS_DIR_NAME = "briefings"
MAX_TURN1_BRIEFING_BYTES = 32_768
SAFE_BRIEFING_TOKEN_RE = re.compile(r"[^A-Za-z0-9._-]+")
FENCED_CODE_BLOCK_RE = re.compile(r"```")
TURN1_DISK_VERIFICATION_CONTRACT = (
    "Turn-1 disk reality check: before editing files, trusting inherited summaries, or "
    "dispatching actions, run one parallel read-only batch checking live `git status`, "
    "`git diff --stat` (strictly to locate touched paths, never inspecting diff hunks alone), "
    "`git log -n 5`, `shared/operator_intent.md`, complete post-edit target source modules "
    "plus upstream callers and downstream consumers, full rendered prompts and doc sections, "
    "raw `artifacts/` outputs/logs, and relevant principle/style files on disk; align in 1-2 "
    "natural sentences on the real bottleneck and remaining gap to target, share your concrete "
    "reasoning plainly, and call the step exit tool in that same turn."
)

CORE_HANDOFF_PRINCIPLES: tuple[str, ...] = (
    "Answer solely to the real end user and long-term subsystem simplicity: inspect firsthand raw "
    "content beyond `git diff` (`git diff` only locates changed files): read "
    "`shared/operator_intent.md`, complete post-edit target modules (`<= 800` lines in parallel) "
    "plus upstream callers and downstream consumers end to end, full rendered prompts and doc "
    "chapters outside the diff, raw `artifacts/` behavior distributions and logs, and primary "
    "principle/style files; share your concrete technical findings plainly and call the step exit "
    "tool in that same turn.",
    "Study official framework tutorials first, stand on the highest permissible floor, and train "
    "thoroughly to the expected target level: before coding or reviewing, study the target language, "
    "framework, or solver's official tutorial and flagship ecosystem primitives rather than inventing "
    "private dialects; compare `#0`, permissible external open-source codebases/solvers, and target "
    "ceilings side by side; test capability headroom with `~10-15s` probes and early `Experimenter` "
    "`screen` checks; drive converging runs to target level; and dissect raw `artifacts/`.",
    "Maintain single-owner deep modules with net subtraction, PEP 8 `_name` private internals paired "
    "with explicit `__all__` public contracts, synchronized reader-facing docs, and zero new isolated "
    "unit tests: clean up inherited wrapper bloat in one cut while cherishing hard-won `git log` "
    "physical invariants, and verify via ephemeral real-data probes (deleted before commit), "
    "full-module causal logic checks, and existing E2E flows.",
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
    "MAX_TURN1_BRIEFING_BYTES",
    "TURN1_DISK_VERIFICATION_CONTRACT",
    "AttributionCategory",
    "BriefingKind",
    "DeadEndAutopsy",
    "HandoffSection",
    "KickDirective",
    "Turn1Briefing",
    "VerifiedFact",
    "build_agent_compaction_note",
    "build_default_boundary_briefing",
    "check_boundary_rotation_due",
    "clear_pending_turn1_briefing",
    "consume_pending_turn1_briefing",
    "has_pending_turn1_briefing",
    "observe_agent_prompt_tokens",
    "read_kick_respawn_counts",
    "read_planned_rotation_counts",
    "render_turn1_briefing_markdown",
    "retire_agent_onto_successor_seat",
    "retire_unspawned_member_onto_successor_seat",
    "rotate_agent_conversation",
    "write_pending_turn1_briefing",
]


class VerifiedFact(BaseModel):
    """One verified primary code-map entry, reusable interface signature, or environment truth."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: str
    fact: str

    @field_validator("source", "fact")
    @classmethod
    def validate_non_empty(cls, value: str) -> str:
        """Require non-empty source and fact text."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("VerifiedFact `source` and `fact` must be non-empty.")
        return cleaned


class DeadEndAutopsy(BaseModel):
    """Objective physical autopsy of one falsified predecessor dead-end without raw poisoned prose."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    attempted_route: str
    physical_falsification: str
    archived_patch_path: str | None = None

    @field_validator("attempted_route")
    @classmethod
    def validate_route(cls, value: str) -> str:
        """Require non-empty route summary free of fenced patch snippets."""
        cleaned = reject_inline_code_fence(value, field_label="attempted_route")
        if not cleaned:
            raise ValueError("`attempted_route` must be non-empty.")
        return cleaned

    @field_validator("physical_falsification")
    @classmethod
    def validate_falsification(cls, value: str) -> str:
        """Require non-empty physical falsification reason free of fenced patch snippets."""
        cleaned = reject_inline_code_fence(value, field_label="physical_falsification")
        if not cleaned:
            raise ValueError("`physical_falsification` must be non-empty.")
        return cleaned


class Turn1Briefing(BaseModel):
    """Structured Turn-1 briefing supporting clean-boundary rotations and de-poisoned kick respawns."""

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
        """Reject code patch blocks inside `clarified_stage_goal`."""
        return reject_inline_code_fence(value, field_label="clarified_stage_goal")

    @field_validator("applicable_principles")
    @classmethod
    def validate_principles(cls, items: tuple[str, ...]) -> tuple[str, ...]:
        """Reject empty bullets and triple-backtick code recipes in `applicable_principles`."""
        cleaned: list[str] = []
        for entry in items:
            item = reject_inline_code_fence(entry, field_label="applicable_principles")
            if item:
                cleaned.append(item)
        return tuple(cleaned)

    @field_validator("observed_defect_phenomena")
    @classmethod
    def validate_phenomena(cls, items: tuple[str, ...]) -> tuple[str, ...]:
        """Reject empty bullets and triple-backtick code recipes in `observed_defect_phenomena`."""
        cleaned: list[str] = []
        for entry in items:
            item = reject_inline_code_fence(entry, field_label="observed_defect_phenomena")
            if item:
                cleaned.append(item)
        return tuple(cleaned)

    @field_validator("invariants_and_acceptance")
    @classmethod
    def validate_invariants(cls, items: tuple[str, ...]) -> tuple[str, ...]:
        """Normalize non-empty invariant and acceptance bullets."""
        return tuple(cleaned for entry in items if (cleaned := entry.strip()))

    @model_validator(mode="after")
    def validate_kick_requirements(self) -> Turn1Briefing:
        """Require causal attribution and clarified goal on directional `kick` respawns."""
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
        """Require a concise non-empty kick reason."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("KickDirective `reason` must be non-empty.")
        return cleaned


def render_turn1_briefing_markdown(
    headline: str,
    sections: Sequence[tuple[str, Sequence[str]]],
    refs: Sequence[Path],
    *,
    briefing: Turn1Briefing | None = None,
    include_core_principles: bool = True,
    max_bytes: int | None = None,
) -> str:
    """Render a unified four-section Turn-1 briefing or clean-boundary rotation card.

    Defaults to uncapped (`max_bytes=None`) rendering so Turn-1 handoffs never chop structured
    sections mid-sentence; applies byte clipping only when an explicit positive `max_bytes` cap
    is requested by the caller.
    """
    merged_sections: list[tuple[str, list[str]]] = []
    if briefing is not None and (
        briefing.clarified_stage_goal
        or briefing.applicable_principles
        or briefing.observed_defect_phenomena
        or briefing.attribution_categories
    ):
        sec_a: list[str] = []
        if briefing.attribution_categories:
            sec_a.append("- Upstream attribution: " + ", ".join(briefing.attribution_categories))
        if briefing.clarified_stage_goal:
            sec_a.append(f"- Clarified stage goal & boundary: {briefing.clarified_stage_goal}")
        for principle in briefing.applicable_principles:
            sec_a.append(f"- Principle: {principle}")
        for phenomenon in briefing.observed_defect_phenomena:
            sec_a.append(f"- Observed defect phenomenon: {phenomenon}")
        merged_sections.append(("Clarified Goal, Stage Boundary & Principles", sec_a))

    if briefing is not None and briefing.verified_code_and_env_facts:
        sec_b = [
            f"- `{entry.source}`: {entry.fact}" for entry in briefing.verified_code_and_env_facts
        ]
        merged_sections.append(
            ("Verified Code Map, Reusable Interfaces & Environment Truth", sec_b)
        )

    if briefing is not None and briefing.falsified_dead_ends:
        sec_c: list[str] = []
        for dead in briefing.falsified_dead_ends:
            patch_note = (
                f" (archived diff: `{dead.archived_patch_path}`)"
                if dead.archived_patch_path
                else ""
            )
            sec_c.append(
                f"- Dead-end route: {dead.attempted_route}{patch_note} | "
                f"Falsified because: {dead.physical_falsification}"
            )
        merged_sections.append(("Falsified Predecessor Dead-End Autopsy", sec_c))

    if briefing is not None:
        sec_d = [f"- {entry}" for entry in briefing.invariants_and_acceptance]
        if not any("operator_intent.md" in entry for entry in sec_d):
            sec_d.append(
                "- Turn-1 task requirements check: re-read `shared/operator_intent.md` in full "
                "on disk before deciding or editing so user constraints and recent task notes "
                "stay exact."
            )
        if sec_d:
            merged_sections.append(("Historical Invariants & Acceptance Contract", sec_d))

    for title, lines in sections:
        clean_title = title.strip()
        rows = [row.rstrip() for row in lines if row and row.strip()]
        if clean_title and rows:
            merged_sections.append((clean_title, rows))

    if include_core_principles:
        core_rows = [
            line.rstrip() for line in read_core_principles_text().splitlines() if line.strip()
        ]
        if core_rows:
            merged_sections.append(("Core Working Principles (Re-Injected on Turn 1)", core_rows))

    prefix = (
        "Turn-1 mandatory reread (`shared/operator_intent.md` + session reference files on disk): "
    )
    default_footer = (
        "Re-read `shared/operator_intent.md` and raw primary files directly in full from the paths "
        "given in your step prompt before acting."
    )
    if max_bytes is None or max_bytes <= 0:
        clean_head = headline.strip()
        footer = prefix + ", ".join(f"`{p}`" for p in refs) if refs else default_footer
        if not merged_sections:
            return f"{clean_head}\n\n{footer}".strip()
        uncapped_blocks = [clean_head]
        for raw_title, rows in merged_sections:
            uncapped_blocks.append(f"### {raw_title.strip()}\n" + "\n".join(rows))
        return "\n\n".join([*uncapped_blocks, footer]).strip()

    clean_head = utf8_clip(headline.strip(), max(32, max_bytes // 3))
    kept_refs = list(refs)
    footer_cap = max(32, min(max_bytes // 4, max_bytes - len(clean_head.encode("utf-8")) - 2))
    footer = prefix + ", ".join(f"`{p}`" for p in kept_refs) if kept_refs else default_footer
    while len(kept_refs) > 1 and len(footer.encode("utf-8")) > footer_cap:
        kept_refs.pop()
        footer = (
            prefix
            + ", ".join(f"`{p}`" for p in kept_refs)
            + f" (+{len(refs) - len(kept_refs)} more)"
        )
    footer = utf8_clip(footer, max(0, footer_cap))

    if not merged_sections:
        return utf8_clip(f"{clean_head}\n{footer}", max_bytes)

    avail = max(0, max_bytes - len(clean_head.encode("utf-8")) - len(footer.encode("utf-8")) - 4)
    active: list[tuple[str, list[str], str]] = []
    for raw_title, rows in merged_sections:
        title = utf8_clip(raw_title, 120)
        header_cost = 6 + len(title.encode("utf-8"))
        if header_cost + 16 > avail:
            break
        avail -= header_cost
        active.append((title, rows, "\n".join(rows)))

    if not active:
        return utf8_clip(f"{clean_head}\n{footer}", max_bytes)

    sizes = [len(body.encode("utf-8")) for _, _, body in active]
    caps = [0] * len(active)
    for pos, idx in enumerate(sorted(range(len(active)), key=sizes.__getitem__)):
        caps[idx] = min(sizes[idx], avail // (len(active) - pos))
        avail = max(0, avail - caps[idx])

    blocks = [clean_head]
    for (title, rows, body), size, cap in zip(active, sizes, caps, strict=True):
        if size > cap:
            logical_lines = [
                sub.rstrip() for row in rows for sub in row.splitlines() if sub.strip()
            ]
            kept_lines: list[str] = []
            used = 0
            for line in logical_lines:
                encoded = line.encode("utf-8")
                sep = 1 if kept_lines else 0
                if used + sep + len(encoded) <= max(0, cap - 12):
                    kept_lines.append(line)
                    used += sep + len(encoded)
                else:
                    break
            body = (
                utf8_clip("\n".join([*kept_lines, "- ..."]), cap)
                if kept_lines
                else utf8_clip(body, cap)
            )
        blocks.append(f"### {title}\n{body}".rstrip())
    return utf8_clip("\n\n".join([*blocks, footer]), max_bytes)


def build_agent_compaction_note(agent: BaseAgent, *, max_bytes: int | None = None) -> str:
    """Build a 100% uncapped 4D re-anchor briefing after intra-seat context compaction."""
    from forersi.workflow_runtimes.seat_heritage import build_compaction_heritage_lines

    if agent.agent_runtime.operator_chat_owned or agent.role_name == "Coordinator":
        msg = (
            "Your earlier conversation context was just compacted. Active task requirements from "
            "`shared/operator_intent.md` and your persistent `coordinator_register.md` are "
            "included inline in this prompt; review your four-dimensional pre-compaction dialogue "
            "heritage below before updating task requirements or steering teammates."
        )
    else:
        msg = (
            "Your earlier conversation context was just compacted. Active task requirements from "
            "`shared/operator_intent.md` and your full live working register are included inline "
            "in this prompt; re-open as needed the primary source, artifact, or log files you are "
            "working on and the relevant principle guides on disk before acting so verified facts "
            "stay exact."
        )
    head = format_agent_focus_headline(agent, msg)
    heritage_rows = build_compaction_heritage_lines(agent)
    blocks = [head]
    if heritage_rows:
        blocks.append(
            "### Four-Dimensional Lossless Pre-Compaction Handoff Index (100% Preserved on Disk)\n"
            + "\n".join(heritage_rows)
        )
    refs = list(agent.compaction_reanchor_paths())
    if refs:
        blocks.append(
            "Session reference files on disk (open as needed): " + ", ".join(f"`{p}`" for p in refs)
        )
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
    """Update `agent` prompt-token/call watermarks and detect root-conversation compactions."""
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
        agent.last_observed_prompt_tokens = agent.peak_prompt_tokens = clamped_tokens
        agent.observed_compaction_events = new_events = max(0, compaction_events or 0)
        agent.last_reanchored_compaction_events = 0
        agent.observed_call_count = max(0, call_count or 0)
        if new_events > 0:
            agent.compaction_detected_since_last_step = True
            logger.info(f"Detected intra-step compaction on {name} (events={new_events}).")
            return True
        return False

    if call_count is not None:
        agent.observed_call_count = max(agent.observed_call_count, max(0, call_count))
    prior = max(agent.peak_prompt_tokens, agent.last_observed_prompt_tokens)
    by_event = (
        compaction_events is not None and compaction_events > agent.observed_compaction_events
    )
    by_ratio = (
        clamped_tokens > 0
        and prior >= COMPACTION_PEAK_FLOOR_TOKENS
        and clamped_tokens < int(prior * COMPACTION_DROP_RATIO)
    )
    agent.last_observed_prompt_tokens = clamped_tokens
    if compaction_events is not None:
        agent.observed_compaction_events = max(agent.observed_compaction_events, compaction_events)
    elif by_ratio:
        agent.observed_compaction_events += 1
    if by_event or by_ratio:
        agent.peak_prompt_tokens = clamped_tokens
        agent.compaction_detected_since_last_step = True
        logger.info(f"Detected compaction on {name} ({prior} -> {clamped_tokens} tokens).")
        return True
    agent.peak_prompt_tokens = max(prior, clamped_tokens)
    return False


def check_boundary_rotation_due(
    agent: BaseAgent,
    *,
    expected_wait_seconds: float = 0.0,
    at_node_boundary: bool = False,
) -> str | None:
    """Return the trigger reason when `agent` warrants clean-boundary or pre-wait window recycling."""
    rt = agent.agent_runtime
    blocked = (
        rt.operator_chat_owned,
        rt.is_entry_pane,
        rt.closed,
        agent.base_workflow.shutting_down,
    )
    if agent.role_name == "Checker" or any(blocked) or agent.state.value in ("retired", "failed"):
        return None
    if (
        at_node_boundary
        and not agent.active_usage_node_ids()
        and rt.has_saved_conversation()
        and agent.needs_boundary_seat_account_switch()
    ):
        return "seat_account_switch"
    decision = agent.evaluate_window_lifecycle_decision(
        expected_wait_seconds=expected_wait_seconds,
        at_node_boundary=at_node_boundary,
    )
    return decision.reason if decision.should_recycle else None


async def retire_agent_onto_successor_seat(
    agent: BaseAgent,
    *,
    reason: str,
    briefing: Turn1Briefing | None = None,
    planned: bool = True,
) -> str:
    """Archive `agent` as `RETIRED` in its workgroup and arm a 4D Turn-1 handoff onto its `-2/-3/-4` successor seat."""
    import asyncio

    from forersi.agent_runtimes.saved_transcript import discover_saved_members
    from forersi.workflow_runtimes.seat_heritage import persist_rotation_seat_heritage

    wg = agent.workgroup
    workflow = agent.base_workflow
    prior_short = agent.agent_name
    prior_full = agent.get_full_name()
    role_name = agent.role_name
    is_non_blind = role_name != "Checker"
    runtime_dir = workflow.workflow_runtime_directory
    effective_briefing = (
        (briefing or build_default_boundary_briefing(agent, kind="boundary"))
        if is_non_blind
        else None
    )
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
            briefing=effective_briefing,
            predecessor_member=prior_full,
            ledger_member=prior_full,
        )
    logger.info(
        "Retired {} at clean boundary ({}) onto successor seat {}{}.",
        prior_full,
        reason,
        successor_full,
        " with pending Turn-1 briefing" if is_non_blind else "",
    )
    return successor_name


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
    """Archive an uninstantiated seat's saved history into `retired_records` and arm its `-2/-3` successor."""
    from forersi.agent_runtimes import find_saved_member_harnesses
    from forersi.agent_runtimes.saved_transcript import (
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
        workgroup.consume_saved_member_name(prior_short)
        if workgroup.saved_agent_names.get(role_name) == prior_short:
            workgroup.saved_agent_names.pop(role_name, None)
        if has_history:
            merged_files = tuple(
                dict.fromkeys((*workgroup.retired_records.get(prior_full, ()), *files))
            )
            workgroup.retired_records[prior_full] = merged_files
            ckpt = getattr(workflow, "checkpoint", None)
            retired_map = getattr(ckpt, "retired_records", None)
            if isinstance(retired_map, dict):
                retired_map[prior_full] = [str(p) for p in merged_files]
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

    if role_name != "Checker":
        write_pending_turn1_briefing(
            workflow.workflow_runtime_directory,
            f"{wg_name}/{next_short}",
            kind=kind,
            reason=reason,
            role=role_name,
            slot_reserved=True,
            briefing=briefing,
            predecessor_member=prior_full if next_short != prior_short else None,
            ledger_member=prior_full,
        )
    return next_short


async def rotate_agent_conversation(
    agent: BaseAgent,
    *,
    expected_wait_seconds: float = 0.0,
    at_node_boundary: bool = False,
) -> bool:
    """Rotate `agent` to a fresh conversation and arm a Turn-1 briefing marker when warranted."""
    reason = check_boundary_rotation_due(
        agent,
        expected_wait_seconds=expected_wait_seconds,
        at_node_boundary=at_node_boundary,
    )
    if reason is None:
        return False
    from forersi.workflow_runtimes.turn_errors import TURN_RUNTIME_EXCEPTIONS

    reset_ok = False
    with suppress(*TURN_RUNTIME_EXCEPTIONS):
        reset_ok = await agent.reset_conversation()
    if not reset_ok:
        return False
    name = agent.get_full_name()
    write_pending_turn1_briefing(
        agent.base_workflow.workflow_runtime_directory,
        name,
        kind="boundary",
        reason=reason,
        role=agent.role_name,
        planned=True,
    )
    logger.info("Rotated {} at clean boundary ({}) with pending Turn-1 briefing.", name, reason)
    return True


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
) -> Path:
    """Persist a crash-safe pending Turn-1 briefing marker on disk and record rotations/kicks."""
    clean_member = member.strip().strip("/")
    stem = SAFE_BRIEFING_TOKEN_RE.sub("--", clean_member) or "member"
    briefings_dir = runtime_dir / BRIEFINGS_DIR_NAME
    briefings_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    marker = briefings_dir / f"{stem}.pending.json"
    payload: dict[str, object] = {
        "kind": kind,
        "reason": reason,
        "member": clean_member,
        "role": role,
    }
    if slot_reserved:
        payload["slot_reserved"] = True
    if predecessor_member and predecessor_member.strip():
        payload["predecessor_member"] = predecessor_member.strip().strip("/")
    if briefing is not None:
        payload["briefing"] = briefing.model_dump(mode="json")
    write_private_text(marker, json.dumps(payload, ensure_ascii=False) + "\n")
    if planned or kind == "kick":
        ledger = briefings_dir / "rotations.jsonl"
        prior = ledger.read_text(encoding="utf-8") if ledger.is_file() else ""
        recorded_member = (ledger_member or member).strip()
        row = {"member": recorded_member, "kind": kind, "reason": reason}
        write_private_text(ledger, f"{prior}{json.dumps(row, ensure_ascii=False)}\n")
    return marker


def _find_rebindable_pending_marker(
    agent: BaseAgent,
    briefings_dir: Path,
) -> tuple[Path, dict[str, object]] | None:
    """Find an unreserved `.pending.json` marker belonging to a retired same-role seat in `agent.workgroup`."""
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
        with suppress(OSError, json.JSONDecodeError, TypeError):
            raw = json.loads(cand.read_text(encoding="utf-8"))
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
    """Return `True` when a `.pending.json` Turn-1 respawn or boundary briefing is armed for `agent`."""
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
    """Render a fresh Turn-1 briefing from `.pending.json` + live stores when armed for `agent`."""
    runtime_dir = agent.base_workflow.workflow_runtime_directory
    briefings_dir = runtime_dir / BRIEFINGS_DIR_NAME
    stem = SAFE_BRIEFING_TOKEN_RE.sub("--", agent.get_full_name().strip().strip("/")) or "member"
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
        with suppress(OSError):
            raw["member"] = agent.get_full_name().strip().strip("/")
            write_private_text(cand, json.dumps(raw, ensure_ascii=False) + "\n")
            replace_path(cand, marker)
    if not marker.is_file():
        return None

    kind: BriefingKind = "boundary"
    reason = ""
    predecessor_member = ""
    parsed_briefing: Turn1Briefing | None = None
    with suppress(OSError, json.JSONDecodeError, TypeError, ValueError):
        if isinstance(payload := json.loads(marker.read_text(encoding="utf-8")), dict):
            raw_kind = str(payload.get("kind") or "boundary")
            if raw_kind in ("boundary", "overflow", "kick"):
                kind = raw_kind
            reason = str(payload.get("reason") or "")
            predecessor_member = str(payload.get("predecessor_member") or "").strip().strip("/")
            if isinstance(raw_briefing := payload.get("briefing"), dict):
                parsed_briefing = Turn1Briefing.model_validate(raw_briefing)

    if kind == "overflow":
        headline = (
            "Context overflow reset: the previous conversation hit the context limit and was "
            "reset cleanly, so do not guess prior details from memory."
        )
    elif kind == "kick":
        headline = (
            f"Fresh restart after a mid-turn reset ({reason or 'directional_reset'}): the previous "
            "conversation was stopped mid-flight to discard poisoned reasoning. Follow the clarified "
            "stage principles, verified code map, and falsified dead-end boundaries below."
        )
    else:
        headline = (
            f"Clean-boundary conversation rotation ({reason or 'degraded'}): I started this fresh "
            "conversation to prevent context degradation, so treat the on-disk state below as "
            "authoritative."
        )

    rendered = build_agent_turn1_briefing(
        agent,
        headline=headline,
        briefing=parsed_briefing,
        kind=kind,
        include_core_principles=include_core_principles,
        predecessor_member=predecessor_member or None,
    )
    with suppress(OSError):
        write_private_text(briefings_dir / f"{stem}.md", rendered.rstrip() + "\n")
        if kind == "kick":
            kick_seq = len(list(briefings_dir.glob(f"{stem}-kick-*.md"))) + 1
            write_private_text(
                briefings_dir / f"{stem}-kick-{kick_seq}.md",
                rendered.rstrip() + "\n",
            )
    return rendered


def clear_pending_turn1_briefing(runtime_dir: Path, member: str) -> None:
    """Delete `<stem>.pending.json` only after Turn 1 of the fresh conversation settles cleanly."""
    stem = SAFE_BRIEFING_TOKEN_RE.sub("--", member.strip().strip("/")) or "member"
    with suppress(OSError):
        (runtime_dir / BRIEFINGS_DIR_NAME / f"{stem}.pending.json").unlink(missing_ok=True)


def read_planned_rotation_counts(runtime_dir: Path) -> dict[str, int]:
    """Return planned clean-boundary rotation counts keyed by `<workgroup>/<agent>` from disk."""
    return read_ledger_counts_by_kind(runtime_dir, include_kinds={"boundary"})


def read_kick_respawn_counts(runtime_dir: Path) -> dict[str, int]:
    """Return directional `kick_and_respawn` counts keyed by `<workgroup>/<agent>` from disk."""
    return read_ledger_counts_by_kind(runtime_dir, include_kinds={"kick"})


def reject_inline_code_fence(value: str, *, field_label: str) -> str:
    """Reject fenced code blocks (` ``` `) so supervisors pass principles rather than patch recipes."""
    cleaned = value.strip()
    if FENCED_CODE_BLOCK_RE.search(cleaned):
        raise ValueError(
            f"`{field_label}` must state general principles or objective falsification facts "
            "without triple-backtick code patch prescriptions."
        )
    return cleaned


def _interleave_companion_dirs(
    root: Path, companion_dirs: Sequence[Path], *, limit: int = 24
) -> tuple[list[str], int]:
    """Return relative `<category>/<slug>/` labels interleaved across categories so no category starves."""
    by_category: dict[str, list[str]] = {}
    resolved_root = root.expanduser().resolve()
    for comp_dir in companion_dirs:
        try:
            rel = comp_dir.resolve().relative_to(resolved_root).as_posix().strip("/") + "/"
        except ValueError:
            rel = comp_dir.as_posix().rstrip("/") + "/"
        cat_key = rel.split("/", 1)[0]
        by_category.setdefault(cat_key, []).append(rel)
    interleaved: list[str] = []
    buckets = [items for _, items in sorted(by_category.items())]
    idx = 0
    while len(interleaved) < limit:
        added_in_round = False
        for bucket in buckets:
            if idx < len(bucket):
                interleaved.append(bucket[idx])
                added_in_round = True
                if len(interleaved) >= limit:
                    break
        if not added_in_round:
            break
        idx += 1
    total = sum(len(b) for b in buckets)
    return interleaved, max(0, total - len(interleaved))


def _format_companion_dir_hint(
    root: Path,
    companion_dirs: Sequence[Path],
    *,
    companion_files: Sequence[Path] = (),
    limit: int = 24,
) -> str:
    """Format concrete `<category>/<slug>/*.py` companion scripts/probes relative to `root`."""
    resolved_root = root.expanduser().resolve()
    if companion_files:
        rel_files: list[str] = []
        for comp_file in companion_files:
            try:
                rel = comp_file.resolve().relative_to(resolved_root).as_posix()
            except ValueError:
                rel = comp_file.as_posix()
            if rel not in rel_files:
                rel_files.append(rel)
        shown_files = rel_files[:limit]
        omitted_files = max(0, len(rel_files) - len(shown_files))
        shown_text = ", ".join(f"`{rel}`" for rel in shown_files)
        extra_text = f" (+{omitted_files} more)" if omitted_files > 0 else ""
        return f"companion `<category>/<slug>/*` scripts & `<15s` probes under root: {shown_text}{extra_text}"
    if not companion_dirs:
        return (
            "sibling `<category>/<slug>/*.py` companion scripts/probes alongside cards when present"
        )
    shown_rels, omitted = _interleave_companion_dirs(root, companion_dirs, limit=limit)
    shown = ", ".join(f"`{rel}`" for rel in shown_rels)
    extra = f" (+{omitted} more)" if omitted > 0 else ""
    return f"companion `<category>/<slug>/` scripts/probes under root: {shown}{extra}"


def extract_probe_and_cache_anchors(agent: BaseAgent) -> tuple[str, ...]:
    """Extract existing fast probe commands, mounted knowledge maps, and cache anchors from `shared/`."""
    from forersi.workflow_runtimes.working_register import extract_live_probe_commands

    base = agent.base_workflow
    shared_dir = getattr(base, "shared_directory", None)
    if not isinstance(shared_dir, Path):
        return ()
    anchors: list[str] = []
    cache = getattr(base, "shared_cache", None)
    if cache is not None:
        lit, repos = getattr(cache, "literature_dir", None), getattr(cache, "repos_dir", None)
        if lit is not None or repos is not None:
            anchors.append(f"- Cache anchors: literature=`{lit}`, repos=`{repos}`")
    if mounted_slices := agent.mounted_knowledge_slices():
        kb_parts: list[str] = []
        for kb, sub, focus_dir in mounted_slices:
            companion_dirs = list_knowledge_companion_directories(kb.directory, category=sub)
            companion_files = list_knowledge_companion_files(kb.directory, category=sub)
            label = f"`{kb.slug}/{sub}`" if sub else f"`{kb.slug}`"
            kb_parts.append(
                f"{label} (index=`{kb.index_path}`, root=`{kb.directory}`, cards=`{focus_dir}`, "
                f"{_format_companion_dir_hint(kb.directory, companion_dirs, companion_files=companion_files)})"
            )
        anchors.append("- Mounted seat knowledge: " + "; ".join(kb_parts))
    if probe_cmds := extract_live_probe_commands(shared_dir):
        anchors.append("- Verified probe commands: " + ", ".join(probe_cmds[:6]))
    return tuple(anchors)


def ensure_turn1_verification_contract(
    briefing: Turn1Briefing,
    *,
    reanchor_files: Sequence[Path] = (),
) -> Turn1Briefing:
    """Guarantee core firsthand/principle/hygiene rules and `TURN1_DISK_VERIFICATION_CONTRACT` are present on `briefing`."""
    principles = list(briefing.applicable_principles)
    existing_lower = " ".join(principles).lower()
    if (
        "firsthand raw content" not in existing_lower
        and "state the governing principles aloud" not in existing_lower
    ):
        principles.insert(0, CORE_HANDOFF_PRINCIPLES[0])
    if (
        "highest permissible floor" not in existing_lower
        and "strongest permissible external floor" not in existing_lower
    ):
        principles.append(CORE_HANDOFF_PRINCIPLES[1])
    if (
        "single-owner deep modules" not in existing_lower
        and "zero new unit tests" not in existing_lower
    ):
        principles.append(CORE_HANDOFF_PRINCIPLES[2])
    if reanchor_files and not any(
        "standards on disk" in item.lower() or "sensitive surfaces" in item.lower()
        for item in principles
    ):
        principles.append(
            "Re-read full primary standards on disk before editing sensitive surfaces: "
            + ", ".join(f"`{p}`" for p in reanchor_files[:6])
        )
    invariants = list(briefing.invariants_and_acceptance)
    if not any("Turn-1 disk reality" in item for item in invariants):
        invariants.append(TURN1_DISK_VERIFICATION_CONTRACT)
    return briefing.model_copy(
        update={
            "applicable_principles": tuple(principles),
            "invariants_and_acceptance": tuple(invariants),
        }
    )


def build_default_boundary_briefing(
    agent: BaseAgent,
    *,
    kind: BriefingKind = "boundary",
) -> Turn1Briefing:
    """Construct a structured `Turn1Briefing` from live on-disk stores for routine boundary rotations.

    Eliminates cold-start codebase re-discovery when `rotate_agent_conversation` or
    `try_recover_context_overflow` rotates a stateful member without an explicit caller briefing.
    """
    base = agent.base_workflow
    session_dir = base.session_directory.expanduser().resolve()
    task_store = getattr(base, "task", None)
    current_rev = getattr(task_store, "current_task", None) if task_store is not None else None

    goal_parts: list[str] = [f"Role `{agent.role_name}` continuing session `{session_dir.name}`"]
    if agent.active_step_name:
        goal_parts.append(f"at step `{agent.active_step_name}`")
    bound_nodes = tuple(nid for nid in agent.active_usage_node_ids() if nid)
    if bound_nodes:
        goal_parts.append("on active candidate(s) " + ", ".join(f"`#{nid}`" for nid in bound_nodes))
    shared_dir = getattr(base, "shared_directory", None)
    intent_exists = isinstance(shared_dir, Path) and (shared_dir / "operator_intent.md").is_file()
    if current_rev is not None:
        if intent_exists:
            goal_parts.append(
                f"for task revision r{current_rev.revision_number} "
                f"(task requirements in `{(shared_dir / 'operator_intent.md').resolve()}`)"
            )
        else:
            clean_goal = " ".join(current_rev.task_submission.goal.split())
            goal_parts.append(f"for task revision r{current_rev.revision_number}: {clean_goal}")
    clarified_goal = " ".join(goal_parts).strip()

    facts: list[VerifiedFact] = []
    if isinstance(shared_dir, Path):
        if (hotspots_md := shared_dir / "codebase_hotspots.md").is_file():
            facts.append(
                VerifiedFact(
                    source=str(hotspots_md.resolve()),
                    fact="Codebase hotspot symbol spans (`Lstart-Lend`) for jumping directly to core classes, functions, and entry points.",
                )
            )
        if (session_kb := session_dir / "knowledge" / "index.md").is_file():
            session_companions = list_knowledge_companion_directories(session_kb.parent)
            session_comp_files = list_knowledge_companion_files(session_kb.parent)
            facts.append(
                VerifiedFact(
                    source=str(session_kb.resolve()),
                    fact=(
                        "Session empirical knowledge (`<session>/knowledge/index.md` + "
                        "`<category>/<slug>.md` cards; "
                        f"{_format_companion_dir_hint(session_kb.parent, session_companions, companion_files=session_comp_files)})."
                    ),
                )
            )
    pool = getattr(base, "exploration_pool", None)
    if pool is not None:
        with suppress(OSError, sqlite3.Error, ValueError):
            for item in reversed(pool.list()):
                if (
                    item.exploration_id
                    and item.code_workspace_path
                    and Path(item.code_workspace_path).is_dir()
                    and (
                        item.exploration_id in bound_nodes or item.status in ("exploring", "mature")
                    )
                ):
                    facts.append(
                        VerifiedFact(
                            source=str(Path(item.code_workspace_path).resolve()),
                            fact=(
                                f"Candidate `#{item.exploration_id}` ({item.status}): "
                                f"{' '.join(item.name.split())}"
                            ),
                        )
                    )
                    if len(facts) >= 8:
                        break
    for anchor in extract_probe_and_cache_anchors(agent):
        facts.append(VerifiedFact(source=str(session_dir), fact=anchor.lstrip("- ").strip()))

    reanchor_files = agent.compaction_reanchor_paths()
    principles: list[str] = list(CORE_HANDOFF_PRINCIPLES)
    if reanchor_files:
        principles.append(
            "Re-read full primary on-disk standards before editing sensitive surfaces: "
            + ", ".join(f"`{p}`" for p in reanchor_files[:6])
        )

    invariants: list[str] = []
    if current_rev is not None:
        for cond in current_rev.task_submission.constraints.stop_conditions:
            cleaned_cond = " ".join(str(cond).split())
            if cleaned_cond:
                invariants.append(f"Declared stop condition: {cleaned_cond}")
    invariants.append(TURN1_DISK_VERIFICATION_CONTRACT)

    return Turn1Briefing(
        kind=kind,
        clarified_stage_goal=clarified_goal,
        applicable_principles=tuple(principles),
        verified_code_and_env_facts=tuple(facts),
        invariants_and_acceptance=tuple(invariants),
    )


def _build_live_sibling_focus_lines(agent: BaseAgent) -> tuple[str, ...]:
    """Summarize live sibling workgroup members, steps, and bound nodes at Turn-1 handoff time."""
    base = agent.base_workflow
    lines: list[str] = []
    self_full = agent.get_full_name()
    for wg_name, wg in sorted(base.workgroups.items()):
        for member_name, member in sorted(wg.agents.items()):
            full = f"{wg_name}/{member_name}"
            if full == self_full or member.state.value in ("retired", "failed"):
                continue
            bits = [f"role=`{member.role_name}`", f"state=`{member.state.value}`"]
            if member.active_step_name:
                bits.append(f"step=`{member.active_step_name}`")
            bound = tuple(nid for nid in member.active_usage_node_ids() if nid)
            if bound:
                bits.append("nodes=" + ",".join(f"`#{nid}`" for nid in bound[:4]))
            lines.append(f"- `{full}`: " + " | ".join(bits))
    return tuple(lines)


def build_agent_turn1_briefing(
    agent: BaseAgent,
    *,
    headline: str,
    briefing: Turn1Briefing | None = None,
    kind: BriefingKind = "boundary",
    include_core_principles: bool = True,
    predecessor_member: str | None = None,
) -> str:
    """Assemble a full Turn-1 briefing combining structured `briefing`, live stores, and 4D heritage."""
    full_headline = format_agent_focus_headline(agent, headline)
    if agent.role_name == "Checker":
        return render_turn1_briefing_markdown(
            full_headline,
            (),
            (),
            briefing=briefing,
            include_core_principles=include_core_principles,
        )

    from forersi.agent_runtimes.saved_transcript import list_saved_member_transcript_files
    from forersi.workflow_runtimes.seat_heritage import (
        build_seat_heritage_handoff_lines,
        persist_rotation_seat_heritage,
    )
    from forersi.workflow_runtimes.telemetry_header import build_screen1_hot_index
    from forersi.workflow_runtimes.working_register import read_task_goal_and_constraints

    session_dir = agent.base_workflow.session_directory.expanduser().resolve()
    target_session_dir = agent.resolve_operator_intent_session_dir()
    archived_transcripts = list_saved_member_transcript_files(
        session_dir,
        agent.workgroup.workgroup_name,
        agent.agent_name,
    )
    if not archived_transcripts and predecessor_member:
        pred_wg, sep, pred_agent = predecessor_member.strip().strip("/").partition("/")
        if sep and pred_wg and pred_agent:
            archived_transcripts = list_saved_member_transcript_files(
                session_dir,
                pred_wg,
                pred_agent,
            )

    reanchor_files = agent.compaction_reanchor_paths()
    effective_briefing = (
        build_default_boundary_briefing(agent, kind=kind)
        if (briefing is None and kind in ("boundary", "overflow"))
        else (
            ensure_turn1_verification_contract(briefing, reanchor_files=reanchor_files)
            if briefing is not None
            else None
        )
    )

    sections: list[HandoffSection] = []
    heritage = (
        persist_rotation_seat_heritage(agent, predecessor_member=predecessor_member)
        if kind in ("boundary", "overflow")
        else None
    )
    if heritage is not None:
        handoff_anchor_lines = list(build_seat_heritage_handoff_lines(heritage))
        ecosystem_files = [
            f"`{cand}`"
            for rel_doc in (
                "shared/operator_intent.md",
                "shared/codebase_hotspots.md",
                "explorations/frontier_brief.md",
                "knowledge/index.md",
                "shared/target_profile.md",
                "shared/experiment_runbook.md",
            )
            if (cand := (target_session_dir / rel_doc).resolve()).is_file()
        ]
        companion_file_anchors: list[Path] = []
        if (session_kb_dir := (target_session_dir / "knowledge").resolve()).is_dir():
            for comp_file in list_knowledge_companion_files(session_kb_dir):
                resolved_file = comp_file.resolve()
                if resolved_file not in companion_file_anchors:
                    companion_file_anchors.append(resolved_file)
        for kb, sub, _ in agent.mounted_knowledge_slices():
            kb_idx_token = f"`{kb.index_path.resolve()}`"
            if kb.index_path.is_file() and kb_idx_token not in ecosystem_files:
                ecosystem_files.append(kb_idx_token)
            for comp_file in list_knowledge_companion_files(kb.directory, category=sub)[:24]:
                resolved_file = comp_file.resolve()
                if resolved_file not in companion_file_anchors:
                    companion_file_anchors.append(resolved_file)
        for comp_file in companion_file_anchors[:24]:
            file_token = f"`{comp_file}`"
            if file_token not in ecosystem_files:
                ecosystem_files.append(file_token)
        if ecosystem_files:
            handoff_anchor_lines.append(
                "- Dimension 4 (Lossless Session Ecosystem Archives & Companion `<category>/<slug>/*.py` Scripts on Disk, inspect targeted sections on demand): "
                + ", ".join(ecosystem_files)
            )
        if handoff_anchor_lines:
            sections.append(
                (
                    "Four-Dimensional Lossless Handoff Index (100% Preserved on Disk)",
                    tuple(handoff_anchor_lines),
                )
            )

    sections.extend(agent.base_workflow.handoff_sections(agent))
    if role_lines := agent.handoff_state_lines():
        sections.append(("Live Role State", role_lines))
    if sibling_lines := _build_live_sibling_focus_lines(agent):
        sections.append(("Active Sibling Seat Focuses", sibling_lines[:6]))
    if (
        briefing is not None
        and kind == "kick"
        and (probe_anchors := extract_probe_and_cache_anchors(agent))
    ):
        existing_fact_prefixes = {
            entry.fact.split(":", 1)[0].strip()
            for entry in (
                effective_briefing.verified_code_and_env_facts
                if effective_briefing is not None
                else ()
            )
        }
        missing_anchors = tuple(
            anchor
            for anchor in probe_anchors
            if anchor.lstrip("- ").split(":", 1)[0].strip() not in existing_fact_prefixes
        )
        if missing_anchors:
            sections.append(("Shared Probe & Cache Anchors", missing_anchors))

    if kind in ("boundary", "overflow") and target_session_dir.is_dir():
        hot_index_text = ""
        with suppress(OSError, sqlite3.Error, ValueError, RuntimeError):
            hot_index_text = build_screen1_hot_index(
                target_session_dir,
                max_bytes=2_300,
                include_spend=(agent.role_name in ("Coordinator", "Watchdog", "Supervisor")),
            ).strip()
        if hot_index_text:
            sections.append(
                (
                    "Screen-1 Frontier, Stepping-Stone & Dead-End Hot Index",
                    tuple(line for line in hot_index_text.splitlines() if line.strip()),
                )
            )

    ref_paths: list[Path] = []
    if heritage is not None:
        for heritage_cand in (heritage.shift_file, heritage.lineage_file, heritage.register_file):
            if heritage_cand is not None and heritage_cand not in ref_paths:
                ref_paths.append(heritage_cand)
    for reanchor in reanchor_files:
        if reanchor not in ref_paths:
            ref_paths.append(reanchor)
    for archived in reversed(archived_transcripts[-2:]):
        if archived not in ref_paths:
            ref_paths.append(archived)

    rendered = render_turn1_briefing_markdown(
        full_headline,
        sections,
        tuple(ref_paths[:8]),
        briefing=effective_briefing,
        include_core_principles=include_core_principles,
        max_bytes=(MAX_TURN1_BRIEFING_BYTES if kind == "kick" else None),
    )
    if kind == "kick" and agent.role_name != "Checker":
        goal, constraint_lines = read_task_goal_and_constraints(target_session_dir)
        intent_blocks = [*([f"- North-star goal: {goal}"] if goal else []), *constraint_lines]
        if intent_blocks:
            rendered = f"{rendered.rstrip()}\n\n## Task Goal & Hard Constraints\n" + "\n".join(
                intent_blocks
            )
    return rendered


def read_ledger_counts_by_kind(
    runtime_dir: Path,
    *,
    include_kinds: set[str],
) -> dict[str, int]:
    """Aggregate `rotations.jsonl` counts per `<workgroup>/<agent>` filtered by `include_kinds`."""
    ledger = runtime_dir / BRIEFINGS_DIR_NAME / "rotations.jsonl"
    counts: dict[str, int] = {}
    if ledger.is_file():
        with suppress(OSError):
            for line in ledger.read_text(encoding="utf-8").splitlines():
                with suppress(json.JSONDecodeError, TypeError):
                    if isinstance(row := json.loads(line), dict) and (
                        name := str(row.get("member") or "").strip()
                    ):
                        row_kind = str(row.get("kind") or "boundary")
                        if row_kind in include_kinds:
                            counts[name] = counts.get(name, 0) + 1
    return counts


def format_agent_focus_headline(agent: BaseAgent, headline: str) -> str:
    """Append active task revision, step name, and bound node IDs onto `headline`."""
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


def utf8_clip(text: str, budget: int) -> str:
    """Clamp `text` to at most `budget` UTF-8 bytes with `...` when truncated."""
    raw = text.encode("utf-8")
    if len(raw) <= budget:
        return text
    if budget < 4:
        return raw[: max(0, budget)].decode("utf-8", "ignore")
    return raw[: budget - 3].decode("utf-8", "ignore").rstrip() + "..."
