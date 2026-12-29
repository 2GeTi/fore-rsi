# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""4D turn anchoring, operator-intent deduplication, compaction re-anchors, and skill/knowledge projection.

Separates durable context projection from `BaseAgent`'s turn state machine while preserving strict
`Checker` blind-review isolation (zero re-anchors, zero heritage/register injection, zero skill or
knowledge mounting) and atomic `BaseException` rollback across queued dispatches.

Queued turn dispatch anchor lifecycle:
    prepare_queued_turn_dispatch(agent, message, pending_inbox)
      --> capture immutable `TurnDispatchAnchorSnapshot`
      --> consume pending Turn-1 briefing & compaction notice
      --> diff `shared/operator_intent.md` (full / compact Turn-1 summary / delta)
      --> refresh live heritage on compaction re-anchor & compose principles check-in
      --> prepend bounded inbox notes
    [on any BaseException during runtime send]
      --> rollback_queued_turn_dispatch(agent, snapshot) restores every watermark atomically
    [on clean settle]
      --> commit_delivered_operator_intent(agent) persists digest + delivered block signatures
"""

from __future__ import annotations

import asyncio
import sqlite3
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from forersi.agent_runtimes.lifecycle.cache_lifecycle import evaluate_window_lifecycle
from forersi.workflow_runtimes.handoffs.briefing import (
    build_agent_compaction_note,
    consume_pending_turn1_briefing,
    has_pending_turn1_briefing,
    write_pending_turn1_briefing,
)
from forersi.workflow_runtimes.handoffs.history import (
    live_heritage_path,
    refresh_seat_live_heritage,
)
from forersi.workflow_runtimes.handoffs.intent_projection import (
    format_operator_intent_compact_summary_block,
    format_operator_intent_context_block,
    format_operator_intent_delta_block,
    read_active_operator_intent_lines,
    read_operator_intent_block_signatures,
    read_operator_intent_note_signatures,
    read_operator_intent_snapshot,
)
from forersi.workflow_runtimes.handoffs.register import (
    append_working_register_reminder,
    persist_operator_intent_delivery,
)
from forersi.workflow_runtimes.handoffs.turn_errors import TURN_RUNTIME_EXCEPTIONS
from forersi.workflow_runtimes.state_graph import InboxMessage, format_bounded_inbox_notes

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_agent import BaseAgent
    from forersi.workflow_runtimes.knowledge.resolver import SnapshottedKnowledge
    from forersi.workflow_runtimes.knowledge.skills import SnapshottedSkill
    from forersi.workflow_runtimes.knowledge.store import KnowledgeStore

__all__ = [
    "PreparedTurnDispatch",
    "TurnDispatchAnchorSnapshot",
    "apply_interactive_tool_result_anchors",
    "build_seat_prompt_knowledge_context",
    "commit_delivered_operator_intent",
    "compose_anchored_turn_prompt",
    "maybe_steer_inflight_compaction_or_watermark",
    "prepare_queued_turn_dispatch",
    "resolve_compaction_reanchor_paths",
    "resolve_mounted_knowledge_slices",
    "resolve_mounted_skills",
    "rollback_queued_turn_dispatch",
]


@dataclass(frozen=True, slots=True)
class TurnDispatchAnchorSnapshot:
    """Immutable pre-dispatch anchor watermarks restored atomically on `BaseException`."""

    previous_prompt_accepted: bool
    previous_dispatched_handoff: bool
    previous_dispatched_intent_digest: str
    previous_dispatched_intent_blocks: tuple[str, ...]
    previous_dispatched_intent_task_rev: int
    previous_dispatched_intent_seen_notes: tuple[str, ...]
    previous_dispatched_system_prompt_digest: str
    previous_reanchored_events: int
    previous_turns_since_principles_refresh: int
    previous_last_principles_refresh_step: str | None
    reanchor_triggered: bool
    pending_handoff_present: bool


@dataclass(frozen=True, slots=True)
class PreparedTurnDispatch:
    """Anchored outbound prompt, attribution sender, and rollback snapshot for `send_message`."""

    composed_message: str
    attribution_sender: str
    snapshot: TurnDispatchAnchorSnapshot


# ------------------------------------------------------------------
# Seat skill and knowledge slice projection
# ------------------------------------------------------------------


def resolve_mounted_skills(
    agent: BaseAgent,
    *,
    requested_names: tuple[str, ...],
) -> tuple[SnapshottedSkill, ...]:
    """Return session skills mounted onto `agent` (empty when disabled or `['none']`)."""
    if not agent.mounts_session_skills:
        return ()
    all_skills = agent.base_workflow.session_skills
    if not all_skills:
        return ()
    if not requested_names:
        return all_skills
    if any(tok.strip().lower() == "none" for tok in requested_names):
        return ()
    requested_set = set(requested_names)
    return tuple(
        skill for skill in all_skills if skill.slug in requested_set or skill.name in requested_set
    )


def resolve_mounted_knowledge_slices(
    agent: BaseAgent,
    *,
    requested_specs: tuple[str, ...],
) -> tuple[tuple[SnapshottedKnowledge, str | None, Path], ...]:
    """Return `(snapshotted_pkg, subtopic, focus_directory)` slices mounted onto `agent`.

    Automatically preserves `general/research-and-learning` meta-knowledge on narrowed seats
    whenever `general` is snapshotted on the session (unless `['none']` was explicitly requested).
    """
    from forersi.workflow_runtimes.knowledge.resolver import parse_knowledge_slice_spec

    if not agent.mounts_session_knowledge:
        return ()
    all_kbs = agent.base_workflow.session_knowledge
    if not all_kbs:
        return ()
    if not requested_specs:
        return tuple((kb, None, kb.directory) for kb in all_kbs)
    if any(tok.strip().lower() == "none" for tok in requested_specs):
        return ()

    slices: list[tuple[SnapshottedKnowledge, str | None, Path]] = []
    seen: set[tuple[str, str | None]] = set()
    effective_specs = list(requested_specs)
    if not any(
        spec.strip().lower() in ("general", "general/research-and-learning")
        for spec in effective_specs
    ):
        effective_specs.append("general/research-and-learning")
    for raw_spec in effective_specs:
        pkg_tok, subtopic = parse_knowledge_slice_spec(raw_spec)
        pkg_low = pkg_tok.lower()
        matched = next(
            (
                kb
                for kb in all_kbs
                if kb.slug == pkg_tok
                or kb.name == pkg_tok
                or kb.slug.lower() == pkg_low
                or kb.name.lower() == pkg_low
            ),
            None,
        )
        if matched is None:
            continue
        if subtopic and not (matched.directory / subtopic).is_dir():
            continue
        key = (matched.slug, subtopic)
        if key in seen:
            continue
        seen.add(key)
        focus_dir = matched.resolve_focus_directory(subtopic) if subtopic else matched.directory
        slices.append((matched, subtopic, focus_dir))
    return tuple(slices)


def build_seat_prompt_knowledge_context(
    agent: BaseAgent,
    base_store: KnowledgeStore,
    *,
    requested_specs: tuple[str, ...],
) -> dict[str, Any]:
    """Build per-seat `knowledge_store`, `mounted_knowledge`, and `mounted_knowledge_slices` context."""
    from forersi.workflow_runtimes.knowledge.store import (
        KnowledgeStore as RuntimeKnowledgeStore,
    )
    from forersi.workflow_runtimes.knowledge.store import (
        list_knowledge_companion_files,
        resolve_sibling_local_overlay_dir,
    )

    slices = agent.mounted_knowledge_slices()
    mounted_kbs = agent.mounted_knowledge()
    if not agent.mounts_session_knowledge:
        scoped_store = RuntimeKnowledgeStore(base_store.session_directory, package_roots=())
    elif not requested_specs:
        scoped_store = base_store
    else:
        snap_root = agent.base_workflow.session_knowledge_root.resolve()
        overlay_roots = tuple(
            root for root in base_store.package_roots if root.resolve().parent != snap_root
        )
        mounted_dirs = tuple(kb.directory for kb in mounted_kbs)
        scoped_store = RuntimeKnowledgeStore(
            base_store.session_directory,
            package_roots=(*overlay_roots, *mounted_dirs),
        )

    shadowed_relpaths = set(scoped_store.shadowed_package_map())
    slice_entries: list[dict[str, Any]] = []
    for kb, sub, focus_dir in slices:
        kb_root_resolved = kb.directory.resolve()
        slice_cards = RuntimeKnowledgeStore(
            scoped_store.session_directory,
            directory=kb_root_resolved,
            package_roots=(),
        ).list_session()
        if sub:
            slice_cards = [entry for entry in slice_cards if entry.category == sub]
        if not slice_cards or (
            shadowed_relpaths
            and all(entry.relative_path in shadowed_relpaths for entry in slice_cards)
        ):
            continue
        comp_files = list_knowledge_companion_files(kb.directory, category=sub)
        overlay_root = resolve_sibling_local_overlay_dir(kb_root_resolved)
        active_comp_files: list[str] = []
        for comp_file in comp_files:
            resolved_comp = comp_file.resolve()
            rel_parts: tuple[str, ...] = ()
            if resolved_comp.is_relative_to(kb_root_resolved):
                rel_parts = resolved_comp.relative_to(kb_root_resolved).parts
                display_path = resolved_comp.relative_to(kb_root_resolved).as_posix()
            else:
                if overlay_root is not None and resolved_comp.is_relative_to(overlay_root):
                    rel_parts = resolved_comp.relative_to(overlay_root).parts
                display_path = resolved_comp.as_posix()
            if len(rel_parts) >= 2 and f"{rel_parts[0]}/{rel_parts[1]}.md" in shadowed_relpaths:
                continue
            active_comp_files.append(display_path)
        rel_comp_files = tuple(active_comp_files[:12])
        slice_entries.append(
            {
                "slug": kb.slug,
                "name": kb.name,
                "subtopic": sub,
                "spec": f"{kb.slug}/{sub}" if sub else kb.slug,
                "directory": kb.directory,
                "focus_directory": focus_dir,
                "index_path": kb.index_path,
                "companion_files": rel_comp_files,
                "companion_total": len(active_comp_files),
            }
        )
    active_slugs = {entry["slug"] for entry in slice_entries}
    active_mounted_kbs = tuple(kb for kb in mounted_kbs if kb.slug in active_slugs)
    out: dict[str, Any] = {
        "knowledge_store": scoped_store,
        "mounted_knowledge": active_mounted_kbs,
        "mounted_knowledge_slices": tuple(slice_entries),
    }
    has_active_inference = any(
        entry["slug"] == "inference" or entry["name"] == "inference" for entry in slice_entries
    )
    had_mounted_inference = any(
        kb.slug == "inference" or kb.name == "inference" for kb in mounted_kbs
    )
    if (
        not agent.mounts_session_knowledge
        or requested_specs
        or (had_mounted_inference and not has_active_inference)
    ):
        inf_dir = next(
            (
                entry["focus_directory"]
                for entry in slice_entries
                if entry["slug"] == "inference" or entry["name"] == "inference"
            ),
            None,
        )
        out["inference_kb_dir"] = inf_dir
    return out


# ------------------------------------------------------------------
# 4D re-anchor paths and operator-intent delivery persistence
# ------------------------------------------------------------------


def resolve_compaction_reanchor_paths(agent: BaseAgent) -> tuple[Path, ...]:
    """Return workflow reference files `agent` may re-read after compaction or rotation.

    Always returns `()` for blind `Checker` roles so derived briefs or author state cards never
    leak into fresh zero-poisoning verification passes. Excludes `shared/operator_intent.md` only
    when active requirements are already inlined verbatim in the active conversation.
    """
    if agent.role_name == "Checker":
        return ()
    full_intent_inlined = bool(
        agent.delivered_operator_intent_blocks
        or agent.last_dispatched_operator_intent_blocks
        or agent.compaction_reanchor_due
        or has_pending_turn1_briefing(agent)
    )
    inlined_intent = (
        (agent.resolve_operator_intent_session_dir() / "shared" / "operator_intent.md").resolve()
        if full_intent_inlined
        else None
    )
    ordered: list[Path] = []
    heritage_file = live_heritage_path(
        agent.base_workflow.session_directory,
        agent.workgroup.workgroup_name,
        agent.agent_name,
    ).resolve()
    if heritage_file.is_file():
        ordered.append(heritage_file)
    reg_path = agent.persistent_register_path()
    if reg_path is not None and reg_path.is_file() and reg_path.resolve() not in ordered:
        ordered.append(reg_path.resolve())
    for path in agent.base_workflow.compaction_reanchor_paths(agent):
        if path.is_file():
            resolved = path.resolve()
            if resolved != inlined_intent and resolved not in ordered:
                ordered.append(resolved)
    return tuple(ordered)


def commit_delivered_operator_intent(agent: BaseAgent) -> None:
    """Latch and persist accepted `OperatorIntentDeliveryState` watermarks on disk."""
    updated = False
    if agent.last_dispatched_operator_intent_digest:
        agent.delivered_operator_intent_digest = agent.last_dispatched_operator_intent_digest
        agent.last_dispatched_operator_intent_digest = ""
        agent.delivered_operator_intent_blocks = agent.last_dispatched_operator_intent_blocks
        agent.last_dispatched_operator_intent_blocks = ()
        if agent.last_dispatched_operator_intent_task_revision > 0:
            agent.delivered_operator_intent_task_revision = (
                agent.last_dispatched_operator_intent_task_revision
            )
        agent.last_dispatched_operator_intent_task_revision = 0
        agent.delivered_operator_intent_seen_notes = (
            agent.last_dispatched_operator_intent_seen_notes
        )
        agent.last_dispatched_operator_intent_seen_notes = ()
        updated = True
    elif agent.last_dispatched_operator_intent_blocks:
        agent.delivered_operator_intent_blocks = agent.last_dispatched_operator_intent_blocks
        agent.last_dispatched_operator_intent_blocks = ()
        updated = True
    if (
        updated
        and agent.delivered_operator_intent_digest
        and not agent.base_workflow.storage_abandoned
    ):
        persist_operator_intent_delivery(
            agent.base_workflow.session_directory,
            agent.workgroup.workgroup_name,
            agent.agent_name,
            delivered_digest=agent.delivered_operator_intent_digest,
            delivered_blocks=agent.delivered_operator_intent_blocks,
            delivered_task_revision=agent.delivered_operator_intent_task_revision,
            seen_note_blocks=agent.delivered_operator_intent_seen_notes,
            conversation_key=agent.observed_conversation_key,
            transcript_files=agent.agent_runtime.conversation_files(),
        )
    agent.commit_delivered_system_prompt_delta()


# ------------------------------------------------------------------
# Queued turn dispatch preparation, rollback, and prompt composition
# ------------------------------------------------------------------


async def prepare_queued_turn_dispatch(
    agent: BaseAgent,
    message: str,
    *,
    pending_inbox: list[InboxMessage],
    resolved_sender: str,
) -> PreparedTurnDispatch:
    """Prepare 4D anchors, intent dedup summaries, and rollback snapshot for a queued turn.

    Called by `BaseAgent.send_message(..., mode="queue")`. Captures every mutated watermark inside
    `TurnDispatchAnchorSnapshot` so `rollback_queued_turn_dispatch` restores identical pre-dispatch
    state on any `BaseException` (including `asyncio.CancelledError`).
    """
    previous_prompt_accepted = agent.agent_runtime.last_prompt_accepted
    previous_dispatched_handoff = agent.last_dispatched_handoff
    previous_dispatched_intent_digest = agent.last_dispatched_operator_intent_digest
    previous_dispatched_intent_blocks = agent.last_dispatched_operator_intent_blocks
    previous_dispatched_intent_task_rev = agent.last_dispatched_operator_intent_task_revision
    previous_dispatched_intent_seen_notes = agent.last_dispatched_operator_intent_seen_notes
    previous_dispatched_system_prompt_digest = agent.last_dispatched_system_prompt_digest
    previous_reanchored_events = agent.last_reanchored_compaction_events
    previous_turns_since_principles_refresh = agent.turns_since_principles_refresh
    previous_last_principles_refresh_step = agent.last_principles_refresh_step
    reanchor_triggered = False
    pending_handoff: str | None = None

    try:
        if (
            proactive_rotation_reason
            := agent.agent_runtime.consume_missing_session_briefing_reason()
        ) is not None:
            agent.clear_prompt_observation_state()
            if agent.role_name != "Checker":
                write_pending_turn1_briefing(
                    agent.base_workflow.workflow_runtime_directory,
                    agent.get_full_name(),
                    kind="boundary",
                    reason=proactive_rotation_reason,
                    role=agent.role_name,
                    planned=False,
                )

        agent.last_dispatched_inbox = pending_inbox
        agent.agent_runtime.last_prompt_accepted = False
        has_saved_conversation = agent.agent_runtime.has_saved_conversation()
        if (
            not agent.delivered_operator_intent_digest
            and has_saved_conversation
            and not has_pending_turn1_briefing(agent)
        ):
            if (
                not agent.model_verified
                and agent.last_observed_prompt_tokens == 0
                and agent.observed_compaction_events == 0
                and agent.observed_call_count == 0
            ):
                agent.base_workflow.hydrate_member_prompt_trace(agent)
            agent.hydrate_operator_intent_delivery_if_needed()

        handoff_already_in_transcript = (
            previous_prompt_accepted and previous_dispatched_handoff and has_saved_conversation
        )
        if not handoff_already_in_transcript:
            pending_handoff = consume_pending_turn1_briefing(
                agent,
                include_core_principles=False,
            )

        was_compacted = agent.compaction_detected_since_last_step
        agent.compaction_detected_since_last_step = False
        reanchor_triggered = (
            was_compacted
            or agent.observed_compaction_events > agent.last_reanchored_compaction_events
        )
        agent.last_reanchored_compaction_events = agent.observed_compaction_events

        intent_session_dir = agent.resolve_operator_intent_session_dir()
        intent_snapshot = read_operator_intent_snapshot(intent_session_dir)
        current_digest = intent_snapshot.digest
        full_intent_text = intent_snapshot.full_text
        active_intent_lines = (
            read_active_operator_intent_lines(
                intent_snapshot.path.parent,
                raw_text=full_intent_text,
            )
            if current_digest
            else []
        )
        expected_intent_body = (
            "\n".join(active_intent_lines).strip() if active_intent_lines else full_intent_text
        )
        is_fresh_turn1 = (
            agent.turns_settled_in_window == 0
            and not agent.delivered_operator_intent_digest
            and agent.last_observed_prompt_tokens == 0
            and agent.observed_call_count == 0
            and not has_saved_conversation
        )
        revision_changed = bool(
            current_digest and current_digest != agent.delivered_operator_intent_digest
        )
        intent_already_in_transcript = (
            previous_prompt_accepted
            and bool(current_digest)
            and previous_dispatched_intent_digest == current_digest
            and has_saved_conversation
        )
        payload_carries_full_intent = bool(expected_intent_body) and (
            expected_intent_body in message
            or (pending_handoff is not None and expected_intent_body in pending_handoff)
        )
        current_intent_blocks = (
            read_operator_intent_block_signatures(full_intent_text) if current_digest else ()
        )
        is_coordinator_seat = bool(
            agent.agent_runtime.operator_chat_owned or agent.role_name == "Coordinator"
        )
        needs_full_intent = is_fresh_turn1 or pending_handoff is not None or reanchor_triggered
        use_compact_summary = (
            not is_coordinator_seat
            and agent.role_name != "Checker"
            and (is_fresh_turn1 or pending_handoff is not None)
            and not reanchor_triggered
        )

        current_task_rev = 0
        current_note_sigs: tuple[str, ...] = ()
        if current_digest:
            from forersi.workflow_runtimes.exploration_pool import task_state

            current_task_rev, _ = task_state.read_latest_task_revision_with_number(
                intent_session_dir
            )
            current_note_sigs = read_operator_intent_note_signatures(full_intent_text)

        intent_context_block = ""
        if (
            current_digest
            and not intent_already_in_transcript
            and not payload_carries_full_intent
            and (needs_full_intent or revision_changed)
        ):
            if not needs_full_intent and agent.delivered_operator_intent_digest:
                (
                    intent_context_block,
                    _,
                    current_intent_blocks,
                ) = format_operator_intent_delta_block(
                    intent_session_dir,
                    delivered_blocks=agent.delivered_operator_intent_blocks,
                    delivered_task_revision=agent.delivered_operator_intent_task_revision,
                    seen_note_blocks=agent.delivered_operator_intent_seen_notes,
                    snapshot=intent_snapshot,
                )
            elif use_compact_summary:
                (
                    intent_context_block,
                    _,
                    current_intent_blocks,
                ) = format_operator_intent_compact_summary_block(
                    intent_session_dir,
                    snapshot=intent_snapshot,
                )
            else:
                intent_context_block, _ = format_operator_intent_context_block(
                    intent_session_dir,
                    snapshot=intent_snapshot,
                )
            agent.last_dispatched_operator_intent_digest = current_digest
            agent.last_dispatched_operator_intent_blocks = current_intent_blocks
            agent.last_dispatched_operator_intent_task_revision = current_task_rev
            agent.last_dispatched_operator_intent_seen_notes = current_note_sigs
        elif current_digest and (intent_already_in_transcript or payload_carries_full_intent):
            agent.last_dispatched_operator_intent_digest = current_digest
            agent.last_dispatched_operator_intent_blocks = current_intent_blocks
            agent.last_dispatched_operator_intent_task_revision = current_task_rev
            agent.last_dispatched_operator_intent_seen_notes = current_note_sigs
        else:
            agent.last_dispatched_operator_intent_digest = ""
            agent.last_dispatched_operator_intent_blocks = ()
            agent.last_dispatched_operator_intent_task_revision = 0
            agent.last_dispatched_operator_intent_seen_notes = ()

        if reanchor_triggered and pending_handoff is None and agent.role_name != "Checker":
            with suppress(OSError, sqlite3.Error, ValueError):
                await asyncio.to_thread(refresh_seat_live_heritage, agent)
        agent.last_dispatched_compaction_reanchor = reanchor_triggered and pending_handoff is None
        agent.last_dispatched_handoff = handoff_already_in_transcript or pending_handoff is not None

        snapshot = TurnDispatchAnchorSnapshot(
            previous_prompt_accepted=previous_prompt_accepted,
            previous_dispatched_handoff=previous_dispatched_handoff,
            previous_dispatched_intent_digest=previous_dispatched_intent_digest,
            previous_dispatched_intent_blocks=previous_dispatched_intent_blocks,
            previous_dispatched_intent_task_rev=previous_dispatched_intent_task_rev,
            previous_dispatched_intent_seen_notes=previous_dispatched_intent_seen_notes,
            previous_dispatched_system_prompt_digest=previous_dispatched_system_prompt_digest,
            previous_reanchored_events=previous_reanchored_events,
            previous_turns_since_principles_refresh=previous_turns_since_principles_refresh,
            previous_last_principles_refresh_step=previous_last_principles_refresh_step,
            reanchor_triggered=reanchor_triggered,
            pending_handoff_present=pending_handoff is not None,
        )
        composed = compose_anchored_turn_prompt(
            agent,
            message,
            pending_handoff=pending_handoff,
            reanchor_triggered=reanchor_triggered,
            intent_context_block=intent_context_block,
            is_fresh_turn1=(is_fresh_turn1 and agent.role_name != "Checker"),
        )
        attribution_sender = resolved_sender
        if pending_inbox:
            inbox_notes = format_bounded_inbox_notes(
                pending_inbox,
                max_bytes=agent.MAX_DRAINED_INBOX_BYTES,
            )
            if inbox_notes:
                composed = f"{inbox_notes}\n\n{composed}"
                first_inbox_sender = str(pending_inbox[0].get("sender") or "").strip()
                if first_inbox_sender and attribution_sender == "workflow":
                    attribution_sender = first_inbox_sender
        return PreparedTurnDispatch(
            composed_message=composed,
            attribution_sender=attribution_sender,
            snapshot=snapshot,
        )
    except BaseException:
        rollback_queued_turn_dispatch(
            agent,
            TurnDispatchAnchorSnapshot(
                previous_prompt_accepted=previous_prompt_accepted,
                previous_dispatched_handoff=previous_dispatched_handoff,
                previous_dispatched_intent_digest=previous_dispatched_intent_digest,
                previous_dispatched_intent_blocks=previous_dispatched_intent_blocks,
                previous_dispatched_intent_task_rev=previous_dispatched_intent_task_rev,
                previous_dispatched_intent_seen_notes=previous_dispatched_intent_seen_notes,
                previous_dispatched_system_prompt_digest=previous_dispatched_system_prompt_digest,
                previous_reanchored_events=previous_reanchored_events,
                previous_turns_since_principles_refresh=previous_turns_since_principles_refresh,
                previous_last_principles_refresh_step=previous_last_principles_refresh_step,
                reanchor_triggered=reanchor_triggered,
                pending_handoff_present=pending_handoff is not None,
            ),
        )
        raise


def rollback_queued_turn_dispatch(
    agent: BaseAgent,
    snapshot: TurnDispatchAnchorSnapshot,
) -> None:
    """Restore every anchor watermark mutated by `prepare_queued_turn_dispatch` on send failure."""
    agent.last_dispatched_inbox = []
    agent.agent_runtime.last_prompt_accepted = snapshot.previous_prompt_accepted
    agent.last_reanchored_compaction_events = snapshot.previous_reanchored_events
    agent.turns_since_principles_refresh = snapshot.previous_turns_since_principles_refresh
    agent.last_principles_refresh_step = snapshot.previous_last_principles_refresh_step
    agent.last_dispatched_compaction_reanchor = False
    agent.last_dispatched_handoff = snapshot.previous_dispatched_handoff
    agent.last_dispatched_operator_intent_digest = snapshot.previous_dispatched_intent_digest
    agent.last_dispatched_operator_intent_blocks = snapshot.previous_dispatched_intent_blocks
    agent.last_dispatched_operator_intent_task_revision = (
        snapshot.previous_dispatched_intent_task_rev
    )
    agent.last_dispatched_operator_intent_seen_notes = (
        snapshot.previous_dispatched_intent_seen_notes
    )
    agent.last_dispatched_system_prompt_digest = snapshot.previous_dispatched_system_prompt_digest
    if snapshot.reanchor_triggered and not snapshot.pending_handoff_present:
        agent.compaction_detected_since_last_step = True


def compose_anchored_turn_prompt(
    agent: BaseAgent,
    message: str,
    *,
    pending_handoff: str | None = None,
    reanchor_triggered: bool = False,
    intent_context_block: str = "",
    is_fresh_turn1: bool = False,
) -> str:
    """Assemble `message` with 4D anchor context, principles check-in, and full working register."""
    composed = message
    if intent_context_block and intent_context_block not in composed:
        composed = f"{intent_context_block}\n\n{composed}"
    if (
        delta_note := agent.pending_system_prompt_delta_for_queued_turn()
    ) and delta_note not in composed:
        composed = f"{delta_note}\n\n{composed}"
    if pending_handoff:
        composed = f"{pending_handoff}\n\n{composed}"
    elif reanchor_triggered:
        reanchor_note = build_agent_compaction_note(agent).strip()
        if reanchor_note:
            composed = f"{reanchor_note}\n\n{composed}"

    refresh_reason = agent.principles_refresh_reason(agent.active_step_name)
    if refresh_reason is not None and agent.role_name != "Checker":
        from forersi.workflow_runtimes.standards import PRINCIPLES_DIR

        core_disk_path = (PRINCIPLES_DIR / "core_principles.j2").resolve()
        agent.turns_since_principles_refresh = 0
        if agent.active_step_name:
            agent.last_principles_refresh_step = agent.active_step_name
        if str(core_disk_path) not in composed:
            lead_clause = (
                "Your conversation just compacted."
                if refresh_reason == "compaction"
                else (
                    "You just transitioned into a new workflow stage."
                    if refresh_reason == "stage_transition"
                    else "Periodic principle check-in after multiple turns in this conversation."
                )
            )
            refresh_cue = (
                f"{lead_clause} Re-read our core principles directly on disk at `{core_disk_path}`, "
                "browse `shared/`, `<session>/knowledge/`, mounted `runtime/knowledge/`, and "
                "`cache/{repos,literature}/` as needed, and state the user's source intent and "
                "governing causal principles aloud in your own plain words in your visible reply "
                "before editing or settling."
            )
            composed = f"{refresh_cue}\n\n{composed}"
    elif agent.active_step_name and not agent.last_principles_refresh_step:
        agent.last_principles_refresh_step = agent.active_step_name

    is_reanchor_or_handoff = bool(pending_handoff is not None or reanchor_triggered)
    is_anchor_turn = bool(is_fresh_turn1 or is_reanchor_or_handoff)
    if is_anchor_turn and agent.role_name != "Checker":
        if agent.agent_runtime.operator_chat_owned or agent.role_name == "Coordinator":
            coord_reg = agent.persistent_register_path()
            if coord_reg is not None and coord_reg.is_file():
                with suppress(OSError, UnicodeDecodeError):
                    reg_text = coord_reg.read_text(encoding="utf-8", errors="replace").strip()
                    if reg_text and reg_text not in composed:
                        composed = f"{composed.rstrip()}\n\n{reg_text}"
        elif agent.workflow_config.WORKING_REGISTER_HEADING not in composed:
            composed = append_working_register_reminder(
                composed,
                agent.base_workflow.session_directory,
                target_session_directory=agent.resolve_operator_intent_session_dir(),
                active_step=agent.active_step_name,
                active_member=agent.get_full_name(),
                compaction_events=agent.observed_compaction_events,
                compaction_reanchor_due=bool(reanchor_triggered),
            )
    return composed


# ------------------------------------------------------------------
# In-flight compaction steers, interactive Coordinator anchors, and store recovery
# ------------------------------------------------------------------


async def maybe_steer_inflight_compaction_or_watermark(
    agent: BaseAgent,
    *,
    last_inflight_compaction_count: int,
    watermark_wrapup_steered: bool,
) -> tuple[int, bool]:
    """Deliver mid-turn compaction re-anchors and post-2-compaction 55% wrap-up steers."""
    if (
        agent.observed_compaction_events > last_inflight_compaction_count
        and agent.role_name != "Checker"
        and not agent.agent_runtime.step_completed
    ):
        target_compactions = agent.observed_compaction_events
        last_inflight_compaction_count = target_compactions
        with suppress(OSError, sqlite3.Error, ValueError):
            await asyncio.to_thread(refresh_seat_live_heritage, agent)
        if not agent.agent_runtime.operator_chat_owned:
            reanchor_notice = (await asyncio.to_thread(build_agent_compaction_note, agent)).strip()
            if reanchor_notice:
                steered_reanchor = False
                with suppress(*TURN_RUNTIME_EXCEPTIONS):
                    await agent.agent_runtime.send_message(
                        reanchor_notice,
                        mode="steer",
                        sender="workflow",
                    )
                    steered_reanchor = True
                if steered_reanchor:
                    agent.last_reanchored_compaction_events = max(
                        agent.last_reanchored_compaction_events,
                        target_compactions,
                    )
                    agent.compaction_detected_since_last_step = False

    if (
        not watermark_wrapup_steered
        and not agent.agent_runtime.operator_chat_owned
        and not agent.agent_runtime.step_completed
    ):
        lifecycle = evaluate_window_lifecycle(
            compaction_events=agent.observed_compaction_events,
            latest_prompt_tokens=agent.last_observed_prompt_tokens,
            auto_compact_tokens=agent.agent_runtime.effective_auto_compact_tokens(),
        )
        if lifecycle.should_recycle:
            watermark_wrapup_steered = True
            wrapup_msg = (
                "Context rotation threshold reached ("
                f"{lifecycle.reason or 'post-compaction rotation'}). "
                "Finish your current verification check and submit the active review "
                "tool now."
                if agent.role_name == "Checker"
                else (
                    "Context rotation threshold reached ("
                    f"{lifecycle.reason or 'post-compaction rotation'}). Finish stabilizing your "
                    "current probe or edit, flush your live working register on disk, "
                    "and submit/checkpoint the active step tool now so we can continue "
                    "losslessly in a fresh successor conversation window."
                )
            )
            with suppress(*TURN_RUNTIME_EXCEPTIONS):
                await agent.agent_runtime.send_message(
                    wrapup_msg,
                    mode="steer",
                    sender="workflow",
                )
    return last_inflight_compaction_count, watermark_wrapup_steered


async def apply_interactive_tool_result_anchors(
    agent: BaseAgent,
    *,
    tool_name: str,
    folded_result: dict[str, object],
) -> dict[str, object]:
    """Attach uncapped 4D re-anchor and 55% rotation notices onto interactive Coordinator tool replies."""
    if not agent.agent_runtime.operator_chat_owned or tool_name == "rotate_coordinator_session":
        return folded_result
    with suppress(OSError, ValueError, sqlite3.Error):
        await agent.base_workflow.record_member_turn_usage_async(agent)

    was_compacted = agent.compaction_detected_since_last_step
    agent.compaction_detected_since_last_step = False
    if was_compacted or agent.observed_compaction_events > agent.last_reanchored_compaction_events:
        agent.last_reanchored_compaction_events = agent.observed_compaction_events
        with suppress(OSError, sqlite3.Error, ValueError):
            await asyncio.to_thread(refresh_seat_live_heritage, agent)
        reanchor_payload = await asyncio.to_thread(
            _build_interactive_compaction_reanchor_payload, agent
        )
        if reanchor_payload:
            folded_result = {
                **folded_result,
                "context_reanchor_notice": reanchor_payload,
            }

    rotation_reason = agent.evaluate_window_lifecycle_decision().reason
    if rotation_reason is not None and not getattr(agent, "operator_rotation_requested", False):
        folded_result = {
            **folded_result,
            "context_rotation_notice": (
                f"Heads-up ({rotation_reason}): your Coordinator conversation has "
                "reached its post-compaction rotation threshold. After answering "
                "the user's current request, ask naturally in one plain sentence "
                "whether they would like to refresh the Coordinator conversation now "
                "(preserving all verbatim user prompts, recent visible dialogue, and "
                "live ledgers), and call `rotate_coordinator_session` once they agree."
            ),
        }
    return folded_result


def _build_interactive_compaction_reanchor_payload(agent: BaseAgent) -> str:
    """Assemble uncapped 4D re-anchor context (`operator_intent.md`, heritage, register) for Coordinator."""
    intent_session_dir = agent.resolve_operator_intent_session_dir()
    intent_snapshot = read_operator_intent_snapshot(intent_session_dir)
    current_digest = intent_snapshot.digest
    full_intent_text = intent_snapshot.full_text
    intent_block = ""
    if current_digest:
        from forersi.workflow_runtimes.exploration_pool import task_state

        intent_block, _ = format_operator_intent_context_block(
            intent_session_dir,
            snapshot=intent_snapshot,
        )
        current_task_rev, _ = task_state.read_latest_task_revision_with_number(intent_session_dir)
        agent.last_dispatched_operator_intent_digest = current_digest
        agent.last_dispatched_operator_intent_blocks = read_operator_intent_block_signatures(
            full_intent_text
        )
        agent.last_dispatched_operator_intent_task_revision = current_task_rev
        agent.last_dispatched_operator_intent_seen_notes = read_operator_intent_note_signatures(
            full_intent_text
        )
        commit_delivered_operator_intent(agent)
    compaction_note = build_agent_compaction_note(agent).strip()
    reg_text = ""
    reg_path = agent.persistent_register_path()
    if reg_path is not None and reg_path.is_file():
        with suppress(OSError, UnicodeDecodeError):
            reg_text = reg_path.read_text(encoding="utf-8", errors="replace").strip()
    return "\n\n".join(part for part in (intent_block, compaction_note, reg_text) if part)
