# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `sidecar-knowledge-live` workflow for non-blocking live wiki curation and external scouting."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Sequence
from contextlib import suppress
from pathlib import Path
from typing import ClassVar

from pydantic import Field

from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.exploration_pool import (
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
    ExplorationItem,
    ExplorationPool,
)
from forersi.workflow_runtimes.knowledge.shared_docs import (
    TARGET_PROFILE_FILENAME,
    probe_network_reachability,
    resolve_session_brief_path,
)
from forersi.workflow_runtimes.monitoring.session_snapshot import resolve_cache_subdirs
from forersi.workflow_runtimes.types import WorkflowState
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

from ..agents import (
    KnowledgeAgent,
    KnowledgeCheckpointBase,
    KnowledgeTurnOutcome,
    KnowledgeWorkflowBase,
    collect_primary_node_coordinates,
)
from . import COMMON_PROMPTS_DIR, PROMPTS_DIR

__all__ = [
    "DEFAULT_LIVE_KNOWLEDGE_INTERVAL_SECONDS",
    "SidecarKnowledgeLiveCheckpoint",
    "SidecarKnowledgeLiveWorkflow",
    "count_settled_nodes",
    "has_settled_baseline",
    "normalize_focus_note",
]

DEFAULT_LIVE_KNOWLEDGE_INTERVAL_SECONDS = 900.0


class SidecarKnowledgeLiveCheckpoint(KnowledgeCheckpointBase):
    """Durable checkpoint persisted at `<sidecar>/runtime/workflow/checkpoint.json`."""

    opening_pioneer_done: bool = False
    last_seen_settled_count: int = 0
    last_turn_epoch: float = 0.0
    pending_focuses: list[str] = Field(default_factory=list)


def normalize_focus_note(raw_focus: str | None) -> str:
    """Collapse whitespace on an explicit colleague or Watchdog focus note."""
    if not raw_focus:
        return ""
    return " ".join(str(raw_focus).strip().split())


def has_settled_baseline(items: Sequence[ExplorationItem]) -> bool:
    """Return `True` once `#0` baseline has produced measured results or settled."""
    for item in items:
        if (item.exploration_id or "").strip() == BASELINE_ID and (
            item.status in ("mature", "reference", "retired") or bool(item.measurements)
        ):
            return True
    return False


def count_settled_nodes(items: Sequence[ExplorationItem]) -> int:
    """Count non-baseline settled nodes produced in the active session (excluding `--reference` imports)."""
    return sum(
        1
        for item in items
        if (eid := (item.exploration_id or "").strip())
        and eid != BASELINE_ID
        and item.reused_from is None
        and item.status in ("mature", "reference", "retired")
    )


class SidecarKnowledgeLiveWorkflow(
    KnowledgeWorkflowBase[SidecarKnowledgeLiveCheckpoint, KnowledgeAgent]
):
    """Curate `<session>/knowledge/` asynchronously as the sole writer with private-draft atomic publish.

    Non-blocking lifecycle:
        `#0` baseline produces results --> async opening pioneer turn (1-3 high-leverage cards)
            --> rest at 0 tokens until gentle periodic timer (with new progress) or direct
                teammate/`Watchdog`/`Coordinator` message
            --> inspect primary workspaces/`artifacts/`/transcripts/`cache/` first, scout external
                blind spots, send 1-line tips to relevant explorers when warranted, edit private
                `draft/` workspace (merge/rewrite/retire first), atomically publish & clear shadows
            --> unified 2-compaction 55% lossless rotation via `rotate_lead_if_needed`
    """

    workflow_name = "sidecar-knowledge-live"
    prompts_dirs: ClassVar[tuple[Path, ...]] = (PROMPTS_DIR, COMMON_PROMPTS_DIR)
    checkpoint_cls = SidecarKnowledgeLiveCheckpoint
    session_concluded_reason = "Live knowledge curation concluded."

    def __init__(
        self,
        config: WorkflowConfig,
        session_directory: Path,
        *,
        cache_directory: Path | None = None,
    ) -> None:
        super().__init__(config, session_directory, cache_directory=cache_directory)
        self.active_workspace_id = ""
        self.attached_ready = asyncio.Event()
        self.attached_close_event = asyncio.Event()
        self.on_operator_interrupt: Callable[[], None] | None = None

    def notify_operator_interrupt(self) -> None:
        """Wake standalone polling or forward attached messages/steers to `AttachedKnowledgeLiveSidecar`."""
        super().notify_operator_interrupt()
        if self.on_operator_interrupt is not None:
            self.on_operator_interrupt()

    def enqueue_focus(self, focus: str) -> bool:
        """Persist an explicit colleague or Watchdog focus note if not already queued."""
        cleaned = normalize_focus_note(focus)
        if not cleaned:
            return False
        if cleaned not in self.checkpoint.pending_focuses:
            self.checkpoint.pending_focuses.append(cleaned)
            self.save_checkpoint()
        return True

    async def run_lead_subflow(self, workspace_id: str) -> None:
        """Serve attached parent wakes, or monitor a `--reference` session standalone."""
        self.active_workspace_id = workspace_id
        if self.attached_parent is not None:
            self.attached_ready.set()
            await self.wait_for_first_signal(
                self.attached_close_event.wait(),
                self.stop_requested.wait(),
                self.task.wait_for_stop(),
            )
            return

        target_dir = self.resolve_target_session_dir()
        db_file = target_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME
        ran_after_stop = False
        while (
            not self.shutting_down
            and not self.stop_requested.is_set()
            and not self.task.should_stop
        ):
            self.operator_interrupt.clear()
            rec = WorkflowRunner.read_workflow_session(target_dir)
            target_live = isinstance(rec, dict) and rec.get("state") == WorkflowState.RUNNING.value
            items: list[ExplorationItem] = []
            if db_file.is_file():
                items = await asyncio.to_thread(
                    lambda: ExplorationPool(target_dir, read_only=True).list()
                )
            settled_count = count_settled_nodes(items)
            has_message = self.has_pending_lead_wakeup() or bool(self.checkpoint.pending_focuses)
            opening_due = not self.checkpoint.opening_pioneer_done and (
                has_settled_baseline(items) or not target_live
            )
            periodic_due = (
                self.checkpoint.opening_pioneer_done
                and settled_count > self.checkpoint.last_seen_settled_count
                and (
                    not target_live
                    or (time.time() - self.checkpoint.last_turn_epoch)
                    >= DEFAULT_LIVE_KNOWLEDGE_INTERVAL_SECONDS
                )
            )
            resumed_draft_due = self.has_unfinished_draft()
            if has_message or resumed_draft_due or opening_due or periodic_due:
                wake_reason = (
                    "teammate_or_watchdog_message"
                    if has_message
                    else (
                        "resumed_unfinished_draft"
                        if resumed_draft_due
                        else (
                            "opening_pioneer_after_baseline"
                            if opening_due
                            else "periodic_curation"
                        )
                    )
                )
                await self.curate_live_turn(
                    workspace_id,
                    wake_reason=wake_reason,
                    focuses=tuple(self.checkpoint.pending_focuses),
                    settled_count=settled_count,
                )
                if not target_live:
                    ran_after_stop = True
                    return
                continue
            if not target_live:
                if ran_after_stop or self.checkpoint.curation_turn_number > 0:
                    return
                await self.curate_live_turn(
                    workspace_id,
                    wake_reason="standalone_reference_pass",
                    focuses=tuple(self.checkpoint.pending_focuses),
                    settled_count=settled_count,
                )
                return
            with suppress(TimeoutError):
                await asyncio.wait_for(
                    self.wait_for_first_signal(
                        self.operator_interrupt.wait(),
                        self.stop_requested.wait(),
                        self.task.wait_for_stop(),
                    ),
                    timeout=min(30.0, DEFAULT_LIVE_KNOWLEDGE_INTERVAL_SECONDS),
                )

    async def curate_live_turn(
        self,
        workspace_id: str,
        *,
        wake_reason: str = "periodic_curation",
        focuses: Sequence[str] = (),
        settled_count: int = 0,
        network_reachability: str | None = None,
    ) -> KnowledgeTurnOutcome:
        """Execute one live `knowledge-1` turn inside the private draft workspace and publish atomically."""
        target_session = self.resolve_target_session_dir()
        clean_net = (network_reachability or "").strip()
        net_state = clean_net or await asyncio.to_thread(probe_network_reachability)
        lit_dir, repos_dir = resolve_cache_subdirs(target_session)
        primary_lines, record_lines = await asyncio.to_thread(
            collect_primary_node_coordinates,
            target_session,
        )
        teammates = self.active_teammate_names()
        clean_focuses = [foc for raw in focuses if (foc := normalize_focus_note(raw))]

        agent = await self.ensure_lead_member(workspace_id)
        if await self.rotate_lead_if_needed(agent):
            agent = await self.ensure_lead_member(workspace_id)
        consumed_wake_reasons = set(self.checkpoint.pending_wake_reasons)

        register_lines = [
            f"- Wake reason: `{wake_reason}`",
            f"- Settled empirical nodes seen: `{settled_count}` (previous turn: `{self.checkpoint.last_seen_settled_count}`)",
            f"- Raw transcripts directory: `{(target_session / 'runtime' / 'harnesses').resolve()}`",
        ]
        if clean_focuses:
            register_lines.append("- Focus notes: " + " | ".join(clean_focuses))

        outcome = await self.execute_knowledge_turn(
            agent,
            template_name="knowledge/curate_batch.j2",
            prompt_context={
                "wake_reason": wake_reason,
                "is_opening_pioneer": wake_reason == "opening_pioneer_after_baseline",
                "focus_notes": clean_focuses,
                "network_reachability": net_state,
                "literature_cache_dir": lit_dir.resolve(),
                "repos_cache_dir": repos_dir.resolve(),
                "transcripts_dir": (target_session / "runtime" / "harnesses").resolve(),
                "primary_node_lines": primary_lines,
                "record_claim_lines": record_lines,
                "active_teammates": teammates,
                "target_profile_exists": resolve_session_brief_path(
                    target_session, TARGET_PROFILE_FILENAME
                ).is_file(),
            },
            register_lines=tuple(register_lines),
        )

        async with self._steering_lock:
            self.checkpoint.pending_wake_reasons = [
                r for r in self.checkpoint.pending_wake_reasons if r not in consumed_wake_reasons
            ]
            # Keep wakeup armed if a teammate/Watchdog message arrived in inbox mid-turn.
            if (
                self.has_pending_lead_wakeup(agent)
                and "team_message_received" not in self.checkpoint.pending_wake_reasons
            ):
                lead_group = self.workgroups.workgroups_by_name.get(self.lead_workgroup_name)
                if agent.inbox or (lead_group is not None and lead_group.saved_inboxes):
                    self.checkpoint.pending_wake_reasons.append("team_message_received")
            self.checkpoint.opening_pioneer_done = True
            self.checkpoint.last_seen_settled_count = max(
                self.checkpoint.last_seen_settled_count,
                settled_count,
            )
            self.checkpoint.last_turn_epoch = time.time()
            if clean_focuses:
                consumed = set(clean_focuses)
                self.checkpoint.pending_focuses = [
                    foc
                    for foc in self.checkpoint.pending_focuses
                    if normalize_focus_note(foc) not in consumed
                ]
            self.save_checkpoint()

        await self.rotate_lead_if_needed(agent)
        return outcome
