# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `sidecar-knowledge-live` workflow for dual-duty empirical curation and bounded blind-spot scouting."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from loguru import logger
from pydantic import Field

from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.exploration_pool import (
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
    ExplorationItem,
    ExplorationPool,
    compute_settled_since_primary_advance,
    count_trailing_closed_door_candidates,
    resolve_item_knowledge_refs,
)
from forersi.workflow_runtimes.exploration_pool.task_state import (
    read_no_external_benchmarks_confirmed,
    read_reference_landmarks,
    resolve_exploration_cadence_policy,
)
from forersi.workflow_runtimes.handoffs.turn_errors import AgentTurnError
from forersi.workflow_runtimes.knowledge.shared_docs import (
    list_cached_corpus_entries,
    probe_network_reachability,
    resolve_scoped_cache_namespace,
)
from forersi.workflow_runtimes.monitoring.budget_pacing import (
    ProportionalPacingSnapshot,
    resolve_session_proportional_pacing,
    resolve_session_workflow_and_external_refs,
)
from forersi.workflow_runtimes.monitoring.telemetry_snapshot import (
    resolve_cache_subdirs,
    summarize_full_evaluation_durations,
)
from forersi.workflow_runtimes.runtime.subworkflows import read_persisted_session_references
from forersi.workflow_runtimes.runtime.workflow_runner import WorkflowRunner
from forersi.workflow_runtimes.types import WorkflowState
from forersi.workflow_runtimes.workspaces.provisioning import is_populated_checkout_directory

from ..agents import (
    KnowledgeAgent,
    KnowledgeCheckpointBase,
    KnowledgeTurnOutcome,
    KnowledgeWorkflowBase,
)
from ..dossier import collect_settled_empirical_node_ids, write_empirical_dossier
from . import COMMON_PROMPTS_DIR, PROMPTS_DIR

__all__ = [
    "OPENING_PROFILE_SCOUT_SIGNATURE",
    "ProactiveScoutPlan",
    "SidecarKnowledgeLiveCheckpoint",
    "SidecarKnowledgeLiveWorkflow",
    "evaluate_proactive_scout_plan",
    "normalize_scout_focus",
    "scout_focus_signature",
]


class SidecarKnowledgeLiveCheckpoint(KnowledgeCheckpointBase):
    """Durable checkpoint persisted at `<sidecar>/runtime/workflow/checkpoint.json`."""

    processed_node_ids: list[str] = Field(default_factory=list)
    scouted_trigger_signatures: list[str] = Field(default_factory=list)
    pending_scout_focuses: list[str] = Field(default_factory=list)
    failed_node_attempts: dict[str, int] = Field(default_factory=dict)


OPENING_PROFILE_SCOUT_SIGNATURE = "opening_profile"


@dataclass(frozen=True, slots=True)
class ProactiveScoutPlan:
    """Bounded, signature-deduplicated proactive blind-spot scouting plan for one live turn."""

    trigger_signatures: tuple[str, ...] = ()
    trigger_descriptions: tuple[str, ...] = ()
    explicit_focuses: tuple[str, ...] = ()

    @property
    def should_scout(self) -> bool:
        """Return `True` when at least one deduplicated proactive scouting trigger is due."""
        return bool(self.trigger_signatures)


_MAX_UNAPPROVED_CURATION_ATTEMPTS = 2
_MAX_CONSECUTIVE_TURN_FAULTS = 3
_FAULT_BACKOFF_BASE_SECONDS = 15.0
_FAULT_BACKOFF_MAX_SECONDS = 300.0


class SidecarKnowledgeLiveWorkflow(
    KnowledgeWorkflowBase[SidecarKnowledgeLiveCheckpoint, KnowledgeAgent]
):
    """Curate `<session>/knowledge/` from empirical settlements and bounded non-blocking scouting.

    Dual-duty background flow (100% asynchronous, zero hardware lease claims, zero Explorer lock wait):
        event wake (opening profile/source readiness | node settlement | impasse | explicit scout focus)
            --> inspect unprocessed settled nodes (`processed_node_ids`) & `evaluate_proactive_scout_plan`
            --> [neither empirical batch nor deduplicated scout due] --> rest at 0 tokens (`SLEEPING`)
            +-> [batch and/or scout due] --> `curate_live_turn` (unified single turn)
                                            --> seed private `staging_knowledge/` (0ms dirty read on live tree)
                                            --> `knowledge-1` + `<15s` probe -> latch `pending_review`
                                            --> zero-context `sidecar-checker` blind review (whole-batch or per-card)
                                            --> `mirror_knowledge_tree()` atomic publish -> latch watermarks
                                            --> refresh `<session>/knowledge/index.md` & `frontier_brief.md`
    """

    workflow_name = "sidecar-knowledge-live"
    prompts_dirs: ClassVar[tuple[Path, ...]] = (PROMPTS_DIR, COMMON_PROMPTS_DIR)
    checkpoint_cls = SidecarKnowledgeLiveCheckpoint
    knowledge_review_mode = "live"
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
        """Wake standalone polling or forward attached steering interrupts to `AttachedKnowledgeLiveSidecar`."""
        super().notify_operator_interrupt()
        if self.on_operator_interrupt is not None:
            self.on_operator_interrupt()

    def enqueue_scout_focus(self, focus: str) -> bool:
        """Persist an explicit blind-spot scouting focus if not already pending or completed."""
        cleaned = normalize_scout_focus(focus)
        if not cleaned:
            return False
        sig = scout_focus_signature(cleaned)
        if sig in self.checkpoint.scouted_trigger_signatures:
            return False
        if cleaned not in self.checkpoint.pending_scout_focuses:
            self.checkpoint.pending_scout_focuses.append(cleaned)
            self.save_checkpoint()
        return True

    async def _settle_live_turn_checkpoint(
        self,
        *,
        batch_node_ids: Sequence[str],
        scout_trigger_signatures: Sequence[str],
        scout_explicit_focuses: Sequence[str],
        approved: bool,
    ) -> None:
        """Persist `processed_node_ids`, `scouted_trigger_signatures`, and consumed focuses."""
        async with self._steering_lock:
            self.checkpoint.pending_wake_reasons.clear()
            seen_nodes = set(self.checkpoint.processed_node_ids)
            if approved:
                for nid in batch_node_ids:
                    self.checkpoint.failed_node_attempts.pop(nid, None)
                    if nid not in seen_nodes:
                        self.checkpoint.processed_node_ids.append(nid)
                        seen_nodes.add(nid)
            else:
                for nid in batch_node_ids:
                    attempts = self.checkpoint.failed_node_attempts.get(nid, 0) + 1
                    if attempts >= _MAX_UNAPPROVED_CURATION_ATTEMPTS:
                        self.checkpoint.failed_node_attempts.pop(nid, None)
                        if nid not in seen_nodes:
                            self.checkpoint.processed_node_ids.append(nid)
                            seen_nodes.add(nid)
                        logger.warning(
                            "Advancing live knowledge watermark past #{} after {} unapproved curation attempts.",
                            nid,
                            attempts,
                        )
                    else:
                        self.checkpoint.failed_node_attempts[nid] = attempts

            seen_sigs = set(self.checkpoint.scouted_trigger_signatures)
            for sig in scout_trigger_signatures:
                if sig not in seen_sigs:
                    self.checkpoint.scouted_trigger_signatures.append(sig)
                    seen_sigs.add(sig)

            if scout_explicit_focuses:
                consumed = {normalize_scout_focus(foc) for foc in scout_explicit_focuses}
                self.checkpoint.pending_scout_focuses = [
                    foc
                    for foc in self.checkpoint.pending_scout_focuses
                    if normalize_scout_focus(foc) not in consumed
                ]
            self.save_checkpoint()

    async def resume_pending_live_review(
        self,
        workspace_id: str | None = None,
    ) -> KnowledgeTurnOutcome | None:
        """Finish any interrupted precheck-validated blind review via the unified rework/publish loop."""
        resumed = await self.resume_pending_blind_review(
            workspace_id=(workspace_id if workspace_id is not None else self.active_workspace_id),
        )
        if resumed is None:
            return None
        staged_state, outcome = resumed
        await self._settle_live_turn_checkpoint(
            batch_node_ids=staged_state.batch_node_ids,
            scout_trigger_signatures=staged_state.scout_trigger_signatures,
            scout_explicit_focuses=staged_state.scout_explicit_focuses,
            approved=outcome.approved,
        )
        return outcome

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
        last_unapproved_batch: tuple[str, ...] = ()
        fault_counts: dict[tuple[object, ...], int] = {}
        exhausted_fault_keys: set[tuple[object, ...]] = set()
        consecutive_faults = 0
        saw_target_stopped = False
        while (
            not self.shutting_down
            and not self.stop_requested.is_set()
            and not self.task.should_stop
        ):
            self.operator_interrupt.clear()
            rec = WorkflowRunner.read_workflow_session(target_dir)
            target_live = isinstance(rec, dict) and rec.get("state") == WorkflowState.RUNNING.value

            # Stage: resume any precheck-validated `staging_state.json` (`status="pending_review"`)
            # under the same backoff and circuit-breaker guard before scheduling new authoring turns.
            steering_feedback = (self.checkpoint.pending_feedback or "").strip()
            wake_reasons_key = tuple(self.checkpoint.pending_wake_reasons)
            staged_state = await asyncio.to_thread(self.read_staged_state)
            if staged_state is not None and staged_state.status == "pending_review":
                review_trigger_key: tuple[object, ...] = (
                    "pending_review",
                    staged_state.base_tree_digest,
                    tuple(staged_state.changed_files),
                    steering_feedback,
                    wake_reasons_key,
                )
                if review_trigger_key in exhausted_fault_keys:
                    if not target_live:
                        return
                    with suppress(TimeoutError):
                        await asyncio.wait_for(
                            self.wait_for_first_signal(
                                self.operator_interrupt.wait(),
                                self.stop_requested.wait(),
                                self.task.wait_for_stop(),
                            ),
                            timeout=2.0,
                        )
                    continue
                saw_target_stopped = False
                try:
                    resumed_outcome = await self.resume_pending_live_review(workspace_id)
                except (TimeoutError, AgentTurnError) as err:
                    consecutive_faults += 1
                    attempts = max(
                        fault_counts.get(review_trigger_key, 0) + 1,
                        consecutive_faults,
                    )
                    fault_counts[review_trigger_key] = attempts
                    if not target_live:
                        logger.warning(
                            "Standalone sidecar-knowledge-live stopping after pending review "
                            "fault while target session is not live: {}",
                            err,
                        )
                        return
                    if attempts >= _MAX_CONSECUTIVE_TURN_FAULTS:
                        exhausted_fault_keys.add(review_trigger_key)
                        logger.warning(
                            "Standalone sidecar-knowledge-live tripping circuit breaker after "
                            "{} consecutive pending-review faults; waiting for new events or "
                            "operator steering: {}",
                            attempts,
                            err,
                        )
                        continue
                    backoff_s = min(
                        _FAULT_BACKOFF_MAX_SECONDS,
                        _FAULT_BACKOFF_BASE_SECONDS * (2 ** (consecutive_faults - 1)),
                    )
                    logger.warning(
                        "Standalone sidecar-knowledge-live isolated transient pending-review "
                        "fault (attempt {}/{}); preserving staged review state and backing "
                        "off {:.0f}s before retry: {}",
                        attempts,
                        _MAX_CONSECUTIVE_TURN_FAULTS,
                        backoff_s,
                        err,
                    )
                    with suppress(TimeoutError):
                        await asyncio.wait_for(
                            self.wait_for_first_signal(
                                self.operator_interrupt.wait(),
                                self.stop_requested.wait(),
                                self.task.wait_for_stop(),
                            ),
                            timeout=backoff_s,
                        )
                    continue
                consecutive_faults = 0
                fault_counts.clear()
                exhausted_fault_keys.clear()
                if resumed_outcome is not None:
                    if not resumed_outcome.approved and staged_state.batch_node_ids:
                        last_unapproved_batch = tuple(staged_state.batch_node_ids)
                    elif resumed_outcome.approved:
                        last_unapproved_batch = ()
                    continue

            items: list[ExplorationItem] = []
            if db_file.is_file():
                items = await asyncio.to_thread(
                    lambda: ExplorationPool(target_dir, read_only=True).list()
                )
            settled_ids = collect_settled_empirical_node_ids(items)
            if (
                items
                and not settled_ids
                and not target_live
                and self.checkpoint.curation_turn_number == 0
                and not self.checkpoint.processed_node_ids
            ):
                settled_ids = collect_settled_empirical_node_ids(items, include_reused=True)
            unprocessed = [
                nid for nid in settled_ids if nid not in set(self.checkpoint.processed_node_ids)
            ]
            cadence = resolve_exploration_cadence_policy(
                target_dir if target_dir.is_dir() else self.session_directory
            )
            interval = cadence.knowledge_curation_interval
            has_steering = bool(
                steering_feedback or "team_message_received" in wake_reasons_key
            )
            has_pending_draft = bool(
                staged_state is not None and staged_state.status == "drafting"
            )
            net_state = await asyncio.to_thread(probe_network_reachability)
            scout_plan = await asyncio.to_thread(
                evaluate_proactive_scout_plan,
                target_session_dir=target_dir,
                items=items,
                interval=interval,
                impasse_streak=cadence.impasse_restudy_streak,
                network_reachability=net_state,
                scouted_signatures=self.checkpoint.scouted_trigger_signatures,
                pending_focuses=self.checkpoint.pending_scout_focuses,
                curation_turn_number=self.checkpoint.curation_turn_number,
                processed_node_ids=self.checkpoint.processed_node_ids,
                allow_automatic_triggers=target_live,
            )
            unprocessed_key = tuple(unprocessed)
            items_by_id = {
                eid: item for item in items if (eid := (item.exploration_id or "").strip())
            }
            has_disproved_knowledge_ref = any(
                is_disproved
                for nid in unprocessed
                if (item := items_by_id.get(nid)) is not None
                for _, is_disproved in resolve_item_knowledge_refs(item)
            )
            batch_due = (
                bool(unprocessed)
                and unprocessed_key != last_unapproved_batch
                and (
                    has_disproved_knowledge_ref
                    or (interval > 0 and (len(unprocessed) >= interval or not target_live))
                )
            )
            has_primary_trigger = batch_due or scout_plan.should_scout or has_steering
            trigger_key: tuple[object, ...] = (
                (
                    unprocessed_key if batch_due else (),
                    scout_plan.trigger_signatures,
                    steering_feedback,
                    wake_reasons_key,
                )
                if has_primary_trigger
                else ("pending_draft",)
            )
            work_due = has_primary_trigger or has_pending_draft
            if work_due and trigger_key not in exhausted_fault_keys:
                saw_target_stopped = False
                try:
                    outcome = await self.curate_live_turn(
                        workspace_id,
                        batch_node_ids=(
                            unprocessed
                            if (
                                batch_due
                                or (bool(unprocessed) and unprocessed_key != last_unapproved_batch)
                            )
                            else ()
                        ),
                        scout_plan=scout_plan,
                        network_reachability=net_state,
                    )
                except (TimeoutError, AgentTurnError) as err:
                    consecutive_faults += 1
                    attempts = max(fault_counts.get(trigger_key, 0) + 1, consecutive_faults)
                    fault_counts[trigger_key] = attempts
                    if not target_live:
                        logger.warning(
                            "Standalone sidecar-knowledge-live stopping after curation fault while "
                            "target session is not live: {}",
                            err,
                        )
                        return
                    if attempts >= _MAX_CONSECUTIVE_TURN_FAULTS:
                        exhausted_fault_keys.add(trigger_key)
                        logger.warning(
                            "Standalone sidecar-knowledge-live tripping circuit breaker after {} "
                            "consecutive curation faults on the same trigger; waiting for new "
                            "settled nodes or operator steering: {}",
                            attempts,
                            err,
                        )
                        continue
                    backoff_s = min(
                        _FAULT_BACKOFF_MAX_SECONDS,
                        _FAULT_BACKOFF_BASE_SECONDS * (2 ** (consecutive_faults - 1)),
                    )
                    logger.warning(
                        "Standalone sidecar-knowledge-live isolated transient curation/review "
                        "fault (attempt {}/{}); preserving draft/review state and backing off "
                        "{:.0f}s before retry: {}",
                        attempts,
                        _MAX_CONSECUTIVE_TURN_FAULTS,
                        backoff_s,
                        err,
                    )
                    with suppress(TimeoutError):
                        await asyncio.wait_for(
                            self.wait_for_first_signal(
                                self.operator_interrupt.wait(),
                                self.stop_requested.wait(),
                                self.task.wait_for_stop(),
                            ),
                            timeout=backoff_s,
                        )
                    continue
                consecutive_faults = 0
                fault_counts.clear()
                exhausted_fault_keys.clear()
                last_unapproved_batch = () if outcome.approved else unprocessed_key
                if outcome.approved or scout_plan.should_scout or not target_live:
                    continue
            if not target_live:
                if saw_target_stopped:
                    return
                saw_target_stopped = True
                continue
            saw_target_stopped = False
            with suppress(TimeoutError):
                await asyncio.wait_for(
                    self.wait_for_first_signal(
                        self.operator_interrupt.wait(),
                        self.stop_requested.wait(),
                        self.task.wait_for_stop(),
                    ),
                    timeout=2.0,
                )

    async def curate_live_turn(
        self,
        workspace_id: str,
        *,
        batch_node_ids: Sequence[str] = (),
        scout_plan: ProactiveScoutPlan | None = None,
        network_reachability: str | None = None,
        pacing: ProportionalPacingSnapshot | None = None,
    ) -> KnowledgeTurnOutcome:
        """Execute one unified `knowledge-1` + `sidecar-checker` turn for batch curation and/or scouting.

        Called by `AttachedKnowledgeLiveSidecar.maybe_curate` and standalone `run_lead_subflow`.
        Combines due empirical settlements (`batch_node_ids`) and bounded blind-spot scouting
        (`scout_plan`) into a single non-blocking turn, advancing `processed_node_ids` strictly on
        approval while always latching `scouted_trigger_signatures` so rejected or no-op scouts
        never loop.
        """
        clean_batch = [nid.strip() for nid in batch_node_ids if nid.strip()]
        active_scout = scout_plan or ProactiveScoutPlan()
        target_session = self.resolve_target_session_dir()
        target_kb_dir = self.resolve_target_knowledge_dir()
        clean_net = (network_reachability or "").strip()
        net_state = clean_net or await asyncio.to_thread(probe_network_reachability)
        target_profile_exists = (target_session / "shared" / "target_profile.md").is_file()
        dossier_file = (
            self.workflow_runtime_directory
            / "dossiers"
            / f"live-turn-{self.checkpoint.curation_turn_number + 1:03d}.md"
        )
        dossier_path, evidence_paths = await asyncio.to_thread(
            write_empirical_dossier,
            dossier_file,
            target_sessions=(target_session,),
            target_knowledge_dir=target_kb_dir,
            focus_node_ids=clean_batch,
            processed_node_ids=tuple(self.checkpoint.processed_node_ids),
            scout_triggers=active_scout.trigger_descriptions,
            scout_focuses=active_scout.explicit_focuses,
            mode_label="live",
        )
        lit_dir, repos_dir = resolve_cache_subdirs(target_session)
        merged_evidence = list(evidence_paths)
        for cache_dir in (
            self.shared_cache.literature_dir,
            self.shared_cache.repos_dir,
            lit_dir,
            repos_dir,
        ):
            resolved_cache = cache_dir.resolve()
            if resolved_cache not in merged_evidence:
                merged_evidence.append(resolved_cache)

        register_lines: list[str] = []
        if clean_batch:
            register_lines.append(
                f"- Newly settled empirical batch: {', '.join(f'`#{n}`' for n in clean_batch)}"
            )
        if active_scout.should_scout:
            register_lines.append(
                "- Active proactive scouting triggers: "
                + "; ".join(active_scout.trigger_descriptions)
            )
        if active_scout.explicit_focuses:
            register_lines.append(
                "- Requested blind-spot focus: " + " | ".join(active_scout.explicit_focuses)
            )
        if not register_lines:
            register_lines.append(
                "- Newly settled empirical batch: none (operator-steered curation pass)"
            )
        register_lines.extend(
            (
                f"- Previously processed empirical nodes: `{len(self.checkpoint.processed_node_ids)}`",
                f"- Dossier on disk: `{dossier_path}`",
            )
        )

        agent = await self.ensure_lead_member(workspace_id)
        if await self.rotate_lead_if_needed(agent):
            agent = await self.ensure_lead_member(workspace_id)
        effective_pacing = (
            pacing
            if pacing is not None
            else await asyncio.to_thread(resolve_session_proportional_pacing, target_session)
        )
        baseline_settled = True
        db_file = target_session / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME
        if db_file.is_file():
            with suppress(OSError, ValueError):
                pool_items = await asyncio.to_thread(
                    lambda: ExplorationPool(target_session, read_only=True).list()
                )
                baseline_settled = any(
                    (it.exploration_id or "").strip() == BASELINE_ID
                    and it.status in ("mature", "retired")
                    for it in pool_items
                )
        scope_ns = resolve_scoped_cache_namespace(target_session)
        outcome = await self.execute_knowledge_turn_with_review(
            agent,
            template_name="knowledge/curate_batch.j2",
            prompt_context={
                "batch_node_ids": clean_batch,
                "processed_node_ids": list(self.checkpoint.processed_node_ids),
                "proactive_scouting_active": active_scout.should_scout,
                "scout_trigger_descriptions": list(active_scout.trigger_descriptions),
                "scout_focuses": list(active_scout.explicit_focuses),
                "target_profile_exists": target_profile_exists,
                "baseline_settled": baseline_settled,
                "network_reachability": net_state,
                "literature_cache_dir": lit_dir.resolve() / scope_ns,
                "repos_cache_dir": repos_dir.resolve() / scope_ns,
                "dossier_path": dossier_path,
                "knowledge_scope_max_cards": effective_pacing.knowledge_scope_max_cards,
            },
            dossier_path=dossier_path,
            evidence_paths=tuple(merged_evidence),
            register_lines=tuple(register_lines),
            batch_node_ids=clean_batch,
            scout_trigger_signatures=active_scout.trigger_signatures,
            scout_explicit_focuses=active_scout.explicit_focuses,
        )
        await self._settle_live_turn_checkpoint(
            batch_node_ids=clean_batch,
            scout_trigger_signatures=active_scout.trigger_signatures,
            scout_explicit_focuses=active_scout.explicit_focuses,
            approved=outcome.approved,
        )
        await self.rotate_lead_if_needed(agent)
        return outcome


# ------------------------------------------------------------------
# Pure proactive scouting trigger & signature deduplication helpers
# ------------------------------------------------------------------


def normalize_scout_focus(raw_focus: str | None) -> str:
    """Collapse whitespace on an explicit blind-spot scouting focus string."""
    if not raw_focus:
        return ""
    return " ".join(str(raw_focus).strip().split())


def scout_focus_signature(focus: str) -> str:
    """Compute a deterministic deduplication signature for an explicit `knowledge_scout_focus`."""
    cleaned = normalize_scout_focus(focus).lower()
    digest = hashlib.sha1(cleaned.encode("utf-8")).hexdigest()[:12]
    return f"focus:{digest}"


def evaluate_proactive_scout_plan(
    *,
    target_session_dir: Path,
    items: Sequence[ExplorationItem],
    interval: int,
    impasse_streak: int,
    network_reachability: str,
    scouted_signatures: Sequence[str],
    pending_focuses: Sequence[str] = (),
    curation_turn_number: int = 0,
    processed_node_ids: Sequence[str] = (),
    has_configured_references: bool | None = None,
    reference_adoption_resolved: bool | None = None,
    primary_study_in_progress: bool = False,
    workflow_name: str = "",
    allow_automatic_triggers: bool = True,
    pacing: ProportionalPacingSnapshot | None = None,
) -> ProactiveScoutPlan:
    """Evaluate bounded, signature-deduplicated proactive scouting triggers without disk mutation.

    Enforces Iron Guardrail 1 (zero unbounded token burn, zero blocking on `Explorer`/`Experimenter`):
        1. Explicit `pending_focuses` (`Watchdog` or `Coordinator` `knowledge_scout_focus`) fire
           at most once per unique normalized focus signature (`focus:<sha1>`). On live Task-layer
           sessions (`allow_automatic_triggers=True` and not `forersi-maintain` / `rsi-default`),
           they wait for `#0` baseline settlement (`has_settled_baseline`) so early streaming
           slices never trigger premature card authoring before `#0` lands.
        2. Automatic external triggers fire strictly when `allow_automatic_triggers` is `True`,
           `interval > 0` (`constraints.knowledge_curation_interval` is the single state owner;
           setting it to `0` skips automatic opening and stagnation scouting cleanly),
           `network_reachability == "open"`, `not read_no_external_benchmarks_confirmed(...)`, and
           continuous budget proportionality (`pacing.proactive_knowledge_scout_allowed`) confirms
           sufficient remaining exploration cycles and overhead headroom:
           - Trigger S1 (`opening_profile`): fires at most once per Task-layer session AFTER `#0`
             baseline settles (`has_settled_baseline`) and upstream foundation profiling settles
             (`shared/target_profile.md` exists, `STUDY_PRIMARY` is not mid-round, cold-start
             `shared/reference_landmarks.json` has settled, and any `--reference` adoption commit
             has finished) while this session has zero prior curation turns, zero processed nodes,
             and zero own non-baseline `mature` nodes (local `retired` probe nodes never suppress
             opening blind-spot scouting).
           - Trigger S2 (`impasse:...` / `closed_door:...`): fires at most once per layer-aligned
             stagnation or closed-door streak bucket relative to the active mature anchor count.
    """
    seen_sigs = set(scouted_signatures)
    signatures: list[str] = []
    descriptions: list[str] = []
    explicit_focuses: list[str] = []
    resolved_session = target_session_dir.expanduser().resolve()
    resolved_wf, session_ext_refs = resolve_session_workflow_and_external_refs(
        resolved_session,
        workflow_name=workflow_name,
    )
    profile_ready = (resolved_session / "shared" / "target_profile.md").is_file()
    baseline_item = next(
        (it for it in items if (it.exploration_id or "").strip() == BASELINE_ID),
        None,
    )
    has_baseline_node = baseline_item is not None
    has_settled_baseline = baseline_item is not None and baseline_item.status in (
        "mature",
        "retired",
    )
    configured_refs = (
        bool(read_persisted_session_references(resolved_session))
        if has_configured_references is None
        else bool(has_configured_references)
    )
    landmarks_ready = (
        configured_refs or (resolved_session / "shared" / "reference_landmarks.json").is_file()
    )
    if not configured_refs:
        pending_reference_adoption = False
    elif reference_adoption_resolved is not None:
        pending_reference_adoption = not reference_adoption_resolved
    else:
        pending_reference_adoption = not (profile_ready and has_baseline_node)

    # Allow high-leverage pre-baseline opening cards on long-eval sessions once `#0`'s
    # deterministic source checkout, `target_profile.md`, `reference_landmarks.json`, and
    # runbook/corpus/peer explorations are ready while `#0` is still evaluating.
    baseline_inflight_with_source = (
        baseline_item is not None
        and baseline_item.status in ("queued_for_experiment", "experimenting")
        and is_populated_checkout_directory(baseline_item.code_workspace_path)
    )
    runbook_ready = (resolved_session / "shared" / "experiment_runbook.md").is_file()
    has_inflight_non_baseline = any(
        (it.exploration_id or "").strip() not in ("", BASELINE_ID) for it in items
    )
    has_cached_corpus = False
    if baseline_inflight_with_source and not (runbook_ready or has_inflight_non_baseline):
        lit_dir, repos_dir = resolve_cache_subdirs(resolved_session)
        lit_entries, repo_entries = list_cached_corpus_entries(
            literature_dir=lit_dir,
            repos_dir=repos_dir,
            session_dir=resolved_session,
        )
        has_cached_corpus = bool(lit_entries or repo_entries)
    pre_baseline_opening_ready = (
        baseline_inflight_with_source
        and profile_ready
        and landmarks_ready
        and not primary_study_in_progress
        and not pending_reference_adoption
        and (runbook_ready or has_inflight_non_baseline or has_cached_corpus)
    )
    opening_foundation_ready = has_settled_baseline or pre_baseline_opening_ready
    require_opening_foundation_for_focuses = (
        allow_automatic_triggers and resolved_wf not in ("forersi-maintain", "rsi-default")
    )

    if not require_opening_foundation_for_focuses or opening_foundation_ready:
        for raw_focus in pending_focuses:
            cleaned = normalize_scout_focus(raw_focus)
            if not cleaned:
                continue
            sig = scout_focus_signature(cleaned)
            if sig in seen_sigs or sig in signatures:
                continue
            signatures.append(sig)
            explicit_focuses.append(cleaned)
            descriptions.append(f"explicit blind-spot focus (`{sig}`): {cleaned}")

    if not allow_automatic_triggers or interval <= 0 or network_reachability != "open":
        return ProactiveScoutPlan(
            trigger_signatures=tuple(signatures),
            trigger_descriptions=tuple(descriptions),
            explicit_focuses=tuple(explicit_focuses),
        )

    if read_no_external_benchmarks_confirmed(resolved_session):
        return ProactiveScoutPlan(
            trigger_signatures=tuple(signatures),
            trigger_descriptions=tuple(descriptions),
            explicit_focuses=tuple(explicit_focuses),
        )

    effective_pacing = pacing
    if effective_pacing is None:
        full_node_p50, _ = summarize_full_evaluation_durations(items)
        eval_durs = sorted(
            float(it.total_experiment_seconds())
            for it in items
            if it.reused_from is None and it.total_experiment_seconds() > 0
        )
        eval_p50 = eval_durs[len(eval_durs) // 2] if eval_durs else None
        effective_pacing = resolve_session_proportional_pacing(
            resolved_session,
            eval_duration_p50_seconds=eval_p50,
            node_duration_p50_seconds=full_node_p50,
        )
    if not effective_pacing.proactive_knowledge_scout_allowed:
        return ProactiveScoutPlan(
            trigger_signatures=tuple(signatures),
            trigger_descriptions=tuple(descriptions),
            explicit_focuses=tuple(explicit_focuses),
        )

    has_mature_non_baseline = any(
        (it.exploration_id or "").strip() not in ("", BASELINE_ID)
        and it.reused_from is None
        and it.status == "mature"
        for it in items
    )
    has_prior_progress = (
        int(curation_turn_number) > 0
        or any(str(nid).strip() for nid in processed_node_ids)
        or has_mature_non_baseline
    )
    if (
        resolved_wf not in ("forersi-maintain", "rsi-default")
        and OPENING_PROFILE_SCOUT_SIGNATURE not in seen_sigs
        and OPENING_PROFILE_SCOUT_SIGNATURE not in signatures
        and opening_foundation_ready
        and not has_prior_progress
        and not pending_reference_adoption
        and not primary_study_in_progress
        and profile_ready
        and landmarks_ready
    ):
        signatures.append(OPENING_PROFILE_SCOUT_SIGNATURE)
        if has_settled_baseline:
            descriptions.append(
                "opening knowledge blind-spot scout (target_profile=ready, baseline=#0_settled)"
            )
        else:
            descriptions.append(
                "opening pre-baseline knowledge scout (target_profile=ready, #0_source_ready_eval_in_flight; "
                "ground in #0 deterministic source, corpus, and real-import probes)"
            )

    if items:
        eff_impasse = max(1, int(impasse_streak))
        stagnation_step = max(eff_impasse, int(interval))
        mature_count = sum(
            1 for it in items if it.exploration_id != BASELINE_ID and it.status == "mature"
        )
        closed_streak = count_trailing_closed_door_candidates(
            items,
            session_external_refs=session_ext_refs,
            no_external_benchmarks=False,
            workflow_name=resolved_wf,
        )
        if closed_streak >= eff_impasse:
            closed_bucket = closed_streak // eff_impasse
            closed_sig = f"closed_door:m{mature_count}:b{closed_bucket}"
            if closed_sig not in seen_sigs and closed_sig not in signatures:
                signatures.append(closed_sig)
                descriptions.append(
                    f"closed-door zero-external-source streak (`{closed_streak}` trailing candidates, `{closed_sig}`)"
                )

        landmarks = read_reference_landmarks(resolved_session)
        stagnant_streak = compute_settled_since_primary_advance(
            items,
            landmarks=landmarks,
            workflow_name=resolved_wf,
        )
        if stagnant_streak >= stagnation_step:
            stagnant_bucket = stagnant_streak // stagnation_step
            stagnant_sig = f"impasse:m{mature_count}:b{stagnant_bucket}"
            if stagnant_sig not in seen_sigs and stagnant_sig not in signatures:
                signatures.append(stagnant_sig)
                descriptions.append(
                    f"frontier stagnation streak (`{stagnant_streak}` settled candidates without primary advance, `{stagnant_sig}`)"
                )

    return ProactiveScoutPlan(
        trigger_signatures=tuple(signatures),
        trigger_descriptions=tuple(descriptions),
        explicit_focuses=tuple(explicit_focuses),
    )
