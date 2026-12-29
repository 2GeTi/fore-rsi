# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Independent `BLIND_CHECK` driver, Option-A clean respawn, and per-node Checker fault isolation.

Single owner of per-node blind `Checker` fault streaks (`_checker_fault_streaks`). Executes
cross-family blind publication sign-off for `ExplorerSlot` candidates and enforces:
  - Approved promotions: pool update, `#0` baseline calibration & knowledge notification, resident
    closeout vs direct promotion hooks, and hotspot refresh.
  - 1-shot `prose_only` / `#0` rejections: bounce back to `CONCLUDE_EXPLORATION`.
  - Option-A `#1+` directional/parity/regression/bloat rejections: archive `workspace.patch` off
    the event loop BEFORE retiring/invalidating, kick & respawn cleanly with a deposioned four-
    section briefing, and reclaim retired checkouts.
  - Non-fatal Checker fault isolation: 1 outer retry on wall-clock timeout or 2 on local faults,
    then bounce ONLY the affected node to `CONCLUDE_EXPLORATION` so healthy peers keep running.

Blind-check settlement flow:
    checker_sidecar.review_publication([spec], author=agent)
        +-- [TimeoutError / local AgentTurnError] --> _isolate_blind_check_fault() (retry or bounce node)
        +-- [approved]                            --> _apply_approved_verdict() -> mature + hooks/closeout
        +-- [prose_only (1st) or #0]              --> bounce to CONCLUDE_EXPLORATION (status='exploring')
        +-> [#1+ directional/bloat rejection]     --> _apply_option_a_rejection()
                                                      (archive patch -> retire -> kick_and_respawn -> reclaim)
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from contextlib import suppress
from typing import TYPE_CHECKING, Any

from loguru import logger

from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.base_agent import AgentState
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.exploration_pool.task_state import (
    TaskStop,
    record_checker_falsified_landmarks,
)
from forersi.workflow_runtimes.handoffs.briefing import (
    DeadEndAutopsy,
    KickDirective,
    write_pending_turn1_briefing,
)
from forersi.workflow_runtimes.handoffs.turn_errors import (
    AgentTurnError,
    is_conversation_local_turn_fault,
    is_wall_clock_turn_timeout,
)
from forersi.workflow_runtimes.workspaces.reclamation import archive_pool_item_workspace
from forersi.workflows.sidecar.checker.checker import PublicationCandidateSpec

from .checkpoint import EXPLORERS_WORKGROUP_NAME
from .explorer_agent import ExplorerAgent
from .explorer_briefings import build_slot_depoisoned_briefing
from .state_machine import (
    EXPLORER_STATE_GRAPH,
    ExplorerSlot,
    ExplorerStep,
    PendingConclusionSubmission,
)

if TYPE_CHECKING:
    from .explorer_driver import ExplorerPoolDriver
    from .explorer_seats import ExplorerSeatManager

__all__ = [
    "CHECKER_FOLLOWUP_NOTES_HEADER",
    "ExplorerBlindCheckRunner",
    "extract_checker_followup_notes",
    "merge_checker_followup_into_causal_notes",
]

CHECKER_FOLLOWUP_NOTES_HEADER = "Blind Checker follow-up notes:"


def _clean_followup_notes(raw_notes: Sequence[object] | None) -> list[str]:
    """Return deduplicated, stripped non-empty follow-up notes preserving original order."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for entry in raw_notes or ():
        if not isinstance(entry, str):
            continue
        text = " ".join(entry.split()).strip()
        if text and text not in seen:
            seen.add(text)
            cleaned.append(text)
    return cleaned


def _format_followup_notes_block(notes: Sequence[str]) -> str:
    """Format `notes` under `CHECKER_FOLLOWUP_NOTES_HEADER`, or `''` when empty."""
    cleaned = _clean_followup_notes(notes)
    if not cleaned:
        return ""
    return CHECKER_FOLLOWUP_NOTES_HEADER + "\n" + "\n".join(f"- {note}" for note in cleaned)


def merge_checker_followup_into_causal_notes(
    existing_causal: str | None,
    notes: Sequence[str],
) -> str:
    """Merge non-blocking Checker follow-up notes into `causal_notes` without duplication or tail clip."""
    block = _format_followup_notes_block(notes)
    existing = (existing_causal or "").strip()
    if not block:
        return existing
    if not existing:
        return block
    if block in existing:
        return existing
    if len(existing.encode("utf-8")) > 1600:
        return f"{block}\n\n{existing}"
    return f"{existing}\n\n{block}"


def extract_checker_followup_notes(causal_notes: str | None) -> str:
    """Extract the persisted `CHECKER_FOLLOWUP_NOTES_HEADER` section from `causal_notes`, if present."""
    text = (causal_notes or "").strip()
    if not text:
        return ""
    idx = text.find(CHECKER_FOLLOWUP_NOTES_HEADER)
    if idx < 0:
        return ""
    section = text[idx:]
    end = section.find("\n\n")
    return (section[:end] if end >= 0 else section).strip()


class ExplorerBlindCheckRunner:
    """Single owner of `BLIND_CHECK` publication verification, Option-A respawn, and fault streaks."""

    def __init__(self, driver: ExplorerPoolDriver, seats: ExplorerSeatManager) -> None:
        self._driver = driver
        self._seats = seats
        self._checker_fault_streaks: dict[str, int] = {}

    async def execute_step(self, slot: ExplorerSlot, agent: ExplorerAgent) -> None:
        """Run fresh cross-family blind `Checker` sign-off and apply approval, bounce, or Option-A respawn.

        Called by `ExplorerPoolDriver.run_slot_loop` whenever `slot.state == ExplorerStep.BLIND_CHECK`.
        Updates `ExplorationPool`, `checkpoint`, `promotion_hooks`, and `slot.state`, waking peer
        slots on terminal settlement or isolated bounce.
        """
        wf = self._driver.workflow
        if slot.active_item_id is None:
            self._driver.heal_orphan_bound_slot(slot)
            return
        pending = slot.pending_conclusion
        if pending is None or pending.exploration_id != slot.active_item_id:
            slot.pending_conclusion = None
            active_eid = slot.active_item_id
            try:
                cur_item = wf.exploration_pool.get(active_eid)
            except FileNotFoundError:
                slot.active_item_id = None
                self._driver.heal_orphan_bound_slot(slot)
                return
            if cur_item.status == "pending_confirmation":
                wf.exploration_pool.update(active_eid, status="exploring")
                slot.state = ExplorerStep.CONCLUDE_EXPLORATION
            elif cur_item.status in ("queued_for_experiment", "experimenting"):
                slot.state = ExplorerStep.AWAIT_EXPERIMENT
            elif cur_item.status == "exploring":
                slot.state = (
                    ExplorerStep.CONCLUDE_EXPLORATION
                    if cur_item.experiment_result
                    else ExplorerStep.IMPLEMENT_AND_PROBE
                )
            else:
                slot.active_item_id = None
                self._driver.heal_orphan_bound_slot(slot)
                return
            logger.warning(
                "Reconciled Explorer slot #{} `BLIND_CHECK` without matching pending conclusion "
                "for `#{}` (pool status `{}`) -> `{}`.",
                slot.slot_index,
                active_eid,
                cur_item.status,
                slot.state,
            )
            return
        eid = pending.exploration_id
        item = wf.exploration_pool.get(eid)
        is_base = eid == BASELINE_ID
        is_finish = pending.action == "finish"

        spec = PublicationCandidateSpec(
            exploration_id=eid,
            is_baseline=is_base,
            publish=pending.publish,
            is_finish=is_finish,
            requested_adopted_conditions=pending.adopted_conditions,
            author_claim_headline=pending.analysis_summary,
        )
        try:
            (
                check,
                checker_name,
                checker_model,
            ) = await wf.checker_sidecar.review_publication([spec], author=agent)
            self._checker_fault_streaks.pop(eid, None)
        except TimeoutError as checker_timeout:
            await self._isolate_blind_check_fault(
                slot,
                item=item,
                pending=pending,
                error=checker_timeout,
            )
            return
        except AgentTurnError as checker_err:
            if not is_conversation_local_turn_fault(checker_err, include_exhausted_transient=True):
                raise
            await self._isolate_blind_check_fault(
                slot,
                item=item,
                pending=pending,
                error=checker_err,
            )
            return

        verdict = check.verdicts[0]
        if verdict.falsified_landmark_labels:
            record_checker_falsified_landmarks(
                wf.session_directory,
                verdict.falsified_landmark_labels,
                falsified_by_node_id=eid,
            )
            wf.request_report_refresh()

        if verdict.approved:
            await self._apply_approved_verdict(
                slot,
                item=item,
                pending=pending,
                check=check,
                verdict=verdict,
                checker_name=checker_name,
                checker_model=checker_model,
                is_base=is_base,
                is_finish=is_finish,
            )
            return

        if verdict.rejection_kind == "prose_only" and not slot.prose_fix_used and not is_base:
            slot.prose_fix_used = True
            slot.pending_conclusion = None
            slot.feedback = verdict.reason
            wf.exploration_pool.update(eid, status="exploring")
            EXPLORER_STATE_GRAPH.validate_transition(
                ExplorerStep.BLIND_CHECK,
                ExplorerStep.CONCLUDE_EXPLORATION,
            )
            slot.state = ExplorerStep.CONCLUDE_EXPLORATION
            return

        if is_base:
            slot.pending_conclusion = None
            slot.feedback = verdict.reason
            wf.exploration_pool.update(eid, status="exploring")
            slot.state = ExplorerStep.CONCLUDE_EXPLORATION
            return

        await self._apply_option_a_rejection(
            slot,
            item=item,
            pending=pending,
            verdict=verdict,
            checker_name=checker_name,
            checker_model=checker_model,
        )

    # ------------------------------------------------------------------
    # Verdict application and per-node Checker fault isolation
    # ------------------------------------------------------------------

    async def _apply_approved_verdict(
        self,
        slot: ExplorerSlot,
        *,
        item: ExplorationItem,
        pending: PendingConclusionSubmission,
        check: Any,
        verdict: Any,
        checker_name: str,
        checker_model: str | None,
        is_base: bool,
        is_finish: bool,
    ) -> None:
        """Promote an approved candidate to `mature`, run hooks/closeout, and reset `slot`."""
        driver = self._driver
        wf = driver.workflow
        eid = pending.exploration_id
        prior_status = item.status
        followup_notes = _clean_followup_notes(getattr(verdict, "followup_notes", None))
        mature_updates: dict[str, Any] = {
            "status": "mature",
            "adopted_conditions": [] if is_base else list(verdict.adopted_conditions),
            "analysis_summary": pending.analysis_summary,
            "checker_name": checker_name,
            "checker_model": checker_model,
        }
        if followup_notes:
            mature_updates["causal_notes"] = merge_checker_followup_into_causal_notes(
                item.causal_notes,
                followup_notes,
            )
        if pending.reusable_contributions is not None:
            mature_updates["reusable_contributions"] = list(pending.reusable_contributions)
        wf.exploration_pool.update(eid, mature_updates)
        if is_base:
            wf.checkpoint.baseline_settled = True
            wf.refresh_baseline_profile_calibration()
        wf.notify_knowledge_curation_progress()

        promoted_item = wf.exploration_pool.get(eid)
        await asyncio.to_thread(wf.refresh_codebase_hotspots)
        is_closeout_candidate = bool(
            check.stop_confirmation is not None or (is_finish and not is_base)
        )
        use_resident_closeout = bool(
            is_closeout_candidate
            and wf.is_resident_coordinator_enabled()
            and wf.coordinator is not None
        )
        followup_clause = (
            f" Follow-up notes: {'; '.join(followup_notes)}" if followup_notes else ""
        )

        if use_resident_closeout:
            stop_cond_txt = (
                check.stop_confirmation.stop_condition
                if check.stop_confirmation is not None
                else None
            )
            stop_ev_txt = (
                check.stop_confirmation.reason
                if check.stop_confirmation is not None
                else verdict.reason
            )
            wf.checkpoint.pending_closeout_candidate_id = eid
            wf.checkpoint.pending_closeout_hook_due = True
            wf.checkpoint.pending_stop_condition = stop_cond_txt
            wf.checkpoint.pending_stop_evidence = stop_ev_txt
            wf.checkpoint.pending_closeout_is_finish = bool(is_finish)
            wf.save_checkpoint()
            cond_clause = (
                f"confirmed stop_condition `{stop_cond_txt}`"
                if stop_cond_txt
                else "proposed `action='finish'` open-ended closeout"
            )
            wf.emit_coordinator_event(
                kind="closeout_request",
                source="blind-checker",
                candidate_id=eid,
                coalesce_key="active_closeout",
                summary=(
                    f"Blind Checker approved candidate `#{eid}` (`{item.name}`) and {cond_clause}: "
                    f"{stop_ev_txt}{followup_clause}"
                ),
            )
        else:
            await wf.promotion_hooks.schedule_or_await(
                promoted_item,
                prior_status=prior_status,
                wait=is_closeout_candidate,
            )
            if is_closeout_candidate:
                await wf.knowledge_live_sidecar.flush_tail_before_closeout()
                rev = wf.task.current_task
                if check.stop_confirmation is not None:
                    wf.task.record_stop(
                        TaskStop(
                            cause="condition",
                            reason=check.stop_confirmation.stop_condition,
                            revision_number=rev.revision_number if rev is not None else 1,
                            evidence=check.stop_confirmation.reason,
                        )
                    )
                else:
                    wf.task.record_stop(
                        TaskStop(
                            cause="condition",
                            reason="Verified final candidate deliverable",
                            revision_number=rev.revision_number if rev is not None else 1,
                            evidence=verdict.reason,
                        )
                    )
            elif wf.is_resident_coordinator_enabled() and (
                (is_base and not wf.checkpoint.post_baseline_ratio_reviewed)
                or not wf.watchdog_sidecar_running
            ):
                if is_base:
                    wf.checkpoint.post_baseline_ratio_reviewed = True
                    wf.emit_coordinator_event(
                        kind="checkpoint_review",
                        source="blind-checker",
                        candidate_id=eid,
                        coalesce_key="post_baseline_ratio_review",
                        summary=(
                            f"Baseline `#0` (`{item.name}`) settled as `mature` with initial "
                            "empirical stage timings. Inspect `Team queueing & supply-demand "
                            "ledger` and tune `Explorer / Experimenter / Checker` ratios via "
                            f"`rebalance_team_quotas` if warranted: {verdict.reason}{followup_clause}"
                        ),
                    )
                else:
                    wf.emit_coordinator_event(
                        kind="checkpoint_review",
                        source="blind-checker",
                        candidate_id=eid,
                        coalesce_key="stage_checkpoint",
                        summary=(
                            f"Candidate `#{eid}` (`{item.name}`) promoted to `mature` "
                            f"(adopted: {list(verdict.adopted_conditions)}): "
                            f"{verdict.reason}{followup_clause}"
                        ),
                    )

        next_step = driver.complete_slot_settlement_next_step(slot, is_baseline=is_base)
        if followup_notes and not is_closeout_candidate:
            followup_notice = (
                f"Blind Checker approved `#{eid}` ({item.name}) with non-blocking follow-up "
                "note(s) to clean up in child nodes branching from it: "
                + "; ".join(followup_notes)
            )
            live_agent = slot.agent
            if (
                live_agent is not None
                and not live_agent.agent_runtime.closed
                and live_agent.state not in (AgentState.RETIRED, AgentState.FAILED)
            ):
                with suppress(OSError, ValueError, RuntimeError):
                    await wf.deliver_agent_notice(
                        live_agent,
                        followup_notice,
                        sender=checker_name,
                        steer=False,
                        coalesce_key="checker_followup",
                        recipient=live_agent.get_full_name(),
                    )
            elif not wf.shutting_down and not wf.storage_abandoned:
                saved_short = driver.resolve_slot_seat_name(
                    slot.slot_index,
                    slot.saved_agent_name,
                )
                slot.saved_agent_name = saved_short
                exp_group = wf.workgroups.ensure(EXPLORERS_WORKGROUP_NAME)
                exp_group.stash_saved_inbox(
                    saved_short,
                    [
                        {
                            "sender": checker_name,
                            "message": followup_notice,
                            "coalesce_key": "checker_followup",
                            "recipient": f"{EXPLORERS_WORKGROUP_NAME}/{saved_short}",
                        }
                    ],
                )
                wf.save_checkpoint()
        EXPLORER_STATE_GRAPH.validate_transition(ExplorerStep.BLIND_CHECK, next_step)
        slot.state = next_step
        driver.wake_all()

    async def _apply_option_a_rejection(
        self,
        slot: ExplorerSlot,
        *,
        item: ExplorationItem,
        pending: PendingConclusionSubmission,
        verdict: Any,
        checker_name: str,
        checker_model: str | None,
    ) -> None:
        """Archive `workspace.patch`, retire/invalidate `#1+`, kick & respawn cleanly, and reclaim."""
        driver = self._driver
        wf = driver.workflow
        eid = pending.exploration_id

        # Stage: Option-A directional, premise, parity, regression, or bloat rejection on `#1+`.
        patch_path = await asyncio.to_thread(
            archive_pool_item_workspace,
            wf.exploration_pool,
            item,
        )

        if verdict.invalidate_measurements:
            wf.exploration_pool.invalidate_measurements(
                eid,
                f"Blind Checker invalidated measurements ({verdict.rejection_kind}): {verdict.reason}",
                retire=True,
                pending_analysis_summary=pending.analysis_summary,
                pending_reusable_contributions=pending.reusable_contributions,
                checker_name=checker_name,
                checker_model=checker_model,
            )
        else:
            pool_updates: dict[str, Any] = {
                "status": "retired",
                "branch_stop_reason": f"Blind Checker rejected ({verdict.rejection_kind}): {verdict.reason}",
                "analysis_summary": pending.analysis_summary,
                "checker_name": checker_name,
                "checker_model": checker_model,
            }
            if pending.reusable_contributions is not None:
                pool_updates["reusable_contributions"] = list(pending.reusable_contributions)
            wf.exploration_pool.update(eid, pool_updates)
        wf.notify_knowledge_curation_progress()
        wf.record_checker_directional_rejection(eid, verdict.reason)

        autopsy = DeadEndAutopsy(
            attempted_route=f"#{eid} ({item.name}): {item.description}".replace("```", "`"),
            physical_falsification=verdict.reason.replace("```", "`"),
            archived_patch_path=str(patch_path) if patch_path.is_file() else None,
        )
        briefing = build_slot_depoisoned_briefing(
            wf,
            reason=verdict.reason,
            latest_autopsy=autopsy,
            latest_candidate_key=(eid, item.name),
        )
        kick_reason = (
            f"Checker Option-A directional/bloat rejection on #{eid}: {verdict.reason[:180]}"
        )
        directive = KickDirective(
            reason=kick_reason,
            sender=checker_name,
            briefing=briefing,
        )
        async with self._seats.slot_lock(slot.slot_index):
            live_agent = slot.agent
            kicked = False
            if (
                live_agent is not None
                and not live_agent.agent_runtime.closed
                and live_agent.state not in (AgentState.RETIRED, AgentState.FAILED)
            ):
                kicked = await live_agent.kick_and_respawn(directive)
            if not kicked and not wf.shutting_down and not wf.storage_abandoned:
                target_short = driver.resolve_slot_seat_name(
                    slot.slot_index,
                    slot.saved_agent_name,
                )
                await asyncio.to_thread(
                    write_pending_turn1_briefing,
                    wf.workflow_runtime_directory,
                    f"{EXPLORERS_WORKGROUP_NAME}/{target_short}",
                    kind="kick",
                    reason=kick_reason,
                    role=ExplorerAgent.role_name,
                    planned=True,
                    briefing=briefing,
                )
        slot.active_item_id = None
        slot.pending_conclusion = None
        slot.prose_fix_used = False
        slot.feedback = None
        slot.mark_prenode_settled(wf.task.elapsed_seconds)
        wf.request_workspace_reclamation()
        next_step = (
            ExplorerStep.STUDY_PRIMARY
            if driver.should_route_slot_to_impasse_study(slot)
            else ExplorerStep.SELECT_DIRECTION
        )
        EXPLORER_STATE_GRAPH.validate_transition(ExplorerStep.BLIND_CHECK, next_step)
        slot.state = next_step
        driver.wake_all()

    async def _isolate_blind_check_fault(
        self,
        slot: ExplorerSlot,
        *,
        item: ExplorationItem,
        pending: PendingConclusionSubmission,
        error: AgentTurnError | TimeoutError,
    ) -> None:
        """Isolate non-fatal blind `Checker` faults per node without pausing or failing the session.

        Retry budget:
        - Wall-clock turn timeouts or sidecar startup `TimeoutError`: at most 1 outer retry
          (since `run_resilient_checker_turn` already respawns once on a fresh window, bounding
          total wall-clock exposure cleanly instead of multiplying retries).
        - Repeated missing `submit_publication_check` or conversation-local faults: at most 2
          outer retries, then bounce ONLY this node back to `CONCLUDE_EXPLORATION` (`exploring`)
          with an objective fault notice and escalate to `Watchdog` / `Coordinator` so healthy
          peer Explorers and Experimenters keep running uninterrupted.
        """
        driver = self._driver
        wf = driver.workflow
        eid = item.exploration_id or pending.exploration_id
        streak = self._checker_fault_streaks.get(eid, 0) + 1
        self._checker_fault_streaks[eid] = streak
        err_text = str(error)
        max_outer_attempts = 1 if is_wall_clock_turn_timeout(error) else 2
        wf.request_watchdog_review(
            f"blind_checker_turn_fault(node=#{eid},streak={streak}/{max_outer_attempts})",
            urgent=True,
        )
        if streak < max_outer_attempts:
            slot.active_item_id = eid
            slot.pending_conclusion = pending
            slot.state = ExplorerStep.BLIND_CHECK
            wf.save_checkpoint()
            logger.warning(
                "Blind Checker hit a non-fatal fault on #{} (attempt {}/{}); "
                "preserving candidate and retrying in a fresh Checker window: {}",
                eid,
                streak,
                max_outer_attempts,
                error,
            )
            await asyncio.sleep(2.0)
            return

        self._checker_fault_streaks.pop(eid, None)
        logger.warning(
            "Blind Checker exhausted local recovery on #{} ({} attempt(s)); isolating fault to "
            "this node and returning to `CONCLUDE_EXPLORATION` without stopping parent session: {}",
            eid,
            streak,
            error,
        )
        slot.active_item_id = eid
        slot.pending_conclusion = None
        slot.feedback = (
            f"Blind `Checker` could not complete verification for `#{eid}` after {streak} "
            f"isolated attempt(s) ({err_text[:280]}). Parent session stayed running; review "
            "whether this node's diff/artifacts are overly sprawling or need tightening, then "
            "either re-submit a concise conclusion (`publish=true`) or pivot cleanly."
        )
        with suppress(FileNotFoundError):
            wf.exploration_pool.update(eid, status="exploring")
        EXPLORER_STATE_GRAPH.validate_transition(
            ExplorerStep.BLIND_CHECK,
            ExplorerStep.CONCLUDE_EXPLORATION,
        )
        slot.state = ExplorerStep.CONCLUDE_EXPLORATION
        if wf.is_resident_coordinator_enabled():
            wf.emit_coordinator_event(
                kind="escalation_request",
                source="sidecar-checker",
                candidate_id=eid,
                coalesce_key=f"checker_fault_{eid}",
                summary=(
                    f"`sidecar-checker` failed to complete blind verification for `#{eid}` "
                    f"(`{item.name}`) after {streak} isolated attempt(s): {err_text[:240]}. "
                    "Candidate was returned to `CONCLUDE_EXPLORATION` so healthy peers kept running."
                ),
            )
        wf.save_checkpoint()
        driver.wake_all()
