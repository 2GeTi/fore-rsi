# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Table-driven `EXPLORER_STATE_GRAPH` slot executor, dynamic elastic scaling, and Option-A respawn."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

from forersi.reporting import BASELINE_ID
from forersi.utils.paths import write_private_text
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import (
    AgentKickedTurnError,
    AgentQuotaExhaustedError,
    AgentState,
    AgentTransientTurnError,
)
from forersi.workflow_runtimes.experiment_report import (
    EXPERIMENT_REPORT_MARKDOWN_FILENAME,
)
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.knowledge_base import validate_knowledge_tree
from forersi.workflow_runtimes.task_pool_workflow import (
    append_decision_ledger_entry,
)
from forersi.workflow_runtimes.task_state import TaskStop
from forersi.workflow_runtimes.turn1_briefing import (
    DeadEndAutopsy,
    KickDirective,
)
from forersi.workflow_runtimes.workspace_patches import archive_retired_workspace
from forersi.workflows.sidecar.checker.checker import (
    KnowledgeNoteProposal,
    PublicationCandidateSpec,
)

from .checkpoint import EXPLORERS_WORKGROUP_NAME, ExplorerSlotCheckpoint
from .state_machine import (
    EXPLORER_STATE_GRAPH,
    ExplorerSlot,
    ExplorerStep,
    compute_desired_active_explorers,
)
from .tools import ExplorerAgent

if TYPE_CHECKING:
    from .workflow import TaskDefaultWorkflow

__all__ = [
    "ExplorerPoolDriver",
    "commit_approved_knowledge_note",
]

ARTIFACTS_DIR_NAME = "artifacts"
IMPASSE_RESTUDY_STREAK = 3


def commit_approved_knowledge_note(
    workflow: TaskDefaultWorkflow,
    proposal: KnowledgeNoteProposal,
) -> Path:
    """Atomically write a blind-Checker-approved `KnowledgeNoteProposal` into `<session>/knowledge_base/`."""
    kb_root = workflow.knowledge_base.directory
    kind_dir = (kb_root / proposal.kind).resolve()
    rel_clean = proposal.relative_path.strip().lstrip("/")
    if not rel_clean.endswith(".md"):
        rel_clean = f"{rel_clean}.md"
    article_path = (kind_dir / rel_clean).resolve()
    if not article_path.is_relative_to(kind_dir) or article_path.name == "index.md":
        raise ValueError(f"Invalid knowledge article relative_path: {proposal.relative_path!r}")

    validated_body = proposal.validated_markdown()
    article_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_private_text(article_path, validated_body.rstrip() + "\n")

    index_path = kind_dir / "index.md"
    heading = (
        "# Session Domain Knowledge" if proposal.kind == "knowledge" else "# Session Meta-Knowledge"
    )
    bullet = f"- [{proposal.title}]({rel_clean}): {proposal.summary}"
    existing_lines = (
        index_path.read_text(encoding="utf-8").splitlines()
        if index_path.is_file()
        else [heading, "", "## Verified Findings", ""]
    )
    filtered = [line for line in existing_lines if f"]({rel_clean})" not in line]
    if not any(line.startswith("# ") for line in filtered):
        filtered = [heading, "", *filtered]
    filtered.append(bullet)
    write_private_text(index_path, "\n".join(filtered).rstrip() + "\n")
    validate_knowledge_tree(kb_root, source="session")
    workflow.request_report_refresh()
    return article_path


class ExplorerPoolDriver:
    """Single owner of `ExplorerSlot` instances, dynamic slot scaling, and `EXPLORER_STATE_GRAPH` turns."""

    def __init__(self, workflow: TaskDefaultWorkflow) -> None:
        self.workflow = workflow
        self.slots: list[ExplorerSlot] = []
        self.wake_condition = asyncio.Condition()
        self.primary_study_lock = asyncio.Lock()
        self.primary_study_owner_slot: int | None = None
        self.baseline_claim_owner_slot: int | None = None

    def restore_from_checkpoint(self) -> None:
        """Restore `ExplorerSlot` step positions and reconcile interrupted pool items."""
        saved_slots = list(self.workflow.checkpoint.explorer_pool_slots)
        self.slots = []
        claimed_items: set[str] = set()
        for idx, saved in enumerate(saved_slots):
            try:
                step = ExplorerStep(saved.step_state)
            except ValueError:
                step = ExplorerStep.SELECT_DIRECTION
            item_id = saved.item_id
            if item_id:
                try:
                    item = self.workflow.exploration_pool.get(item_id)
                    if item.status == "pending_confirmation":
                        self.workflow.exploration_pool.update(item_id, status="exploring")
                        step = ExplorerStep.CONCLUDE_EXPLORATION
                    elif item.status in ("queued_for_experiment", "experimenting"):
                        step = ExplorerStep.AWAIT_EXPERIMENT
                    elif item.status == "exploring":
                        step = (
                            ExplorerStep.CONCLUDE_EXPLORATION
                            if item.experiment_result
                            else ExplorerStep.IMPLEMENT_AND_PROBE
                        )
                    else:
                        item_id = None
                        step = ExplorerStep.SELECT_DIRECTION
                except FileNotFoundError:
                    item_id = None
                    step = ExplorerStep.SELECT_DIRECTION
            if item_id:
                claimed_items.add(item_id)
            self.slots.append(
                ExplorerSlot(
                    slot_index=idx,
                    saved_agent_name=saved.explorer_name,
                    state=step,
                    active_item_id=item_id,
                    prose_fix_used=saved.prose_fix_used,
                )
            )

        # Re-attach any orphaned `exploring` / `queued_for_experiment` items not bound to a saved slot.
        for item in self.workflow.exploration_pool.list():
            eid = item.exploration_id
            if not eid or eid in claimed_items:
                continue
            if item.status == "pending_confirmation":
                self.workflow.exploration_pool.update(eid, status="exploring")
                item = self.workflow.exploration_pool.get(eid)
            if item.status in ("exploring", "queued_for_experiment", "experimenting"):
                step = (
                    ExplorerStep.AWAIT_EXPERIMENT
                    if item.status in ("queued_for_experiment", "experimenting")
                    else (
                        ExplorerStep.CONCLUDE_EXPLORATION
                        if item.experiment_result
                        else ExplorerStep.IMPLEMENT_AND_PROBE
                    )
                )
                free_slot = next((s for s in self.slots if s.active_item_id is None), None)
                if free_slot is not None:
                    free_slot.active_item_id = eid
                    free_slot.state = step
                else:
                    self.slots.append(
                        ExplorerSlot(
                            slot_index=len(self.slots),
                            state=step,
                            active_item_id=eid,
                        )
                    )
                claimed_items.add(eid)

    def ensure_slot_capacity(self, max_slots: int) -> None:
        """Grow `self.slots` up to `max_slots` without dropping existing active slots."""
        while len(self.slots) < max(1, max_slots):
            self.slots.append(ExplorerSlot(slot_index=len(self.slots)))

    def snapshot_slot_checkpoints(self) -> list[ExplorerSlotCheckpoint]:
        """Serialize `ExplorerSlot` states for `checkpoint.json`."""
        out: list[ExplorerSlotCheckpoint] = []
        for slot in self.slots:
            name = (
                slot.agent.agent_name
                if slot.agent is not None
                else (slot.saved_agent_name or f"explorer-{slot.slot_index + 1}")
            )
            out.append(
                ExplorerSlotCheckpoint(
                    explorer_name=name,
                    step_state=str(slot.state),
                    item_id=slot.active_item_id,
                    prose_fix_used=slot.prose_fix_used,
                    dormant=(slot.agent is None or slot.agent.state != AgentState.RUNNING),
                )
            )
        return out

    def live_focuses(self) -> tuple[str, ...]:
        """Return active pre-registration direction focus strings across slots."""
        return tuple(s.live_focus for s in self.slots if s.live_focus)

    def wake_all(self) -> None:
        """Wake parked or scaled-down `ExplorerSlot` coroutines."""
        for slot in self.slots:
            slot.no_viable_direction_parked = False
        with suppress(RuntimeError):
            asyncio.get_running_loop()
            self.workflow.subflow_tasks.create_task(self.broadcast_wake())

    async def broadcast_wake(self) -> None:
        """Notify all waiters on `self.wake_condition`."""
        async with self.wake_condition:
            self.wake_condition.notify_all()

    def desired_active_slots(self) -> int:
        """Compute current dynamic active `Explorer` slot target (`1..authorized_max`)."""
        max_slots = self.workflow.authorized_explorer_slots()
        has_base = self.workflow.has_baseline_item()
        has_profile = self.workflow.target_profile_path.is_file()
        runbook_ok = (
            not self.workflow.has_team_experimenter()
            or self.workflow.experiments.runbook_ready
            or self.workflow.runbook_path.is_file()
        )
        foundation_ready = has_base and has_profile and runbook_ok
        in_flight_bound = sum(1 for s in self.slots if s.active_item_id is not None)
        return compute_desired_active_explorers(
            authorized_max_slots=max_slots,
            foundation_ready=foundation_ready,
            primary_study_in_progress=(self.primary_study_owner_slot is not None),
            suggested_orthogonal_tracks=self.workflow.checkpoint.suggested_orthogonal_tracks,
            requested_directions_count=len(self.workflow.checkpoint.requested_directions),
            total_experiment_units=len(self.workflow.experiments.resource_units),
            queued_experiments_count=len(self.workflow.experiments.fifo_queue),
            in_flight_bound_slots=in_flight_bound,
            remaining_budget_ratio=self.workflow.remaining_budget_ratio(),
        )

    def claim_foundation_state_if_needed(self, slot: ExplorerSlot) -> bool:
        """Assign cold-start `STUDY_PRIMARY`, `#0` setup, or baseline calibration to one elite slot."""
        if slot.active_item_id is not None:
            return True
        if self.primary_study_owner_slot not in (None, slot.slot_index):
            return False
        if self.baseline_claim_owner_slot not in (None, slot.slot_index):
            return False

        # 1. Cold-start `target_profile.md` before `#0` or Wave 1.
        if not self.workflow.target_profile_path.is_file() and not self.workflow.reference_sessions:
            if self.primary_study_owner_slot in (None, slot.slot_index):
                self.primary_study_owner_slot = slot.slot_index
                slot.state = ExplorerStep.STUDY_PRIMARY
                slot.study_mode = "cold_start"
                return True
            return False

        # 2. `#0` baseline or `--reference` adoption owned by a single slot while peers sleep at 0 tokens.
        if not self.workflow.has_baseline_item():
            if self.baseline_claim_owner_slot in (None, slot.slot_index):
                self.baseline_claim_owner_slot = slot.slot_index
                if slot.state not in (
                    ExplorerStep.STUDY_PRIMARY,
                    ExplorerStep.ADOPT_REFERENCE,
                    ExplorerStep.PREPARE_BASELINE,
                ):
                    slot.state = (
                        ExplorerStep.ADOPT_REFERENCE
                        if self.workflow.reference_sessions
                        else ExplorerStep.PREPARE_BASELINE
                    )
                return True
            return False

        self.baseline_claim_owner_slot = None
        if slot.state in (ExplorerStep.PREPARE_BASELINE, ExplorerStep.ADOPT_REFERENCE):
            slot.state = ExplorerStep.SELECT_DIRECTION
        if not self.workflow.checkpoint.baseline_settled:
            return False

        # 3. Post-`#0` empirical calibration or impasse restudy of single-writer `target_profile.md`.
        if not self.workflow.checkpoint.target_profile_baseline_calibrated:
            if self.primary_study_owner_slot in (None, slot.slot_index):
                self.primary_study_owner_slot = slot.slot_index
                slot.state = ExplorerStep.STUDY_PRIMARY
                slot.study_mode = "calibrate_baseline"
                return True
            return False
        if self.workflow.checkpoint.impasse_restudy_pending:
            if self.primary_study_owner_slot in (None, slot.slot_index):
                self.primary_study_owner_slot = slot.slot_index
                slot.state = ExplorerStep.STUDY_PRIMARY
                slot.study_mode = "restudy_impasse"
                return True
            return False

        return True

    async def run_slot_loop(self, slot: ExplorerSlot, workspace_id: str) -> None:
        """Drive `slot` across `EXPLORER_STATE_GRAPH` with dynamic elastic sleep and clean-origin kick resets."""
        draft_dir = self.workflow.workflow_runtime_directory / "drafts" / f"slot-{slot.slot_index}"
        draft_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        record_draft = draft_dir / "record_draft.md"
        spec_draft = draft_dir / "spec_draft.md"

        while not self.workflow.should_stop_execution():
            can_proceed = self.claim_foundation_state_if_needed(slot)
            desired = self.desired_active_slots()
            should_sleep = (
                not can_proceed
                or (
                    slot.active_item_id is None
                    and slot.slot_index >= desired
                    and self.primary_study_owner_slot != slot.slot_index
                    and self.baseline_claim_owner_slot != slot.slot_index
                )
                or (
                    slot.no_viable_direction_parked
                    and slot.active_item_id is None
                    and not self.workflow.checkpoint.requested_directions
                )
            )
            if should_sleep:
                async with self.wake_condition:
                    await self.workflow.wait_for_first_signal(
                        self.wake_condition.wait(),
                        self.workflow.stop_requested.wait(),
                        self.workflow.task.wait_for_stop(),
                    )
                continue

            if slot.state == ExplorerStep.AWAIT_EXPERIMENT:
                assert slot.active_item_id is not None
                await self.workflow.experiments.wait_until_measured(slot.active_item_id)
                if self.workflow.should_stop_execution():
                    return
                item = self.workflow.exploration_pool.get(slot.active_item_id)
                if item.status == "retired":
                    slot.active_item_id = None
                    next_step = ExplorerStep.SELECT_DIRECTION
                elif item.status == "exploring" and not item.experiment_result:
                    # Bounced pre-launch by Experimenter.
                    slot.feedback = item.experiment_summary
                    next_step = ExplorerStep.IMPLEMENT_AND_PROBE
                else:
                    next_step = ExplorerStep.CONCLUDE_EXPLORATION
                EXPLORER_STATE_GRAPH.validate_transition(slot.state, next_step)
                slot.state = next_step
                self.workflow.save_checkpoint()
                if slot.agent is not None:
                    await slot.agent.rotate_conversation_if_needed()
                continue

            agent = await self.ensure_slot_agent(slot, workspace_id)
            agent.bound_slot = slot
            agent.record_draft_path = record_draft
            agent.spec_draft_path = spec_draft
            agent.step_next_state = None
            record_draft.unlink(missing_ok=True)
            spec_draft.unlink(missing_ok=True)

            if slot.state == ExplorerStep.BLIND_CHECK:
                await self.execute_blind_check_step(slot, agent)
                self.workflow.save_checkpoint()
                await agent.rotate_conversation_if_needed()
                continue

            spec = EXPLORER_STATE_GRAPH.get(slot.state)
            assert spec.template is not None
            agent.refresh_system_prompt(exploration_id=slot.active_item_id)
            prompt = self.render_slot_step_prompt(
                slot,
                agent,
                template=spec.template,
                record_draft=record_draft,
                spec_draft=spec_draft,
            )

            try:
                usage_nodes = (
                    (slot.active_item_id,)
                    if (slot.active_item_id and slot.active_item_id != BASELINE_ID)
                    else ()
                )
                prior_bound = agent.temporary_bound_node_ids
                agent.temporary_bound_node_ids = usage_nodes
                try:
                    await agent.request_submission(
                        prompt,
                        spec.expected_tool_calls(),
                        retry_prompt=(
                            f"Complete the `{slot.state}` step now by calling one of "
                            f"{sorted(spec.exit_tools)}."
                        ),
                    )
                finally:
                    agent.temporary_bound_node_ids = prior_bound
                next_state = agent.step_next_state or ExplorerStep.SELECT_DIRECTION
                EXPLORER_STATE_GRAPH.validate_transition(
                    slot.state,
                    next_state,
                    trigger=str(slot.state),
                )
                was_study = slot.state == ExplorerStep.STUDY_PRIMARY
                slot.state = next_state
                if next_state in (ExplorerStep.PREPARE_BASELINE, ExplorerStep.ADOPT_REFERENCE):
                    self.baseline_claim_owner_slot = slot.slot_index
                if was_study and self.primary_study_owner_slot == slot.slot_index:
                    self.primary_study_owner_slot = None
                    self.wake_all()
                self.workflow.save_checkpoint()
                if next_state != ExplorerStep.BLIND_CHECK:
                    await agent.rotate_conversation_if_needed()

            except AgentKickedTurnError as kick:
                if self.primary_study_owner_slot == slot.slot_index:
                    self.primary_study_owner_slot = None
                if self.baseline_claim_owner_slot == slot.slot_index:
                    self.baseline_claim_owner_slot = None
                self.apply_in_flight_kick_reset(slot, kick)
                self.workflow.save_checkpoint()
            except AgentTransientTurnError:
                await asyncio.sleep(1.0)
            except AgentQuotaExhaustedError as quota_err:
                if self.primary_study_owner_slot == slot.slot_index:
                    self.primary_study_owner_slot = None
                if self.baseline_claim_owner_slot == slot.slot_index:
                    self.baseline_claim_owner_slot = None
                await self.handle_explorer_quota_failover(slot, agent, quota_err)

    def apply_in_flight_kick_reset(
        self,
        slot: ExplorerSlot,
        kick: AgentKickedTurnError,
    ) -> None:
        """Retire any poisoned in-flight candidate node and reset `slot` cleanly to a `reset_origins` state."""
        if slot.active_item_id and slot.active_item_id != BASELINE_ID:
            eid = slot.active_item_id
            with suppress(FileNotFoundError):
                item = self.workflow.exploration_pool.get(eid)
                if item.status in ("exploring", "pending_confirmation"):
                    self.workflow.exploration_pool.update(
                        eid,
                        status="retired",
                        branch_stop_reason=f"Watchdog circuit-breaker respawn: {kick.directive.reason}",
                    )
                    slot.dead_ends.append(
                        DeadEndAutopsy(
                            attempted_route=f"#{eid} ({item.name})",
                            physical_falsification=kick.directive.reason,
                            archived_patch_path=kick.directive.archive_patch_path,
                        )
                    )
            slot.active_item_id = None

        target = slot.kick_reset_target or ExplorerStep.SELECT_DIRECTION
        slot.kick_reset_target = None
        if target == ExplorerStep.STUDY_PRIMARY:
            slot.study_mode = "self_requested"
        EXPLORER_STATE_GRAPH.validate_transition(
            slot.state,
            target,
            trigger="kick_and_respawn",
            is_kick_reset=True,
        )
        slot.state = target
        slot.pending_conclusion = None
        slot.prose_fix_used = False
        slot.live_focus = None
        slot.feedback = None

    async def execute_blind_check_step(
        self,
        slot: ExplorerSlot,
        agent: ExplorerAgent,
    ) -> None:
        """Run fresh cross-family blind `Checker` sign-off and apply approval, 1-shot prose fix, or Option-A respawn."""
        pending = slot.pending_conclusion
        if pending is None or slot.active_item_id is None:
            slot.state = ExplorerStep.SELECT_DIRECTION
            return
        eid = pending.exploration_id
        item = self.workflow.exploration_pool.get(eid)
        is_base = eid == BASELINE_ID
        is_finish = pending.action == "finish"

        spec = PublicationCandidateSpec(
            exploration_id=eid,
            is_baseline=is_base,
            publish=pending.publish,
            is_finish=is_finish,
            requested_adopted_conditions=pending.adopted_conditions,
            author_claim_headline=pending.analysis_summary,
            knowledge_note=pending.knowledge_note,
        )
        check, checker_name, checker_model = await self.workflow.checker_sidecar.review_publication(
            [spec],
            author=agent,
        )
        verdict = check.verdicts[0]

        if verdict.approved:
            self.workflow.exploration_pool.update(
                eid,
                status="mature",
                adopted_conditions=[] if is_base else list(verdict.adopted_conditions),
                analysis_summary=pending.analysis_summary,
                checker_name=checker_name,
                checker_model=checker_model,
            )
            append_decision_ledger_entry(
                self.workflow.session_directory,
                candidate_id=eid,
                title=item.name,
                outcome="mature",
                rationale=verdict.reason,
            )
            if (
                pending.knowledge_note is not None
                and verdict.approve_knowledge_note
                and isinstance(pending.knowledge_note, KnowledgeNoteProposal)
            ):
                with suppress(Exception):
                    commit_approved_knowledge_note(self.workflow, pending.knowledge_note)

            if is_base:
                self.workflow.checkpoint.baseline_settled = True

            if check.stop_confirmation is not None:
                rev = self.workflow.task.current_task
                self.workflow.task.record_stop(
                    TaskStop(
                        cause="condition",
                        reason=check.stop_confirmation.stop_condition,
                        revision_number=rev.revision_number if rev is not None else 1,
                        evidence=check.stop_confirmation.reason,
                    )
                )

            slot.active_item_id = None
            slot.pending_conclusion = None
            slot.prose_fix_used = False
            slot.feedback = None
            next_step = (
                ExplorerStep.STUDY_PRIMARY
                if (is_base and not self.workflow.checkpoint.target_profile_baseline_calibrated)
                else ExplorerStep.SELECT_DIRECTION
            )
            if next_step == ExplorerStep.STUDY_PRIMARY:
                slot.study_mode = "calibrate_baseline"
                self.primary_study_owner_slot = slot.slot_index
            EXPLORER_STATE_GRAPH.validate_transition(ExplorerStep.BLIND_CHECK, next_step)
            slot.state = next_step
            self.wake_all()
            return

        if verdict.rejection_kind == "prose_only" and not slot.prose_fix_used and not is_base:
            slot.prose_fix_used = True
            slot.pending_conclusion = None
            slot.feedback = verdict.reason
            self.workflow.exploration_pool.update(eid, status="exploring")
            EXPLORER_STATE_GRAPH.validate_transition(
                ExplorerStep.BLIND_CHECK,
                ExplorerStep.CONCLUDE_EXPLORATION,
            )
            slot.state = ExplorerStep.CONCLUDE_EXPLORATION
            return

        if is_base:
            # `#0` baseline launch/parity defect: reopen `#0` in `CONCLUDE_EXPLORATION` so Explorer can `retry_experiment`.
            slot.pending_conclusion = None
            slot.feedback = verdict.reason
            self.workflow.exploration_pool.update(eid, status="exploring")
            slot.state = ExplorerStep.CONCLUDE_EXPLORATION
            return

        # Option A: Directional, premise, parity, regression, or bloat rejection on `#1+`!
        # 1) Retire `#k` immediately to preserve its falsified lineage and measurements/patch.
        patch_path = self.workflow.exploration_pool.item_file(
            eid, "workspace.patch", name=item.name
        )
        if item.code_workspace_path and Path(item.code_workspace_path).is_dir():
            with suppress(Exception):
                archive_retired_workspace(Path(item.code_workspace_path), patch_path)

        pool_updates: dict[str, Any] = {
            "status": "retired",
            "branch_stop_reason": f"Blind Checker rejected ({verdict.rejection_kind}): {verdict.reason}",
            "analysis_summary": pending.analysis_summary,
            "checker_name": checker_name,
            "checker_model": checker_model,
        }
        if verdict.invalidate_measurements:
            pool_updates["measurements"] = []
        self.workflow.exploration_pool.update(eid, pool_updates)
        append_decision_ledger_entry(
            self.workflow.session_directory,
            candidate_id=eid,
            title=item.name,
            outcome="retired (checker rejection)",
            rationale=verdict.reason,
        )

        # 2) Joint accountability signal for `Watchdog` if `Watchdog` previously passed `#k` via `observe`.
        self.workflow.record_checker_directional_rejection(eid, verdict.reason)

        # 3) De-poisoned Turn-1 respawn onto a clean parent branch (`#k+1`)!
        autopsy = DeadEndAutopsy(
            attempted_route=f"#{eid} ({item.name}): {item.description}",
            physical_falsification=verdict.reason,
            archived_patch_path=str(patch_path) if patch_path.is_file() else None,
        )
        slot.dead_ends.append(autopsy)
        briefing = self.workflow.build_slot_depoisoned_briefing(
            slot,
            reason=verdict.reason,
            latest_autopsy=autopsy,
        )
        await agent.kick_and_respawn(
            KickDirective(
                reason=f"Checker Option-A directional/bloat rejection on #{eid}: {verdict.reason[:180]}",
                sender=checker_name,
                briefing=briefing,
            )
        )
        slot.active_item_id = None
        slot.pending_conclusion = None
        slot.prose_fix_used = False
        slot.feedback = None
        next_step = (
            ExplorerStep.STUDY_PRIMARY
            if self.workflow.should_route_slot_to_impasse_study(slot)
            else ExplorerStep.SELECT_DIRECTION
        )
        EXPLORER_STATE_GRAPH.validate_transition(ExplorerStep.BLIND_CHECK, next_step)
        slot.state = next_step
        self.wake_all()

    def render_slot_step_prompt(
        self,
        slot: ExplorerSlot,
        agent: ExplorerAgent,
        *,
        template: str,
        record_draft: Path,
        spec_draft: Path,
    ) -> str:
        """Render `common/user.j2` + the active small-step `.j2` template with exact disk paths."""
        rev = self.workflow.task.current_task
        assert rev is not None
        user_hdr = self.workflow.render_role_prompt(
            "common/user.j2",
            {
                "viewer_workgroup": agent.workgroup.workgroup_name,
                "viewer_member": agent.get_full_name(),
            },
            exploration_id=slot.active_item_id,
        )
        ctx: dict[str, Any] = {
            "task_file": rev.revision_file_path.resolve(),
            "record_draft_path": record_draft,
            "spec_draft_path": spec_draft,
            "feedback": slot.feedback,
            "comparison_catalog": self.workflow.comparison_catalog_summary(),
        }

        if slot.state == ExplorerStep.STUDY_PRIMARY:
            ctx.update(
                {
                    "study_mode": slot.study_mode or "cold_start",
                    "tool": "complete_primary_study",
                }
            )
        elif slot.state in (ExplorerStep.ADOPT_REFERENCE, ExplorerStep.PREPARE_BASELINE):
            ctx.update(
                {
                    "can_adopt_references": bool(
                        self.workflow.reference_sessions and not self.workflow.has_baseline_item()
                    ),
                    "adoption_tool": "submit_reference_adoption",
                    "tool": "submit_exploration_item",
                }
            )
        elif slot.state == ExplorerStep.SELECT_DIRECTION:
            if slot.suggested_direction is None and self.workflow.checkpoint.requested_directions:
                slot.suggested_direction = self.workflow.checkpoint.requested_directions.pop(0)
            parent_item: ExplorationItem | None = None
            if slot.continuation_parent_id:
                with suppress(FileNotFoundError):
                    parent_item = self.workflow.exploration_pool.get(slot.continuation_parent_id)
            elif mature_items := [
                it for it in self.workflow.exploration_pool.list() if it.status == "mature"
            ]:
                parent_item = mature_items[-1]
            if parent_item is not None and parent_item.exploration_id:
                pdir = self.workflow.exploration_pool.item_directory(
                    parent_item.exploration_id, parent_item.name
                )
                ctx["exploration_item"] = parent_item
                ctx["exploration_record_path"] = pdir / parent_item.exploration_record_path
            ctx.update(
                {
                    "suggested_direction": slot.suggested_direction,
                    "tool": "submit_exploration_item",
                    "study_tool": "request_primary_study",
                }
            )
        elif slot.state in (ExplorerStep.IMPLEMENT_AND_PROBE, ExplorerStep.CONCLUDE_EXPLORATION):
            assert slot.active_item_id is not None
            item = self.workflow.exploration_pool.get(slot.active_item_id)
            item_dir = self.workflow.exploration_pool.item_directory(slot.active_item_id, item.name)
            parent_ws: list[tuple[str, str]] = []
            for pid in item.parent_exploration_ids:
                with suppress(FileNotFoundError):
                    p_it = self.workflow.exploration_pool.get(pid)
                    if p_it.code_workspace_path:
                        parent_ws.append((pid, p_it.code_workspace_path))
            ctx.update(
                {
                    "exploration_item": item,
                    "exploration_record_path": item_dir / item.exploration_record_path,
                    "artifacts_directory": item_dir / ARTIFACTS_DIR_NAME,
                    "experiment_report_markdown_path": item_dir
                    / EXPERIMENT_REPORT_MARKDOWN_FILENAME,
                    "parent_workspaces": parent_ws,
                    "parent_workspace_path": parent_ws[0][1] if parent_ws else None,
                    "provisioned_from_parent_id": item.provisioned_from_parent_id,
                    "calibrate_target_profile": (
                        slot.active_item_id == BASELINE_ID
                        and not self.workflow.checkpoint.target_profile_baseline_calibrated
                    ),
                    "tool": (
                        "submit_exploration_update"
                        if slot.state == ExplorerStep.IMPLEMENT_AND_PROBE
                        else "submit_next_action"
                    ),
                }
            )

        body = self.workflow.render_role_prompt(
            template,
            ctx,
            exploration_id=slot.active_item_id,
        )
        return merge_prompts([user_hdr, body])

    async def ensure_slot_agent(
        self,
        slot: ExplorerSlot,
        workspace_id: str,
    ) -> ExplorerAgent:
        """Ensure one live quota-eligible `ExplorerAgent` bound to `slot`."""
        group = self.workflow.workgroups.ensure(EXPLORERS_WORKGROUP_NAME)
        await group.reactivate_members(self.workflow)
        if slot.agent is not None and slot.agent.state not in (
            AgentState.RETIRED,
            AgentState.FAILED,
        ):
            return slot.agent
        created = await self.workflow.agent_scheduler.create_agent(
            agent_class=ExplorerAgent,
            workgroup=group,
            workflow=self.workflow,
            workspace_id=workspace_id,
            is_entry_agent=False,
            saved_agent_name=slot.saved_agent_name,
        )
        slot.agent = created
        slot.saved_agent_name = created.agent_name
        created.bound_slot = slot
        self.workflow.save_checkpoint()
        return created

    async def handle_explorer_quota_failover(
        self,
        slot: ExplorerSlot,
        agent: ExplorerAgent,
        error: AgentQuotaExhaustedError,
    ) -> None:
        """Report quota depletion on `agent`, discard it from `explorers`, and fail over onto backup quota."""
        await self.workflow.agent_scheduler.report_quota_exhausted(agent, reason=str(error))
        await agent.workgroup.discard_member(agent)
        slot.agent = None
        slot.saved_agent_name = None
        if not self.workflow.agent_scheduler.has_healthy_quota((ExplorerAgent,)):
            raise error
