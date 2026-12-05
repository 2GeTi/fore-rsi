# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Schedule persistent Explorer workgroups across baseline `#0`, direction review, and conclusion.

`ExplorationSubflow` runs baseline `#0` setup (or `--reference` frontier adoption) in `workgroup-1`,
leases cross-model `Checker` reviewers on demand from the shared elastic `CheckerPool` (`checkers`),
persists reusable target architecture notes to `shared/target_profile.md` once when absent, and
drives each persistent `Workgroup` (`workgroup-1..K`) through one cohesive `WorkgroupSlot` state
machine and linear async round loop (`select_direction -> implement -> await experiment -> conclude`).
"""

import asyncio
import re
from collections import deque
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal

from loguru import logger

from forersi.agent_runtimes import canonical_harness_name
from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.agent_scheduler import Quota
from forersi.workflow_runtimes.base_agent import (
    AgentQuotaExhaustedError,
    AgentState,
    AgentTransientTurnError,
    extract_quota_errors,
    first_recoverable_fault,
)
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    ExplorationPool,
)
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflow_runtimes.workspace_provisioning import (
    provision_workspace_checkout,
)

from ..agents.explorer import ExplorerAgent
from ..checkpoint import (
    DefaultWorkflowCheckpoint,
    EvaluationMode,
    ExplorationGroupCheckpoint,
    WorkgroupStage,
)
from ..workspaces import (
    inside_directory,
    reclaim_retired_workspaces,
    release_empty_checkout,
    same_directory,
)
from .baseline_lifecycle import (
    broadcast_baseline_notice,
    broadcast_mature_node_notice,
    initialize_explorers,
    settle_baseline,
)
from .checker_pool import CheckerPool

if TYPE_CHECKING:
    from ..workflow import DefaultWorkflow

type SearchState = tuple[int, tuple[tuple[str, str], ...]]


@dataclass(frozen=True)
class NewExplorationRound:
    """Assignment parameters for a workgroup beginning or resuming direction selection."""

    suggested_direction: str | None = None
    required_parent_exploration_id: str | None = None
    initial_feedback: str | None = None


@dataclass(frozen=True)
class NoViableDirectionFound:
    """Returned when a workgroup finds no viable direction at `search_state` and parks until frontier changes."""

    search_state: SearchState


@dataclass(frozen=True)
class ReadyToConclude:
    """Returned when implementation completes without queuing an external/team experiment."""

    initial_feedback: str | None = None
    allow_in_node_loop: bool = True


@dataclass(frozen=True)
class InNodeContinuation:
    """Returned when `conclude_item` loops back to `implement_and_review_item` on the same node."""

    feedback: str | None = None


type TaskStopped = Literal["task_stopped"]
type RoundDecision = NewExplorationRound | NoViableDirectionFound | TaskStopped
type ImplementationOutcome = asyncio.Future[str] | ReadyToConclude | RoundDecision
type ConclusionOutcome = InNodeContinuation | RoundDecision


@dataclass
class WorkgroupSlot:
    """Single source of truth for one persistent exploration workgroup (`workgroup-k`).

    Stage transitions:
        `select_direction` --> `review_direction` --> `implement`
            --> [`await_experiment`] --> `conclude` --> [`review_continuation`]
            +-- `InNodeContinuation` (`retry_experiment` / `advance_experiment`) --> `implement`
            +-- `NewExplorationRound` --> `select_direction`
            +-- `NoViableDirectionFound` --> `idle_search_state` set (`driver_task` exits)
    """

    workgroup: Workgroup
    stage: WorkgroupStage = "select_direction"
    item_id: str | None = None
    suggested_direction: str | None = None
    required_parent_exploration_id: str | None = None
    direction_feedback: str | None = None
    awaiting_implementation_review: bool = False
    submitted_parent_entries: dict[str, str] = field(default_factory=dict)
    submitted_evaluation_mode: EvaluationMode | None = None
    continuation_conclusion: str | None = None
    continuation_publish: bool = False
    pending_experiment: asyncio.Future[str] | None = None

    dormant: bool = False
    idle_search_state: SearchState | None = None
    proposing_direction: bool = False
    active_llm_step: bool = False
    finish_review_attempts: int = 0
    rounds_without_progress: int = 0
    consecutive_aborted_rounds: int = 0
    transient_recoveries: int = 0
    paused_error: AgentTransientTurnError | None = None
    paused_retry_at: float | None = None
    round_started_at: float | None = None
    driver_task: asyncio.Task[None] | None = None

    def current_round_spec(self) -> NewExplorationRound:
        """Return the active direction-selection parameters held by this slot."""
        return NewExplorationRound(
            suggested_direction=self.suggested_direction,
            required_parent_exploration_id=self.required_parent_exploration_id,
            initial_feedback=self.direction_feedback,
        )

    def begin_round(self, assignment: NewExplorationRound = NewExplorationRound()) -> None:
        """Reset per-item fields and enter `select_direction` for `assignment`."""
        self.stage = "select_direction"
        self.item_id = None
        self.suggested_direction = assignment.suggested_direction
        self.required_parent_exploration_id = assignment.required_parent_exploration_id
        self.direction_feedback = assignment.initial_feedback
        self.awaiting_implementation_review = False
        self.submitted_parent_entries.clear()
        self.submitted_evaluation_mode = None
        self.continuation_conclusion = None
        self.continuation_publish = False
        self.pending_experiment = None

    def enter_direction_review(self, item_id: str) -> None:
        """Record a newly submitted proposal awaiting `CheckerPool` direction review."""
        self.stage = "review_direction"
        self.item_id = item_id

    def enter_implement(
        self,
        item_id: str,
        *,
        feedback: str | None = None,
        awaiting_review: bool = False,
        parent_entries: Mapping[str, str] | None = None,
        evaluation_mode: EvaluationMode | None = None,
    ) -> None:
        """Transition into `implement` while preserving any round `suggested_direction`."""
        self.stage = "implement"
        self.item_id = item_id
        self.direction_feedback = feedback
        self.awaiting_implementation_review = awaiting_review
        self.submitted_parent_entries = dict(parent_entries or {})
        self.submitted_evaluation_mode = evaluation_mode
        self.continuation_conclusion = None
        self.continuation_publish = False
        self.pending_experiment = None

    def enter_experiment_wait(
        self,
        item_id: str,
        completion: asyncio.Future[str],
    ) -> None:
        """Transition into `await_experiment` while `ExperimentSubflow` runs `item_id`."""
        self.stage = "await_experiment"
        self.item_id = item_id
        self.pending_experiment = completion
        self.direction_feedback = None
        self.awaiting_implementation_review = False
        self.submitted_parent_entries.clear()
        self.submitted_evaluation_mode = None
        self.continuation_conclusion = None
        self.continuation_publish = False

    def enter_conclude(self, item_id: str) -> None:
        """Transition into `conclude` once measurement or unmeasured implementation settles."""
        self.stage = "conclude"
        self.item_id = item_id
        self.pending_experiment = None
        self.awaiting_implementation_review = False
        self.continuation_conclusion = None
        self.continuation_publish = False

    def enter_continuation_review(
        self,
        item_id: str,
        *,
        required_parent_id: str | None,
        conclusion: str,
        publish: bool,
    ) -> None:
        """Record a pending `review_progress` call so resume can finish Checker verification."""
        self.stage = "review_continuation"
        self.item_id = item_id
        self.required_parent_exploration_id = required_parent_id
        self.continuation_conclusion = conclusion
        self.continuation_publish = publish

    def reset_round_counters(self) -> None:
        """Clear per-node review, abort, and stall-streak counters when a branch finishes."""
        self.finish_review_attempts = 0
        self.consecutive_aborted_rounds = 0
        self.rounds_without_progress = 0
        self.round_started_at = None

    def clear_pause(self) -> None:
        """Clear transient pause error and scheduled retry timestamp."""
        self.paused_error = None
        self.paused_retry_at = None

    def apply_checkpoint(self, cp: ExplorationGroupCheckpoint) -> None:
        """Populate slot fields from a reconciled `ExplorationGroupCheckpoint`."""
        self.stage = cp.stage
        self.item_id = cp.item_id
        self.suggested_direction = cp.suggested_direction
        self.required_parent_exploration_id = cp.required_parent_exploration_id
        self.direction_feedback = cp.direction_feedback
        self.awaiting_implementation_review = cp.awaiting_implementation_review
        self.submitted_parent_entries = dict(cp.submitted_parent_entries)
        self.submitted_evaluation_mode = cp.submitted_evaluation_mode
        self.continuation_conclusion = cp.continuation_conclusion
        self.continuation_publish = cp.continuation_publish
        self.finish_review_attempts = cp.finish_review_attempts
        self.rounds_without_progress = cp.rounds_without_progress

    def to_checkpoint(self, pool: ExplorationPool) -> ExplorationGroupCheckpoint:
        """Serialize this slot's current step position and counters into `ExplorationGroupCheckpoint`."""
        completed_stages: int | None = None
        if self.item_id is not None:
            with suppress(FileNotFoundError):
                completed_stages = len(pool.get(self.item_id).prior_stage_durations)
        return ExplorationGroupCheckpoint(
            workgroup_name=self.workgroup.workgroup_name,
            explorer_name=self.workgroup.saved_agent_names.get(ExplorerAgent.role_name),
            dormant=self.dormant,
            idle_search=self.idle_search_state is not None,
            finish_review_attempts=self.finish_review_attempts,
            rounds_without_progress=self.rounds_without_progress,
            stage=self.stage,
            item_id=self.item_id,
            completed_stages=completed_stages,
            awaiting_implementation_review=self.awaiting_implementation_review,
            suggested_direction=self.suggested_direction,
            required_parent_exploration_id=self.required_parent_exploration_id,
            direction_feedback=self.direction_feedback,
            submitted_parent_entries=dict(self.submitted_parent_entries),
            submitted_evaluation_mode=self.submitted_evaluation_mode,
            continuation_conclusion=self.continuation_conclusion,
            continuation_publish=self.continuation_publish,
        )


class ExplorationSubflow:
    """Own baseline `#0` initialization and persistent `WorkgroupSlot` round coroutines.

    Workgroup lifecycle:
        [workgroup-1 baseline] (`baseline_lifecycle.py`)
            +-- `--reference` attached --> `initialize_empty_pool` (adopt `#0..#K` & `shared/` docs,
            |                              or fall back to `study_framework` + fresh `#0`)
            +-- cold start             --> `ensure_target_profile` (`shared/target_profile.md`)
                                           --> `prepare_baseline` (`#0`) --> static Checker review
            +-- `experiment_spec` set  --> head-queue `#0` (`slot.enter_experiment_wait`, pane in
            |                              `SLEEPING`), open `workgroup-2..K` immediately, then
            |                              `conclude_item("#0")` --> `settle_baseline` --> continue
            +-- `experiment_spec` null --> `#0` mature --> continue into candidate rounds
        [persistent `workgroup-1..K` slot coroutines (`run_slot`)]
            `select_direction` --> `drive_item` (iterative loop: `implement_and_review_item`
            --> [`await pending_experiment`] --> `conclude_item`)
            +-- `retry_experiment` / `advance_experiment` --> iterate same node in place
            +-- `continue_exploration` / `start_new_round` --> start next round in same slot
            +-- `finish` / `no_viable_direction` --> park `slot.idle_search_state` until frontier changes
            +-- quota scaled down --> park surplus slots (`slot.dormant = True`, panes open)
    """

    PAUSED_GROUP_COOLDOWN_SECONDS: ClassVar[float] = 60.0

    def __init__(self, workflow: "DefaultWorkflow", workspace_id: str) -> None:
        """Initialize cohesive `slots` table, direction request queue, and CheckerPool."""
        self.workflow = workflow
        self.workspace_id = workspace_id
        self.slots: dict[Workgroup, WorkgroupSlot] = {}
        self.requested_directions: deque[str] = deque()
        self.state_changed = asyncio.Event()

        self.baseline_initialized = False
        self.baseline_group: Workgroup | None = None
        self.baseline_settled = False
        self.baseline_attempts = 0
        self.target_profile_attempted = False
        self.target_profile_lock = asyncio.Lock()
        self.consecutive_no_direction_count = 0

        if workflow.checker_pool is None:
            workflow.checker_pool = CheckerPool(workflow, workspace_id)
        workflow.agent_scheduler.on_capacity_change = self.publish_explorer_slots

    def slot(self, group: Workgroup) -> WorkgroupSlot:
        """Return or create the `WorkgroupSlot` owning `group`'s state and counters."""
        existing = self.slots.get(group)
        if existing is None:
            existing = WorkgroupSlot(workgroup=group)
            self.slots[group] = existing
        return existing

    async def run(self) -> None:
        """Prepare baseline `#0` and supervise persistent `WorkgroupSlot` coroutines until done."""
        if self.workflow.task.should_stop:
            self.workflow.initial_reference_resolved.set()
            return
        try:
            if not self.baseline_initialized:
                try:
                    await initialize_explorers(self)
                finally:
                    self.workflow.initial_reference_resolved.set()
                if not self.baseline_initialized:
                    return
            else:
                self.workflow.initial_reference_resolved.set()
                await self.wait_for_team_quota()

            scheduler = self.workflow.agent_scheduler
            async with asyncio.TaskGroup() as tasks:
                while not self.workflow.task.should_stop:
                    state_changed = self.state_changed
                    quota_changed = scheduler.quota_changed
                    quota = self.explorer_workgroup_quota()
                    await self.reconcile_workgroup_pool(quota, tasks)

                    for slot in self.slots.values():
                        if slot.driver_task is not None and slot.driver_task.done():
                            slot.driver_task.result()

                    running_drivers = [
                        slot
                        for slot in self.slots.values()
                        if slot.driver_task is not None and not slot.driver_task.done()
                    ]
                    if self.paused_errors() and not self.has_unpaused_live_progress():
                        for slot in running_drivers:
                            assert slot.driver_task is not None
                            slot.driver_task.cancel()
                        break
                    if not running_drivers and not self.requested_directions and quota != 0:
                        break
                    await self.wait_for_signal(state_changed, quota_changed)

            if not self.workflow.task.should_stop and (paused := self.paused_errors()):
                raise paused[0]
        except BaseException as error:
            if first_recoverable_fault(error) is not None:
                self.workflow.shutting_down = True
            raise
        finally:
            if self.workflow.checker_pool is not None:
                await self.workflow.checker_pool.close()

    # ------------------------------------------------------------------
    # Per-slot lifecycle coroutine: propose -> implement -> conclude
    # ------------------------------------------------------------------

    async def run_slot(self, slot: WorkgroupSlot) -> None:
        """Drive one persistent `WorkgroupSlot` across rounds until parked idle, dormant, or stopped."""
        try:
            while (
                not self.workflow.task.should_stop
                and not slot.dormant
                and slot.idle_search_state is None
            ):
                try:
                    decision = await self.execute_slot_round(slot)
                except AgentTransientTurnError as error:
                    slot.paused_error = error
                    await slot.workgroup.discard_failed_members()
                    self.workflow.save_checkpoint()
                    self.wake_dispatcher()
                    if not await self.wait_transient_recovery(slot, error):
                        return
                    continue
                except BaseException as error:
                    if (
                        not isinstance(error, asyncio.CancelledError)
                        and (quota_err := await self.try_recover_quota_fault(error)) is not None
                    ):
                        await slot.workgroup.discard_failed_members()
                        self.workflow.save_checkpoint()
                        logger.warning(
                            "Model quota exhausted in {}; failing over to remaining healthy model slots: {}",
                            slot.workgroup.workgroup_name,
                            quota_err,
                        )
                        self.wake_dispatcher()
                        continue
                    raise

                slot.clear_pause()
                slot.transient_recoveries = 0
                match decision:
                    case NewExplorationRound() as next_round:
                        slot.begin_round(next_round)
                        self.workflow.save_checkpoint()
                        self.wake_dispatcher()
                    case NoViableDirectionFound(search_state=search_state):
                        if slot.workgroup is self.baseline_group:
                            self.mark_baseline_settled()
                        slot.reset_round_counters()
                        if self.requested_directions:
                            slot.begin_round(
                                NewExplorationRound(
                                    suggested_direction=self.requested_directions.popleft()
                                )
                            )
                            self.workflow.save_checkpoint()
                        elif search_state != self.current_search_state():
                            slot.begin_round(NewExplorationRound())
                            self.workflow.save_checkpoint()
                        else:
                            slot.idle_search_state = search_state
                            slot.begin_round(NewExplorationRound())
                            self.workflow.save_checkpoint()
                            return
                    case "task_stopped":
                        if slot.workgroup is self.baseline_group:
                            self.mark_baseline_settled()
                        slot.reset_round_counters()
                        self.workflow.save_checkpoint()
                        return
        finally:
            self.wake_dispatcher()

    async def execute_slot_round(self, slot: WorkgroupSlot) -> RoundDecision:
        """Execute or resume the current round on `slot` from `slot.stage`."""
        group = slot.workgroup
        if slot.stage == "select_direction" or slot.item_id is None:
            if self.should_park_surplus(slot):
                await self.park_slot_dormant(slot)
                return "task_stopped"
            if (
                slot.suggested_direction is None
                and slot.required_parent_exploration_id is None
                and self.requested_directions
            ):
                slot.suggested_direction = self.requested_directions.popleft()
                self.workflow.save_checkpoint()

            async with self.llm_step_gate(slot):
                if slot.round_started_at is None:
                    slot.round_started_at = self.workflow.task.elapsed_seconds
                if not await self.ensure_group_members(group):
                    return "task_stopped"
                await self.replace_reconfigured_members(group)
                if not await self.ensure_group_members(group):
                    return "task_stopped"
                if slot.direction_feedback is None:
                    if slot.required_parent_exploration_id is not None:
                        await group.member(ExplorerAgent).reset_conversation_if_bloated(
                            max_prompt_tokens=180_000
                        )
                    else:
                        await group.member(ExplorerAgent).reset_conversation_if_bloated()
                selected = await self.select_direction(group, slot.current_round_spec())
            if isinstance(selected, (NewExplorationRound, NoViableDirectionFound)):
                await self.reclaim_workspaces_if_needed()
                return selected
            if selected is None:
                return "task_stopped"
            slot.enter_implement(selected)
            self.workflow.save_checkpoint()

        elif slot.stage == "review_direction":
            item_id = slot.item_id
            async with self.llm_step_gate(slot):
                if not await self.ensure_group_members(group):
                    return "task_stopped"
                explorer = group.member(ExplorerAgent)
                assert self.workflow.checker_pool is not None
                review = await self.workflow.checker_pool.review_direction(explorer, item_id)
                if review is None:
                    self.retire_pending_direction(
                        item_id, "No decision was submitted before attempts ran out."
                    )
                    await self.reclaim_workspaces_if_needed()
                    return self.round_after_aborted_item(group)
                approved, feedback = review
                if not approved:
                    retry_spec = NewExplorationRound(
                        suggested_direction=slot.suggested_direction,
                        required_parent_exploration_id=slot.required_parent_exploration_id,
                        initial_feedback=feedback,
                    )
                    slot.begin_round(retry_spec)
                    self.workflow.save_checkpoint()
                    selected = await self.select_direction(group, retry_spec)
                    if isinstance(selected, (NewExplorationRound, NoViableDirectionFound)):
                        await self.reclaim_workspaces_if_needed()
                        return selected
                    if selected is None:
                        return "task_stopped"
                    item_id = selected
            slot.enter_implement(item_id)
            self.workflow.save_checkpoint()

        assert slot.item_id is not None
        return await self.drive_item(slot, slot.item_id)

    async def drive_item(self, slot: WorkgroupSlot, item_id: str) -> RoundDecision:
        """Iteratively run `implement -> [await experiment] -> conclude` across in-node stages."""
        group = slot.workgroup
        conclude_feedback: str | None = None
        allow_in_node_loop = True

        while not self.workflow.task.should_stop:
            if slot.stage == "implement":
                async with self.llm_step_gate(slot):
                    if not await self.ensure_group_members(group):
                        if item_id == BASELINE_ID:
                            self.mark_baseline_settled()
                        return "task_stopped"
                    explorer = group.member(ExplorerAgent)
                    if slot.awaiting_implementation_review:
                        explorer.submitted_parent_entries = dict(slot.submitted_parent_entries)
                        explorer.submitted_evaluation_mode = slot.submitted_evaluation_mode
                    impl_outcome = await self.implement_and_review_item(
                        group,
                        item_id,
                        skip_initial_explore=slot.awaiting_implementation_review,
                        initial_feedback=slot.direction_feedback,
                        had_checker_feedback=bool(slot.direction_feedback),
                    )
                match impl_outcome:
                    case asyncio.Future() as completion:
                        slot.enter_experiment_wait(item_id, completion)
                        self.workflow.save_checkpoint()
                    case ReadyToConclude(
                        initial_feedback=fb,
                        allow_in_node_loop=can_loop,
                    ):
                        conclude_feedback = fb
                        allow_in_node_loop = can_loop
                        slot.enter_conclude(item_id)
                        self.workflow.save_checkpoint()
                    case decision:
                        await self.reclaim_workspaces_if_needed()
                        return decision

            if slot.stage == "await_experiment":
                slot.transient_recoveries = 0
                slot.consecutive_aborted_rounds = 0
                completion = slot.pending_experiment
                if completion is not None:
                    await completion
                if self.workflow.task.should_stop:
                    if item_id == BASELINE_ID:
                        self.mark_baseline_settled()
                    return "task_stopped"
                slot.enter_conclude(item_id)
                self.workflow.save_checkpoint()

            await self.wait_until_can_conclude(item_id)
            if self.workflow.task.should_stop:
                if item_id == BASELINE_ID:
                    self.mark_baseline_settled()
                return "task_stopped"

            async with self.llm_step_gate(slot):
                conc_outcome = await self.conclude_item(
                    group,
                    item_id,
                    initial_feedback=conclude_feedback,
                    allow_in_node_loop=allow_in_node_loop,
                )
            conclude_feedback = None
            allow_in_node_loop = True
            if isinstance(conc_outcome, InNodeContinuation):
                slot.enter_implement(item_id, feedback=conc_outcome.feedback)
                self.workflow.save_checkpoint()
                continue
            await self.reclaim_workspaces_if_needed()
            return conc_outcome

        if item_id == BASELINE_ID:
            self.mark_baseline_settled()
        return "task_stopped"

    # ------------------------------------------------------------------
    # Direction selection, implementation review, and unified conclusion
    # ------------------------------------------------------------------

    async def select_direction(
        self,
        group: Workgroup,
        assignment: NewExplorationRound,
        *,
        initial_feedback: str | None = None,
    ) -> str | NewExplorationRound | NoViableDirectionFound | None:
        """Propose a candidate direction concurrently and obtain Checker approval.

        Proposal and review loop:
            `explorer.propose_direction`
                +-- `None` (constrained parent exhausted) --> `NewExplorationRound()` (open frontier)
                +-- `None` (open frontier saturated)      --> `NoViableDirectionFound`
                +-- `item_id` --> `checker_pool.review_direction(explorer, item_id)`
                                      +-- approved --> return `item_id`
                                      +-- rejected --> retry with feedback up to `max_attempts`
        """
        explorer = group.member(ExplorerAgent)
        slot = self.slot(group)
        pending_suggestion = assignment.suggested_direction
        feedback: str | None = (
            initial_feedback if initial_feedback is not None else assignment.initial_feedback
        )
        limit = self.workflow.config.max_attempts
        try:
            for attempt in range(1, limit + 1):
                if self.workflow.task.should_stop:
                    return None
                explorer.current_exploration_item_id = None
                slot.begin_round(
                    NewExplorationRound(
                        suggested_direction=assignment.suggested_direction,
                        required_parent_exploration_id=assignment.required_parent_exploration_id,
                        initial_feedback=feedback,
                    )
                )
                self.workflow.save_checkpoint()
                state_before_propose = self.current_search_state()
                was_unconstrained = (
                    pending_suggestion is None
                    and assignment.suggested_direction is None
                    and assignment.required_parent_exploration_id is None
                )
                if pending_suggestion is not None:
                    explorer.add_to_inbox(
                        f"Consider this requested direction: {pending_suggestion}"
                    )
                    pending_suggestion = None
                if slot.round_started_at is None:
                    slot.round_started_at = self.workflow.task.elapsed_seconds
                slot.proposing_direction = True
                try:
                    exploration_item_id = await explorer.propose_direction(
                        feedback,
                        assignment.required_parent_exploration_id,
                    )
                finally:
                    slot.proposing_direction = False
                    if (submitted_id := explorer.current_exploration_item_id) is not None:
                        slot.enter_direction_review(submitted_id)
                        self.workflow.save_checkpoint()
                    if self.workflow.checker_pool is not None:
                        self.workflow.checker_pool.notify_direction_progress()
                if self.workflow.task.should_stop:
                    if exploration_item_id is not None:
                        stop = self.workflow.task.stop_decision
                        if stop is not None and stop.is_budget_limit:
                            slot.enter_direction_review(exploration_item_id)
                            self.workflow.save_checkpoint()
                        else:
                            self.retire_pending_direction(
                                exploration_item_id,
                                self.workflow.task.stop_reason or "Task stopped.",
                            )
                    return None
                if exploration_item_id is None:
                    if explorer.reported_no_viable_direction and not was_unconstrained:
                        slot.rounds_without_progress = 0
                        return NewExplorationRound()
                    if explorer.reported_no_viable_direction:
                        self.consecutive_no_direction_count += 1
                        if (
                            self.consecutive_no_direction_count >= 3
                            and self.consecutive_no_direction_count % 3 == 0
                        ):
                            self.workflow.request_watchdog_review(
                                f"{self.consecutive_no_direction_count} consecutive workgroups reported no "
                                "viable direction; audit whether the frontier is genuinely saturated or "
                                "idle quotas are burning tokens."
                            )
                    return NoViableDirectionFound(state_before_propose)
                self.consecutive_no_direction_count = 0
                assert self.workflow.checker_pool is not None
                review = await self.workflow.checker_pool.review_direction(
                    explorer, exploration_item_id
                )
                if review is None:
                    self.retire_pending_direction(
                        exploration_item_id,
                        "No decision was submitted before attempts ran out.",
                    )
                    return self.round_after_aborted_item(group)
                approved, feedback = review
                if approved:
                    return exploration_item_id
                if attempt == limit:
                    self.workflow.exploration_pool.update(
                        exploration_item_id,
                        branch_stop_reason=f"Direction proposal limit ({limit}) reached: {feedback}",
                    )
                    slot.rounds_without_progress = 0
                    return (
                        NoViableDirectionFound(self.current_search_state())
                        if was_unconstrained
                        else self.next_unconstrained_round()
                    )
        except BaseException:
            stop = self.workflow.task.stop_decision
            if (
                explorer.current_exploration_item_id is not None
                and stop is not None
                and not stop.is_budget_limit
            ):
                self.retire_pending_direction(
                    explorer.current_exploration_item_id,
                    stop.reason or "Selection interrupted before a decision.",
                )
            elif explorer.current_exploration_item_id is not None:
                slot.enter_direction_review(explorer.current_exploration_item_id)
                self.workflow.save_checkpoint()
            raise
        finally:
            explorer.current_exploration_item_id = None
        return None

    async def implement_and_review_item(
        self,
        group: Workgroup,
        exploration_item_id: str,
        *,
        skip_initial_explore: bool = False,
        initial_feedback: str | None = None,
        had_checker_feedback: bool = False,
    ) -> ImplementationOutcome:
        """Execute candidate changes (or `#0` command fixes), gate review by risk, and dispatch runs.

        Implementation and review loop:
            [auto-provision empty candidate checkout from primary parent via locked worktree/CoW]
            `explorer.explore_item`
                +-- stage-0 single-unit fast probe (isolated checkout, host preflight OK)
                |                                      --> fast-track directly to `ExperimentSubflow`
                +-- high-value / high-cost / rework    --> `checker.review_exploration`
                    +-- `approve` (`experiment_spec` set)  --> enqueue on `ExperimentSubflow` (`Future`)
                    +-- `approve` (`experiment_spec` null) --> `ReadyToConclude`
                    +-- `continue_exploration`             --> rework in place up to `max_attempts`
                    +-- `conclude_item`                    --> `ReadyToConclude(allow_in_node_loop=False)`
                    +-- `retire_workgroup`                 --> finalize node & start `next_unconstrained_round`
        """
        workflow = self.workflow
        if workflow.task.should_stop:
            return "task_stopped"
        if not await self.ensure_group_members(group):
            return "task_stopped"
        explorer = group.member(ExplorerAgent)
        slot = self.slot(group)

        exploration_pool = workflow.exploration_pool
        exploration_pool.update(exploration_item_id, status="exploring")
        seeded_high = bool(slot.suggested_direction)
        feedback: str | None = initial_feedback
        limit = workflow.config.max_attempts
        for attempt_index in range(limit):
            if workflow.task.should_stop:
                return "task_stopped"
            if not (skip_initial_explore and attempt_index == 0):
                if attempt_index == 0 and exploration_item_id != BASELINE_ID:
                    await self.ensure_candidate_workspace_provisioned(exploration_item_id)
                slot.enter_implement(exploration_item_id, feedback=feedback)
                workflow.save_checkpoint()
                if not await explorer.explore_item(exploration_item_id, feedback):
                    self.finalize_aborted_item(
                        group,
                        exploration_item_id,
                        "Explorer did not submit the implementation for review.",
                    )
                    return self.round_after_aborted_item(group)
            if self.can_bypass_implementation_review(
                exploration_item_id,
                evaluation_mode=explorer.submitted_evaluation_mode,
                had_checker_feedback=(attempt_index > 0 or had_checker_feedback),
            ):
                exploration_pool.update(
                    exploration_item_id,
                    record_entry=(
                        "\n**Exploration preflight — fast-tracked:** Single-unit screening probe "
                        "in isolated checkout passed host preflight.\n"
                    ),
                    parent_entries=explorer.submitted_parent_entries or None,
                )
                experiment_completion = workflow.experiments.queue_exploration_item_for_experiment(
                    exploration_item_id,
                    priority="high" if seeded_high else None,
                    evaluation_mode="screen",
                )
                if experiment_completion is None:
                    return "task_stopped"
                slot.enter_experiment_wait(exploration_item_id, experiment_completion)
                workflow.save_checkpoint()
                return experiment_completion

            slot.enter_implement(
                exploration_item_id,
                feedback=feedback,
                awaiting_review=True,
                parent_entries=explorer.submitted_parent_entries,
                evaluation_mode=explorer.submitted_evaluation_mode,
            )
            workflow.save_checkpoint()
            if workflow.task.should_stop:
                return "task_stopped"
            assert workflow.checker_pool is not None
            stopped_by_checker = False
            async with workflow.checker_pool.lease(
                explorer, item_id=exploration_item_id
            ) as checker:
                review = await checker.review_exploration(exploration_item_id)
                if review is not None and review["result"] == "retire_workgroup":
                    status = "mature" if exploration_item_id == BASELINE_ID else "retired"
                    exploration_pool.update(
                        exploration_item_id,
                        status=status,
                        analysis_summary=review["reason"],
                        record_entry=(
                            f"\n**Exploration review — {review['result']}:** {review['reason']}\n"
                        ),
                    )
                    if exploration_item_id == BASELINE_ID:
                        self.mark_baseline_settled()
                    stopped_by_checker = checker.apply_task_stop()
            if review is None:
                self.finalize_aborted_item(
                    group,
                    exploration_item_id,
                    "Checker did not submit the implementation review.",
                )
                return self.round_after_aborted_item(group)
            if review["result"] == "retire_workgroup":
                slot.reset_round_counters()
                if stopped_by_checker or workflow.task.should_stop:
                    return "task_stopped"
                return self.next_unconstrained_round()
            feedback = review["reason"]
            approved = review["result"] == "approve"
            item = exploration_pool.update(
                exploration_item_id,
                record_entry=f"\n**Exploration review — {review['result']}:** {feedback}\n",
                parent_entries=explorer.submitted_parent_entries if approved else None,
            )
            if approved:
                if exploration_item_id == BASELINE_ID:
                    broadcast_baseline_notice(
                        self,
                        f"[Baseline #{BASELINE_ID} evaluation update] Baseline #{BASELINE_ID} revised its "
                        "experiment_spec after an execution issue; check exploration #0's record "
                        "if your branch relies on the same evaluation setup.",
                        exclude_group=group,
                        include_experimenters=True,
                    )
                if not item.experiment_spec:
                    return ReadyToConclude()
                effective_priority = review.get("priority") or (
                    "high" if seeded_high else None
                )
                effective_eval_mode = (
                    review.get("evaluation_mode") or explorer.submitted_evaluation_mode
                )
                experiment_completion = workflow.experiments.queue_exploration_item_for_experiment(
                    exploration_item_id,
                    priority=effective_priority,
                    evaluation_mode=effective_eval_mode,
                )
                if experiment_completion is None:
                    return "task_stopped"
                slot.enter_experiment_wait(exploration_item_id, experiment_completion)
                workflow.save_checkpoint()
                return experiment_completion
            if review["result"] == "conclude_item":
                exploration_pool.update(exploration_item_id, experiment_spec=None)
                return ReadyToConclude(initial_feedback=feedback, allow_in_node_loop=False)

        self.finalize_aborted_item(
            group,
            exploration_item_id,
            f"Implementation still needs rework after {limit} reviews: {feedback}",
        )
        return self.round_after_aborted_item(group)

    def can_bypass_implementation_review(
        self,
        exploration_item_id: str,
        *,
        evaluation_mode: EvaluationMode | None = None,
        had_checker_feedback: bool,
    ) -> bool:
        """Return True when a first-stage single-parent, single-unit `"screen"` probe passes preflight.

        Risk-tiered gating keeps `CheckerPool` mandatory on baseline `#0`, prior Checker reworks,
        stage promotions (`prior_stage_durations`), retries (`attempt` archives / `estimated_seconds`),
        multi-parent syntheses, multi-unit jobs, full or unclassified sweeps, zero-run milestones,
        and shared/parent checkouts, while fast-tracking unmeasured stage-0 `"screen"` probes.
        """
        if exploration_item_id == BASELINE_ID or had_checker_feedback or evaluation_mode != "screen":
            return False
        pool = self.workflow.exploration_pool
        item = pool.get(exploration_item_id)
        item_dir = pool.item_directory(exploration_item_id, item.name)
        if (
            len(item.parent_exploration_ids) != 1
            or not (item.experiment_spec and item.experiment_spec.strip())
            or (item.required_units or 1) != 1
            or item.prior_stage_durations
            or item.experiment_result is not None
            or item.estimated_seconds is not None
            or not item.code_workspace_path
            or any(item_dir.glob("experiment_report.attempt-*.json"))
        ):
            return False

        checkout = Path(item.code_workspace_path)
        if checkout.is_symlink() or not checkout.is_dir():
            return False
        resolved_checkout = checkout.resolve()
        code_root = self.workflow.workspaces_directory.resolve()
        if not inside_directory(resolved_checkout, code_root) or same_directory(
            resolved_checkout, code_root
        ):
            return False
        if not any(entry.name != ".git" for entry in resolved_checkout.iterdir()):
            return False
        if pool.shares_workspace_checkout(exploration_item_id, resolved_checkout):
            return False

        record_file = item_dir / "record.md"
        return record_file.is_file() and record_file.stat().st_size > 0

    async def conclude_item(
        self,
        group: Workgroup,
        exploration_item_id: str,
        *,
        initial_feedback: str | None = None,
        allow_in_node_loop: bool = True,
    ) -> ConclusionOutcome:
        """Analyze completed evidence for `#0` or a candidate item and decide the next step.

        Unified conclusion routing flow (`#0` and candidate items):
            `explorer.conclude_exploration`
                +-- `retry_experiment` | `advance_experiment` --> `InNodeContinuation`
                +-- `continue_exploration` | `start_new_round` --> `review_continuation`
                +-- `finish`                                  --> `checker.review_finish`
        """
        is_baseline = exploration_item_id == BASELINE_ID
        if not await self.ensure_group_members(group):
            if is_baseline:
                self.mark_baseline_settled()
            return "task_stopped"

        feedback: str | None = initial_feedback
        slot = self.slot(group)
        if slot.stage == "review_continuation" and slot.continuation_conclusion is not None:
            next_round = NewExplorationRound(
                required_parent_exploration_id=slot.required_parent_exploration_id,
            )
            outcome = await self.review_continuation(
                group,
                exploration_item_id,
                slot.continuation_conclusion,
                True if is_baseline else slot.continuation_publish,
                next_round,
            )
            if not (isinstance(outcome, tuple) and outcome[0] == "rejected"):
                slot.finish_review_attempts = 0
                return outcome
            slot.finish_review_attempts += 1
            feedback = outcome[1]

        slot.enter_conclude(exploration_item_id)
        self.workflow.save_checkpoint()
        explorer = group.member(ExplorerAgent)
        pool = self.workflow.exploration_pool
        limit = self.workflow.config.max_attempts
        while slot.finish_review_attempts < limit:
            if self.workflow.task.should_stop:
                if is_baseline:
                    self.mark_baseline_settled()
                return "task_stopped"
            revision = self.workflow.task.current_task
            decision = await explorer.conclude_exploration(exploration_item_id, feedback)
            if decision is None:
                self.finalize_aborted_item(
                    group, exploration_item_id, "Explorer did not submit a conclusion."
                )
                return self.round_after_aborted_item(group)
            if self.workflow.task.should_stop:
                if is_baseline:
                    self.mark_baseline_settled()
                return "task_stopped"

            action = decision.action
            conclusion = decision.summary
            publish = True if is_baseline else decision.publish
            routine_retirement = False if is_baseline else decision.routine_retirement

            if action in ("retry_experiment", "advance_experiment"):
                if not allow_in_node_loop:
                    slot.finish_review_attempts += 1
                    feedback = (
                        "Checker stopped further in-node experiment loops on this item; "
                        "finalize this node with continue_exploration, start_new_round, or finish."
                    )
                    continue
                slot.finish_review_attempts = 0
                if is_baseline:
                    self.baseline_attempts += 1
                if action == "advance_experiment":
                    pool.advance_experiment_stage(exploration_item_id)
                    await explorer.reset_conversation_if_bloated()
                return InNodeContinuation(
                    feedback=None if action == "advance_experiment" else conclusion
                )

            if action != "finish":
                required_parent = (
                    None
                    if is_baseline
                    else (exploration_item_id if action == "continue_exploration" else None)
                )
                next_round = NewExplorationRound(required_parent_exploration_id=required_parent)
                outcome = await self.review_continuation(
                    group,
                    exploration_item_id,
                    conclusion,
                    publish,
                    next_round,
                    routine_retirement=(
                        routine_retirement
                        and action == "start_new_round"
                        and feedback is None
                        and revision is self.workflow.task.current_task
                    ),
                )
                if isinstance(outcome, tuple) and outcome[0] == "rejected":
                    slot.finish_review_attempts += 1
                    slot.enter_conclude(exploration_item_id)
                    self.workflow.save_checkpoint()
                    feedback = outcome[1]
                    continue
                slot.finish_review_attempts = 0
                return outcome

            remaining = limit - slot.finish_review_attempts
            assert self.workflow.checker_pool is not None
            stopped_by_checker = False
            async with self.workflow.checker_pool.lease(
                explorer, item_id=exploration_item_id
            ) as checker:
                review = await checker.review_finish(
                    exploration_item_id,
                    conclusion,
                    attempts_left=remaining,
                    publish=publish,
                )
                if review is not None:
                    feedback = review["reason"]
                    verdict = "approved" if review["approved"] else "rejected"
                    pool.append_record(exploration_item_id, f"\n**Finish {verdict}:** {feedback}\n")
                    if review["approved"]:
                        pool.update(exploration_item_id, status="mature" if publish else "retired")
                        if is_baseline:
                            settle_baseline(self, group)
                            stopped_by_checker = checker.apply_task_stop()
                        else:
                            stopped_by_checker = checker.apply_task_stop()
                            if publish and not stopped_by_checker and not self.workflow.task.should_stop:
                                broadcast_mature_node_notice(
                                    self, exploration_item_id, exclude_group=group
                                )
                    elif checker.apply_task_stop():
                        pool.update(
                            exploration_item_id, status="mature" if is_baseline else "retired"
                        )
                        if is_baseline:
                            self.mark_baseline_settled()
                        stopped_by_checker = True
            if review is None:
                self.finalize_aborted_item(
                    group, exploration_item_id, "Checker did not submit the finish review."
                )
                return self.round_after_aborted_item(group)
            if review["approved"]:
                slot.reset_round_counters()
                if stopped_by_checker or self.workflow.task.should_stop:
                    return "task_stopped"
                return NoViableDirectionFound(self.current_search_state())
            if stopped_by_checker:
                slot.finish_review_attempts = 0
                return "task_stopped"
            slot.finish_review_attempts += review["attempts_used"]

        self.finalize_aborted_item(
            group,
            exploration_item_id,
            f"Finish review limit ({limit}) reached: {feedback}",
        )
        return self.round_after_aborted_item(group)

    async def review_continuation(
        self,
        group: Workgroup,
        exploration_item_id: str,
        conclusion: str,
        publish: bool,
        next_round: NewExplorationRound,
        *,
        routine_retirement: bool = False,
    ) -> RoundDecision | tuple[Literal["rejected"], str]:
        """Finalize a self-checked retirement or collect the Checker's independent progress review."""
        is_baseline = exploration_item_id == BASELINE_ID
        pool = self.workflow.exploration_pool
        slot = self.slot(group)
        stopped_by_checker = False
        if (
            not is_baseline
            and routine_retirement
            and not publish
            and next_round.required_parent_exploration_id is None
            and self.can_retire_after_self_check(group, exploration_item_id)
        ):
            reason = conclusion
            made_progress = False
            streak = slot.rounds_without_progress + 1
            stop_reason: str | None = (
                f"{streak} consecutive rounds without progress: {reason}"
                if streak >= self.workflow.config.max_rounds_without_progress
                else None
            )
            pool.update(
                exploration_item_id,
                record_entry=f"\n**Routine retirement after Explorer self-check:** {reason}\n",
                status="retired",
                branch_stop_reason=stop_reason,
            )
        else:
            explorer = group.member(ExplorerAgent)
            slot.enter_continuation_review(
                exploration_item_id,
                required_parent_id=next_round.required_parent_exploration_id,
                conclusion=conclusion,
                publish=True if is_baseline else publish,
            )
            self.workflow.save_checkpoint()
            assert self.workflow.checker_pool is not None
            async with self.workflow.checker_pool.lease(
                explorer, item_id=exploration_item_id
            ) as checker:
                progress = await checker.review_progress(
                    exploration_item_id, conclusion, publish=True if is_baseline else publish
                )
                if progress is None:
                    self.finalize_aborted_item(
                        group, exploration_item_id, "Checker did not submit the progress review."
                    )
                    return self.round_after_aborted_item(group)
                reason = progress["reason"]
                if not progress["approved"]:
                    heading = (
                        "Baseline finalization rejected — continue #0"
                        if is_baseline
                        else "Node finalization rejected — continue current node"
                    )
                    pool.append_record(exploration_item_id, f"\n**{heading}:** {reason}\n")
                    return ("rejected", reason)
                made_progress = progress["made_progress"]
                label = "Progress" if made_progress else "No new progress"
                if is_baseline:
                    streak = 0
                    stop_reason = None
                    pool.append_record(BASELINE_ID, f"\n**{label}:** {reason}\n")
                    pool.update(BASELINE_ID, status="mature")
                    settle_baseline(self, group)
                    stopped_by_checker = checker.apply_task_stop()
                else:
                    streak = 0 if made_progress else slot.rounds_without_progress + 1
                    stop_reason = (
                        f"{streak} consecutive rounds without progress: {reason}"
                        if streak >= self.workflow.config.max_rounds_without_progress
                        else None
                    )
                    pool.update(
                        exploration_item_id,
                        record_entry=f"\n**{label}:** {reason}\n",
                        status="mature" if publish else "retired",
                        branch_stop_reason=stop_reason,
                    )
                    stopped_by_checker = checker.apply_task_stop()
                    if publish and not stopped_by_checker and not self.workflow.task.should_stop:
                        broadcast_mature_node_notice(self, exploration_item_id, exclude_group=group)

        slot.consecutive_aborted_rounds = 0
        if not is_baseline:
            slot.rounds_without_progress = 0 if (made_progress or stop_reason) else streak
        self.workflow.save_checkpoint()
        if stopped_by_checker or self.workflow.task.should_stop:
            return "task_stopped"
        if stop_reason:
            return self.next_unconstrained_round()
        if (
            (is_baseline or next_round.required_parent_exploration_id is None)
            and next_round.suggested_direction is None
            and self.requested_directions
        ):
            next_round = NewExplorationRound(
                suggested_direction=self.requested_directions.popleft(),
                required_parent_exploration_id=next_round.required_parent_exploration_id,
            )
            self.workflow.save_checkpoint()
        return next_round

    def can_retire_after_self_check(self, group: Workgroup, exploration_item_id: str) -> bool:
        """Gate a routine retirement request on workflow state and recorded evidence."""
        slot = self.slot(group)
        if (
            exploration_item_id == BASELINE_ID
            or slot.finish_review_attempts
            or slot.rounds_without_progress + 1 >= self.workflow.config.max_rounds_without_progress
        ):
            return False
        pool = self.workflow.exploration_pool
        item = pool.get(exploration_item_id)
        if (
            len(item.parent_exploration_ids) > 1
            or item.adopted_conditions
            or item.prior_stage_durations
            or any(measurement.status == "valid" for measurement in item.measurements)
        ):
            return False
        item_dir = pool.item_directory(exploration_item_id, item.name)
        return not any(item_dir.glob("experiment_report.attempt-*.json"))

    async def ensure_candidate_workspace_provisioned(self, exploration_item_id: str) -> None:
        """Populate an empty candidate `code_workspace_path` from its primary parent checkout."""
        pool = self.workflow.exploration_pool
        item = pool.get(exploration_item_id)
        if not item.code_workspace_path:
            return
        dest = Path(item.code_workspace_path)
        if dest.is_symlink():
            return
        code_root = self.workflow.workspaces_directory.resolve()
        resolved_dest = dest.resolve()
        if not inside_directory(resolved_dest, code_root) or same_directory(
            resolved_dest, code_root
        ):
            return
        if dest.exists() and any(dest.iterdir()):
            return

        queue: deque[str] = deque(item.parent_exploration_ids or [BASELINE_ID])
        visited: set[str] = set()
        source_checkout: Path | None = None
        while queue:
            pid = queue.popleft()
            if pid in visited:
                continue
            visited.add(pid)
            try:
                parent_item = pool.get(pid)
            except FileNotFoundError:
                continue
            if parent_item.code_workspace_path:
                cand = Path(parent_item.code_workspace_path)
                if (
                    cand.is_dir()
                    and not cand.is_symlink()
                    and not same_directory(cand.resolve(), resolved_dest)
                    and any(cand.iterdir())
                ):
                    source_checkout = cand.resolve()
                    break
            for anc_id in parent_item.parent_exploration_ids:
                if anc_id not in visited:
                    queue.append(anc_id)
        if source_checkout is None and BASELINE_ID not in visited:
            with suppress(FileNotFoundError):
                base_item = pool.get(BASELINE_ID)
                if base_item.code_workspace_path:
                    cand = Path(base_item.code_workspace_path)
                    if cand.is_dir() and not cand.is_symlink() and any(cand.iterdir()):
                        source_checkout = cand.resolve()
        if source_checkout is None:
            return
        await asyncio.to_thread(provision_workspace_checkout, source_checkout, resolved_dest)

    # ------------------------------------------------------------------
    # Persistent workgroup pool sizing, concurrency gates, and recovery
    # ------------------------------------------------------------------

    async def reconcile_workgroup_pool(
        self,
        quota: Quota,
        tasks: asyncio.TaskGroup,
    ) -> None:
        """Wake idle slots on frontier changes, park surplus idle slots, and start `run_slot` up to `quota`."""
        if self.workflow.checker_pool is not None:
            await self.workflow.checker_pool.reconcile_idle_members()
        changed = self.wake_idle_search_groups()
        active_slots = [s for s in self.slots.values() if not s.dormant]

        # Stage 1: Park surplus idle slots dormant (keeping panes open) when quota shrinks.
        if quota != "unlimited" and len(active_slots) > quota:
            for slot in reversed(active_slots):
                if len(active_slots) <= quota:
                    break
                if slot.idle_search_state is None:
                    continue
                if slot.driver_task is not None and not slot.driver_task.done():
                    continue
                await self.park_slot_dormant(slot)
                active_slots.remove(slot)
                changed = True

        # Stage 2: Launch `run_slot` for ready non-dormant slots (prioritizing `#0` & warm slots).
        ready_existing = sorted(
            (
                s
                for s in active_slots
                if s.idle_search_state is None
                and (s.driver_task is None or s.driver_task.done())
            ),
            key=lambda s: (
                0 if s.item_id == BASELINE_ID else 1,
                0 if s.item_id is not None else 1,
                0 if s.workgroup.has_active_members() else 1,
                workgroup_sort_key(s.workgroup.workgroup_name),
            ),
        )
        for slot in ready_existing:
            if self.workflow.task.should_stop:
                break
            if quota == 0 and slot.stage != "await_experiment":
                continue
            slot.driver_task = tasks.create_task(self.run_slot(slot))
            slot.driver_task.add_done_callback(lambda done_task: self.wake_dispatcher())

        # Stage 3: Wake dormant slots first, then open new `workgroup-1..K` up to `quota`.
        search_open = not self.has_idle_search_groups() or bool(self.requested_directions)
        if not search_open or self.workflow.task.should_stop or quota == 0:
            if changed:
                self.workflow.save_checkpoint()
            return

        target_count = (
            max(1, len(active_slots) + len(self.requested_directions))
            if quota == "unlimited"
            else quota
        )
        dormant_candidates = sorted(
            (s for s in self.slots.values() if s.dormant),
            key=lambda s: workgroup_sort_key(s.workgroup.workgroup_name),
        )
        while len(active_slots) < target_count and not self.workflow.task.should_stop:
            if not self.requested_directions and self.has_idle_search_groups():
                break
            if dormant_candidates:
                slot = dormant_candidates.pop(0)
                slot.dormant = False
            else:
                group = await self.workflow.workgroups.create(workspace_id=self.workspace_id)
                slot = self.slot(group)
            suggestion = (
                self.requested_directions.popleft() if self.requested_directions else None
            )
            slot.begin_round(NewExplorationRound(suggested_direction=suggestion))
            slot.driver_task = tasks.create_task(self.run_slot(slot))
            slot.driver_task.add_done_callback(lambda done_task: self.wake_dispatcher())
            active_slots.append(slot)
            changed = True

        if changed:
            self.workflow.save_checkpoint()

    @asynccontextmanager
    async def llm_step_gate(self, slot: WorkgroupSlot) -> AsyncIterator[None]:
        """Bound concurrent Explorer LLM turns to `explorer_workgroup_quota()` across mid-round resizes."""
        scheduler = self.workflow.agent_scheduler
        while not self.workflow.task.should_stop:
            state_changed = self.state_changed
            quota_changed = scheduler.quota_changed
            quota = self.explorer_workgroup_quota()
            active_llm = sum(1 for s in self.slots.values() if s.active_llm_step)
            if quota == "unlimited" or (
                quota > 0 and (active_llm < quota or slot.item_id == BASELINE_ID)
            ):
                break
            await self.wait_for_signal(state_changed, quota_changed)
        slot.active_llm_step = True
        try:
            yield
        finally:
            slot.active_llm_step = False
            self.wake_dispatcher()

    def should_park_surplus(self, slot: WorkgroupSlot) -> bool:
        """Return True at a round boundary when active non-dormant slots exceed shrunk `quota`."""
        quota = self.explorer_workgroup_quota()
        if quota == "unlimited":
            return False
        active_count = sum(1 for s in self.slots.values() if not s.dormant)
        return active_count > quota and slot.workgroup is not self.baseline_group

    async def park_slot_dormant(self, slot: WorkgroupSlot) -> None:
        """Park `slot` into `dormant` state, returning any unconsumed `suggested_direction`."""
        if slot.suggested_direction:
            self.requested_directions.appendleft(slot.suggested_direction)
        slot.idle_search_state = None
        slot.round_started_at = None
        slot.dormant = True
        slot.begin_round(NewExplorationRound())
        await slot.workgroup.park_members()
        self.workflow.save_checkpoint()

    async def replace_reconfigured_members(self, group: Workgroup) -> None:
        """Discard failed, model-exhausted, or zero-quota members on `group` before a new round."""
        if not group.agents:
            return
        await group.discard_failed_members()
        scheduler = self.workflow.agent_scheduler
        if group.has_active_members() and not scheduler.can_reuse_workgroup(group):
            for member in tuple(group.agents.values()):
                cfg = member.agent_runtime.agent_config
                slot_info = scheduler.active_agents.get(member)
                if (
                    slot_info is None
                    or (canonical_harness_name(cfg.harness), cfg.model)
                    in scheduler.exhausted_models
                    or scheduler.quotas.get(type(member), {}).get(slot_info[1], 0) == 0
                ):
                    await group.discard_member(member)

    async def wait_transient_recovery(
        self,
        slot: WorkgroupSlot,
        error: AgentTransientTurnError,
    ) -> bool:
        """Cool down `slot` while siblings remain active, returning True to retry or False to stop."""
        if not self.has_unpaused_live_progress(exclude=slot):
            return False
        if slot.transient_recoveries >= self.workflow.config.max_attempts:
            logger.warning(
                "Workgroup {} remained paused after exhausting recovery budget while sibling branches continue: {}",
                slot.workgroup.workgroup_name,
                error,
            )
            while not self.workflow.task.should_stop:
                state_changed = self.state_changed
                quota_changed = self.workflow.agent_scheduler.quota_changed
                if not self.has_unpaused_live_progress(exclude=slot):
                    break
                await self.wait_for_signal(state_changed, quota_changed)
            return False

        slot.transient_recoveries += 1
        deadline = asyncio.get_running_loop().time() + self.PAUSED_GROUP_COOLDOWN_SECONDS
        slot.paused_retry_at = deadline
        logger.warning(
            "{} paused after transient errors; scheduling recovery {}/{} in {:.0f}s while siblings continue: {}",
            slot.workgroup.workgroup_name,
            slot.transient_recoveries,
            self.workflow.config.max_attempts,
            self.PAUSED_GROUP_COOLDOWN_SECONDS,
            error,
        )
        while not self.workflow.task.should_stop:
            state_changed = self.state_changed
            quota_changed = self.workflow.agent_scheduler.quota_changed
            if not self.has_unpaused_live_progress(exclude=slot):
                slot.paused_retry_at = None
                return False
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                slot.clear_pause()
                return True
            await self.wait_for_signal(state_changed, quota_changed, timeout=remaining)
        slot.paused_retry_at = None
        return False

    async def try_recover_quota_fault(
        self, error: BaseException
    ) -> AgentQuotaExhaustedError | None:
        """Shift quotas off exhausted `(harness, model)` pairs when healthy role slots remain."""
        quota_errors = extract_quota_errors(error)
        if not quota_errors:
            return None
        scheduler = self.workflow.agent_scheduler
        recovered = [
            await scheduler.report_quota_exhausted(item.agent)
            for item in quota_errors
            if item.agent is not None
        ]
        if recovered and all(recovered) and scheduler.has_healthy_quota(
            self.workflow.exploration_roles
        ):
            return quota_errors[0]
        return None

    async def wait_for_signal(
        self,
        state_changed: asyncio.Event,
        extra_event: asyncio.Event,
        *,
        timeout: float | None = None,
    ) -> None:
        """Wait until `state_changed`, `extra_event`, or optional `timeout` fires."""
        waiters = (
            asyncio.create_task(state_changed.wait()),
            asyncio.create_task(extra_event.wait()),
        )
        try:
            await asyncio.wait(
                waiters,
                timeout=timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            for waiter in waiters:
                waiter.cancel()
            await asyncio.gather(*waiters, return_exceptions=True)

    # ------------------------------------------------------------------
    # Frontier wakeups, direction requests, and checkpoint persistence
    # ------------------------------------------------------------------

    def wake_dispatcher(self) -> None:
        """Broadcast a state transition to `run()` and waiting slots without `.clear()` races."""
        self.state_changed.set()
        self.state_changed = asyncio.Event()

    def request_direction(self, direction: str) -> None:
        """Enqueue a user- or Watchdog-requested direction and wake idle slots immediately."""
        self.requested_directions.append(direction)
        self.wake_idle_search_groups()
        self.workflow.save_checkpoint()
        self.wake_dispatcher()

    def wake_idle_search_groups(self) -> bool:
        """Clear `idle_search_state` on parked slots when frontier state or `requested_directions` change."""
        idle_slots = [s for s in self.slots.values() if s.idle_search_state is not None]
        if not idle_slots:
            return False
        current = self.current_search_state()
        woke_any = False
        for slot in idle_slots:
            if self.requested_directions or slot.idle_search_state != current:
                slot.idle_search_state = None
                suggestion = (
                    self.requested_directions.popleft() if self.requested_directions else None
                )
                slot.begin_round(NewExplorationRound(suggested_direction=suggestion))
                woke_any = True
        return woke_any

    def clear_idle_search_states(self) -> None:
        """Wake all parked idle search slots explicitly (e.g. `resume_workflow`)."""
        woke = False
        for slot in self.slots.values():
            if slot.idle_search_state is not None:
                slot.idle_search_state = None
                suggestion = (
                    self.requested_directions.popleft() if self.requested_directions else None
                )
                slot.begin_round(NewExplorationRound(suggested_direction=suggestion))
                woke = True
        if woke or any(s.dormant for s in self.slots.values()):
            self.wake_dispatcher()

    def mark_baseline_settled(self) -> None:
        """Release the baseline conclude barrier and wake parked candidate conclusions."""
        self.baseline_settled = True
        self.baseline_group = None
        self.wake_dispatcher()

    async def wait_until_can_conclude(self, exploration_item_id: str) -> None:
        """Hold candidate conclusions with `adoptable_conditions` until `#0` settles."""
        scheduler = self.workflow.agent_scheduler
        while not self.workflow.task.should_stop:
            state_changed = self.state_changed
            quota_changed = scheduler.quota_changed
            if self.can_conclude_item(exploration_item_id):
                break
            await self.wait_for_signal(state_changed, quota_changed)

    def can_conclude_item(self, exploration_item_id: str) -> bool:
        """Return False only when a candidate with valid metrics reaches conclusion before `#0` settles."""
        if self.baseline_settled or exploration_item_id == BASELINE_ID:
            return True
        if not self.has_active_baseline():
            self.mark_baseline_settled()
            return True
        return not self.workflow.exploration_pool.get(exploration_item_id).adoptable_conditions

    def has_active_baseline(self) -> bool:
        """Return True while `baseline_group` is actively scheduled or awaiting `#0`'s experiment."""
        group = self.baseline_group
        if group is None or group not in self.slots:
            return False
        slot = self.slots[group]
        return not slot.dormant and slot.idle_search_state is None

    def restore_from_checkpoint(self, checkpoint: DefaultWorkflowCheckpoint) -> None:
        """Restore persistent `WorkgroupSlot`s, baseline settlement state, and pool items on resume."""
        self.requested_directions = deque(checkpoint.requested_directions)
        self.baseline_settled = checkpoint.baseline_settled
        self.baseline_attempts = checkpoint.baseline_attempts

        items_by_id = {
            item.exploration_id: item
            for item in self.workflow.exploration_pool.list()
            if item.exploration_id is not None
        }
        if BASELINE_ID in items_by_id:
            baseline_item = items_by_id[BASELINE_ID]
            self.baseline_settled = baseline_item.status in ("mature", "retired")
            self.baseline_initialized = not (
                baseline_item.status == "exploring"
                and baseline_item.experiment_result is None
                and self.baseline_attempts == 0
                and not baseline_item.prior_stage_durations
            )

        claimed_items: set[str] = set()
        reconciled_groups: list[ExplorationGroupCheckpoint] = []
        for saved in checkpoint.exploration_groups:
            cp = saved.model_copy(deep=True)
            item = items_by_id.get(cp.item_id) if cp.item_id is not None else None
            if cp.item_id is not None and item is None:
                cp.stage = "select_direction"
                cp.item_id = None
            elif cp.item_id is not None and item is not None:
                if item.status in ("mature", "retired") and cp.stage != "review_continuation":
                    cp.stage = "select_direction"
                    cp.item_id = None
                    cp.direction_feedback = None
                    reconciled_groups.append(cp)
                    continue
                if item.status == "rejected":
                    cp.stage = "select_direction"
                    cp.item_id = None
                    cp.direction_feedback = (
                        None
                        if item.branch_stop_reason is not None
                        else (item.analysis_summary or cp.direction_feedback)
                    )
                    reconciled_groups.append(cp)
                    continue
                claimed_items.add(cp.item_id)
                if item.status == "pending_confirmation":
                    cp.stage = "review_direction"
                elif item.status in ("queued_for_experiment", "experimenting"):
                    cp.stage = "await_experiment"
                elif item.status in ("approved", "exploring"):
                    if item.experiment_result is not None and not item.cleanup_pending:
                        retrying = cp.stage == "implement" and (
                            cp.item_id != BASELINE_ID or self.baseline_attempts > 0
                        )
                        if not retrying and cp.stage not in (
                            "conclude",
                            "review_continuation",
                        ):
                            cp.stage = "conclude"
                    else:
                        stage_advanced_after_checkpoint = (
                            cp.completed_stages is not None
                            and len(item.prior_stage_durations) > cp.completed_stages
                        )
                        if stage_advanced_after_checkpoint or cp.stage not in (
                            "conclude",
                            "review_continuation",
                        ):
                            cp.stage = "implement"
                            if stage_advanced_after_checkpoint:
                                cp.direction_feedback = None
                                cp.continuation_conclusion = None
                                cp.continuation_publish = False
                    cp.completed_stages = len(item.prior_stage_durations)
            reconciled_groups.append(cp)

        existing_wg_names = {cp.workgroup_name for cp in reconciled_groups}
        for item_id, item in items_by_id.items():
            if item_id in claimed_items or item.status not in ACTIVE_EXPLORATION_STATUSES:
                continue
            if (
                item_id == BASELINE_ID
                and checkpoint.baseline_workgroup
                and checkpoint.baseline_workgroup not in existing_wg_names
            ):
                wg_name = checkpoint.baseline_workgroup
            else:
                self.workflow.workgroups.workgroup_sequence += 1
                wg_name = f"workgroup-{self.workflow.workgroups.workgroup_sequence}"
            existing_wg_names.add(wg_name)
            stage: WorkgroupStage
            if item.status == "pending_confirmation":
                stage = "review_direction"
            elif item.status in ("queued_for_experiment", "experimenting"):
                stage = "await_experiment"
            elif item.experiment_result is not None and not item.cleanup_pending:
                stage = "conclude"
            else:
                stage = "implement"
            reconciled_groups.append(
                ExplorationGroupCheckpoint(
                    workgroup_name=wg_name,
                    stage=stage,
                    item_id=item_id,
                )
            )

        reconciled_groups.sort(key=lambda entry: workgroup_sort_key(entry.workgroup_name))
        search_state_now = self.current_search_state()
        for cp in reconciled_groups:
            saved_names: dict[str, str] = {}
            if cp.explorer_name is not None:
                saved_names[ExplorerAgent.role_name] = cp.explorer_name
            group = Workgroup(cp.workgroup_name, saved_agent_names=saved_names)
            self.workflow.workgroups.workgroups_by_name[cp.workgroup_name] = group
            slot = self.slot(group)
            slot.apply_checkpoint(cp)
            if not self.baseline_settled and (
                cp.workgroup_name == checkpoint.baseline_workgroup or cp.item_id == BASELINE_ID
            ):
                self.baseline_group = group

            if cp.dormant:
                slot.dormant = True
            elif cp.idle_search:
                slot.idle_search_state = search_state_now
            elif cp.stage == "await_experiment" and cp.item_id is not None:
                slot.pending_experiment = self.workflow.experiments.requeue_saved_experiment(
                    cp.item_id
                )

    def snapshot_group_checkpoints(self) -> list[ExplorationGroupCheckpoint]:
        """Return updated `ExplorationGroupCheckpoint` entries for all persistent exploration slots."""
        pool = self.workflow.exploration_pool
        ordered = sorted(
            self.slots.values(),
            key=lambda s: workgroup_sort_key(s.workgroup.workgroup_name),
        )
        return [slot.to_checkpoint(pool) for slot in ordered]

    def clear_group_states(self) -> None:
        """Clear persistent slot checkpoints when the session finalizes completely."""
        self.slots.clear()

    # ------------------------------------------------------------------
    # Slot queries, workspace cleanup, and target-profile bootstrap
    # ------------------------------------------------------------------

    def selecting_peer_names(self, *, exclude: Workgroup) -> list[str]:
        """Return sorted workgroup names actively in `select_direction`, excluding `exclude`."""
        return sorted(
            group.workgroup_name
            for group, slot in self.slots.items()
            if group is not exclude
            and not slot.dormant
            and slot.idle_search_state is None
            and slot.stage == "select_direction"
        )

    def has_idle_search_groups(self) -> bool:
        """Return True when at least one managed slot is parked awaiting frontier changes."""
        return any(s.idle_search_state is not None for s in self.slots.values())

    def paused_errors(self) -> list[AgentTransientTurnError]:
        """Return active `AgentTransientTurnError`s held by paused slots."""
        return [s.paused_error for s in self.slots.values() if s.paused_error is not None]

    def has_unpaused_live_progress(self, *, exclude: WorkgroupSlot | None = None) -> bool:
        """Return True while at least one unpaused sibling slot or requested direction can advance."""
        if self.requested_directions:
            return True
        return any(
            slot is not exclude
            and not slot.dormant
            and slot.idle_search_state is None
            and slot.paused_error is None
            for slot in self.slots.values()
        )

    def next_unconstrained_round(self) -> NewExplorationRound:
        """Build a fresh frontier round, consuming any queued `requested_directions`."""
        suggestion = (
            self.requested_directions.popleft() if self.requested_directions else None
        )
        return NewExplorationRound(suggested_direction=suggestion)

    def round_after_aborted_item(self, group: Workgroup) -> RoundDecision:
        """Continue onto a fresh frontier round after an isolated node abort, parking repeated loops."""
        slot = self.slot(group)
        slot.consecutive_aborted_rounds += 1
        limit = max(2, self.workflow.config.max_attempts)
        if slot.consecutive_aborted_rounds >= limit:
            slot.consecutive_aborted_rounds = 0
            logger.warning(
                "{} aborted {} consecutive nodes without completing a round; parking until frontier state changes.",
                group.workgroup_name,
                limit,
            )
            return NoViableDirectionFound(self.current_search_state())
        return self.next_unconstrained_round()

    def current_search_state(self) -> SearchState:
        """Return `(task_revision_number, settled_items)` visible to unconstrained direction search."""
        revision = self.workflow.task.current_task
        revision_number = revision.revision_number if revision is not None else 0
        settled = tuple(
            (item.exploration_id, item.status)
            for item in self.workflow.exploration_pool.list()
            if item.exploration_id is not None
            and item.status in ("mature", "retired")
            and (
                item.status == "mature"
                or item.experiment_result is not None
                or item.analysis_summary is not None
            )
        )
        return (revision_number, settled)

    async def reclaim_workspaces_if_needed(self) -> None:
        """Archive `workspace.patch` and reclaim unreferenced `retired`/`rejected` checkouts."""
        if not any(
            it.status in ("retired", "rejected") and it.code_workspace_path
            for it in self.workflow.exploration_pool.list()
        ):
            return
        await asyncio.to_thread(
            reclaim_retired_workspaces,
            self.workflow.exploration_pool,
            self.workflow.workspaces_directory,
            protected_parent_ids=self.active_continuation_parent_ids(),
            shared_cache=self.workflow.shared_cache,
        )

    def active_continuation_parent_ids(self) -> set[str]:
        """Return `required_parent_exploration_id`s held by active non-idle slots."""
        return {
            slot.required_parent_exploration_id
            for slot in self.slots.values()
            if not slot.dormant
            and slot.idle_search_state is None
            and slot.required_parent_exploration_id is not None
        }

    def retire_pending_direction(self, exploration_item_id: str, reason: str) -> None:
        """Retire an unconfirmed direction proposal and remove any empty checkout directory it reserved."""
        exploration_pool = self.workflow.exploration_pool
        item = exploration_pool.get(exploration_item_id)
        if item.status == "pending_confirmation":
            exploration_pool.update(
                exploration_item_id,
                status="retired",
                code_workspace_path=None,
                branch_stop_reason=reason,
                record_entry=f"\n**Direction review:** {reason}\n",
            )
            release_empty_checkout(item.code_workspace_path, self.workflow.workspaces_directory)

    def finalize_aborted_item(
        self,
        group: Workgroup,
        exploration_item_id: str,
        reason: str,
    ) -> None:
        """Finalize `exploration_item_id` (`mature` for `#0`, `retired` otherwise) and reset per-node counters."""
        status = "mature" if exploration_item_id == BASELINE_ID else "retired"
        self.workflow.exploration_pool.update(
            exploration_item_id,
            status=status,
            branch_stop_reason=reason,
        )
        if exploration_item_id == BASELINE_ID:
            self.mark_baseline_settled()
        self.slot(group).finish_review_attempts = 0

    async def ensure_target_profile(self, explorer: ExplorerAgent) -> None:
        """Generate `shared/target_profile.md` once when absent, skipping immediately if already persisted."""
        if (
            self.workflow.task.should_stop
            or self.workflow.has_target_profile()
            or self.target_profile_attempted
        ):
            return
        async with self.target_profile_lock:
            if (
                self.workflow.task.should_stop
                or self.workflow.has_target_profile()
                or self.target_profile_attempted
            ):
                return
            await explorer.study_framework(self.workflow.task.current_revision_file)
            self.target_profile_attempted = True

    async def ensure_group_members(self, group: Workgroup) -> bool:
        """Reactivate dormant members or start a clean zero-context `Explorer` session for `group`."""
        if self.workflow.task.should_stop:
            return False
        if group.agents:
            await group.reactivate_members(self.workflow)
        missing = tuple(
            role
            for role in (ExplorerAgent,)
            if not any(
                isinstance(agent, role)
                and agent.state not in (AgentState.RETIRED, AgentState.FAILED)
                for agent in group.agents.values()
            )
        )
        if missing:
            await group.start_members(
                self.workflow,
                missing,
                workspace_id=self.workspace_id,
            )
            self.workflow.save_checkpoint()
        if self.baseline_initialized and not self.workflow.has_target_profile():
            await self.ensure_target_profile(group.member(ExplorerAgent))
        return not self.workflow.task.should_stop

    def active_direction_proposers_count(self) -> int:
        """Return the number of workgroups actively drafting a direction proposal right now."""
        return sum(1 for slot in self.slots.values() if slot.proposing_direction)

    def explorer_workgroup_quota(self) -> Quota:
        """Return concurrent Explorer workgroup capacity once Explorer and Checker both have healthy quota."""
        scheduler = self.workflow.agent_scheduler
        if not scheduler.has_healthy_quota(self.workflow.exploration_roles):
            return 0
        quota = scheduler.max_concurrent_workgroups((ExplorerAgent,))
        cap = self.workflow.explorer_quota_cap
        if cap is not None and (quota == "unlimited" or quota > cap):
            return max(0, cap)
        return quota

    async def wait_for_team_quota(self) -> None:
        """Block until `AgentScheduler` permits at least one Explorer workgroup and one Checker."""
        scheduler = self.workflow.agent_scheduler
        while self.explorer_workgroup_quota() == 0 and not self.workflow.task.should_stop:
            await scheduler.quota_changed.wait()

    def publish_explorer_slots(self) -> None:
        """Write active Explorer workgroup occupancy and quota into `ExplorationPool.session_progress`."""
        if self.workflow.task.current_task is None:
            return
        scheduler = self.workflow.agent_scheduler
        explorers = {
            agent.workgroup
            for agent in scheduler.active_agents
            if isinstance(agent, ExplorerAgent)
        }
        self.workflow.exploration_pool.set_explorer_slots(
            len(explorers), self.explorer_workgroup_quota()
        )
        self.wake_dispatcher()


def workgroup_sort_key(workgroup_name: str) -> tuple[int, int | str]:
    """Order `workgroup-1..N` numerically ahead of custom workgroup names."""
    if match := re.fullmatch(r"workgroup-(\d+)", workgroup_name):
        return (0, int(match[1]))
    return (1, workgroup_name)
