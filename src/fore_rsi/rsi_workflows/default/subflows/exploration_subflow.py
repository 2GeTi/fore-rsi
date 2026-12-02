# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Schedule Explorer/Checker workgroups across baseline `#0`, direction review, and conclusion.

`ExplorationSubflow` runs baseline `#0` setup and static Checker review in `workgroup-1`,
captures progressive `ForkSnapshot`s so peer `Workgroup`s fork immediately without waiting
for `#0`'s baseline run, elastically backfills slots vacated during experiment waits while
`ExperimentSubflow` has queue headroom, and cooperatively preempts `select_direction` rounds
when finished experiments return for conclusion.
"""

import asyncio
from collections import Counter, deque
from collections.abc import Coroutine
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from loguru import logger

from fore_rsi.agent_runtimes.base_runtime import RuntimeForkSource
from fore_rsi.reporting import BASELINE_ID
from fore_rsi.workflow_runtimes.agent_scheduler import Quota
from fore_rsi.workflow_runtimes.base_agent import (
    AgentQuotaExhaustedError,
    AgentState,
    AgentTransientTurnError,
    BaseAgent,
    ForkSnapshot,
    extract_quota_errors,
    first_recoverable_fault,
)
from fore_rsi.workflow_runtimes.workgroup import Workgroup

from ..agents.checker import CheckerAgent
from ..agents.experimenter import ExperimenterAgent
from ..agents.explorer import ExplorerAgent
from ..agents.explorer.tools import reclaim_retired_workspaces, release_empty_checkout
from ..checkpoint import (
    DefaultWorkflowCheckpoint,
    ExplorationGroupCheckpoint,
    WorkgroupStage,
)

if TYPE_CHECKING:
    from ..workflow import DefaultWorkflow


@dataclass(frozen=True)
class NewExplorationRound:
    """Assignment parameters for a workgroup beginning or resuming direction selection."""

    suggested_direction: str | None = None
    required_parent_exploration_id: str | None = None
    initial_feedback: str | None = None


@dataclass(frozen=True)
class StepTransientFailure:
    """Returned when a single workgroup exhausts transient turn recovery so healthy peers keep running."""

    error: AgentTransientTurnError


@dataclass(frozen=True)
class StepQuotaFailover:
    """Returned when an exhausted `(harness, model)` fails over to remaining healthy model slots."""

    error: AgentQuotaExhaustedError


type GroupExit = Literal["try_refill", "leave_slot_open"]
type RoundDecision = NewExplorationRound | GroupExit
type ExplorationStepResult = (
    asyncio.Future[str] | RoundDecision | StepTransientFailure | StepQuotaFailover
)


class ExplorationSubflow:
    """Own baseline `Explorer`/`Checker` snapshots, active workgroups, and round dispatch queues.

    Workgroup lifecycle:
        [workgroup-1 baseline] `study_framework` (`Explorer` + `Checker` in parallel)
                                   --> `prepare_baseline` (`#0`) --> static Checker review
            +-- commands non-empty --> Snapshot v1 (peers fork immediately) --> head-queue `#0`
                                       --> `conclude_baseline_item` (retry broken command OR Snapshot v2 & mature)
                                       --> continue into `explore_new_round`
            +-- commands empty     --> `#0` mature & Snapshot v1 --> continue into `explore_new_round`
        [candidate rounds] `explore_new_round` (propose & review direction --> implement & review item)
            +-- experiment queued --> sleep until `ExperimentSubflow` resolves Future --> `conclude_item`
            |                         +-- `advance_experiment` (`micro` -> `probe` -> `full` in place)
            |                         +-- `continue_exploration` / `start_new_round` / `finish`
            +-- no commands       --> `conclude_item` immediately
    """

    PAUSED_GROUP_COOLDOWN_SECONDS: ClassVar[float] = 60.0

    def __init__(self, workflow: "DefaultWorkflow", workspace_id: str) -> None:
        """Initialize per-workgroup step queues and bind capacity reporting to `AgentScheduler`."""
        self.workflow = workflow
        self.workspace_id = workspace_id
        self.tasks = asyncio.TaskGroup()
        self.explorer_fork_sources: dict[str, ForkSnapshot] = {}
        self.checker_fork_sources: dict[str, ForkSnapshot] = {}
        self.exploration_fork_sources: dict[type[BaseAgent], dict[str, ForkSnapshot]] = {
            ExplorerAgent: self.explorer_fork_sources,
            CheckerAgent: self.checker_fork_sources,
        }
        self.explorer_seed_locks: dict[str, asyncio.Lock] = {}
        self.checker_seed_locks: dict[str, asyncio.Lock] = {}
        self.baseline_group: Workgroup | None = None
        self.baseline_settled = False
        self.baseline_attempts = 0
        self.direction_selection_lock = asyncio.Lock()

        # Per-workgroup step queues; durable item state lives in `workflow.exploration_pool`.
        self.directions_to_select: dict[Workgroup, NewExplorationRound] = {}
        self.resumed_rounds: dict[Workgroup, ExplorationGroupCheckpoint] = {}
        self.waiting_for_experiment: dict[asyncio.Future[str], Workgroup] = {}
        self.exploration_items_ready_for_analysis: dict[Workgroup, str] = {}
        self.running_steps: dict[asyncio.Task[ExplorationStepResult], Workgroup] = {}
        self.group_states: dict[Workgroup, ExplorationGroupCheckpoint] = {}
        self.paused_groups: dict[Workgroup, AgentTransientTurnError] = {}
        self.paused_group_retry_at: dict[Workgroup, float] = {}
        self.group_transient_recoveries: Counter[Workgroup] = Counter()

        # Review budgets are tracked per `Workgroup` so members recreated after a quota pause preserve counts.
        self.finish_review_attempts: Counter[Workgroup] = Counter()
        self.rounds_without_progress: Counter[Workgroup] = Counter()

        self.requested_directions: deque[str] = deque()
        self.dispatch_requested = asyncio.Event()
        self.new_slot_searches = 0
        self.replacement_searches = 0
        self.previous_quota: Quota = 0
        self.backfilled_experiments: set[str] = set()
        self.exhausted_search_state: tuple[int, tuple[tuple[str, str], ...]] | None = None
        self.continuing_direction_groups: set[Workgroup] = set()
        self.direction_lock_holder: Workgroup | None = None
        self.preempted_groups: set[Workgroup] = set()
        self.preemption_changed = asyncio.Event()
        # Initial-slot groups and replacement groups with Checker-verified progress earn one refill on exit.
        self.refill_eligible_groups: set[Workgroup] = set()
        workflow.agent_scheduler.on_capacity_change = self.publish_explorer_slots

    async def run(self) -> None:
        """Prepare baseline `#0` and run the quota-aware dispatch loop until all branches settle."""
        if self.workflow.task.should_stop:
            return
        try:
            if not self.explorer_fork_sources:
                await self.initialize_explorers()
                if not self.explorer_fork_sources:
                    return
                for group in self.group_states:
                    if group.fork_source is None:
                        group.fork_source = self.exploration_fork_sources
            else:
                await self.wait_for_team_quota()
            scheduler = self.workflow.agent_scheduler
            exited_branches = 0
            async with self.tasks:
                while not self.workflow.task.should_stop:
                    quota_changed = scheduler.quota_changed
                    self.dispatch_requested.clear()
                    self.wake_cooled_paused_groups()
                    quota = scheduler.max_concurrent_workgroups(self.workflow.exploration_roles)
                    before = (
                        self.previous_quota,
                        self.new_slot_searches,
                        self.replacement_searches,
                        tuple(sorted(self.backfilled_experiments)),
                    )
                    self.plan_direction_searches(quota, self.previous_quota, exited_branches)
                    self.previous_quota = quota
                    if (
                        self.previous_quota,
                        self.new_slot_searches,
                        self.replacement_searches,
                        tuple(sorted(self.backfilled_experiments)),
                    ) != before:
                        self.workflow.save_checkpoint()
                    if not self.has_work:
                        break
                    if self.paused_groups and not self.has_live_progress(quota):
                        break
                    await self.dispatch_and_wait(quota, quota_changed)
                    exited_branches = await self.collect_finished_work()
            if not self.workflow.task.should_stop and self.paused_groups:
                raise next(iter(self.paused_groups.values()))
        except BaseException as error:
            if first_recoverable_fault(error) is not None:
                self.workflow.shutting_down = True
            raise

    async def initialize_explorers(self) -> None:
        """Prepare `#0` in `workgroup-1`, run static Checker review, snapshot v1, and dispatch `#0` without blocking peers.

        Baseline initialization flow:
            create/resume `workgroup-1` (`Explorer` + `Checker`, occupying 1 normal quota slot)
                --> parallel `study_framework` (`Explorer` + `Checker`)
                --> `prepare_baseline` (`#0`) --> `review_baseline_setup`
                --> capture Snapshot v1 (`explorer_fork_sources` + `checker_fork_sources`)
                    +-- `#0.experiment_spec` non-null --> head-queue `#0` (`waiting_for_experiment`)
                    |                                     & release slots `2..N` to fork immediately
                    +-- `#0.experiment_spec` null     --> mark `#0` `mature`, `baseline_settled=True`,
                                                          & transition `workgroup-1` to `select_direction`
        """
        await self.wait_for_team_quota()
        while not self.workflow.task.should_stop:
            baseline_group: Workgroup | None = None
            try:
                if self.baseline_group is not None:
                    baseline_group = self.baseline_group
                    if not await self.ensure_group_members(
                        baseline_group, seed_new_members=False
                    ):
                        return
                elif (
                    (saved_wg := self.workflow.checkpoint.baseline_workgroup)
                    and saved_wg in self.workflow.workgroups.workgroups_by_name
                ):
                    baseline_group = self.workflow.workgroups.workgroups_by_name[saved_wg]
                    if not await self.ensure_group_members(
                        baseline_group, seed_new_members=False
                    ):
                        return
                else:
                    baseline_group = await self.workflow.workgroups.create(
                        workspace_id=self.workspace_id,
                        agents=self.workflow.exploration_roles,
                        fork_source=self.exploration_fork_sources,
                    )
                    if not self.baseline_settled:
                        self.baseline_group = baseline_group
                self.refill_eligible_groups.add(baseline_group)
                if (
                    baseline_group not in self.group_states
                    and self.workflow.exploration_pool.is_empty()
                ):
                    self.record_group_stage(baseline_group, "select_direction")

                explorer = baseline_group.member(ExplorerAgent)
                checker = baseline_group.member(CheckerAgent)
                pool = self.workflow.exploration_pool
                need_explorer_study = (
                    explorer.needs_seed_study
                    or not explorer.agent_runtime.has_saved_conversation()
                )
                need_checker_study = (
                    checker.needs_seed_study
                    or not checker.agent_runtime.has_saved_conversation()
                )
                if need_explorer_study or need_checker_study:
                    async with asyncio.TaskGroup() as study_tasks:
                        if need_explorer_study:
                            study_tasks.create_task(self.run_seed_study(explorer))
                        if need_checker_study:
                            study_tasks.create_task(self.run_seed_study(checker))
                    if self.workflow.task.should_stop:
                        await baseline_group.close_members()
                        return
                if pool.is_empty():
                    self.resumed_rounds.pop(baseline_group, None)
                    await explorer.prepare_baseline()

                baseline_item = pool.get(BASELINE_ID)
                if baseline_item.status == "exploring" and baseline_item.experiment_result is None:
                    saved_cp = self.resumed_rounds.pop(baseline_group, None)
                    resume_explore = (
                        saved_cp is not None
                        and saved_cp.item_id == BASELINE_ID
                        and not saved_cp.awaiting_implementation_review
                    )
                    if not await self.review_baseline_setup(
                        baseline_group,
                        resume_explore=resume_explore,
                        initial_feedback=(
                            saved_cp.direction_feedback if saved_cp is not None else None
                        ),
                    ):
                        await baseline_group.close_members()
                        return
                    baseline_item = pool.get(BASELINE_ID)
                    await self.snapshot_workgroup_roles(baseline_group)
                    if baseline_item.experiment_spec:
                        self.record_group_stage(
                            baseline_group, "await_experiment", item_id=BASELINE_ID
                        )
                        completion = (
                            self.workflow.experiments.queue_exploration_item_for_experiment(
                                BASELINE_ID
                            )
                        )
                        if completion is None:
                            await baseline_group.close_members()
                            return
                        self.waiting_for_experiment[completion] = baseline_group
                        if not self.workflow.agent_scheduler.can_reuse_workgroup(baseline_group):
                            await baseline_group.close_members()
                    else:
                        pool.update(BASELINE_ID, status="mature")
                        self.mark_baseline_settled()
                        await self.activate_initial_workgroup(baseline_group)
                    self.workflow.save_checkpoint()
                else:
                    await self.snapshot_workgroup_roles(baseline_group)
                    if baseline_item.status in ("mature", "retired"):
                        self.mark_baseline_settled()
                    group_is_tracked = (
                        baseline_group in self.waiting_for_experiment.values()
                        or baseline_group in self.exploration_items_ready_for_analysis
                        or baseline_group in self.resumed_rounds
                    )
                    if not group_is_tracked:
                        if not self.group_states:
                            await self.activate_initial_workgroup(baseline_group)
                        else:
                            await baseline_group.close_members()
                    self.workflow.save_checkpoint()
                break
            except BaseException as error:
                if not isinstance(error, asyncio.CancelledError):
                    quota_err = await self.try_recover_quota_fault(error)
                    if quota_err is not None:
                        if baseline_group is not None:
                            await baseline_group.discard_failed_members()
                        self.workflow.save_checkpoint()
                        logger.warning(
                            "Model quota exhausted during baseline setup; failing over to remaining healthy model slots: {}",
                            quota_err,
                        )
                        continue
                if baseline_group is not None:
                    await baseline_group.close_members()
                raise
        if self.workflow.task.should_stop:
            return
        await self.wait_for_team_quota()

    async def review_baseline_setup(
        self,
        group: Workgroup,
        *,
        resume_explore: bool = False,
        initial_feedback: str | None = None,
    ) -> bool:
        """Run static Checker review on `#0`'s unedited checkout, commands, and `target_metrics`."""
        explorer = group.member(ExplorerAgent)
        checker = group.member(CheckerAgent)
        pool = self.workflow.exploration_pool
        feedback: str | None = initial_feedback
        limit = self.workflow.config.max_attempts
        for attempt_index in range(limit):
            if self.workflow.task.should_stop:
                return False
            if attempt_index > 0 or resume_explore:
                self.record_group_stage(
                    group, "implement", item_id=BASELINE_ID, direction_feedback=feedback,
                )
                if not await explorer.explore_item(BASELINE_ID, feedback):
                    raise RuntimeError(f"{explorer.agent_name} did not submit revised baseline #0 setup.")
                if self.workflow.task.should_stop:
                    return False
            self.record_group_stage(
                group,
                "implement",
                item_id=BASELINE_ID,
                awaiting_implementation_review=True,
            )
            review = await checker.review_exploration(BASELINE_ID)
            if review is None:
                raise RuntimeError(f"{checker.agent_name} did not review baseline #0 setup.")
            feedback = review["reason"]
            approved = review["result"] == "approve"
            pool.update(
                BASELINE_ID,
                record_entry=f"\n**Exploration review — {review['result']}:** {feedback}\n",
            )
            if approved:
                return True
            if review["result"] == "retire_workgroup":
                if checker.apply_task_stop():
                    pool.update(BASELINE_ID, status="mature", analysis_summary=feedback)
                    self.mark_baseline_settled()
                    return False
                raise RuntimeError(f"Baseline #0 setup was rejected: {feedback}")
            self.record_group_stage(
                group,
                "implement",
                item_id=BASELINE_ID,
                awaiting_implementation_review=False,
                direction_feedback=feedback,
            )
        raise RuntimeError(f"Baseline #0 setup still needs rework after {limit} reviews: {feedback}")

    async def activate_initial_workgroup(self, group: Workgroup) -> None:
        """Transition settled `workgroup-1` directly into candidate direction selection when quota-eligible."""
        if (
            not self.workflow.task.should_stop
            and self.workflow.agent_scheduler.can_reuse_workgroup(group)
        ):
            suggestion = (
                self.requested_directions.popleft() if self.requested_directions else None
            )
            self.enqueue_direction_round(
                group,
                NewExplorationRound(suggested_direction=suggestion),
                continuing=True,
            )
            self.previous_quota = 1
            self.record_group_stage(
                group,
                "select_direction",
                suggested_direction=suggestion,
            )
        else:
            self.group_states.pop(group, None)
            self.refill_eligible_groups.discard(group)
            await group.close_members()

    # ------------------------------------------------------------------
    # Per-workgroup exploration round: propose -> implement -> conclude
    # ------------------------------------------------------------------

    async def explore_new_round(
        self, group: Workgroup, assignment: NewExplorationRound,
    ) -> ExplorationStepResult:
        """Run direction selection and implementation for one `Workgroup` round."""
        self.record_group_stage(
            group,
            "select_direction",
            suggested_direction=assignment.suggested_direction,
            required_parent_exploration_id=assignment.required_parent_exploration_id,
            direction_feedback=assignment.initial_feedback,
        )
        if self.should_yield_for_preemption(group):
            return assignment
        if not await self.ensure_group_members(group):
            return "leave_slot_open"
        if self.should_yield_for_preemption(group):
            return assignment
        selected = await self.select_direction(group, assignment)
        if isinstance(selected, NewExplorationRound):
            return selected
        if selected is None:
            return "leave_slot_open"
        return await self.implement_and_review_item(group, selected)

    async def resume_round(
        self, group: Workgroup, cp: ExplorationGroupCheckpoint,
    ) -> ExplorationStepResult:
        """Resume an interrupted `select_direction`, `review_direction`, or `implement` step."""
        if cp.stage == "select_direction" or cp.item_id is None:
            return await self.explore_new_round(
                group,
                NewExplorationRound(
                    suggested_direction=cp.suggested_direction,
                    required_parent_exploration_id=cp.required_parent_exploration_id,
                    initial_feedback=cp.direction_feedback,
                ),
            )
        if not await self.ensure_group_members(group):
            return "leave_slot_open"

        if cp.stage == "review_direction":
            checker = group.member(CheckerAgent)
            review = await checker.review_direction(cp.item_id)
            if review is None:
                self.retire_pending_direction(
                    cp.item_id, "No decision was submitted before attempts ran out.",
                )
                return "leave_slot_open"
            approved, feedback = review
            if not approved:
                assignment = NewExplorationRound(
                    suggested_direction=cp.suggested_direction,
                    required_parent_exploration_id=cp.required_parent_exploration_id,
                    initial_feedback=feedback,
                )
                self.record_group_stage(
                    group,
                    "select_direction",
                    suggested_direction=assignment.suggested_direction,
                    required_parent_exploration_id=assignment.required_parent_exploration_id,
                    direction_feedback=feedback,
                )
                selected = await self.select_direction(group, assignment)
                if isinstance(selected, NewExplorationRound):
                    return selected
                if selected is None:
                    return "leave_slot_open"
                return await self.implement_and_review_item(group, selected)
            return await self.implement_and_review_item(group, cp.item_id)

        explorer = group.member(ExplorerAgent)
        explorer.submitted_parent_entries = dict(cp.submitted_parent_entries)
        return await self.implement_and_review_item(
            group,
            cp.item_id,
            skip_initial_explore=cp.awaiting_implementation_review,
            initial_feedback=cp.direction_feedback,
        )

    async def select_direction(
        self,
        group: Workgroup,
        assignment: NewExplorationRound,
        *,
        initial_feedback: str | None = None,
    ) -> str | NewExplorationRound | None:
        """Propose a candidate direction under `direction_selection_lock` and obtain Checker approval.

        Cooperatively yields `NewExplorationRound` at safe pre-registration boundaries (before or
        while waiting on `direction_selection_lock`, or after a rejected proposal) if a higher-priority
        returning experiment preempts `group`.
        """
        explorer = group.member(ExplorerAgent)
        checker = group.member(CheckerAgent)
        pending_suggestion = assignment.suggested_direction
        feedback: str | None = (
            initial_feedback if initial_feedback is not None else assignment.initial_feedback
        )
        limit = self.workflow.config.max_attempts
        try:
            for attempt in range(1, limit + 1):
                if self.workflow.task.should_stop:
                    break
                explorer.current_exploration_item_id = None
                current_assignment = NewExplorationRound(
                    suggested_direction=pending_suggestion,
                    required_parent_exploration_id=assignment.required_parent_exploration_id,
                    initial_feedback=feedback,
                )
                self.record_group_stage(
                    group,
                    "select_direction",
                    suggested_direction=pending_suggestion,
                    required_parent_exploration_id=assignment.required_parent_exploration_id,
                    direction_feedback=feedback,
                )
                if not await self.acquire_direction_lock_or_preempt(group):
                    return current_assignment
                self.direction_lock_holder = group
                try:
                    if self.workflow.task.should_stop:
                        break
                    if pending_suggestion is not None:
                        explorer.add_to_inbox(
                            f"Consider this requested direction: {pending_suggestion}"
                        )
                        pending_suggestion = None
                    exploration_item_id = await explorer.propose_direction(
                        feedback, assignment.required_parent_exploration_id,
                    )
                finally:
                    self.direction_lock_holder = None
                    self.direction_selection_lock.release()
                if exploration_item_id is None:
                    if (
                        explorer.reported_no_viable_direction
                        and pending_suggestion is None
                        and assignment.suggested_direction is None
                        and assignment.required_parent_exploration_id is None
                    ):
                        self.exhausted_search_state = self.current_search_state()
                    break
                if (stop_reason := self.workflow.task.stop_reason) is not None:
                    self.retire_pending_direction(exploration_item_id, stop_reason)
                    break
                self.record_group_stage(
                    group,
                    "review_direction",
                    item_id=exploration_item_id,
                    suggested_direction=pending_suggestion,
                    required_parent_exploration_id=assignment.required_parent_exploration_id,
                )
                review = await checker.review_direction(exploration_item_id)
                if review is None:
                    self.retire_pending_direction(
                        exploration_item_id, "No decision was submitted before attempts ran out.",
                    )
                    break
                approved, feedback = review
                if approved:
                    self.exhausted_search_state = None
                    return exploration_item_id
                if attempt == limit:
                    self.workflow.exploration_pool.update(
                        exploration_item_id,
                        branch_stop_reason=f"Direction proposal limit ({limit}) reached: {feedback}",
                    )
                elif self.should_yield_for_preemption(group):
                    return NewExplorationRound(
                        suggested_direction=pending_suggestion,
                        required_parent_exploration_id=assignment.required_parent_exploration_id,
                        initial_feedback=feedback,
                    )
        except BaseException:
            # Retire a pending proposal only when the whole task stopped; on session pause,
            # network interruption, or quota exhaustion, checkpoint `review_direction` for `resume`.
            if explorer.current_exploration_item_id is not None and self.workflow.task.should_stop:
                self.retire_pending_direction(
                    explorer.current_exploration_item_id,
                    self.workflow.task.stop_reason or "Selection interrupted before a decision.",
                )
            elif explorer.current_exploration_item_id is not None:
                self.record_group_stage(
                    group,
                    "review_direction",
                    item_id=explorer.current_exploration_item_id,
                    suggested_direction=pending_suggestion,
                    required_parent_exploration_id=assignment.required_parent_exploration_id,
                )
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
    ) -> ExplorationStepResult:
        """Execute candidate changes (or `#0` command fixes), run Checker review, and dispatch experiments."""
        workflow = self.workflow
        if workflow.task.should_stop:
            return "leave_slot_open"
        explorer = group.member(ExplorerAgent)
        checker = group.member(CheckerAgent)

        # Invariant: Rework iterations reuse the same `exploration_item_id` and source checkout;
        # attributed `parent_entries` are published to parent records only once Checker approves.
        exploration_pool = workflow.exploration_pool
        exploration_pool.update(exploration_item_id, status="exploring")
        feedback: str | None = initial_feedback
        limit = workflow.config.max_attempts
        for attempt_index in range(limit):
            if workflow.task.should_stop:
                return "leave_slot_open"
            if not (skip_initial_explore and attempt_index == 0):
                self.record_group_stage(
                    group,
                    "implement",
                    item_id=exploration_item_id,
                    direction_feedback=feedback,
                )
                if not await explorer.explore_item(exploration_item_id, feedback):
                    return self.stop_branch(
                        exploration_item_id, "Explorer did not submit the implementation for review.",
                    )
            if workflow.task.should_stop:
                return "leave_slot_open"
            self.record_group_stage(
                group,
                "implement",
                item_id=exploration_item_id,
                awaiting_implementation_review=True,
                submitted_parent_entries=explorer.submitted_parent_entries,
            )
            review = await checker.review_exploration(exploration_item_id)
            if review is None:
                return self.stop_branch(
                    exploration_item_id, "Checker did not submit the implementation review.",
                )
            feedback = review["reason"]
            approved = review["result"] == "approve"
            item = exploration_pool.update(
                exploration_item_id,
                record_entry=f"\n**Exploration review — {review['result']}:** {feedback}\n",
                parent_entries=explorer.submitted_parent_entries if approved else None,
            )
            if approved:
                if exploration_item_id == BASELINE_ID:
                    await self.snapshot_workgroup_roles(group)
                    self.broadcast_baseline_notice(
                        f"[Baseline #{BASELINE_ID} evaluation update] Baseline #{BASELINE_ID} revised its "
                        "experiment_spec after an execution issue; check exploration #0's record "
                        "if your branch relies on the same evaluation setup.",
                        exclude_group=group,
                        include_experimenters=True,
                    )
                if not item.experiment_spec:
                    return await self.conclude_item(group, exploration_item_id)
                self.record_group_stage(group, "await_experiment", item_id=exploration_item_id)
                experiment_completion = workflow.experiments.queue_exploration_item_for_experiment(
                    exploration_item_id,
                )
                return "leave_slot_open" if experiment_completion is None else experiment_completion
            if review["result"] == "conclude_item":
                exploration_pool.update(exploration_item_id, experiment_spec=None)
                return await self.conclude_item(
                    group,
                    exploration_item_id,
                    initial_feedback=feedback,
                    allow_in_node_loop=False,
                )
            if review["result"] == "retire_workgroup":
                status = "mature" if exploration_item_id == BASELINE_ID else "retired"
                exploration_pool.update(
                    exploration_item_id, status=status, analysis_summary=feedback,
                )
                if exploration_item_id == BASELINE_ID:
                    self.mark_baseline_settled()
                if review["made_progress"]:
                    self.refill_eligible_groups.add(group)
                return "leave_slot_open" if checker.apply_task_stop() else "try_refill"

        return self.stop_branch(
            exploration_item_id,
            f"Implementation still needs rework after {limit} reviews: {feedback}",
            on_exit="try_refill",
        )

    async def conclude_item(
        self,
        group: Workgroup,
        exploration_item_id: str,
        *,
        initial_feedback: str | None = None,
        allow_in_node_loop: bool = True,
    ) -> ExplorationStepResult:
        """Analyze completed evidence for `exploration_item_id` and decide the branch's next transition."""
        if exploration_item_id == BASELINE_ID:
            return await self.conclude_baseline_item(
                group,
                initial_feedback=initial_feedback,
                allow_in_node_loop=allow_in_node_loop,
            )
        if not await self.ensure_group_members(group):
            return "leave_slot_open"
        feedback: str | None = initial_feedback
        saved_cp = self.group_states.get(group)
        if saved_cp is not None and saved_cp.stage == "review_continuation" and saved_cp.continuation_conclusion is not None:
            next_round = NewExplorationRound(
                required_parent_exploration_id=saved_cp.required_parent_exploration_id,
            )
            outcome = await self.review_continuation(
                group,
                exploration_item_id,
                saved_cp.continuation_conclusion,
                saved_cp.continuation_publish,
                next_round,
            )
            if not (isinstance(outcome, tuple) and outcome[0] == "rejected"):
                return outcome
            self.finish_review_attempts[group] += 1
            feedback = outcome[1]
        self.record_group_stage(group, "conclude", item_id=exploration_item_id)
        explorer = group.member(ExplorerAgent)
        checker = group.member(CheckerAgent)
        pool = self.workflow.exploration_pool
        limit = self.workflow.config.max_attempts
        while self.finish_review_attempts[group] < limit:
            if self.workflow.task.should_stop:
                return "leave_slot_open"
            decision = await explorer.conclude_exploration(exploration_item_id, feedback)
            if decision is None:
                return self.stop_branch(exploration_item_id, "Explorer did not submit a conclusion.")
            if self.workflow.task.should_stop:
                return "leave_slot_open"
            action, conclusion, publish = decision
            if action in ("retry_experiment", "advance_experiment"):
                if not allow_in_node_loop:
                    self.finish_review_attempts[group] += 1
                    feedback = (
                        "Checker stopped further in-node experiment loops on this item; "
                        "finalize this node with continue_exploration, start_new_round, or finish."
                    )
                    continue
                self.finish_review_attempts[group] = 0
                if action == "advance_experiment":
                    pool.advance_experiment_stage(exploration_item_id)
                self.record_group_stage(
                    group,
                    "implement",
                    item_id=exploration_item_id,
                    direction_feedback=conclusion,
                )
                return await self.implement_and_review_item(
                    group, exploration_item_id, initial_feedback=conclusion
                )
            if action != "finish":
                required_parent = exploration_item_id if action == "continue_exploration" else None
                self.record_group_stage(
                    group,
                    "review_continuation",
                    item_id=exploration_item_id,
                    required_parent_exploration_id=required_parent,
                    continuation_conclusion=conclusion,
                    continuation_publish=publish,
                )
                next_round = NewExplorationRound(required_parent_exploration_id=required_parent)
                outcome = await self.review_continuation(
                    group, exploration_item_id, conclusion, publish, next_round,
                )
                if isinstance(outcome, tuple) and outcome[0] == "rejected":
                    self.finish_review_attempts[group] += 1
                    self.record_group_stage(group, "conclude", item_id=exploration_item_id)
                    feedback = outcome[1]
                    continue
                return outcome

            remaining = limit - self.finish_review_attempts[group]
            review = await checker.review_finish(
                exploration_item_id, conclusion, attempts_left=remaining,
            )
            if review is None:
                return self.stop_branch(
                    exploration_item_id, "Checker did not submit the finish review.",
                )
            feedback = review["reason"]
            verdict = "approved" if review["approved"] else "rejected"
            pool.append_record(exploration_item_id, f"\n**Finish {verdict}:** {feedback}\n")
            if review["approved"]:
                pool.update(exploration_item_id, status="mature" if publish else "retired")
                if review["made_progress"]:
                    self.refill_eligible_groups.add(group)
                checker.apply_task_stop()
                return "try_refill"
            if checker.apply_task_stop():
                pool.update(exploration_item_id, status="retired")
                return "leave_slot_open"
            self.finish_review_attempts[group] += review["attempts_used"]

        return self.stop_branch(
            exploration_item_id,
            f"Finish review limit ({limit}) reached: {feedback}",
            on_exit="try_refill",
        )

    async def review_continuation(
        self,
        group: Workgroup,
        exploration_item_id: str,
        conclusion: str,
        publish: bool,
        next_round: NewExplorationRound,
    ) -> RoundDecision | tuple[Literal["rejected"], str]:
        """Verify node-exit readiness and progress with the Checker before opening another round.

        Progress & exit gate:
            Checker `review_progress`
                +-- `approved` False      --> keep node open, return `("rejected", reason)` for in-node iteration
                +-- `made_progress` True  --> reset stall streak, mark group refill-eligible --> `next_round`
                +-- `made_progress` False --> increment `rounds_without_progress`
                    +-- below `max_rounds_without_progress` --> `next_round`
                    +-- limit reached                       --> record `branch_stop_reason` --> `try_refill`
        """
        checker = group.member(CheckerAgent)
        progress = await checker.review_progress(exploration_item_id, conclusion)
        if progress is None:
            return self.stop_branch(
                exploration_item_id, "Checker did not submit the progress review.",
            )
        reason = progress["reason"]
        pool = self.workflow.exploration_pool
        if not progress["approved"]:
            pool.append_record(
                exploration_item_id,
                f"\n**Node finalization rejected — continue current node:** {reason}\n",
            )
            return ("rejected", reason)
        made_progress = progress["made_progress"]
        label = "Progress" if made_progress else "No new progress"
        pool.append_record(exploration_item_id, f"\n**{label}:** {reason}\n")

        stop_reason: str | None = None
        if made_progress:
            self.refill_eligible_groups.add(group)
            self.rounds_without_progress.pop(group, None)
        else:
            self.rounds_without_progress[group] += 1
            streak = self.rounds_without_progress[group]
            if streak >= self.workflow.config.max_rounds_without_progress:
                stop_reason = f"{streak} consecutive rounds without progress: {reason}"

        pool.update(
            exploration_item_id,
            status="mature" if publish else "retired",
            branch_stop_reason=stop_reason,
        )
        if checker.apply_task_stop() or self.workflow.task.should_stop:
            return "leave_slot_open"
        if stop_reason:
            return "try_refill"
        if (
            next_round.required_parent_exploration_id is None
            and next_round.suggested_direction is None
            and self.requested_directions
        ):
            next_round = NewExplorationRound(
                suggested_direction=self.requested_directions.popleft()
            )
            self.workflow.save_checkpoint()
        return next_round

    async def conclude_baseline_item(
        self,
        group: Workgroup,
        *,
        initial_feedback: str | None = None,
        allow_in_node_loop: bool = True,
    ) -> ExplorationStepResult:
        """Conclude `#0`'s measurement, iterating broken baseline configs or capturing Snapshot v2.

        Baseline conclusion flow:
            `explorer.conclude_exploration("0")`
                +-- `retry_experiment` / `advance_experiment`
                |       --> `implement_and_review_item(group, "0")` --> head-queue `#0` run
                +-- `continue_exploration` / `start_new_round`
                |       --> `finalize_baseline_continuation`
                |           +-- `approved` False --> keep `#0` open & return Checker feedback
                |           +-- `approved` True  --> `#0` mature + Snapshot v2 --> next round
                +-- `finish`
                        --> Checker finish review --> `#0` mature + Snapshot v2 --> `try_refill`
        """
        if not await self.ensure_group_members(group):
            self.mark_baseline_settled()
            return "leave_slot_open"
        feedback: str | None = initial_feedback
        saved_cp = self.group_states.get(group)
        if (
            saved_cp is not None
            and saved_cp.stage == "review_continuation"
            and saved_cp.continuation_conclusion is not None
        ):
            next_round = NewExplorationRound(
                required_parent_exploration_id=saved_cp.required_parent_exploration_id,
            )
            outcome = await self.finalize_baseline_continuation(
                group, saved_cp.continuation_conclusion, next_round
            )
            if not (isinstance(outcome, tuple) and outcome[0] == "rejected"):
                return outcome
            self.finish_review_attempts[group] += 1
            feedback = outcome[1]

        self.record_group_stage(group, "conclude", item_id=BASELINE_ID)
        explorer = group.member(ExplorerAgent)
        checker = group.member(CheckerAgent)
        pool = self.workflow.exploration_pool
        limit = self.workflow.config.max_attempts
        while self.finish_review_attempts[group] < limit:
            if self.workflow.task.should_stop:
                self.mark_baseline_settled()
                return "leave_slot_open"
            decision = await explorer.conclude_exploration(BASELINE_ID, feedback)
            if decision is None:
                return self.stop_branch(BASELINE_ID, "Explorer did not submit a baseline conclusion.")
            if self.workflow.task.should_stop:
                self.mark_baseline_settled()
                return "leave_slot_open"
            action, conclusion, _publish = decision
            if action in ("retry_experiment", "advance_experiment"):
                if not allow_in_node_loop:
                    self.finish_review_attempts[group] += 1
                    feedback = (
                        "Checker stopped further baseline retry loops; finalize baseline #0 "
                        "with start_new_round, continue_exploration, or finish."
                    )
                    continue
                self.finish_review_attempts[group] = 0
                if action == "advance_experiment":
                    pool.advance_experiment_stage(BASELINE_ID)
                self.baseline_attempts += 1
                self.record_group_stage(
                    group,
                    "implement",
                    item_id=BASELINE_ID,
                    direction_feedback=conclusion,
                )
                return await self.implement_and_review_item(
                    group, BASELINE_ID, initial_feedback=conclusion
                )

            if action != "finish":
                required_parent = BASELINE_ID if action == "continue_exploration" else None
                self.record_group_stage(
                    group,
                    "review_continuation",
                    item_id=BASELINE_ID,
                    required_parent_exploration_id=required_parent,
                    continuation_conclusion=conclusion,
                    continuation_publish=True,
                )
                next_round = NewExplorationRound(required_parent_exploration_id=required_parent)
                outcome = await self.finalize_baseline_continuation(group, conclusion, next_round)
                if isinstance(outcome, tuple) and outcome[0] == "rejected":
                    self.finish_review_attempts[group] += 1
                    self.record_group_stage(group, "conclude", item_id=BASELINE_ID)
                    feedback = outcome[1]
                    continue
                return outcome

            remaining = limit - self.finish_review_attempts[group]
            review = await checker.review_finish(
                BASELINE_ID, conclusion, attempts_left=remaining
            )
            if review is None:
                return self.stop_branch(
                    BASELINE_ID, "Checker did not submit the baseline finish review."
                )
            feedback = review["reason"]
            verdict = "approved" if review["approved"] else "rejected"
            pool.append_record(BASELINE_ID, f"\n**Finish {verdict}:** {feedback}\n")
            if review["approved"]:
                pool.update(BASELINE_ID, status="mature")
                await self.settle_baseline_and_snapshot(group)
                checker.apply_task_stop()
                return "try_refill"
            if checker.apply_task_stop():
                pool.update(BASELINE_ID, status="mature")
                self.mark_baseline_settled()
                return "leave_slot_open"
            self.finish_review_attempts[group] += review["attempts_used"]

        return self.stop_branch(
            BASELINE_ID,
            f"Baseline conclusion review limit ({limit}) reached: {feedback}",
            on_exit="try_refill",
        )

    async def finalize_baseline_continuation(
        self,
        group: Workgroup,
        conclusion: str,
        next_round: NewExplorationRound,
    ) -> RoundDecision | tuple[Literal["rejected"], str]:
        """Verify `#0`'s baseline readiness with Checker, publish Snapshot v2, and enter candidate rounds."""
        checker = group.member(CheckerAgent)
        progress = await checker.review_progress(BASELINE_ID, conclusion)
        if progress is None:
            return self.stop_branch(
                BASELINE_ID, "Checker did not submit the baseline progress review."
            )
        reason = progress["reason"]
        pool = self.workflow.exploration_pool
        if not progress["approved"]:
            pool.append_record(
                BASELINE_ID,
                f"\n**Baseline finalization rejected — continue #0:** {reason}\n",
            )
            return ("rejected", reason)
        made_progress = progress["made_progress"]
        label = "Progress" if made_progress else "No new progress"
        pool.append_record(BASELINE_ID, f"\n**{label}:** {reason}\n")
        pool.update(BASELINE_ID, status="mature")
        await self.settle_baseline_and_snapshot(group)
        if checker.apply_task_stop() or self.workflow.task.should_stop:
            return "leave_slot_open"
        if self.requested_directions and next_round.suggested_direction is None:
            next_round = NewExplorationRound(
                suggested_direction=self.requested_directions.popleft(),
                required_parent_exploration_id=next_round.required_parent_exploration_id,
            )
        return next_round

    async def settle_baseline_and_snapshot(self, group: Workgroup) -> None:
        """Capture Snapshot v2 after `#0` concludes, notify active peers, and release parked conclusions."""
        await self.snapshot_workgroup_roles(group)
        self.mark_baseline_settled()

        baseline_item = self.workflow.exploration_pool.get(BASELINE_ID)
        valid_metrics = [
            f"{m.condition} / {m.metric} = {m.value} {m.unit}"
            for m in baseline_item.measurements
            if m.status == "valid" and m.value is not None
        ]
        summary = (
            "; ".join(valid_metrics)
            or baseline_item.experiment_summary
            or baseline_item.analysis_summary
            or "completed"
        )
        self.broadcast_baseline_notice(
            f"[Baseline #{BASELINE_ID} settled] Baseline #{BASELINE_ID} is now mature ({summary}). "
            "Use `comparison_catalog` / exploration #0's record for baseline comparisons.",
            exclude_group=group,
            include_experimenters=False,
        )
        self.workflow.save_checkpoint()

    def mark_baseline_settled(self) -> None:
        """Release the baseline conclude barrier and wake dispatch so parked candidates can conclude."""
        self.baseline_settled = True
        self.baseline_group = None
        self.dispatch_requested.set()

    def broadcast_baseline_notice(
        self,
        message: str,
        *,
        exclude_group: Workgroup | None = None,
        include_experimenters: bool = False,
    ) -> None:
        """Queue a baseline update in the inbox of active peer Explorers/Checkers (and optionally Experimenters)."""
        for agent in tuple(self.workflow.agent_scheduler.active_agents):
            if agent.workgroup is exclude_group or agent.state in (AgentState.RETIRED, AgentState.FAILED):
                continue
            if isinstance(agent, (ExplorerAgent, CheckerAgent)) or (
                include_experimenters and isinstance(agent, ExperimenterAgent)
            ):
                agent.add_to_inbox(message)

    # ------------------------------------------------------------------
    # Quota planning, priority preemption, dispatch, and step collection
    # ------------------------------------------------------------------

    def plan_direction_searches(
        self, quota: Quota, previous_quota: Quota, exited_branches: int,
    ) -> None:
        """Update primary `new_slot_searches` and `replacement_searches` budgets.

        Called at the top of each `run()` iteration before `has_work` and `dispatch_and_wait`.
        Elastic backfills for `waiting_for_experiment` slots are evaluated on demand by
        `next_backfill_experiment_id(quota)` inside `open_next_direction_workgroup` so temporary
        queue backpressure never consumes backfill tokens or resurrects `leave_slot_open` slots.

        Search budget flow:
            compute `primary_vacancies` (`quota - total_assigned`)
                --> [scale-up with active backfills] promote absorbed backfills & free wait tokens
                --> `new_slot_searches` fills newly added primary slots
                --> `replacement_searches` refills productive `try_refill` exits (releasing wait tokens
                    when an active backfill already occupies the primary lineage count)
        """
        total_assigned = (
            len(self.running_steps)
            + len(self.resumed_rounds)
            + len(self.directions_to_select)
            + len(self.waiting_for_experiment)
            + len(self.exploration_items_ready_for_analysis)
            + len(self.paused_groups)
        )
        if quota == "unlimited":
            if previous_quota == 0 and total_assigned == 0:
                self.new_slot_searches += 1
            self.replacement_searches += exited_branches
            return

        primary_vacancies = max(0, quota - total_assigned)
        added_slots = 0 if previous_quota == "unlimited" else max(0, quota - previous_quota)

        absorbed_by_scale_up = max(0, added_slots - primary_vacancies)
        if absorbed_by_scale_up:
            self.promote_backfills_to_primary(absorbed_by_scale_up)
            self.release_backfilled_experiments(absorbed_by_scale_up)

        self.new_slot_searches = min(primary_vacancies, self.new_slot_searches + added_slots)
        replacement_cap = primary_vacancies - self.new_slot_searches
        absorbed_by_exit = max(0, self.replacement_searches + exited_branches - replacement_cap)
        if absorbed_by_exit and exited_branches:
            self.release_backfilled_experiments(min(exited_branches, absorbed_by_exit))
        self.replacement_searches = min(replacement_cap, self.replacement_searches + exited_branches)

    async def dispatch_and_wait(self, quota: Quota, quota_changed: asyncio.Event) -> None:
        """Enforce quota limits, pause sleeping/preempted groups, open backfills, and run steps.

        Stage order:
        1. Build `ready` in queue priority order (`exploration_items_ready_for_analysis` ->
           `resumed_rounds` -> warm `directions_to_select` -> cold `directions_to_select`)
           and mark preemptions for waiting conclusions.
        2. Lazily pause one sleeping/parked or tail `directions_to_select` resident group when a
           returning experiment conclusion or backfill needs its slot.
        3. Open at most one new forked workgroup if capacity and budgets allow, then launch `ready[:slots]`.
        """
        slots = None if quota == "unlimited" else max(0, quota - len(self.running_steps))
        ready = self.ready_workgroups()
        self.plan_preemptions(quota, ready)

        parked = [
            group
            for group, item_id in self.exploration_items_ready_for_analysis.items()
            if not self.can_conclude_item(item_id) and group.agents
        ]
        sleeping = [group for group in self.waiting_for_experiment.values() if group.agents]
        returning = [group for group in ready if group.agents]
        resident = returning + parked + sleeping

        desired = ready if slots is None else ready[:slots]
        desired_waiting = [group for group in desired if not group.agents]
        pending_new_group = int(
            not self.has_active_direction_selection()
            and self.has_openable_search(quota)
            and (slots is None or len(ready) < slots)
        )

        # Stage 1: Reclaim a resident slot when quota shrinks, a paused experiment conclusion
        # preempts a lower-priority `directions_to_select` group, or a sleeping group yields for backfill.
        retiring = self.select_over_quota_workgroup(
            slots,
            resident=resident,
            desired=set(desired),
            io_blocked=parked + sleeping,
            extra_slots_needed=len(desired_waiting) + pending_new_group,
        )
        if retiring is not None:
            retiring.fork_source = self.exploration_fork_sources
            self.continuing_direction_groups.discard(retiring)
            await retiring.close_members()
            self.workflow.save_checkpoint()
            return

        # Stage 2: Open at most one new forked workgroup while no other group is actively in `select_direction`.
        free_slots = None if slots is None else max(0, slots - len(resident))
        waiting = [group for group in ready if not group.agents]
        await self.open_next_direction_workgroup(quota, free_slots, waiting)

        # Stage 3: Launch ready steps in queue order within available slots and block until progress.
        if quota_changed.is_set() or self.workflow.task.should_stop:
            return
        ready = self.ready_workgroups()
        self.plan_preemptions(quota, ready)
        launchable = ready if slots is None else ready[:slots]
        self.assign_work(launchable)
        await self.wait_for_progress(quota_changed)

    def assign_work(self, available: list[Workgroup]) -> None:
        """Schedule `conclude_item`, `resume_round`, or `explore_new_round` tasks for each runnable `Workgroup`."""
        for group in available:
            self.preempted_groups.discard(group)
            self.continuing_direction_groups.discard(group)
            measured_item_id = self.exploration_items_ready_for_analysis.pop(group, None)
            if measured_item_id is not None:
                step = self.conclude_item(group, measured_item_id)
            elif (resumed := self.resumed_rounds.pop(group, None)) is not None:
                step = self.resume_round(group, resumed)
            else:
                step = self.explore_new_round(group, self.directions_to_select.pop(group))
            self.running_steps[self.tasks.create_task(self.guard_group_step(step))] = group

    async def guard_group_step(
        self,
        step: Coroutine[Any, Any, ExplorationStepResult],
    ) -> ExplorationStepResult:
        """Capture recoverable transient or model-quota faults so healthy sibling workgroups keep running."""
        try:
            return await step
        except AgentTransientTurnError as error:
            return StepTransientFailure(error)
        except BaseException as error:
            if (
                not isinstance(error, asyncio.CancelledError)
                and (quota_err := await self.try_recover_quota_fault(error)) is not None
            ):
                return StepQuotaFailover(quota_err)
            raise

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

    async def wait_for_progress(self, quota_changed: asyncio.Event) -> None:
        """Wait until any running step, queued experiment Future, cooldown timer, or quota/direction event fires."""
        signals = [
            self.tasks.create_task(event.wait())
            for event in (quota_changed, self.dispatch_requested)
        ]
        timeout: float | None = None
        if self.paused_group_retry_at:
            timeout = max(
                0.05,
                min(self.paused_group_retry_at.values()) - asyncio.get_running_loop().time(),
            )
        try:
            await asyncio.wait(
                (*self.running_steps, *self.waiting_for_experiment, *signals),
                timeout=timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            for signal in signals:
                signal.cancel()

    def wake_cooled_paused_groups(self) -> None:
        """Re-enqueue transiently paused sibling workgroups once their cooldown elapses."""
        if not self.paused_group_retry_at:
            return
        now = asyncio.get_running_loop().time()
        for group, retry_at in tuple(self.paused_group_retry_at.items()):
            if now >= retry_at:
                self.paused_group_retry_at.pop(group, None)
                self.paused_groups.pop(group, None)
                self.requeue_checkpointed_group(group)

    def requeue_checkpointed_group(self, group: Workgroup) -> None:
        """Restore `group` onto `exploration_items_ready_for_analysis` or `resumed_rounds` from `group_states`."""
        cp = self.group_states.get(group)
        if (
            cp is not None
            and cp.stage in ("conclude", "review_continuation")
            and cp.item_id is not None
        ):
            if cp.item_id == BASELINE_ID:
                self.exploration_items_ready_for_analysis = {
                    group: cp.item_id,
                    **self.exploration_items_ready_for_analysis,
                }
            else:
                self.exploration_items_ready_for_analysis[group] = cp.item_id
        elif cp is not None:
            self.resumed_rounds[group] = cp

    async def collect_finished_work(self) -> int:
        """Route completed step tasks and experiment Futures to their next queues; return refillable exits."""
        exited_branches = 0
        had_step_completion = False
        transient_errors: list[tuple[Workgroup, AgentTransientTurnError]] = []
        for step in list(self.running_steps):
            if not step.done():
                continue
            had_step_completion = True
            group = self.running_steps.pop(step)
            self.preempted_groups.discard(group)
            result = step.result()
            match result:
                case asyncio.Future() as experiment_completion:
                    self.group_transient_recoveries.pop(group, None)
                    self.waiting_for_experiment[experiment_completion] = group
                case NewExplorationRound() as next_round:
                    self.group_transient_recoveries.pop(group, None)
                    prior = self.group_states.get(group)
                    continuing = prior is not None and prior.stage != "select_direction"
                    self.enqueue_direction_round(group, next_round, continuing=continuing)
                    self.record_group_stage(
                        group,
                        "select_direction",
                        suggested_direction=next_round.suggested_direction,
                        required_parent_exploration_id=next_round.required_parent_exploration_id,
                        direction_feedback=next_round.initial_feedback,
                    )
                case "try_refill" | "leave_slot_open":
                    self.group_transient_recoveries.pop(group, None)
                    if group is self.baseline_group:
                        self.mark_baseline_settled()
                    if result == "try_refill" and group in self.refill_eligible_groups:
                        exited_branches += 1
                    self.refill_eligible_groups.discard(group)
                    self.continuing_direction_groups.discard(group)
                    self.group_states.pop(group, None)
                    await group.close_members()
                    self.finish_review_attempts.pop(group, None)
                    self.rounds_without_progress.pop(group, None)
                    self.workflow.save_checkpoint()
                case StepTransientFailure(error=error):
                    self.continuing_direction_groups.discard(group)
                    self.paused_groups[group] = error
                    await group.close_members()
                    self.workflow.save_checkpoint()
                    transient_errors.append((group, error))
                case StepQuotaFailover(error=error):
                    self.continuing_direction_groups.discard(group)
                    await group.discard_failed_members()
                    self.requeue_checkpointed_group(group)
                    self.workflow.save_checkpoint()
                    logger.warning(
                        "Model quota exhausted in {}; failing over to remaining healthy model slots: {}",
                        group.workgroup_name,
                        error,
                    )

        if had_step_completion:
            await asyncio.to_thread(
                reclaim_retired_workspaces,
                self.workflow.exploration_pool,
                self.workflow.workspaces_directory,
                protected_parent_ids=self.active_continuation_parent_ids(),
                shared_cache=self.workflow.shared_cache,
            )

        for experiment_completion in list(self.waiting_for_experiment):
            if experiment_completion.done():
                exploration_item_id = experiment_completion.result()
                group = self.waiting_for_experiment.pop(experiment_completion)
                self.backfilled_experiments.discard(exploration_item_id)
                if exploration_item_id == BASELINE_ID:
                    self.exploration_items_ready_for_analysis = {
                        group: exploration_item_id,
                        **self.exploration_items_ready_for_analysis,
                    }
                else:
                    self.exploration_items_ready_for_analysis[group] = exploration_item_id
                self.record_group_stage(group, "conclude", item_id=exploration_item_id)

        if transient_errors:
            sibling_alive = bool(
                self.running_steps
                or self.waiting_for_experiment
                or self.exploration_items_ready_for_analysis
                or self.resumed_rounds
                or self.directions_to_select
            )
            if sibling_alive:
                now = asyncio.get_running_loop().time()
                for group, error in transient_errors:
                    if self.group_transient_recoveries[group] < self.workflow.config.max_attempts:
                        self.group_transient_recoveries[group] += 1
                        self.paused_group_retry_at[group] = now + self.PAUSED_GROUP_COOLDOWN_SECONDS
                        logger.warning(
                            "{} paused after transient errors; scheduling recovery {}/{} in {:.0f}s while siblings continue: {}",
                            group.workgroup_name,
                            self.group_transient_recoveries[group],
                            self.workflow.config.max_attempts,
                            self.PAUSED_GROUP_COOLDOWN_SECONDS,
                            error,
                        )
                    else:
                        logger.warning(
                            "Workgroup {} remained paused after exhausting recovery budget while sibling branches continue: {}",
                            group.workgroup_name,
                            error,
                        )
            else:
                raise transient_errors[0][1]
        return exited_branches

    def request_direction(self, direction: str) -> None:
        """Enqueue a Coordinator-requested direction (`request_exploration_direction` MCP tool) and wake dispatch."""
        self.requested_directions.append(direction)
        self.workflow.save_checkpoint()
        self.dispatch_requested.set()

    # ------------------------------------------------------------------
    # Queue ordering, cooperative preemption, and checkpoint helpers
    # ------------------------------------------------------------------

    def enqueue_direction_round(
        self,
        group: Workgroup,
        assignment: NewExplorationRound,
        *,
        continuing: bool,
    ) -> None:
        """Insert `group` into `directions_to_select` keeping `[warm continuing, warm preempted, cold]` order."""
        self.directions_to_select.pop(group, None)
        if continuing and group.agents:
            self.continuing_direction_groups.add(group)
        else:
            self.continuing_direction_groups.discard(group)

        warm_continuing = {
            g: rnd
            for g, rnd in self.directions_to_select.items()
            if g.agents and g in self.continuing_direction_groups
        }
        warm_preempted = {
            g: rnd
            for g, rnd in self.directions_to_select.items()
            if g.agents and g not in self.continuing_direction_groups
        }
        cold = {
            g: rnd for g, rnd in self.directions_to_select.items() if not g.agents
        }
        if not group.agents:
            cold[group] = assignment
        elif continuing:
            warm_continuing[group] = assignment
        else:
            warm_preempted[group] = assignment
        self.directions_to_select = {**warm_continuing, **warm_preempted, **cold}

    def ready_workgroups(self) -> list[Workgroup]:
        """Return runnable `Workgroup`s in queue priority order (`analysis` -> `resumed` -> warm `select` -> cold `select`)."""
        return [
            *(
                group
                for group, item_id in self.exploration_items_ready_for_analysis.items()
                if self.can_conclude_item(item_id)
            ),
            *self.resumed_rounds,
            *(group for group in self.directions_to_select if group.agents),
            *(group for group in self.directions_to_select if not group.agents),
        ]

    def has_active_direction_selection(self) -> bool:
        """Return True while any queued, resumed, or running workgroup is in `select_direction`."""
        if self.directions_to_select:
            return True
        for group in (*self.resumed_rounds, *self.running_steps.values()):
            cp = self.group_states.get(group)
            if cp is not None and cp.stage == "select_direction":
                return True
        return False

    def promote_backfills_to_primary(self, count: int) -> None:
        """Promote up to `count` existing backfill groups to `refill_eligible` primary lineages on scale-up."""
        remaining = count
        for group in (
            *self.running_steps.values(),
            *self.exploration_items_ready_for_analysis,
            *self.resumed_rounds,
            *self.directions_to_select,
            *self.waiting_for_experiment.values(),
        ):
            if remaining <= 0:
                return
            if group not in self.refill_eligible_groups:
                self.refill_eligible_groups.add(group)
                remaining -= 1

    def release_backfilled_experiments(self, count: int) -> None:
        """Release up to `count` FIFO waiting experiment IDs from `backfilled_experiments`."""
        remaining = count
        for item_id in self.waiting_experiment_item_ids():
            if remaining <= 0:
                return
            if item_id in self.backfilled_experiments:
                self.backfilled_experiments.discard(item_id)
                remaining -= 1

    def current_search_state(self) -> tuple[int, tuple[tuple[str, str], ...]]:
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

    def is_search_space_exhausted(self) -> bool:
        """Return True while an unconstrained `report_no_viable_direction` still covers current evidence."""
        if self.exhausted_search_state is None or self.requested_directions:
            return False
        if self.current_search_state() != self.exhausted_search_state:
            self.exhausted_search_state = None
            return False
        return True

    def next_backfill_experiment_id(self, quota: Quota) -> str | None:
        """Return the next un-backfilled waiting experiment ID when active slots and queue headroom permit."""
        if self.is_search_space_exhausted() or not self.workflow.experiments.has_backfill_headroom(quota):
            return None
        runnable_conclusions = sum(
            self.can_conclude_item(item_id)
            for item_id in self.exploration_items_ready_for_analysis.values()
        )
        active_assigned = (
            len(self.running_steps)
            + runnable_conclusions
            + len(self.resumed_rounds)
            + len(self.directions_to_select)
        )
        pending_primary = (
            self.new_slot_searches + self.replacement_searches + len(self.requested_directions)
        )
        if quota == "unlimited":
            if active_assigned + pending_primary > 0:
                return None
        elif active_assigned + pending_primary >= quota:
            return None
        experiments = self.workflow.experiments
        for item_id in self.waiting_experiment_item_ids():
            if item_id in self.backfilled_experiments:
                continue
            # Wait for an assigned Experimenter's initial launch turn to classify the run so fast
            # inline checks or `<= 90s` runs never tear down and respawn the waiting workgroup panes.
            if (
                item_id in experiments.assigned_experiments
                and item_id not in experiments.running_experiments
            ):
                continue
            est = self.workflow.exploration_pool.get(item_id).estimated_seconds
            if est is not None and est <= 90:
                continue
            return item_id
        return None

    def has_openable_search(self, quota: Quota) -> bool:
        """Return True when primary budgets, Coordinator requests, or elastic backfill can open a group."""
        if self.is_search_space_exhausted():
            return False
        return bool(
            self.new_slot_searches
            or self.replacement_searches
            or self.requested_directions
            or self.next_backfill_experiment_id(quota) is not None
        )

    def has_live_progress(self, quota: Quota) -> bool:
        """Return True while at least one running step, experiment, cooldown timer, runnable group, or search can advance."""
        return bool(
            self.running_steps
            or self.waiting_for_experiment
            or self.paused_group_retry_at
            or self.ready_workgroups()
            or self.has_openable_search(quota)
        )

    def is_preemptible_running_group(self, group: Workgroup) -> bool:
        """Return True when `group` is running `select_direction` before registering a proposal."""
        cp = self.group_states.get(group)
        if cp is None or cp.stage != "select_direction":
            return False
        for agent in group.agents.values():
            if isinstance(agent, ExplorerAgent) and agent.current_exploration_item_id is not None:
                return False
        return True

    def plan_preemptions(self, quota: Quota, ready: list[Workgroup]) -> None:
        """Mark the most-recently started running `select_direction` groups when conclusions need slots."""
        if quota == "unlimited":
            self.preempted_groups.clear()
            return
        slots = max(0, quota - len(self.running_steps))
        waiting_conclusions = [
            group
            for group in ready[slots:]
            if group in self.exploration_items_ready_for_analysis
        ]
        if not waiting_conclusions:
            self.preempted_groups.clear()
            return
        non_holders = [
            group
            for group in reversed(self.running_steps.values())
            if group is not self.direction_lock_holder and self.is_preemptible_running_group(group)
        ]
        holders = (
            [self.direction_lock_holder]
            if self.direction_lock_holder is not None
            and self.is_preemptible_running_group(self.direction_lock_holder)
            else []
        )
        victims = [*non_holders, *holders]
        selected = set(victims[: len(waiting_conclusions)])
        added = selected - self.preempted_groups
        self.preempted_groups = selected
        if added:
            self.preemption_changed.set()
            self.preemption_changed = asyncio.Event()

    def should_yield_for_preemption(self, group: Workgroup) -> bool:
        """Return True if `group` is marked preempted and a finished experiment still lacks a slot."""
        if self.workflow.task.should_stop or group not in self.preempted_groups:
            return False
        quota = self.workflow.agent_scheduler.max_concurrent_workgroups(
            self.workflow.exploration_roles
        )
        if quota == "unlimited":
            self.preempted_groups.discard(group)
            return False
        other_running = len(self.running_steps) - int(group in self.running_steps.values())
        free_without_self = max(0, quota - other_running)
        runnable_conclusions = sum(
            self.can_conclude_item(item_id)
            for item_id in self.exploration_items_ready_for_analysis.values()
        )
        if runnable_conclusions < free_without_self:
            self.preempted_groups.discard(group)
            return False
        return True

    async def wait_until_preempted(self, group: Workgroup) -> None:
        """Block until `group` enters `preempted_groups` with an active slot deficit."""
        while not self.should_yield_for_preemption(group):
            waiter = self.preemption_changed
            if self.should_yield_for_preemption(group):
                return
            await waiter.wait()

    async def acquire_direction_lock_or_preempt(self, group: Workgroup) -> bool:
        """Acquire `direction_selection_lock`, returning False immediately if `group` is preempted."""
        if self.should_yield_for_preemption(group):
            return False
        if not self.direction_selection_lock.locked():
            await self.direction_selection_lock.acquire()
            if self.should_yield_for_preemption(group):
                self.direction_selection_lock.release()
                return False
            return True

        acquire_task = asyncio.create_task(self.direction_selection_lock.acquire())
        preempt_task = asyncio.create_task(self.wait_until_preempted(group))
        try:
            await asyncio.wait(
                (acquire_task, preempt_task),
                return_when=asyncio.FIRST_COMPLETED,
            )
        except BaseException:
            preempt_task.cancel()
            with suppress(asyncio.CancelledError):
                await preempt_task
            if not acquire_task.done():
                acquire_task.cancel()
                with suppress(asyncio.CancelledError):
                    await acquire_task
            if acquire_task.done() and not acquire_task.cancelled():
                self.direction_selection_lock.release()
            raise

        preempt_task.cancel()
        with suppress(asyncio.CancelledError):
            await preempt_task

        if acquire_task.done() and not acquire_task.cancelled():
            if self.should_yield_for_preemption(group):
                self.direction_selection_lock.release()
                return False
            return True

        acquire_task.cancel()
        with suppress(asyncio.CancelledError):
            await acquire_task
        if acquire_task.done() and not acquire_task.cancelled():
            self.direction_selection_lock.release()
        return False

    def waiting_experiment_item_ids(self) -> list[str]:
        """Return item IDs currently awaiting experiment completion, in queue order."""
        ids: list[str] = []
        for group in self.waiting_for_experiment.values():
            cp = self.group_states.get(group)
            if cp is not None and cp.item_id is not None:
                ids.append(cp.item_id)
        return ids

    def restore_from_checkpoint(self, checkpoint: DefaultWorkflowCheckpoint) -> None:
        """Restore `Explorer`/`Checker` fork snapshots, in-flight `Workgroup`s, and pool items on resume."""
        self.requested_directions = deque(checkpoint.requested_directions)
        self.new_slot_searches = checkpoint.new_slot_searches
        self.replacement_searches = checkpoint.replacement_searches
        self.baseline_settled = checkpoint.baseline_settled
        self.baseline_attempts = checkpoint.baseline_attempts

        items_by_id = {
            item.exploration_id: item
            for item in self.workflow.exploration_pool.list()
            if item.exploration_id is not None
        }
        self.backfilled_experiments = {
            item_id
            for item_id in checkpoint.backfilled_experiments
            if item_id in items_by_id
            and items_by_id[item_id].status in ("queued_for_experiment", "experimenting")
        }
        if BASELINE_ID in items_by_id:
            self.baseline_settled = items_by_id[BASELINE_ID].status in ("mature", "retired")
            for harness_name, identifier in checkpoint.explorer_fork_snapshots.items():
                snapshot = ForkSnapshot(
                    role=ExplorerAgent,
                    runtime_source=RuntimeForkSource(
                        harness_name,
                        self.workflow.session_directory,
                        identifier,
                    ),
                )
                if snapshot.is_available():
                    self.explorer_fork_sources[harness_name] = snapshot
            for harness_name, identifier in checkpoint.checker_fork_snapshots.items():
                snapshot = ForkSnapshot(
                    role=CheckerAgent,
                    runtime_source=RuntimeForkSource(
                        harness_name,
                        self.workflow.session_directory,
                        identifier,
                    ),
                )
                if snapshot.is_available():
                    self.checker_fork_sources[harness_name] = snapshot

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
                    continue
                if item.status == "rejected":
                    if item.branch_stop_reason is not None:
                        continue
                    cp.stage = "select_direction"
                    cp.item_id = None
                    cp.direction_feedback = item.analysis_summary or cp.direction_feedback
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
                        cp.stage = "implement"
            reconciled_groups.append(cp)

        existing_wg_names = {cp.workgroup_name for cp in reconciled_groups}
        for item_id, item in items_by_id.items():
            if item_id in claimed_items:
                continue
            if item.status not in (
                "pending_confirmation",
                "approved",
                "exploring",
                "queued_for_experiment",
                "experimenting",
            ):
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
                    refill_eligible=True,
                    stage=stage,
                    item_id=item_id,
                )
            )

        for cp in reconciled_groups:
            saved_names: dict[str, str] = {}
            if cp.explorer_name is not None:
                saved_names[ExplorerAgent.role_name] = cp.explorer_name
            if cp.checker_name is not None:
                saved_names[CheckerAgent.role_name] = cp.checker_name
            group = Workgroup(
                cp.workgroup_name,
                fork_source=self.exploration_fork_sources,
                saved_agent_names=saved_names,
            )
            self.workflow.workgroups.workgroups_by_name[cp.workgroup_name] = group
            self.group_states[group] = cp
            if not self.baseline_settled and (
                cp.workgroup_name == checkpoint.baseline_workgroup or cp.item_id == BASELINE_ID
            ):
                self.baseline_group = group
            if cp.refill_eligible:
                self.refill_eligible_groups.add(group)
            if cp.finish_review_attempts:
                self.finish_review_attempts[group] = cp.finish_review_attempts
            if cp.rounds_without_progress:
                self.rounds_without_progress[group] = cp.rounds_without_progress

            if cp.stage == "await_experiment" and cp.item_id is not None:
                future = self.workflow.experiments.requeue_saved_experiment(cp.item_id)
                self.waiting_for_experiment[future] = group
            elif cp.stage in ("conclude", "review_continuation") and cp.item_id is not None:
                if cp.item_id == BASELINE_ID:
                    self.exploration_items_ready_for_analysis = {
                        group: cp.item_id,
                        **self.exploration_items_ready_for_analysis,
                    }
                else:
                    self.exploration_items_ready_for_analysis[group] = cp.item_id
            else:
                self.resumed_rounds[group] = cp

        if self.workflow.force_search_slots:
            self.previous_quota = 0
        elif checkpoint.previous_quota:
            self.previous_quota = checkpoint.previous_quota
        elif reconciled_groups:
            self.previous_quota = (
                len(reconciled_groups) + self.new_slot_searches + self.replacement_searches
            )
        else:
            self.previous_quota = 0

    def snapshot_group_checkpoints(self) -> list[ExplorationGroupCheckpoint]:
        """Return updated `ExplorationGroupCheckpoint` entries for all active exploration groups."""
        snapshots: list[ExplorationGroupCheckpoint] = []
        for group, cp in self.group_states.items():
            if ExplorerAgent.role_name in group.saved_agent_names:
                cp.explorer_name = group.saved_agent_names[ExplorerAgent.role_name]
            if CheckerAgent.role_name in group.saved_agent_names:
                cp.checker_name = group.saved_agent_names[CheckerAgent.role_name]
            cp.refill_eligible = group in self.refill_eligible_groups
            cp.finish_review_attempts = self.finish_review_attempts[group]
            cp.rounds_without_progress = self.rounds_without_progress[group]
            snapshots.append(cp.model_copy(deep=True))
        return snapshots

    def record_group_stage(
        self,
        group: Workgroup,
        stage: WorkgroupStage,
        *,
        item_id: str | None = None,
        awaiting_implementation_review: bool = False,
        suggested_direction: str | None = None,
        required_parent_exploration_id: str | None = None,
        direction_feedback: str | None = None,
        submitted_parent_entries: dict[str, str] | None = None,
        continuation_conclusion: str | None = None,
        continuation_publish: bool = False,
    ) -> None:
        """Update `group`'s in-flight stage metadata and flush `checkpoint.json`."""
        cp = self.group_states.get(group)
        prior_stage: WorkgroupStage | None = cp.stage if cp is not None else None
        if cp is None:
            cp = ExplorationGroupCheckpoint(workgroup_name=group.workgroup_name)
            self.group_states[group] = cp
        cp.stage = stage
        cp.item_id = item_id
        cp.awaiting_implementation_review = awaiting_implementation_review
        cp.suggested_direction = suggested_direction
        cp.required_parent_exploration_id = required_parent_exploration_id
        cp.direction_feedback = direction_feedback
        cp.submitted_parent_entries = dict(submitted_parent_entries or {})
        cp.continuation_conclusion = continuation_conclusion
        cp.continuation_publish = continuation_publish
        if stage != "select_direction" and (
            prior_stage == "select_direction" or group in self.preempted_groups
        ):
            self.preempted_groups.discard(group)
            self.dispatch_requested.set()
        self.workflow.save_checkpoint()

    @property
    def has_work(self) -> bool:
        """Return True while any active step, pending experiment, queued round, or viable search remains."""
        return bool(
            self.running_steps
            or self.waiting_for_experiment
            or self.exploration_items_ready_for_analysis
            or self.resumed_rounds
            or self.directions_to_select
            or self.requested_directions
            or (
                not self.is_search_space_exhausted()
                and (self.new_slot_searches or self.replacement_searches)
            )
        )

    def record_explorer_snapshot(self, snapshot: ForkSnapshot) -> None:
        """Store `snapshot` under its runtime `harness_name` for matching peer Explorers."""
        self.explorer_fork_sources[snapshot.runtime_source.harness_name] = snapshot

    def record_checker_snapshot(self, snapshot: ForkSnapshot) -> None:
        """Store `snapshot` under its runtime `harness_name` for matching peer Checkers."""
        self.checker_fork_sources[snapshot.runtime_source.harness_name] = snapshot

    async def snapshot_workgroup_roles(self, group: Workgroup) -> None:
        """Capture per-harness `ForkSnapshot`s from `group`'s settled `Explorer` and `Checker`."""
        explorer = group.member(ExplorerAgent)
        checker = group.member(CheckerAgent)
        explorer_snap, checker_snap = await asyncio.gather(
            explorer.snapshot_fork_source(),
            checker.snapshot_fork_source(),
        )
        self.record_explorer_snapshot(explorer_snap)
        self.record_checker_snapshot(checker_snap)

    async def run_seed_study(self, member: ExplorerAgent | CheckerAgent) -> None:
        """Run `study_framework` on `member` when unstudied and persist its `.studied` marker."""
        if self.workflow.task.should_stop:
            return
        if member.needs_seed_study or not member.agent_runtime.has_saved_conversation():
            await member.study_framework(self.workflow.task.current_revision_file)
            member.agent_runtime.mark_seed_study_completed()
            member.needs_seed_study = False

    async def ensure_group_members(
        self, group: Workgroup, *, seed_new_members: bool = True,
    ) -> bool:
        """Start any missing `Explorer` or `Checker` sessions for `group`; return False if task stopped."""
        if self.workflow.task.should_stop:
            return False
        missing = tuple(
            role
            for role in self.workflow.exploration_roles
            if not any(isinstance(agent, role) for agent in group.agents.values())
        )
        if missing:
            await group.start_members(
                self.workflow,
                missing,
                workspace_id=self.workspace_id,
            )
            self.workflow.save_checkpoint()
        if seed_new_members:
            explorer = group.member(ExplorerAgent)
            checker = group.member(CheckerAgent)
            need_explorer = (
                explorer.needs_seed_study
                or explorer.agent_runtime.harness_name not in self.explorer_fork_sources
            )
            need_checker = (
                checker.needs_seed_study
                or checker.agent_runtime.harness_name not in self.checker_fork_sources
            )
            if need_explorer or need_checker:
                async with asyncio.TaskGroup() as seed_tasks:
                    if need_explorer:
                        seed_tasks.create_task(self.seed_unforked_member(explorer))
                    if need_checker:
                        seed_tasks.create_task(self.seed_unforked_member(checker))
        return not self.workflow.task.should_stop

    async def seed_unforked_member(self, member: ExplorerAgent | CheckerAgent) -> None:
        """Run `study_framework` (when unstudied) and capture a per-harness `ForkSnapshot` for `member`'s role."""
        harness_name = member.agent_runtime.harness_name
        if isinstance(member, ExplorerAgent):
            sources = self.explorer_fork_sources
            locks = self.explorer_seed_locks
        else:
            sources = self.checker_fork_sources
            locks = self.checker_seed_locks
        if self.workflow.task.should_stop:
            return
        await self.run_seed_study(member)
        if self.workflow.task.should_stop:
            return
        if harness_name not in sources:
            lock = locks.setdefault(harness_name, asyncio.Lock())
            async with lock:
                if harness_name not in sources:
                    sources[harness_name] = await member.snapshot_fork_source()
                    self.workflow.save_checkpoint()

    def active_continuation_parent_ids(self) -> set[str]:
        """Return `required_parent_exploration_id`s held by active, queued, resumed, or paused rounds."""
        ids = {
            cp.required_parent_exploration_id
            for cp in (*self.group_states.values(), *self.resumed_rounds.values())
            if cp.required_parent_exploration_id is not None
        }
        ids.update(
            rnd.required_parent_exploration_id
            for rnd in self.directions_to_select.values()
            if rnd.required_parent_exploration_id is not None
        )
        return ids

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

    def stop_branch(
        self,
        exploration_item_id: str,
        reason: str,
        *,
        on_exit: GroupExit = "leave_slot_open",
    ) -> GroupExit:
        """Mark `exploration_item_id` finalized with `branch_stop_reason=reason` and return `on_exit`."""
        status = "mature" if exploration_item_id == BASELINE_ID else "retired"
        self.workflow.exploration_pool.update(
            exploration_item_id, status=status, branch_stop_reason=reason,
        )
        if exploration_item_id == BASELINE_ID:
            self.mark_baseline_settled()
        return on_exit

    def has_active_baseline(self) -> bool:
        """Return True while `baseline_group` is actively scheduled or awaiting `#0`'s experiment."""
        group = self.baseline_group
        if group is None:
            return False
        return (
            group in self.running_steps.values()
            or group in self.waiting_for_experiment.values()
            or group in self.exploration_items_ready_for_analysis
            or group in self.resumed_rounds
            or group in self.paused_groups
        )

    def can_conclude_item(self, exploration_item_id: str) -> bool:
        """Return False only when a candidate with valid metrics reaches conclusion before `#0` settles."""
        if self.baseline_settled or exploration_item_id == BASELINE_ID:
            return True
        if not self.has_active_baseline():
            self.mark_baseline_settled()
            return True
        return not self.workflow.exploration_pool.get(exploration_item_id).adoptable_conditions

    def select_over_quota_workgroup(
        self,
        slots: int | None,
        *,
        resident: list[Workgroup],
        desired: set[Workgroup],
        io_blocked: list[Workgroup],
        extra_slots_needed: int,
    ) -> Workgroup | None:
        """Choose an over-quota, I/O-blocked, or tail `directions_to_select` `Workgroup` to pause.

        Victim preference (rightmost in `ordered_resident` is paused first by `select_workgroup_to_retire`):
            1. Non-baseline `io_blocked` (`waiting_for_experiment` / `parked`) groups
            2. Baseline `io_blocked` group (while `#0` is waiting on experiment resources and all slots are needed)
            3. Tail `undesired` ready groups (newest `directions_to_select` before older rounds)
            4. Tail `desired` groups (only when `slots` shrank below `len(desired)`)
        """
        if not resident:
            return None
        io_set = set(io_blocked)
        desired_resident = [group for group in resident if group in desired and group not in io_set]
        undesired_ready = [
            group for group in resident if group not in desired and group not in io_set
        ]
        baseline_io = [
            group
            for group in io_blocked
            if group is self.baseline_group and not self.baseline_settled
        ]
        candidate_io = [group for group in io_blocked if group not in baseline_io]
        ordered_resident = [*desired_resident, *undesired_ready, *baseline_io, *candidate_io]

        retiring = self.workflow.agent_scheduler.select_workgroup_to_retire(
            ordered_resident, capacity=slots
        )
        if (
            retiring is None
            and slots is not None
            and extra_slots_needed > 0
            and len(ordered_resident) + extra_slots_needed > slots
        ):
            undesired = [*undesired_ready, *baseline_io, *candidate_io]
            if undesired:
                retiring = undesired[-1]
        return retiring

    async def open_next_direction_workgroup(
        self, quota: Quota, free_slots: int | None, waiting: list[Workgroup],
    ) -> None:
        """Create one new `Workgroup` forked from `exploration_fork_sources` when capacity and budgets permit."""
        if self.is_search_space_exhausted():
            return
        backfill_id = (
            None
            if (self.new_slot_searches or self.replacement_searches or self.requested_directions)
            else self.next_backfill_experiment_id(quota)
        )
        has_search_request = bool(
            self.new_slot_searches
            or self.replacement_searches
            or self.requested_directions
            or backfill_id is not None
        )
        has_free_capacity = free_slots is None or free_slots > len(waiting)
        if (
            not self.has_active_direction_selection()
            and has_search_request
            and has_free_capacity
            and not self.workflow.task.should_stop
        ):
            group = await self.workflow.workgroups.create(
                workspace_id=self.workspace_id,
                fork_source=self.exploration_fork_sources,
            )
            suggestion = (
                self.requested_directions.popleft() if self.requested_directions else None
            )
            self.enqueue_direction_round(
                group,
                NewExplorationRound(suggested_direction=suggestion),
                continuing=False,
            )
            if self.new_slot_searches:
                self.new_slot_searches -= 1
                self.refill_eligible_groups.add(group)
            elif self.replacement_searches:
                self.replacement_searches -= 1
            elif suggestion is None and backfill_id is not None:
                self.backfilled_experiments.add(backfill_id)
            self.record_group_stage(
                group,
                "select_direction",
                suggested_direction=suggestion,
            )
            waiting.append(group)

    async def wait_for_team_quota(self) -> None:
        """Block until `AgentScheduler` permits at least one concurrent Explorer/Checker workgroup."""
        scheduler = self.workflow.agent_scheduler
        while scheduler.max_concurrent_workgroups(self.workflow.exploration_roles) == 0:
            await scheduler.quota_changed.wait()

    def publish_explorer_slots(self) -> None:
        """Write active Explorer/Checker pair occupancy and quota into `ExplorationPool.session_progress`."""
        if self.workflow.task.current_task is None:
            return
        scheduler = self.workflow.agent_scheduler
        explorers = {
            agent.workgroup
            for agent in scheduler.active_agents
            if isinstance(agent, ExplorerAgent)
        }
        checkers = {
            agent.workgroup
            for agent in scheduler.active_agents
            if isinstance(agent, CheckerAgent)
        }
        quota = scheduler.max_concurrent_workgroups(self.workflow.exploration_roles)
        self.workflow.exploration_pool.set_explorer_slots(len(explorers & checkers), quota)
