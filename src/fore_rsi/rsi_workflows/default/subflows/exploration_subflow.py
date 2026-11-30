# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Schedule Explorer/Checker workgroups across baseline `#0`, direction review, and conclusion.

`ExplorationSubflow` runs baseline `#0` setup and static Checker review in `workgroup-1`,
captures progressive `ForkSnapshot`s so peer `Workgroup`s fork immediately without waiting
for `#0`'s GPU benchmark, prioritizes `#0` (and any command-fix retries) in `ExperimentSubflow`,
and lets `workgroup-1` continue into normal candidate rounds once `#0` settles.
"""

import asyncio
from collections import Counter, deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from fore_rsi.agent_runtimes import get_agent_runtime_class
from fore_rsi.agent_runtimes.base_runtime import RuntimeForkSource
from fore_rsi.reporting import BASELINE_ID
from fore_rsi.workflow_runtimes.agent_scheduler import Quota
from fore_rsi.workflow_runtimes.base_agent import AgentState, ForkSnapshot
from fore_rsi.workflow_runtimes.workgroup import Workgroup

from ..agents.checker import CheckerAgent
from ..agents.experimenter import ExperimenterAgent
from ..agents.explorer import ExplorerAgent
from ..agents.explorer.tools import release_empty_checkout
from ..checkpoint import (
    DefaultWorkflowCheckpoint,
    ExplorationGroupCheckpoint,
    WorkgroupStage,
)

if TYPE_CHECKING:
    from ..workflow import DefaultWorkflow


@dataclass(frozen=True)
class NewExplorationRound:
    """Assignment parameters for a workgroup beginning direction selection."""

    suggested_direction: str | None = None
    required_parent_exploration_id: str | None = None


type GroupExit = Literal["try_refill", "leave_slot_open"]
type RoundDecision = NewExplorationRound | GroupExit
type ExplorationStepResult = asyncio.Future[str] | RoundDecision


class ExplorationSubflow:
    """Own the baseline Explorer snapshot, active Explorer/Checker workgroups, and round dispatch queues.

    Workgroup lifecycle:
        [workgroup-1 baseline] `study_framework` --> `prepare_baseline` (`#0`) --> static Checker review
            +-- commands non-empty --> Snapshot v1 (peers fork immediately) --> head-queue `#0`
                                       --> `conclude_baseline_item` (retry broken command OR Snapshot v2 & mature)
                                       --> continue into `explore_new_round`
            +-- commands empty     --> `#0` mature & Snapshot v1 --> continue into `explore_new_round`
        [candidate rounds] `explore_new_round` (propose & review direction --> implement & review item)
            +-- experiment queued --> sleep until `ExperimentSubflow` resolves Future --> `conclude_item`
            +-- no commands       --> `conclude_item` immediately
    """

    def __init__(self, workflow: "DefaultWorkflow", workspace_id: str) -> None:
        """Initialize per-workgroup step queues and bind capacity reporting to `AgentScheduler`."""
        self.workflow = workflow
        self.workspace_id = workspace_id
        self.tasks = asyncio.TaskGroup()
        self.explorer_fork_source: ForkSnapshot | None = None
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

        # Review budgets are tracked per `Workgroup` so members recreated after a quota pause preserve counts.
        self.finish_review_attempts: Counter[Workgroup] = Counter()
        self.rounds_without_progress: Counter[Workgroup] = Counter()

        self.requested_directions: deque[str] = deque()
        self.dispatch_requested = asyncio.Event()
        self.new_slot_searches = 0
        self.replacement_searches = 0
        self.previous_quota: Quota = 0
        # Initial-slot groups and replacement groups with Checker-verified progress earn one refill on exit.
        self.refill_eligible_groups: set[Workgroup] = set()
        self.group_selecting_first_direction: Workgroup | None = None
        workflow.agent_scheduler.on_capacity_change = self.publish_explorer_slots

    async def run(self) -> None:
        """Prepare baseline `#0` and run the quota-aware dispatch loop until all branches settle."""
        if self.workflow.task.should_stop:
            return
        if self.explorer_fork_source is None:
            await self.initialize_explorers()
            if self.explorer_fork_source is None:
                return
            for group in self.group_states:
                if group.fork_source is None:
                    group.fork_source = self.explorer_fork_source
        else:
            await self.wait_for_team_quota()
        scheduler = self.workflow.agent_scheduler
        exited_branches = 0
        async with self.tasks:
            while not self.workflow.task.should_stop:
                quota_changed = scheduler.quota_changed
                self.dispatch_requested.clear()
                quota = scheduler.max_concurrent_workgroups(self.workflow.exploration_roles)
                before = (self.previous_quota, self.new_slot_searches, self.replacement_searches)
                self.plan_direction_searches(quota, self.previous_quota, exited_branches)
                self.previous_quota = quota
                if (
                    self.previous_quota,
                    self.new_slot_searches,
                    self.replacement_searches,
                ) != before:
                    self.workflow.save_checkpoint()
                if not self.has_work:
                    break
                await self.dispatch_and_wait(quota, quota_changed)
                exited_branches = await self.collect_finished_work()

    async def initialize_explorers(self) -> None:
        """Prepare `#0` in `workgroup-1`, run static Checker review, snapshot v1, and dispatch `#0` without blocking peers.

        Baseline initialization flow:
            create/resume `workgroup-1` (`Explorer` + `Checker`, occupying 1 normal quota slot)
                --> `study_framework` --> `prepare_baseline` (`#0`) --> `review_baseline_setup`
                --> capture Snapshot v1 (`self.explorer_fork_source`)
                    +-- `#0.experiment_commands` non-empty --> head-queue `#0` (`waiting_for_experiment`)
                    |                                          & release slots `2..N` to fork immediately
                    +-- `#0.experiment_commands` empty     --> mark `#0` `mature`, `baseline_settled=True`,
                                                               & transition `workgroup-1` to `select_direction`
        """
        await self.wait_for_team_quota()
        if self.workflow.task.should_stop:
            return
        created_fresh_seed = False
        if self.baseline_group is not None:
            baseline_group = self.baseline_group
            if not await self.ensure_group_members(baseline_group):
                return
        elif (
            (saved_wg := self.workflow.checkpoint.baseline_workgroup)
            and saved_wg in self.workflow.workgroups.workgroups_by_name
        ):
            baseline_group = self.workflow.workgroups.workgroups_by_name[saved_wg]
            if not await self.ensure_group_members(baseline_group):
                return
        else:
            created_fresh_seed = True
            baseline_group = await self.workflow.workgroups.create(
                workspace_id=self.workspace_id,
                agents=self.workflow.exploration_roles,
            )
            if not self.baseline_settled:
                self.baseline_group = baseline_group
        self.refill_eligible_groups.add(baseline_group)

        explorer = baseline_group.member(ExplorerAgent)
        pool = self.workflow.exploration_pool
        try:
            if pool.is_empty():
                await explorer.study_framework(self.workflow.task.current_revision_file)
                if self.workflow.task.should_stop:
                    await baseline_group.close_members()
                    return
                await explorer.prepare_baseline()
            elif created_fresh_seed:
                await explorer.study_framework(self.workflow.task.current_revision_file)
                if self.workflow.task.should_stop:
                    await baseline_group.close_members()
                    return

            baseline_item = pool.get(BASELINE_ID)
            if baseline_item.status == "exploring" and baseline_item.experiment_result is None:
                self.resumed_rounds.pop(baseline_group, None)
                if not await self.review_baseline_setup(baseline_group):
                    await baseline_group.close_members()
                    return
                baseline_item = pool.get(BASELINE_ID)
                self.explorer_fork_source = await explorer.snapshot_fork_source()
                baseline_group.fork_source = self.explorer_fork_source
                if baseline_item.experiment_commands:
                    self.record_group_stage(baseline_group, "await_experiment", item_id=BASELINE_ID)
                    completion = self.workflow.experiments.queue_exploration_item_for_experiment(
                        BASELINE_ID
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
                self.explorer_fork_source = await explorer.snapshot_fork_source()
                baseline_group.fork_source = self.explorer_fork_source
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
        except BaseException:
            await baseline_group.close_members()
            raise
        await self.wait_for_team_quota()

    async def review_baseline_setup(self, group: Workgroup) -> bool:
        """Run static Checker review on `#0`'s unedited checkout, commands, and `target_metrics`."""
        explorer = group.member(ExplorerAgent)
        checker = group.member(CheckerAgent)
        pool = self.workflow.exploration_pool
        feedback: str | None = None
        limit = self.workflow.config.max_attempts
        for attempt_index in range(limit):
            if self.workflow.task.should_stop:
                return False
            if attempt_index > 0:
                self.record_group_stage(group, "implement", item_id=BASELINE_ID)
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
            self.directions_to_select[group] = NewExplorationRound(
                suggested_direction=suggestion
            )
            self.group_selecting_first_direction = group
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
        )
        if not await self.ensure_group_members(group):
            return "leave_slot_open"
        exploration_item_id = await self.select_direction(group, assignment)
        if exploration_item_id is None:
            return "leave_slot_open"
        if group is self.group_selecting_first_direction:
            # Invariant: Once a newly forked group registers an approved direction, the next vacant
            # slot may fork from `explorer_fork_source` while this group implements its candidate.
            self.group_selecting_first_direction = None
            self.dispatch_requested.set()
        return await self.implement_and_review_item(group, exploration_item_id)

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
                )
                self.record_group_stage(
                    group,
                    "select_direction",
                    suggested_direction=assignment.suggested_direction,
                    required_parent_exploration_id=assignment.required_parent_exploration_id,
                )
                next_id = await self.select_direction(group, assignment, initial_feedback=feedback)
                if next_id is None:
                    return "leave_slot_open"
                return await self.implement_and_review_item(group, next_id)
            return await self.implement_and_review_item(group, cp.item_id)

        explorer = group.member(ExplorerAgent)
        explorer.submitted_parent_entries = dict(cp.submitted_parent_entries)
        return await self.implement_and_review_item(
            group,
            cp.item_id,
            skip_initial_explore=cp.awaiting_implementation_review,
        )

    async def select_direction(
        self,
        group: Workgroup,
        assignment: NewExplorationRound,
        *,
        initial_feedback: str | None = None,
    ) -> str | None:
        """Propose a candidate direction under `direction_selection_lock` and obtain Checker approval."""
        explorer = group.member(ExplorerAgent)
        checker = group.member(CheckerAgent)
        if assignment.suggested_direction is not None:
            explorer.add_to_inbox(f"Consider this requested direction: {assignment.suggested_direction}")

        feedback: str | None = initial_feedback
        limit = self.workflow.config.max_attempts
        try:
            for attempt in range(1, limit + 1):
                if self.workflow.task.should_stop:
                    break
                explorer.current_exploration_item_id = None
                self.record_group_stage(
                    group,
                    "select_direction",
                    suggested_direction=assignment.suggested_direction,
                    required_parent_exploration_id=assignment.required_parent_exploration_id,
                )
                # Invariant: Serialize proposal registration so each Explorer sees peers' pending
                # claims in `ExplorationPool`; release the lock before Checker review so reviews overlap.
                async with self.direction_selection_lock:
                    if self.workflow.task.should_stop:
                        break
                    exploration_item_id = await explorer.propose_direction(
                        feedback, assignment.required_parent_exploration_id,
                    )
                if exploration_item_id is None:
                    break
                if (stop_reason := self.workflow.task.stop_reason) is not None:
                    self.retire_pending_direction(exploration_item_id, stop_reason)
                    break
                self.record_group_stage(
                    group,
                    "review_direction",
                    item_id=exploration_item_id,
                    suggested_direction=assignment.suggested_direction,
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
                    return exploration_item_id
                if attempt == limit:
                    self.workflow.exploration_pool.update(
                        exploration_item_id,
                        branch_stop_reason=f"Direction proposal limit ({limit}) reached: {feedback}",
                    )
        except BaseException:
            # Preserve a newly registered `pending_confirmation` item during fast session shutdown
            # so `resume` can hand it directly to `Checker.review_direction`.
            if explorer.current_exploration_item_id is not None and (
                not self.workflow.shutting_down or self.workflow.task.should_stop
            ):
                self.retire_pending_direction(
                    explorer.current_exploration_item_id,
                    "Selection interrupted before a decision.",
                )
            elif explorer.current_exploration_item_id is not None:
                self.record_group_stage(
                    group,
                    "review_direction",
                    item_id=explorer.current_exploration_item_id,
                    suggested_direction=assignment.suggested_direction,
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
                self.record_group_stage(group, "implement", item_id=exploration_item_id)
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
                    self.explorer_fork_source = await explorer.snapshot_fork_source()
                    for peer_group in self.group_states:
                        peer_group.fork_source = self.explorer_fork_source
                    self.broadcast_baseline_notice(
                        f"[Baseline #{BASELINE_ID} command update] Baseline #{BASELINE_ID} revised its "
                        "experiment_commands after an execution error; check exploration #0's record "
                        "if your branch uses the same benchmark invocation.",
                        exclude=explorer,
                        include_experimenters=True,
                    )
                if not item.experiment_commands:
                    return await self.conclude_item(group, exploration_item_id)
                self.record_group_stage(group, "await_experiment", item_id=exploration_item_id)
                experiment_completion = workflow.experiments.queue_exploration_item_for_experiment(
                    exploration_item_id,
                )
                return "leave_slot_open" if experiment_completion is None else experiment_completion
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

    async def conclude_item(self, group: Workgroup, exploration_item_id: str) -> ExplorationStepResult:
        """Analyze completed evidence for `exploration_item_id` and decide the branch's next transition."""
        if exploration_item_id == BASELINE_ID:
            return await self.conclude_baseline_item(group)
        if not await self.ensure_group_members(group):
            return "leave_slot_open"
        saved_cp = self.group_states.get(group)
        if saved_cp is not None and saved_cp.stage == "review_continuation" and saved_cp.continuation_conclusion is not None:
            next_round = NewExplorationRound(
                required_parent_exploration_id=saved_cp.required_parent_exploration_id,
            )
            return await self.review_continuation(
                group,
                exploration_item_id,
                saved_cp.continuation_conclusion,
                saved_cp.continuation_publish,
                next_round,
            )
        self.record_group_stage(group, "conclude", item_id=exploration_item_id)
        explorer = group.member(ExplorerAgent)
        checker = group.member(CheckerAgent)
        pool = self.workflow.exploration_pool
        feedback: str | None = None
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
                return await self.review_continuation(
                    group, exploration_item_id, conclusion, publish, next_round,
                )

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
    ) -> RoundDecision:
        """Verify round progress with the Checker, finalize `exploration_item_id`, and gate the next round.

        Progress gate:
            Checker `review_progress`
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
        made_progress, reason = progress
        label = "Progress" if made_progress else "No new progress"
        pool = self.workflow.exploration_pool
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

    async def conclude_baseline_item(self, group: Workgroup) -> ExplorationStepResult:
        """Conclude `#0`'s measurement, retrying broken baseline commands or capturing Snapshot v2.

        Baseline conclusion flow:
            `explorer.conclude_exploration("0")`
                +-- `retry_experiment` (command/flag error, attempts left)
                |       --> `implement_and_review_item(group, "0")` --> head-queue `#0` retry
                +-- `continue_exploration` / `start_new_round`
                |       --> `finalize_baseline_continuation` (Checker review --> `#0` mature
                |           --> Snapshot v2 + peer inbox notice --> `workgroup-1` next round)
                +-- `finish`
                        --> Checker finish review --> `#0` mature + Snapshot v2 --> `try_refill`
        """
        if not await self.ensure_group_members(group):
            self.mark_baseline_settled()
            return "leave_slot_open"
        saved_cp = self.group_states.get(group)
        if (
            saved_cp is not None
            and saved_cp.stage == "review_continuation"
            and saved_cp.continuation_conclusion is not None
        ):
            next_round = NewExplorationRound(
                required_parent_exploration_id=saved_cp.required_parent_exploration_id,
            )
            return await self.finalize_baseline_continuation(
                group, saved_cp.continuation_conclusion, next_round
            )

        self.record_group_stage(group, "conclude", item_id=BASELINE_ID)
        explorer = group.member(ExplorerAgent)
        checker = group.member(CheckerAgent)
        pool = self.workflow.exploration_pool
        feedback: str | None = None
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
            if action == "retry_experiment":
                if self.baseline_attempts >= limit:
                    feedback = (
                        f"Baseline experiment retry limit ({limit}) reached; summarize the observed "
                        "outcome and finalize baseline #0 with start_new_round, continue_exploration, or finish."
                    )
                    self.finish_review_attempts[group] += 1
                    continue
                self.baseline_attempts += 1
                self.workflow.save_checkpoint()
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
                return await self.finalize_baseline_continuation(group, conclusion, next_round)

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
                await self.settle_baseline_and_snapshot(explorer)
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
    ) -> RoundDecision:
        """Verify `#0`'s baseline summary with Checker, publish Snapshot v2, and enter candidate rounds."""
        explorer = group.member(ExplorerAgent)
        checker = group.member(CheckerAgent)
        progress = await checker.review_progress(BASELINE_ID, conclusion)
        if progress is None:
            return self.stop_branch(
                BASELINE_ID, "Checker did not submit the baseline progress review."
            )
        made_progress, reason = progress
        label = "Progress" if made_progress else "No new progress"
        pool = self.workflow.exploration_pool
        pool.append_record(BASELINE_ID, f"\n**{label}:** {reason}\n")
        pool.update(BASELINE_ID, status="mature")
        await self.settle_baseline_and_snapshot(explorer)
        if checker.apply_task_stop() or self.workflow.task.should_stop:
            return "leave_slot_open"
        if self.requested_directions and next_round.suggested_direction is None:
            next_round = NewExplorationRound(
                suggested_direction=self.requested_directions.popleft(),
                required_parent_exploration_id=next_round.required_parent_exploration_id,
            )
        return next_round

    async def settle_baseline_and_snapshot(self, explorer: ExplorerAgent) -> None:
        """Capture Snapshot v2 after `#0` concludes, notify active Explorers, and release parked conclusions."""
        self.explorer_fork_source = await explorer.snapshot_fork_source()
        for peer_group in self.group_states:
            peer_group.fork_source = self.explorer_fork_source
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
            exclude=explorer,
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
        exclude: ExplorerAgent | None = None,
        include_experimenters: bool = False,
    ) -> None:
        """Queue a baseline update in the inbox of active peer Explorers (and optionally Experimenters)."""
        for agent in tuple(self.workflow.agent_scheduler.active_agents):
            if agent is exclude or agent.state in (AgentState.RETIRED, AgentState.FAILED):
                continue
            if isinstance(agent, ExplorerAgent) or (
                include_experimenters and isinstance(agent, ExperimenterAgent)
            ):
                agent.add_to_inbox(message)

    # ------------------------------------------------------------------
    # Quota planning, workgroup dispatch, and step collection
    # ------------------------------------------------------------------

    def plan_direction_searches(
        self, quota: Quota, previous_quota: Quota, exited_branches: int,
    ) -> None:
        """Update `new_slot_searches` and `replacement_searches` after quota edits or productive exits.

        Called at the top of each `run()` iteration before `has_work` and `dispatch_and_wait`.
        """
        if quota == "unlimited":
            if (
                previous_quota == 0
                and not self.directions_to_select
                and not self.resumed_rounds
            ):
                self.new_slot_searches += 1
            self.replacement_searches += exited_branches
            return
        assigned = (
            len(self.running_steps)
            + len(self.resumed_rounds)
            + len(self.directions_to_select)
            + len(self.waiting_for_experiment)
            + len(self.exploration_items_ready_for_analysis)
        )
        vacancies = max(0, quota - assigned)
        added_slots = 0 if previous_quota == "unlimited" else max(0, quota - previous_quota)
        # Newly added quota slots earn one initial search; productive branch exits refill remaining vacancies.
        self.new_slot_searches = min(vacancies, self.new_slot_searches + added_slots)
        replacements = vacancies - self.new_slot_searches
        if exited_branches or added_slots:
            self.replacement_searches = replacements
        else:
            self.replacement_searches = min(self.replacement_searches, replacements)

    async def dispatch_and_wait(self, quota: Quota, quota_changed: asyncio.Event) -> None:
        """Enforce quota limits, open at most one forked group, start ready steps, and await progress.

        Stage order:
        1. Pause one over-quota idle/sleeping group if needed (protecting active `#0` when `slots >= 1`).
        2. Create at most one new workgroup from `explorer_fork_source` if capacity and budgets allow.
        3. Prioritize resident `returning` groups over `waiting` paused/new groups up to `free_slots`.
        """
        slots = None if quota == "unlimited" else max(0, quota - len(self.running_steps))
        runnable_conclusions = [
            group
            for group, item_id in self.exploration_items_ready_for_analysis.items()
            if self.can_conclude_item(item_id)
        ]
        parked = [
            group
            for group, item_id in self.exploration_items_ready_for_analysis.items()
            if not self.can_conclude_item(item_id) and group.agents
        ]
        ready = [
            *runnable_conclusions,
            *self.resumed_rounds,
            *self.directions_to_select,
        ]
        returning = [group for group in ready if group.agents]
        sleeping = [group for group in self.waiting_for_experiment.values() if group.agents]
        resident = returning + parked + sleeping

        # Stage 1: Reclaim a resident slot when quota shrinks or a paused group's experiment completes.
        retiring = self.select_over_quota_workgroup(slots, resident, parked + sleeping)
        if retiring is not None:
            retiring.fork_source = self.explorer_fork_source
            await retiring.close_members()
            self.workflow.save_checkpoint()
            return

        # Stage 2: Open at most one new forked workgroup while no other group is choosing its first direction.
        free_slots = None if slots is None else slots - len(resident)
        waiting = [group for group in ready if not group.agents]
        await self.open_next_direction_workgroup(free_slots, waiting)

        # Stage 3: Launch ready steps within available slots and block until an event or task settles.
        if quota_changed.is_set() or self.workflow.task.should_stop:
            return
        self.assign_work(returning + waiting[:free_slots])
        await self.wait_for_progress(quota_changed)

    def assign_work(self, available: list[Workgroup]) -> None:
        """Schedule `conclude_item`, `resume_round`, or `explore_new_round` tasks for each runnable `Workgroup`."""
        for group in available:
            measured_item_id = self.exploration_items_ready_for_analysis.pop(group, None)
            if measured_item_id is not None:
                step = self.conclude_item(group, measured_item_id)
            elif (resumed := self.resumed_rounds.pop(group, None)) is not None:
                step = self.resume_round(group, resumed)
            else:
                step = self.explore_new_round(group, self.directions_to_select.pop(group))
            self.running_steps[self.tasks.create_task(step)] = group

    async def wait_for_progress(self, quota_changed: asyncio.Event) -> None:
        """Wait until any running step, queued experiment Future, quota update, or direction request fires."""
        signals = [
            self.tasks.create_task(event.wait())
            for event in (quota_changed, self.dispatch_requested)
        ]
        try:
            await asyncio.wait(
                (*self.running_steps, *self.waiting_for_experiment, *signals),
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            for signal in signals:
                signal.cancel()

    async def collect_finished_work(self) -> int:
        """Route completed step tasks and experiment Futures to their next queues; return refillable exits."""
        exited_branches = 0
        for step in list(self.running_steps):
            if not step.done():
                continue
            group = self.running_steps.pop(step)
            result = step.result()
            match result:
                case asyncio.Future() as experiment_completion:
                    self.waiting_for_experiment[experiment_completion] = group
                case NewExplorationRound() as next_round:
                    self.directions_to_select[group] = next_round
                    self.record_group_stage(
                        group,
                        "select_direction",
                        suggested_direction=next_round.suggested_direction,
                        required_parent_exploration_id=next_round.required_parent_exploration_id,
                    )
                case "try_refill" | "leave_slot_open":
                    if group is self.baseline_group:
                        self.mark_baseline_settled()
                    if result == "try_refill" and group in self.refill_eligible_groups:
                        exited_branches += 1
                    self.refill_eligible_groups.discard(group)
                    self.group_states.pop(group, None)
                    if group is self.group_selecting_first_direction:
                        self.group_selecting_first_direction = None
                    await group.close_members()
                    self.finish_review_attempts.pop(group, None)
                    self.rounds_without_progress.pop(group, None)
                    self.workflow.save_checkpoint()

        for experiment_completion in list(self.waiting_for_experiment):
            if experiment_completion.done():
                exploration_item_id = experiment_completion.result()
                group = self.waiting_for_experiment.pop(experiment_completion)
                self.exploration_items_ready_for_analysis[group] = exploration_item_id
                self.record_group_stage(group, "conclude", item_id=exploration_item_id)
        return exited_branches

    def request_direction(self, direction: str) -> None:
        """Enqueue a Coordinator-requested direction (`request_exploration_direction` MCP tool) and wake dispatch."""
        self.requested_directions.append(direction)
        self.workflow.save_checkpoint()
        self.dispatch_requested.set()

    # ------------------------------------------------------------------
    # Workgroup lifecycle, checkpointing, retirement, and occupancy helpers
    # ------------------------------------------------------------------

    def restore_from_checkpoint(self, checkpoint: DefaultWorkflowCheckpoint) -> None:
        """Restore `explorer_fork_source`, in-flight `Workgroup`s, and reconciled pool items on session resume."""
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
        if BASELINE_ID in items_by_id:
            self.baseline_settled = items_by_id[BASELINE_ID].status in ("mature", "retired")
        if BASELINE_ID in items_by_id and checkpoint.explorer_fork_snapshot is not None:
            runtime_class = get_agent_runtime_class(self.workflow.default_agent_config.harness)
            snapshot = ForkSnapshot(
                role=ExplorerAgent,
                runtime_source=RuntimeForkSource(
                    runtime_class.harness_name,
                    self.workflow.session_directory,
                    checkpoint.explorer_fork_snapshot,
                ),
            )
            if snapshot.is_available():
                self.explorer_fork_source = snapshot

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
                claimed_items.add(cp.item_id)
                if item.status == "pending_confirmation":
                    cp.stage = "review_direction"
                elif item.status in ("queued_for_experiment", "experimenting"):
                    cp.stage = "await_experiment"
                elif item.status in ("approved", "exploring"):
                    if item.experiment_result is not None and not item.cleanup_pending:
                        retrying_baseline = (
                            cp.item_id == BASELINE_ID
                            and cp.stage == "implement"
                            and self.baseline_attempts > 0
                        )
                        if not retrying_baseline and cp.stage not in (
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
                fork_source=self.explorer_fork_source,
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
                self.exploration_items_ready_for_analysis[group] = cp.item_id
            else:
                self.resumed_rounds[group] = cp
                if (
                    cp.stage == "select_direction"
                    and self.group_selecting_first_direction is None
                    and cp.explorer_name is None
                ):
                    self.group_selecting_first_direction = group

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
        submitted_parent_entries: dict[str, str] | None = None,
        continuation_conclusion: str | None = None,
        continuation_publish: bool = False,
    ) -> None:
        """Update `group`'s in-flight stage metadata and flush `checkpoint.json`."""
        cp = self.group_states.get(group)
        if cp is None:
            cp = ExplorationGroupCheckpoint(workgroup_name=group.workgroup_name)
            self.group_states[group] = cp
        cp.stage = stage
        cp.item_id = item_id
        cp.awaiting_implementation_review = awaiting_implementation_review
        cp.suggested_direction = suggested_direction
        cp.required_parent_exploration_id = required_parent_exploration_id
        cp.submitted_parent_entries = dict(submitted_parent_entries or {})
        cp.continuation_conclusion = continuation_conclusion
        cp.continuation_publish = continuation_publish
        self.workflow.save_checkpoint()

    @property
    def has_work(self) -> bool:
        """Return True while any active step, pending experiment, queued round, or search budget remains."""
        return bool(
            self.running_steps
            or self.waiting_for_experiment
            or self.exploration_items_ready_for_analysis
            or self.resumed_rounds
            or self.directions_to_select
            or self.requested_directions
            or self.new_slot_searches
            or self.replacement_searches
        )

    async def ensure_group_members(self, group: Workgroup) -> bool:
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
        return True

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
            release_empty_checkout(item.code_workspace_path, self.workflow.session_directory / "code")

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
        resident: list[Workgroup],
        pauseable: list[Workgroup],
    ) -> Workgroup | None:
        """Choose an over-quota or pauseable `Workgroup` to pause while protecting active `#0`."""
        if (
            not self.baseline_settled
            and self.baseline_group is not None
            and (slots is None or slots >= 1)
        ):
            non_baseline = [group for group in resident if group is not self.baseline_group]
            if len(non_baseline) >= len(resident) - 1 and (
                slots is None or len(resident) > slots
            ):
                candidate_choice = self.workflow.agent_scheduler.select_workgroup_to_retire(
                    non_baseline,
                    capacity=max(0, slots - 1) if slots is not None else None,
                )
                if candidate_choice is not None:
                    return candidate_choice

        retiring = self.workflow.agent_scheduler.select_workgroup_to_retire(
            resident, capacity=slots
        )
        # If a previously paused group's experiment finished after a quota reduction, pause a sleeping
        # or parked group so the runnable returning group can analyze its finished report.
        if retiring is None and pauseable and slots is not None:
            paused_reports = sum(
                not group.agents and self.can_conclude_item(item_id)
                for group, item_id in self.exploration_items_ready_for_analysis.items()
            )
            if len(resident) + paused_reports > slots:
                non_baseline = [
                    group
                    for group in pauseable
                    if group is not self.baseline_group or self.baseline_settled
                ]
                retiring = (non_baseline or pauseable)[-1]
        return retiring

    async def open_next_direction_workgroup(
        self, free_slots: int | None, waiting: list[Workgroup],
    ) -> None:
        """Create one new `Workgroup` forked from `explorer_fork_source` when capacity and budgets permit."""
        has_search_request = bool(
            self.new_slot_searches or self.replacement_searches or self.requested_directions
        )
        has_free_capacity = free_slots is None or free_slots > len(waiting)
        if (
            self.group_selecting_first_direction is None
            and has_search_request
            and has_free_capacity
            and not self.workflow.task.should_stop
        ):
            group = await self.workflow.workgroups.create(
                workspace_id=self.workspace_id,
                fork_source=self.explorer_fork_source,
            )
            suggestion = (
                self.requested_directions.popleft() if self.requested_directions else None
            )
            self.directions_to_select[group] = NewExplorationRound(suggested_direction=suggestion)
            if self.new_slot_searches:
                self.new_slot_searches -= 1
                self.refill_eligible_groups.add(group)
            else:
                self.replacement_searches = max(0, self.replacement_searches - 1)
            self.record_group_stage(
                group,
                "select_direction",
                suggested_direction=suggestion,
            )
            self.group_selecting_first_direction = group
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
