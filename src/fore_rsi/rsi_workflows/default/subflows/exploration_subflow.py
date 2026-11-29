# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Schedule exploration groups from direction review through implementation and experiment analysis."""

import asyncio
from collections import Counter, deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from fore_rsi.workflow_runtimes.agent_scheduler import Quota
from fore_rsi.workflow_runtimes.workgroup import Workgroup

from ..agents.checker import CheckerAgent
from ..agents.explorer import ExplorerAgent

if TYPE_CHECKING:
    from ..workflow import DefaultWorkflow


@dataclass(frozen=True)
class NewExplorationRound:
    """Direction selection awaiting a group slot, including the parent a continuation must build on."""

    suggested_direction: str | None = None
    required_parent_exploration_id: str | None = None


type GroupExit = Literal["try_refill", "leave_slot_open"]
type RoundDecision = NewExplorationRound | GroupExit
type ExplorationStepResult = asyncio.Future[str] | RoundDecision


class ExplorationSubflow:
    """Own the baseline seed, runnable groups and experiment handoffs for one workflow."""

    def __init__(self, workflow: "DefaultWorkflow", workspace_id: str) -> None:
        """Bind this session's dispatch queues without starting any members."""
        self.workflow = workflow
        self.workspace_id = workspace_id
        self.tasks = asyncio.TaskGroup()
        self.seed_explorer: ExplorerAgent
        self.direction_selection_lock = asyncio.Lock()

        # Each group resumes its own round. The pool holds the evidence; these queues hold only assignments.
        self.directions_to_select: dict[Workgroup, NewExplorationRound] = {}
        self.waiting_for_experiment: dict[asyncio.Future[str], Workgroup] = {}
        self.exploration_items_ready_for_analysis: dict[Workgroup, str] = {}
        self.running_steps: dict[asyncio.Task[ExplorationStepResult], Workgroup] = {}
        # Count per workgroup, not per native member: a quota pause can replace both members.
        self.finish_review_attempts: Counter[Workgroup] = Counter()
        self.rounds_without_progress: Counter[Workgroup] = Counter()

        self.requested_directions: deque[str] = deque()
        self.dispatch_requested = asyncio.Event()
        self.new_slot_searches = 0
        self.replacement_searches = 0
        # A new slot gets one refill opportunity. A replacement earns the same opportunity
        # once its Checker confirms progress, even if the group's members later change.
        self.refill_eligible_groups: set[Workgroup] = set()
        self.group_selecting_first_direction: Workgroup | None = None
        workflow.agent_scheduler.on_capacity_change = self.publish_explorer_slots

    async def run(self) -> None:
        """Prepare the baseline and dispatch until all rounds and their experiments have ended.

        initialize_explorers --> [dispatch at current quota]
            +-- report ready --> original group analyzes the same item first
            +-- original or productive group exited, or quota grew --> try the vacant slots in sequence
            +-- replacement exited without verified progress --> leave its slot open; finish the batch
            +-- no viable direction --> release that slot; do not refill again on this exit
            +-- no slot --> wait; active steps finish and surplus idle members release their slots

        [deadline or confirmed task stop] --> stop admission; workflow settles the active groups
        [no work, explicit requests or search attempts left] --> END
        """
        if self.workflow.task.should_stop:
            return
        await self.initialize_explorers()
        previous_quota: Quota = 0
        exited_branches = 0
        scheduler = self.workflow.agent_scheduler
        async with self.tasks:
            while not self.workflow.task.should_stop:
                quota_changed = scheduler.quota_changed
                self.dispatch_requested.clear()
                quota = scheduler.max_concurrent_workgroups(self.workflow.exploration_roles)
                self.plan_direction_searches(quota, previous_quota, exited_branches)
                previous_quota = quota
                if not self.has_work:
                    break
                await self.dispatch_and_wait(quota, quota_changed)
                exited_branches = await self.collect_finished_work()

    async def initialize_explorers(self) -> None:
        """Prepare the shared baseline before any group selects a direction.

        [team quota available] --> start seed Explorer --> study_framework --> prepare_baseline
        [baseline ready] --> retain idle seed and release its slot --> wait_for_team_quota
        [first assignment] --> start Explorer from seed history + fresh Checker --> select_direction
        """
        await self.wait_for_team_quota()
        if self.workflow.task.should_stop:
            return
        seed_group = await self.workflow.workgroups.create(
            workspace_id=self.workspace_id, agents=(ExplorerAgent,), is_fork_seed=True,
        )
        seed = seed_group.member(ExplorerAgent)
        try:
            await seed.study_framework(self.workflow.task.current_revision_file)
            if self.workflow.task.should_stop:
                return
            await seed.prepare_baseline()
            await seed.retain_as_fork_source()
        except BaseException:
            await seed_group.close_members()
            raise

        # The seed remains in its own pane until workflow shutdown; only its forks take direction assignments.
        self.seed_explorer = seed
        await self.wait_for_team_quota()

    async def ensure_group_members(self, group: Workgroup) -> bool:
        """Start or resume the pair for its next step unless the task has stopped."""
        if self.workflow.task.should_stop:
            return False
        if not group.agents:
            await group.start_members(self.workflow, self.workflow.exploration_roles, workspace_id=self.workspace_id)
        return True

    async def explore_new_round(self, group: Workgroup, assignment: NewExplorationRound) -> ExplorationStepResult:
        """Choose one direction under the selection lock, then implement it outside the lock.

        select_direction --> Checker approves --> implement_and_review_item
                         +-> Checker rejects  --> propose again while attempts remain
                         +-> no direction     --> leave slot open
        """
        if not await self.ensure_group_members(group):
            return "leave_slot_open"
        exploration_item_id = await self.select_direction(group, assignment)
        if exploration_item_id is None:
            return "leave_slot_open"
        if group is self.group_selecting_first_direction:
            # The next seed fork can select while this approved group implements its own item.
            self.group_selecting_first_direction = None
            self.dispatch_requested.set()
        return await self.implement_and_review_item(group, exploration_item_id)

    async def select_direction(self, group: Workgroup, assignment: NewExplorationRound) -> str | None:
        """Hold the team's selection lock through proposal, Checker review and any rejected attempts."""
        explorer = group.member(ExplorerAgent)
        checker = group.member(CheckerAgent)
        if assignment.suggested_direction is not None:
            explorer.add_to_inbox(f"Consider this requested direction: {assignment.suggested_direction}")
        async with self.direction_selection_lock:
            feedback = None
            try:
                limit = self.workflow.config.max_attempts
                for attempt in range(1, limit + 1):
                    if self.workflow.task.should_stop:
                        break
                    exploration_item_id = await explorer.propose_direction(feedback, assignment.required_parent_exploration_id)
                    if exploration_item_id is None:
                        break
                    if (stop_reason := self.workflow.task.stop_reason) is not None:
                        self.retire_pending_direction(exploration_item_id, stop_reason)
                        break
                    review = await checker.review_direction(exploration_item_id)
                    if review is None:
                        self.retire_pending_direction(exploration_item_id, "No decision was submitted before attempts ran out.")
                        break
                    approved, feedback = review
                    if approved:
                        return exploration_item_id
                    if attempt == limit:
                        self.workflow.exploration_pool.update(
                            exploration_item_id, branch_stop_reason=f"Direction proposal limit ({limit}) reached: {feedback}",
                        )
            except BaseException:
                # The MCP submission can complete before its native conversation settles and returns the ID.
                if explorer.current_exploration_item_id is not None:
                    self.retire_pending_direction(explorer.current_exploration_item_id, "Selection interrupted before a decision.")
                raise
        return None

    def retire_pending_direction(self, exploration_item_id: str, reason: str) -> None:
        """Release an unreviewed proposal, preserving any decision already written by the Checker."""
        exploration_pool = self.workflow.exploration_pool
        if exploration_pool.get(exploration_item_id).status == "pending_confirmation":
            exploration_pool.append_record(exploration_item_id, f"\n**Direction review:** {reason}\n")
            exploration_pool.update(exploration_item_id, status="retired", code_workspace_path=None, branch_stop_reason=reason)

    async def implement_and_review_item(self, group: Workgroup, exploration_item_id: str) -> ExplorationStepResult:
        """Keep the checkout and item through implementation review.

        implement --> review --> approved without commands --> conclude the item
                             +-> approved with commands    --> wait for its experiment
                             +-> rework                    --> revise the same item up to the limit
                             +-> retire                    --> close the group
        """
        workflow = self.workflow
        if workflow.task.should_stop:
            return "leave_slot_open"
        explorer = group.member(ExplorerAgent)
        checker = group.member(CheckerAgent)

        # The item and checkout stay the same through implementation rework. Tool submission
        # retries happen inside each turn and do not count as another implementation review.
        exploration_pool = workflow.exploration_pool
        exploration_pool.update(exploration_item_id, status="exploring")
        feedback = None
        limit = workflow.config.max_attempts
        for _ in range(limit):
            if workflow.task.should_stop:
                return "leave_slot_open"
            if not await explorer.explore_item(exploration_item_id, feedback):
                return self.stop_branch(exploration_item_id, "Explorer did not submit the implementation for review.")
            if workflow.task.should_stop:
                return "leave_slot_open"
            review = await checker.review_exploration(exploration_item_id)
            if review is None:
                return self.stop_branch(exploration_item_id, "Checker did not submit the implementation review.")
            feedback = review["reason"]
            exploration_pool.append_record(exploration_item_id, f"\n**Exploration review — {review['result']}:** {feedback}\n")
            if review["result"] == "approve":
                if not exploration_pool.get(exploration_item_id).experiment_commands:
                    return await self.conclude_item(group, exploration_item_id)
                experiment_completion = workflow.experiments.queue_exploration_item_for_experiment(exploration_item_id)
                if experiment_completion is None:
                    return "leave_slot_open"
                return experiment_completion
            if review["result"] == "retire_workgroup":
                exploration_pool.update(exploration_item_id, status="retired", analysis_summary=feedback)
                if review["made_progress"]:
                    self.refill_eligible_groups.add(group)
                return "leave_slot_open" if checker.apply_task_stop() else "try_refill"
        return self.stop_branch(exploration_item_id, f"Implementation still needs rework after {limit} reviews: {feedback}",
                                on_exit="try_refill")

    async def conclude_item(self, group: Workgroup, exploration_item_id: str) -> RoundDecision:
        """Conclude the original item, with or without a measurement.

        conclude --> finish requested --> Checker approves or asks for reconsideration within the limit
                 +-> more work        --> review progress --> stop or select the next direction
        A continuation requires this item as a parent; an independent round starts from mature items.
        """
        if not await self.ensure_group_members(group):
            return "leave_slot_open"
        explorer = group.member(ExplorerAgent)
        checker = group.member(CheckerAgent)
        pool = self.workflow.exploration_pool
        feedback = None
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
            pool.append_record(exploration_item_id, f"\n**Next action — {action}:** {conclusion}\n")
            if action != "finish":
                next_round = NewExplorationRound(
                    required_parent_exploration_id=exploration_item_id if action == "continue_exploration" else None,
                )
                return await self.review_continuation(group, exploration_item_id, conclusion, publish, next_round)

            remaining = limit - self.finish_review_attempts[group]
            review = await checker.review_finish(exploration_item_id, conclusion, attempts_left=remaining)
            if review is None:
                return self.stop_branch(exploration_item_id, "Checker did not submit the finish review.")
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
        return self.stop_branch(exploration_item_id, f"Finish review limit ({limit}) reached: {feedback}", on_exit="try_refill")

    async def review_continuation(
        self, group: Workgroup, exploration_item_id: str, conclusion: str, publish: bool, next_round: NewExplorationRound,
    ) -> RoundDecision:
        """Count this completed item once and publish its evidence before deciding whether to continue."""
        checker = group.member(CheckerAgent)
        progress = await checker.review_progress(exploration_item_id, conclusion)
        if progress is None:
            return self.stop_branch(exploration_item_id, "Checker did not submit the progress review.")
        made_progress, reason = progress
        label = "Progress" if made_progress else "No new progress"
        pool = self.workflow.exploration_pool
        pool.append_record(exploration_item_id, f"\n**{label}:** {reason}\n")
        stop_reason = None
        if made_progress:
            self.refill_eligible_groups.add(group)
            self.rounds_without_progress.pop(group, None)
        else:
            self.rounds_without_progress[group] += 1
            streak = self.rounds_without_progress[group]
            if streak >= self.workflow.config.max_rounds_without_progress:
                stop_reason = f"{streak} consecutive rounds without progress: {reason}"
        pool.update(exploration_item_id, status="mature" if publish else "retired", branch_stop_reason=stop_reason)
        if checker.apply_task_stop() or self.workflow.task.should_stop:
            return "leave_slot_open"
        return "try_refill" if stop_reason else next_round

    def stop_branch(
        self, exploration_item_id: str, reason: str, *, on_exit: GroupExit = "leave_slot_open",
    ) -> GroupExit:
        """Retire an unfinished item and retain the reason in the progress view."""
        self.workflow.exploration_pool.update(exploration_item_id, status="retired", branch_stop_reason=reason)
        return on_exit

    def request_direction(self, direction: str) -> None:
        """Accept an independent line of work; a new group will select and review it when capacity permits."""
        self.requested_directions.append(direction)
        self.dispatch_requested.set()

    async def wait_for_team_quota(self) -> None:
        """Wait until the task permits at least one Explorer/Checker pair; startup reserves the actual slots."""
        scheduler = self.workflow.agent_scheduler
        while scheduler.max_concurrent_workgroups(self.workflow.exploration_roles) == 0:
            await scheduler.quota_changed.wait()

    def publish_explorer_slots(self) -> None:
        """Show admitted pairs, excluding seed sessions and groups that have released either role."""
        if self.workflow.task.current_task is None:
            return
        scheduler = self.workflow.agent_scheduler
        explorers = {agent.workgroup for agent in scheduler.active_agents
                     if isinstance(agent, ExplorerAgent) and not agent.workgroup.is_fork_seed}
        checkers = {agent.workgroup for agent in scheduler.active_agents if isinstance(agent, CheckerAgent)}
        quota = scheduler.max_concurrent_workgroups(self.workflow.exploration_roles)
        self.workflow.exploration_pool.set_explorer_slots(len(explorers & checkers), quota)

    def plan_direction_searches(self, quota: Quota, previous_quota: Quota, exited_branches: int) -> None:
        """Snapshot vacant slots on a real branch exit or capacity increase, never on a failed search."""
        if quota == "unlimited":
            # No finite target to fill: start one initial search and replace only actual exits.
            self.new_slot_searches += int(previous_quota == 0)
            self.replacement_searches += exited_branches
            return
        assigned = (len(self.running_steps) + len(self.directions_to_select)
                    + len(self.waiting_for_experiment) + len(self.exploration_items_ready_for_analysis))
        vacancies = max(0, quota - assigned)
        added_slots = 0 if previous_quota == "unlimited" else max(0, quota - previous_quota)
        # Untried new slots keep their first chance even if a fast sibling exits mid-batch.
        self.new_slot_searches = min(vacancies, self.new_slot_searches + added_slots)
        replacements = vacancies - self.new_slot_searches
        if exited_branches or added_slots:
            self.replacement_searches = replacements
        else:
            self.replacement_searches = min(self.replacement_searches, replacements)

    @property
    def has_work(self) -> bool:
        """Include sleeping groups, explicit requests and the remaining attempts in this search batch."""
        return bool(self.running_steps or self.waiting_for_experiment or self.exploration_items_ready_for_analysis
                    or self.directions_to_select or self.requested_directions or self.new_slot_searches or self.replacement_searches)

    async def dispatch_and_wait(self, quota: Quota, quota_changed: asyncio.Event) -> None:
        """Dispatch ready groups and wait for progress; recheck capacity immediately after releasing a pair."""
        scheduler = self.workflow.agent_scheduler
        slots = None if quota == "unlimited" else max(0, quota - len(self.running_steps))

        ready = [*self.exploration_items_ready_for_analysis, *self.directions_to_select]
        returning = [group for group in ready if group.agents]
        sleeping = [group for group in self.waiting_for_experiment.values() if group.agents]
        resident = returning + sleeping
        retiring = scheduler.select_workgroup_to_retire(resident, capacity=slots)
        # After a quota cut, the first report back may belong to a paused group. Make room
        # for its analysis without evicting a waiting pair just to start a new direction.
        if retiring is None and sleeping and slots is not None:
            paused_reports = sum(not group.agents for group in self.exploration_items_ready_for_analysis)
            if len(resident) + paused_reports > slots:
                retiring = sleeping[-1]
        if retiring is not None:
            retiring.fork_source = retiring.member(ExplorerAgent)
            await retiring.close_members()
            return

        free_slots = None if slots is None else slots - len(resident)
        waiting = [group for group in ready if not group.agents]
        if (self.group_selecting_first_direction is None
                and (self.new_slot_searches or self.replacement_searches or self.requested_directions)
                and (free_slots is None or free_slots > len(waiting)) and not self.workflow.task.should_stop):
            group = await self.workflow.workgroups.create(workspace_id=self.workspace_id, fork_source=self.seed_explorer)
            suggestion = self.requested_directions.popleft() if self.requested_directions else None
            self.directions_to_select[group] = NewExplorationRound(suggested_direction=suggestion)
            if self.new_slot_searches:
                self.new_slot_searches -= 1
                self.refill_eligible_groups.add(group)
            else:
                # An explicit suggestion can use a vacancy even after all replacement attempts were spent.
                self.replacement_searches = max(0, self.replacement_searches - 1)
            self.group_selecting_first_direction = group
            waiting.append(group)
        if quota_changed.is_set() or self.workflow.task.should_stop:
            return
        self.assign_work(returning + waiting[:free_slots])
        await self.wait_for_progress(quota_changed)

    def assign_work(self, available: list[Workgroup]) -> None:
        """Start one step per selected group, preserving the item and conversation on experiment return."""
        for group in available:
            measured_item_id = self.exploration_items_ready_for_analysis.pop(group, None)
            if measured_item_id is not None:
                step = self.conclude_item(group, measured_item_id)
            else:
                step = self.explore_new_round(group, self.directions_to_select.pop(group))
            self.running_steps[self.tasks.create_task(step)] = group

    async def wait_for_progress(self, quota_changed: asyncio.Event) -> None:
        """Wait for a completed step, a measurement, a new direction or a quota change."""
        signals = [self.tasks.create_task(event.wait()) for event in (quota_changed, self.dispatch_requested)]
        try:
            await asyncio.wait(
                (*self.running_steps, *self.waiting_for_experiment, *signals), return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            for signal in signals:
                signal.cancel()

    async def collect_finished_work(self) -> int:
        """Route finished work and return the number of exits that warrant a fresh vacancy search."""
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
                case "try_refill" | "leave_slot_open":
                    if result == "try_refill" and group in self.refill_eligible_groups:
                        exited_branches += 1
                    self.refill_eligible_groups.discard(group)
                    if group is self.group_selecting_first_direction:
                        self.group_selecting_first_direction = None
                    await group.close_members()
                    self.finish_review_attempts.pop(group, None)
                    self.rounds_without_progress.pop(group, None)

        # An external report may already be available when its group's step returns.
        for experiment_completion in list(self.waiting_for_experiment):
            if experiment_completion.done():
                exploration_item_id = experiment_completion.result()
                group = self.waiting_for_experiment.pop(experiment_completion)
                self.exploration_items_ready_for_analysis[group] = exploration_item_id
        return exited_branches
