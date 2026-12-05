# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Schedule persistent Explorer workgroups across baseline `#0`, direction review, and conclusion.

`ExplorationSubflow` runs baseline `#0` setup (or `--reference` frontier adoption) in `workgroup-1`,
leases cross-model `Checker` reviewers on demand from the shared elastic `CheckerPool` (`checkers`),
persists reusable target architecture notes to `shared/target_profile.md` once when absent, opens
peer `Workgroup`s (`workgroup-2..K`) from clean zero-context conversations so sibling branches
consult `shared/` and `knowledge_base/` on demand without dragging seed chat transcripts, reuses
each `Workgroup` across multiple nodes and directions via cohesive `WorkgroupSlot` records, parks
idle/over-quota workgroups in place, and wakes existing workgroups first when new frontier evidence
or quota arrives.
"""

import asyncio
import re
from collections import deque
from collections.abc import Coroutine
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from loguru import logger

from fore_rsi.agent_runtimes import canonical_harness_name
from fore_rsi.reporting import BASELINE_ID
from fore_rsi.workflow_runtimes.agent_scheduler import Quota
from fore_rsi.workflow_runtimes.base_agent import (
    AgentQuotaExhaustedError,
    AgentState,
    AgentTransientTurnError,
    extract_quota_errors,
    first_recoverable_fault,
)
from fore_rsi.workflow_runtimes.exploration_pool import ACTIVE_EXPLORATION_STATUSES
from fore_rsi.workflow_runtimes.workgroup import Workgroup
from fore_rsi.workflow_runtimes.workspace_provisioning import (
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
    conclude_baseline_item,
    initialize_explorers,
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
class StepTransientFailure:
    """Returned when a single workgroup exhausts transient turn recovery so healthy peers keep running."""

    error: AgentTransientTurnError


@dataclass(frozen=True)
class StepQuotaFailover:
    """Returned when an exhausted `(harness, model)` fails over to remaining healthy model slots."""

    error: AgentQuotaExhaustedError


type TaskStopped = Literal["task_stopped"]
type RoundDecision = NewExplorationRound | NoViableDirectionFound | TaskStopped
type ExplorationStepResult = (
    asyncio.Future[str] | RoundDecision | StepTransientFailure | StepQuotaFailover
)


@dataclass
class WorkgroupSlot:
    """Cohesive per-workgroup checkpoint state, review counters, and fault recovery state."""

    workgroup: Workgroup
    checkpoint: ExplorationGroupCheckpoint | None = None
    dormant: bool = False
    idle_search_state: SearchState | None = None
    paused_error: AgentTransientTurnError | None = None
    paused_retry_at: float | None = None
    transient_recoveries: int = 0
    finish_review_attempts: int = 0
    consecutive_aborted_rounds: int = 0
    rounds_without_progress: int = 0
    continuing_direction: bool = False
    proposing_direction: bool = False
    round_started_at: float | None = None

    def reset_round_counters(self) -> None:
        """Clear per-node review, abort, and stall-streak counters when a branch finishes or retires."""
        self.finish_review_attempts = 0
        self.consecutive_aborted_rounds = 0
        self.rounds_without_progress = 0
        self.round_started_at = None

    def clear_pause(self) -> None:
        """Clear transient pause error and scheduled retry timestamp."""
        self.paused_error = None
        self.paused_retry_at = None


class ExplorationSubflow:
    """Own baseline `#0` initialization, persistent resident workgroups, and round queues.

    Workgroup lifecycle:
        [workgroup-1 baseline] (`baseline_lifecycle.py`)
            +-- `--reference` attached --> `initialize_empty_pool` (adopt `#0..#K` & `shared/` docs,
            |                              or fall back to `study_framework` + fresh `#0`)
            +-- cold start             --> `ensure_target_profile` (`shared/target_profile.md`)
                                           --> `prepare_baseline` (`#0`) --> static Checker review
            +-- commands non-empty     --> head-queue `#0` (pane stays open in `SLEEPING`), open
            |                              clean zero-context `workgroup-2..K` immediately
            |                              --> `conclude_baseline_item` --> continue in `workgroup-1`
            +-- commands empty         --> `#0` mature --> continue into `explore_new_round`
        [persistent `workgroup-1..K` rounds]
            `explore_new_round` (concurrent direction proposal & Checker review --> implement & review item)
            +-- experiment queued  --> keep `workgroup-k` panes open in `SLEEPING` until `ExperimentSubflow`
            |                          resolves Future --> same `workgroup-k` runs `conclude_item`
            |                          +-- `retry_experiment` / `advance_experiment` (iterate same node in place)
            |                          +-- `continue_exploration` / `start_new_round` (open next node in `workgroup-k`)
            |                          +-- `finish` / `no_viable_direction` --> park `slot.idle_search_state`
            |                              (wakes same `workgroup-k` when frontier/task advances)
            +-- quota scaled down  --> park surplus `workgroup-k` (`slot.dormant = True`, panes open);
                                       wake dormant slots first before creating new workgroups on scale-up
    """

    PAUSED_GROUP_COOLDOWN_SECONDS: ClassVar[float] = 60.0

    def __init__(self, workflow: "DefaultWorkflow", workspace_id: str) -> None:
        """Initialize persistent workgroup slots, step queues, and scheduler capacity hooks."""
        self.workflow = workflow
        self.workspace_id = workspace_id
        self.tasks = asyncio.TaskGroup()
        self.baseline_initialized = False
        self.baseline_group: Workgroup | None = None
        self.baseline_settled = False
        self.baseline_attempts = 0
        self.target_profile_attempted = False
        self.target_profile_lock = asyncio.Lock()

        # Persistent workgroup roster (`workgroup-1..K`), cohesive per-group slots, and step queues.
        self.managed_groups: list[Workgroup] = []
        self.slots: dict[Workgroup, WorkgroupSlot] = {}
        self.directions_to_select: dict[Workgroup, NewExplorationRound] = {}
        self.resumed_rounds: dict[Workgroup, ExplorationGroupCheckpoint] = {}
        self.waiting_for_experiment: dict[asyncio.Future[str], Workgroup] = {}
        self.exploration_items_ready_for_analysis: dict[Workgroup, str] = {}
        self.running_steps: dict[asyncio.Task[ExplorationStepResult], Workgroup] = {}
        self.consecutive_no_direction_count = 0

        self.requested_directions: deque[str] = deque()
        self.dispatch_requested = asyncio.Event()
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
        """Prepare baseline `#0` and run the persistent workgroup pool until all branches settle."""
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
            async with self.tasks:
                while not self.workflow.task.should_stop:
                    quota_changed = scheduler.quota_changed
                    self.dispatch_requested.clear()
                    self.wake_cooled_paused_groups()
                    quota = self.explorer_workgroup_quota()
                    await self.reconcile_workgroup_pool(quota)
                    if not self.has_work:
                        break
                    if self.paused_errors() and not self.has_live_progress():
                        break
                    await self.dispatch_and_wait(quota, quota_changed)
                    await self.collect_finished_work()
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
    # Per-workgroup exploration round: propose -> implement -> conclude
    # ------------------------------------------------------------------

    async def explore_new_round(
        self,
        group: Workgroup,
        assignment: NewExplorationRound,
        *,
        allow_context_reset: bool = True,
    ) -> ExplorationStepResult:
        """Run direction selection and implementation for one `Workgroup` round."""
        slot = self.slot(group)
        if slot.round_started_at is None:
            slot.round_started_at = self.workflow.task.elapsed_seconds
        self.record_group_stage(
            group,
            "select_direction",
            suggested_direction=assignment.suggested_direction,
            required_parent_exploration_id=assignment.required_parent_exploration_id,
            direction_feedback=assignment.initial_feedback,
        )
        if not await self.ensure_group_members(group):
            return "task_stopped"
        if allow_context_reset and assignment.initial_feedback is None:
            await asyncio.gather(
                *(
                    agent.reset_conversation_if_bloated()
                    for agent in group.agents.values()
                    if isinstance(agent, ExplorerAgent)
                )
            )
        selected = await self.select_direction(group, assignment)
        if isinstance(selected, (NewExplorationRound, NoViableDirectionFound)):
            return selected
        if selected is None:
            return "task_stopped"
        return await self.implement_and_review_item(group, selected)

    async def resume_round(
        self,
        group: Workgroup,
        cp: ExplorationGroupCheckpoint,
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
                allow_context_reset=False,
            )
        if not await self.ensure_group_members(group):
            return "task_stopped"

        if cp.stage == "review_direction":
            explorer = group.member(ExplorerAgent)
            assert self.workflow.checker_pool is not None
            review = await self.workflow.checker_pool.review_direction(explorer, cp.item_id)
            if review is None:
                self.retire_pending_direction(
                    cp.item_id,
                    "No decision was submitted before attempts ran out.",
                )
                return self.round_after_aborted_item(group)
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
                if isinstance(selected, (NewExplorationRound, NoViableDirectionFound)):
                    return selected
                if selected is None:
                    return "task_stopped"
                return await self.implement_and_review_item(group, selected)
            return await self.implement_and_review_item(group, cp.item_id)

        explorer = group.member(ExplorerAgent)
        explorer.submitted_parent_entries = dict(cp.submitted_parent_entries)
        explorer.submitted_evaluation_mode = cp.submitted_evaluation_mode
        return await self.implement_and_review_item(
            group,
            cp.item_id,
            skip_initial_explore=cp.awaiting_implementation_review,
            initial_feedback=cp.direction_feedback,
            had_checker_feedback=bool(cp.direction_feedback),
        )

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
                self.record_group_stage(
                    group,
                    "select_direction",
                    suggested_direction=assignment.suggested_direction,
                    required_parent_exploration_id=assignment.required_parent_exploration_id,
                    direction_feedback=feedback,
                )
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
                        self.record_group_stage(
                            group,
                            "review_direction",
                            item_id=submitted_id,
                            suggested_direction=assignment.suggested_direction,
                            required_parent_exploration_id=assignment.required_parent_exploration_id,
                        )
                    if self.workflow.checker_pool is not None:
                        self.workflow.checker_pool.notify_direction_progress()
                if self.workflow.task.should_stop:
                    if exploration_item_id is not None:
                        stop = self.workflow.task.stop_decision
                        if stop is not None and stop.is_budget_limit:
                            self.record_group_stage(
                                group,
                                "review_direction",
                                item_id=exploration_item_id,
                                suggested_direction=assignment.suggested_direction,
                                required_parent_exploration_id=assignment.required_parent_exploration_id,
                            )
                        else:
                            self.retire_pending_direction(
                                exploration_item_id,
                                self.workflow.task.stop_reason or "Task stopped.",
                            )
                    return None
                if exploration_item_id is None:
                    if explorer.reported_no_viable_direction and not was_unconstrained:
                        # Constrained child lineage exhausted: pivot this workgroup to the open frontier.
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
        had_checker_feedback: bool = False,
    ) -> ExplorationStepResult:
        """Execute candidate changes (or `#0` command fixes), gate review by risk, and dispatch runs.

        Implementation and review loop:
            [auto-provision empty candidate checkout from primary parent via locked worktree/CoW]
            `explorer.explore_item`
                +-- single-unit fast probe (isolated checkout, host preflight OK)
                |                                      --> fast-track directly to `ExperimentSubflow`
                +-- high-value / high-cost / rework    --> `checker.review_exploration`
                    +-- `approve` (`experiment_spec` set)  --> enqueue on `ExperimentSubflow` (`Future`)
                    +-- `approve` (`experiment_spec` null) --> `conclude_item` directly
                    +-- `continue_exploration`             --> rework in place up to `max_attempts`
                    +-- `conclude_item`                    --> `conclude_item(allow_in_node_loop=False)`
                    +-- `retire_workgroup`                 --> finalize node & start `next_unconstrained_round`
        """
        workflow = self.workflow
        if workflow.task.should_stop:
            return "task_stopped"
        explorer = group.member(ExplorerAgent)
        slot = self.slot(group)

        # Invariant: Rework iterations reuse the same `exploration_item_id` and source checkout;
        # attributed `parent_entries` are published to parent records only once approved.
        exploration_pool = workflow.exploration_pool
        exploration_pool.update(exploration_item_id, status="exploring")
        prior_cp = slot.checkpoint
        preserved_suggestion = prior_cp.suggested_direction if prior_cp is not None else None
        seeded_high = bool(preserved_suggestion)
        feedback: str | None = initial_feedback
        limit = workflow.config.max_attempts
        for attempt_index in range(limit):
            if workflow.task.should_stop:
                return "task_stopped"
            if not (skip_initial_explore and attempt_index == 0):
                if attempt_index == 0 and exploration_item_id != BASELINE_ID:
                    await self.ensure_candidate_workspace_provisioned(exploration_item_id)
                self.record_group_stage(
                    group,
                    "implement",
                    item_id=exploration_item_id,
                    suggested_direction=preserved_suggestion,
                    direction_feedback=feedback,
                )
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
                self.record_group_stage(group, "await_experiment", item_id=exploration_item_id)
                experiment_completion = workflow.experiments.queue_exploration_item_for_experiment(
                    exploration_item_id,
                    priority="high" if seeded_high else None,
                    evaluation_mode="screen",
                )
                return "task_stopped" if experiment_completion is None else experiment_completion
            self.record_group_stage(
                group,
                "implement",
                item_id=exploration_item_id,
                awaiting_implementation_review=True,
                suggested_direction=preserved_suggestion,
                submitted_parent_entries=explorer.submitted_parent_entries,
                submitted_evaluation_mode=explorer.submitted_evaluation_mode,
            )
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
                    return await self.conclude_item(group, exploration_item_id)
                effective_priority = review.get("priority") or (
                    "high" if seeded_high else None
                )
                effective_eval_mode = (
                    review.get("evaluation_mode") or explorer.submitted_evaluation_mode
                )
                self.record_group_stage(group, "await_experiment", item_id=exploration_item_id)
                experiment_completion = workflow.experiments.queue_exploration_item_for_experiment(
                    exploration_item_id,
                    priority=effective_priority,
                    evaluation_mode=effective_eval_mode,
                )
                return "task_stopped" if experiment_completion is None else experiment_completion
            if review["result"] == "conclude_item":
                exploration_pool.update(exploration_item_id, experiment_spec=None)
                return await self.conclude_item(
                    group,
                    exploration_item_id,
                    initial_feedback=feedback,
                    allow_in_node_loop=False,
                )

        self.finalize_aborted_item(
            group,
            exploration_item_id,
            f"Implementation still needs rework after {limit} reviews: {feedback}",
        )
        return self.round_after_aborted_item(group)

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
            try:
                base_item = pool.get(BASELINE_ID)
                if base_item.code_workspace_path:
                    cand = Path(base_item.code_workspace_path)
                    if cand.is_dir() and not cand.is_symlink() and any(cand.iterdir()):
                        source_checkout = cand.resolve()
            except FileNotFoundError:
                pass
        if source_checkout is None:
            return
        await asyncio.to_thread(provision_workspace_checkout, source_checkout, resolved_dest)

    def can_bypass_implementation_review(
        self,
        exploration_item_id: str,
        *,
        evaluation_mode: EvaluationMode | None = None,
        had_checker_feedback: bool,
    ) -> bool:
        """Return True when a single-parent, single-unit fast screening probe passes host preflight.

        Risk-tiered gating keeps `CheckerPool` mandatory on baseline `#0`, prior Checker reworks,
        multi-parent syntheses, multi-unit jobs, full or unclassified benchmark sweeps, zero-run
        milestones, and shared/parent checkouts, while fast-tracking isolated `"screen"` probes.
        """
        if exploration_item_id == BASELINE_ID or had_checker_feedback or evaluation_mode != "screen":
            return False
        pool = self.workflow.exploration_pool
        item = pool.get(exploration_item_id)
        if (
            len(item.parent_exploration_ids) != 1
            or not (item.experiment_spec and item.experiment_spec.strip())
            or (item.required_units or 1) != 1
            or item.estimated_seconds is not None
            or not item.code_workspace_path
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

        record_file = pool.item_directory(exploration_item_id, item.name) / "record.md"
        return record_file.is_file() and record_file.stat().st_size > 0

    async def conclude_item(
        self,
        group: Workgroup,
        exploration_item_id: str,
        *,
        initial_feedback: str | None = None,
        allow_in_node_loop: bool = True,
    ) -> ExplorationStepResult:
        """Analyze completed evidence for `exploration_item_id` in the same `Workgroup` and decide next step.

        Conclusion routing flow:
            `explorer.conclude_exploration`
                +-- `retry_experiment` | `advance_experiment` --> archive stage & loop `implement_and_review_item`
                +-- `continue_exploration` | `start_new_round` --> `checker.review_progress` --> `NewExplorationRound`
                +-- `finish`                                  --> `checker.review_finish`   --> `NoViableDirectionFound`
        """
        if exploration_item_id == BASELINE_ID:
            return await conclude_baseline_item(
                self,
                group,
                initial_feedback=initial_feedback,
                allow_in_node_loop=allow_in_node_loop,
            )
        if not await self.ensure_group_members(group):
            return "task_stopped"
        feedback: str | None = initial_feedback
        slot = self.slot(group)
        saved_cp = slot.checkpoint
        if (
            saved_cp is not None
            and saved_cp.stage == "review_continuation"
            and saved_cp.continuation_conclusion is not None
        ):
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
                slot.finish_review_attempts = 0
                return outcome
            slot.finish_review_attempts += 1
            feedback = outcome[1]
        self.record_group_stage(group, "conclude", item_id=exploration_item_id)
        explorer = group.member(ExplorerAgent)
        pool = self.workflow.exploration_pool
        limit = self.workflow.config.max_attempts
        while slot.finish_review_attempts < limit:
            if self.workflow.task.should_stop:
                return "task_stopped"
            revision = self.workflow.task.current_task
            decision = await explorer.conclude_exploration(exploration_item_id, feedback)
            if decision is None:
                self.finalize_aborted_item(
                    group, exploration_item_id, "Explorer did not submit a conclusion."
                )
                return self.round_after_aborted_item(group)
            if self.workflow.task.should_stop:
                return "task_stopped"
            action, conclusion, publish, routine_retirement = decision
            if action in ("retry_experiment", "advance_experiment"):
                if not allow_in_node_loop:
                    slot.finish_review_attempts += 1
                    feedback = (
                        "Checker stopped further in-node experiment loops on this item; "
                        "finalize this node with continue_exploration, start_new_round, or finish."
                    )
                    continue
                slot.finish_review_attempts = 0
                if action == "advance_experiment":
                    pool.advance_experiment_stage(exploration_item_id)
                    await explorer.reset_conversation_if_bloated(max_prompt_tokens=120_000)
                next_feedback = None if action == "advance_experiment" else conclusion
                self.record_group_stage(
                    group,
                    "implement",
                    item_id=exploration_item_id,
                    direction_feedback=next_feedback,
                )
                return await self.implement_and_review_item(
                    group, exploration_item_id, initial_feedback=next_feedback
                )
            if action != "finish":
                required_parent = exploration_item_id if action == "continue_exploration" else None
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
                    self.record_group_stage(group, "conclude", item_id=exploration_item_id)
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
                        stopped_by_checker = checker.apply_task_stop()
                        if publish and not stopped_by_checker and not self.workflow.task.should_stop:
                            broadcast_mature_node_notice(
                                self, exploration_item_id, exclude_group=group
                            )
                    elif checker.apply_task_stop():
                        pool.update(exploration_item_id, status="retired")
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
        """Finalize a self-checked retirement or collect the Checker's independent decision.

        Progress & completion review:
            Explorer self-check --> record routine retirement as no progress
            Checker `review_progress`
                +-- `approved` False      --> keep node open, return `("rejected", reason)` for in-node iteration
                +-- `approved` True       --> accept Checker's `made_progress`
            Accepted conclusion --> update stall streak and retire or publish item
                +-- pending task stop         --> stop workflow
                +-- stall limit reached       --> pivot to fresh unconstrained frontier round
                +-- otherwise                --> `next_round`
        """
        pool = self.workflow.exploration_pool
        slot = self.slot(group)
        stopped_by_checker = False
        if (
            routine_retirement
            and not publish
            and next_round.required_parent_exploration_id is None
            and self.can_retire_after_self_check(group, exploration_item_id)
        ):
            reason = conclusion
            made_progress = False
            label = "Routine retirement after Explorer self-check"
            streak = slot.rounds_without_progress + 1
            stop_reason: str | None = (
                f"{streak} consecutive rounds without progress: {reason}"
                if streak >= self.workflow.config.max_rounds_without_progress
                else None
            )
            pool.update(
                exploration_item_id,
                record_entry=f"\n**{label}:** {reason}\n",
                status="retired",
                branch_stop_reason=stop_reason,
            )
        else:
            explorer = group.member(ExplorerAgent)
            self.record_group_stage(
                group,
                "review_continuation",
                item_id=exploration_item_id,
                required_parent_exploration_id=next_round.required_parent_exploration_id,
                continuation_conclusion=conclusion,
                continuation_publish=publish,
            )
            assert self.workflow.checker_pool is not None
            async with self.workflow.checker_pool.lease(
                explorer, item_id=exploration_item_id
            ) as checker:
                progress = await checker.review_progress(
                    exploration_item_id, conclusion, publish=publish
                )
                if progress is None:
                    self.finalize_aborted_item(
                        group, exploration_item_id, "Checker did not submit the progress review."
                    )
                    return self.round_after_aborted_item(group)
                reason = progress["reason"]
                if not progress["approved"]:
                    pool.append_record(
                        exploration_item_id,
                        f"\n**Node finalization rejected — continue current node:** {reason}\n",
                    )
                    return ("rejected", reason)
                made_progress = progress["made_progress"]
                label = "Progress" if made_progress else "No new progress"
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
        slot.rounds_without_progress = 0 if (made_progress or stop_reason) else streak
        self.workflow.save_checkpoint()
        if stopped_by_checker or self.workflow.task.should_stop:
            return "task_stopped"
        if stop_reason:
            return self.next_unconstrained_round()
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

    def can_retire_after_self_check(self, group: Workgroup, exploration_item_id: str) -> bool:
        """Gate a routine retirement request on workflow state and recorded evidence.

        Called by `review_continuation`. Review retries, synthesis, formal measurements,
        archived experiments, and rounds that may trigger a stall pivot need a Checker.
        """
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

    def mark_baseline_settled(self) -> None:
        """Release the baseline conclude barrier and wake dispatch so parked candidates can conclude."""
        self.baseline_settled = True
        self.baseline_group = None
        self.dispatch_requested.set()

    # ------------------------------------------------------------------
    # Persistent workgroup pool management, dispatch, and step collection
    # ------------------------------------------------------------------

    async def reconcile_workgroup_pool(self, quota: Quota) -> None:
        """Wake idle groups when search state advances, park over-quota groups in place, and scale up to `quota`.

        Pool reconciliation flow:
            reconcile idle `CheckerPool` members --> wake idle search groups if frontier/requests changed
                --> park surplus groups dormant --> replace failed or model-exhausted members on idle groups
                --> bind pending `requested_directions` to queued unconstrained groups
                --> reactivate dormant slots first, then create new `workgroup-N` up to `quota`
        """
        if self.workflow.checker_pool is not None:
            await self.workflow.checker_pool.reconcile_idle_members()
        changed = self.wake_idle_search_groups()
        scheduler = self.workflow.agent_scheduler
        active_pool = [g for g in self.managed_groups if not self.slot(g).dormant]

        # Stage 1: Park surplus idle/queued workgroups into `RETIRED` dormancy (keeping panes open) when quota shrinks.
        if quota != "unlimited" and len(active_pool) > quota:
            idle_parkable = [
                g
                for g in reversed(self.managed_groups)
                if self.slot(g).idle_search_state is not None
            ]
            parkable = [*idle_parkable, *reversed(list(self.directions_to_select))]
            for victim in parkable:
                if len(active_pool) <= quota:
                    break
                if victim not in active_pool:
                    continue
                vslot = self.slot(victim)
                vslot.idle_search_state = None
                vslot.continuing_direction = False
                if (
                    rnd := self.directions_to_select.pop(victim, None)
                ) is not None and rnd.suggested_direction:
                    self.requested_directions.appendleft(rnd.suggested_direction)
                await victim.park_members()
                vslot.dormant = True
                active_pool.remove(victim)
                self.record_group_stage(victim, "select_direction")
                changed = True

        # Stage 2: Replace failed or model-reconfigured members on idle non-running groups when quota allows.
        idle_groups = tuple(
            g for g in self.managed_groups if self.slot(g).idle_search_state is not None
        )
        for group in (*idle_groups, *tuple(self.directions_to_select), *tuple(self.resumed_rounds)):
            if self.slot(group).dormant or not group.agents:
                continue
            await group.discard_failed_members()
            if (
                group.has_active_members()
                and not scheduler.can_reuse_workgroup(group)
                and (quota == "unlimited" or len(active_pool) <= quota)
            ):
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
                        changed = True

        # Stage 3: Attach pending Coordinator direction requests to queued unconstrained groups first.
        if self.requested_directions:
            for group, rnd in list(self.directions_to_select.items()):
                if not self.requested_directions:
                    break
                if rnd.suggested_direction is None and rnd.required_parent_exploration_id is None:
                    suggestion = self.requested_directions.popleft()
                    self.directions_to_select[group] = NewExplorationRound(
                        suggested_direction=suggestion,
                        initial_feedback=rnd.initial_feedback,
                    )
                    self.record_group_stage(
                        group,
                        "select_direction",
                        suggested_direction=suggestion,
                        direction_feedback=rnd.initial_feedback,
                    )
                    changed = True

        # Stage 4: Wake dormant slots first, then open new workgroups up to `quota` (`workgroup-1..K`).
        search_open = not self.has_idle_search_groups() or bool(self.requested_directions)
        if not search_open or self.workflow.task.should_stop or quota == 0:
            if changed:
                self.workflow.save_checkpoint()
            return

        if quota == "unlimited":
            target_count = max(1, len(active_pool) + len(self.requested_directions))
        else:
            target_count = quota

        dormant_candidates = sorted(
            (g for g in self.managed_groups if self.slot(g).dormant),
            key=lambda g: workgroup_sort_key(g.workgroup_name),
        )
        while len(active_pool) < target_count and not self.workflow.task.should_stop:
            if not self.requested_directions and self.has_idle_search_groups():
                break
            if dormant_candidates:
                group = dormant_candidates.pop(0)
                self.slot(group).dormant = False
            else:
                group = await self.workflow.workgroups.create(
                    workspace_id=self.workspace_id,
                )
                self.managed_groups.append(group)
            suggestion = (
                self.requested_directions.popleft() if self.requested_directions else None
            )
            self.enqueue_direction_round(
                group,
                NewExplorationRound(suggested_direction=suggestion),
                continuing=False,
            )
            self.record_group_stage(
                group,
                "select_direction",
                suggested_direction=suggestion,
            )
            active_pool.append(group)
            changed = True

        if changed:
            self.workflow.save_checkpoint()

    def wake_idle_search_groups(self) -> bool:
        """Move parked idle search groups back to `directions_to_select` when frontier or requests change."""
        idle_pairs = [
            (g, s.idle_search_state)
            for g in self.managed_groups
            if (s := self.slot(g)).idle_search_state is not None
        ]
        if not idle_pairs:
            return False
        current = self.current_search_state()
        woke_any = False
        for group, saved_state in idle_pairs:
            if self.requested_directions or saved_state != current:
                self.slot(group).idle_search_state = None
                suggestion = (
                    self.requested_directions.popleft() if self.requested_directions else None
                )
                self.enqueue_direction_round(
                    group,
                    NewExplorationRound(suggested_direction=suggestion),
                    continuing=False,
                )
                self.record_group_stage(
                    group,
                    "select_direction",
                    suggested_direction=suggestion,
                )
                woke_any = True
        return woke_any

    def clear_idle_search_states(self) -> None:
        """Wake all idle search groups explicitly (e.g. `resume_workflow` with `force_search_slots`)."""
        idle_groups = [
            g for g in self.managed_groups if self.slot(g).idle_search_state is not None
        ]
        if not idle_groups:
            return
        for group in idle_groups:
            self.slot(group).idle_search_state = None
            suggestion = (
                self.requested_directions.popleft() if self.requested_directions else None
            )
            self.enqueue_direction_round(
                group,
                NewExplorationRound(suggested_direction=suggestion),
                continuing=False,
            )
            self.record_group_stage(
                group,
                "select_direction",
                suggested_direction=suggestion,
            )
        self.dispatch_requested.set()

    async def dispatch_and_wait(self, quota: Quota, quota_changed: asyncio.Event) -> None:
        """Launch ready workgroup steps within `quota` without closing sleeping or idle panes."""
        if quota_changed.is_set() or self.workflow.task.should_stop:
            return
        slots = None if quota == "unlimited" else max(0, quota - len(self.running_steps))
        ready = self.ready_workgroups()
        launchable = ready if slots is None else ready[:slots]
        self.assign_work(launchable)
        await self.wait_for_progress(quota_changed)

    def assign_work(self, available: list[Workgroup]) -> None:
        """Schedule `conclude_item`, `resume_round`, or `explore_new_round` tasks for each runnable `Workgroup`."""
        for group in available:
            self.slot(group).continuing_direction = False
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
        if (earliest_retry := self.earliest_pause_retry_at()) is not None:
            timeout = max(0.05, earliest_retry - asyncio.get_running_loop().time())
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
        if self.earliest_pause_retry_at() is None:
            return
        now = asyncio.get_running_loop().time()
        for group in self.managed_groups:
            slot = self.slot(group)
            if slot.paused_retry_at is not None and now >= slot.paused_retry_at:
                slot.clear_pause()
                self.requeue_checkpointed_group(group)

    def requeue_checkpointed_group(self, group: Workgroup) -> None:
        """Restore `group` onto `exploration_items_ready_for_analysis` or `resumed_rounds` from its slot."""
        cp = self.slot(group).checkpoint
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

    async def collect_finished_work(self) -> None:
        """Route completed step tasks and experiment Futures back to their owning `Workgroup`s.

        Completion routing:
            `running_steps` done:
                +-- `Future`                 --> register in `waiting_for_experiment`
                +-- `NewExplorationRound`    --> `enqueue_direction_round`
                +-- `NoViableDirectionFound` --> consume `requested_directions` or set `idle_search_state`
                +-- `StepTransientFailure`   --> schedule cooldown retry while healthy siblings continue
                +-- `StepQuotaFailover`      --> discard exhausted members & requeue checkpointed stage
            `waiting_for_experiment` done    --> move group to `exploration_items_ready_for_analysis`
        """
        had_step_completion = False
        transient_errors: list[tuple[Workgroup, AgentTransientTurnError]] = []
        for step in list(self.running_steps):
            if not step.done():
                continue
            had_step_completion = True
            group = self.running_steps.pop(step)
            slot = self.slot(group)
            result = step.result()
            match result:
                case asyncio.Future() as experiment_completion:
                    slot.transient_recoveries = 0
                    slot.consecutive_aborted_rounds = 0
                    self.waiting_for_experiment[experiment_completion] = group
                case NewExplorationRound() as next_round:
                    slot.transient_recoveries = 0
                    prior = slot.checkpoint
                    continuing = prior is not None and prior.stage != "select_direction"
                    self.enqueue_direction_round(group, next_round, continuing=continuing)
                    self.record_group_stage(
                        group,
                        "select_direction",
                        suggested_direction=next_round.suggested_direction,
                        required_parent_exploration_id=next_round.required_parent_exploration_id,
                        direction_feedback=next_round.initial_feedback,
                    )
                case NoViableDirectionFound(search_state=search_state):
                    slot.transient_recoveries = 0
                    if group is self.baseline_group:
                        self.mark_baseline_settled()
                    slot.continuing_direction = False
                    slot.reset_round_counters()
                    if self.requested_directions:
                        suggestion = self.requested_directions.popleft()
                        self.enqueue_direction_round(
                            group,
                            NewExplorationRound(suggested_direction=suggestion),
                            continuing=False,
                        )
                        self.record_group_stage(
                            group, "select_direction", suggested_direction=suggestion
                        )
                    elif search_state != self.current_search_state():
                        self.enqueue_direction_round(
                            group, NewExplorationRound(), continuing=False
                        )
                        self.record_group_stage(group, "select_direction")
                    else:
                        slot.idle_search_state = search_state
                        self.record_group_stage(group, "select_direction")
                case "task_stopped":
                    slot.transient_recoveries = 0
                    if group is self.baseline_group:
                        self.mark_baseline_settled()
                    slot.continuing_direction = False
                    slot.reset_round_counters()
                    self.workflow.save_checkpoint()
                case StepTransientFailure(error=error):
                    slot.continuing_direction = False
                    slot.paused_error = error
                    await group.discard_failed_members()
                    self.workflow.save_checkpoint()
                    transient_errors.append((group, error))
                case StepQuotaFailover(error=error):
                    slot.continuing_direction = False
                    await group.discard_failed_members()
                    self.requeue_checkpointed_group(group)
                    self.workflow.save_checkpoint()
                    logger.warning(
                        "Model quota exhausted in {}; failing over to remaining healthy model slots: {}",
                        group.workgroup_name,
                        error,
                    )

        if had_step_completion and any(
            it.status in ("retired", "rejected") and it.code_workspace_path
            for it in self.workflow.exploration_pool.list()
        ):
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
                    slot = self.slot(group)
                    if slot.transient_recoveries < self.workflow.config.max_attempts:
                        slot.transient_recoveries += 1
                        slot.paused_retry_at = now + self.PAUSED_GROUP_COOLDOWN_SECONDS
                        logger.warning(
                            "{} paused after transient errors; scheduling recovery {}/{} in {:.0f}s while siblings continue: {}",
                            group.workgroup_name,
                            slot.transient_recoveries,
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

    def request_direction(self, direction: str) -> None:
        """Enqueue a Coordinator-requested direction (`request_exploration_direction` MCP tool) and wake dispatch."""
        self.requested_directions.append(direction)
        self.wake_idle_search_groups()
        self.workflow.save_checkpoint()
        self.dispatch_requested.set()

    # ------------------------------------------------------------------
    # Queue ordering, slot queries, and checkpoint helpers
    # ------------------------------------------------------------------

    def selecting_peer_names(self, *, exclude: Workgroup) -> list[str]:
        """Return sorted workgroup names currently in `select_direction`, excluding `exclude`."""
        return sorted(
            group.workgroup_name
            for group, slot in self.slots.items()
            if group is not exclude
            and slot.checkpoint is not None
            and slot.checkpoint.stage == "select_direction"
        )

    def clear_group_states(self) -> None:
        """Clear in-flight `ExplorationGroupCheckpoint` entries across all slots on finalization."""
        for slot in self.slots.values():
            slot.checkpoint = None

    def has_idle_search_groups(self) -> bool:
        """Return True when at least one managed workgroup is parked awaiting frontier changes."""
        return any(self.slot(g).idle_search_state is not None for g in self.managed_groups)

    def paused_errors(self) -> list[AgentTransientTurnError]:
        """Return active `AgentTransientTurnError`s held by paused workgroup slots."""
        return [
            slot.paused_error
            for g in self.managed_groups
            if (slot := self.slot(g)).paused_error is not None
        ]

    def earliest_pause_retry_at(self) -> float | None:
        """Return the earliest scheduled transient-recovery wakeup timestamp, or `None`."""
        retries = [
            slot.paused_retry_at
            for g in self.managed_groups
            if (slot := self.slot(g)).paused_retry_at is not None
        ]
        return min(retries) if retries else None

    def next_unconstrained_round(self) -> NewExplorationRound:
        """Build a fresh frontier round, consuming any queued Coordinator `requested_directions`."""
        suggestion = (
            self.requested_directions.popleft() if self.requested_directions else None
        )
        return NewExplorationRound(suggested_direction=suggestion)

    def round_after_aborted_item(self, group: Workgroup) -> RoundDecision:
        """Continue onto a fresh frontier round after an isolated node abort, parking repeated abort loops."""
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

    def enqueue_direction_round(
        self,
        group: Workgroup,
        assignment: NewExplorationRound,
        *,
        continuing: bool,
    ) -> None:
        """Insert `group` into `directions_to_select` keeping `[warm continuing, warm ready, cold]` order."""
        self.directions_to_select.pop(group, None)
        slot = self.slot(group)
        slot.idle_search_state = None
        slot.continuing_direction = bool(continuing and group.has_active_members())

        warm_continuing = {
            g: rnd
            for g, rnd in self.directions_to_select.items()
            if g.has_active_members() and self.slot(g).continuing_direction
        }
        warm_other = {
            g: rnd
            for g, rnd in self.directions_to_select.items()
            if g.has_active_members() and not self.slot(g).continuing_direction
        }
        cold = {
            g: rnd for g, rnd in self.directions_to_select.items() if not g.has_active_members()
        }
        if not group.has_active_members():
            cold[group] = assignment
        elif continuing:
            warm_continuing[group] = assignment
        else:
            warm_other[group] = assignment
        self.directions_to_select = {**warm_continuing, **warm_other, **cold}

    def ready_workgroups(self) -> list[Workgroup]:
        """Return runnable `Workgroup`s in queue priority order (`analysis` -> `resumed` -> warm `select` -> cold `select`)."""
        return [
            *(
                group
                for group, item_id in self.exploration_items_ready_for_analysis.items()
                if self.can_conclude_item(item_id)
            ),
            *self.resumed_rounds,
            *(group for group in self.directions_to_select if group.has_active_members()),
            *(group for group in self.directions_to_select if not group.has_active_members()),
        ]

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

    def has_live_progress(self) -> bool:
        """Return True while at least one running step, experiment, cooldown timer, or runnable group can advance."""
        return bool(
            self.running_steps
            or self.waiting_for_experiment
            or self.earliest_pause_retry_at() is not None
            or self.ready_workgroups()
            or self.requested_directions
        )

    def restore_from_checkpoint(self, checkpoint: DefaultWorkflowCheckpoint) -> None:
        """Restore persistent `Workgroup`s, baseline settlement state, and pool items on resume."""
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
            if item_id in claimed_items:
                continue
            if item.status not in ACTIVE_EXPLORATION_STATUSES:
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
            group = Workgroup(
                cp.workgroup_name,
                saved_agent_names=saved_names,
            )
            self.workflow.workgroups.workgroups_by_name[cp.workgroup_name] = group
            self.managed_groups.append(group)
            slot = self.slot(group)
            slot.checkpoint = cp
            slot.finish_review_attempts = cp.finish_review_attempts
            slot.rounds_without_progress = cp.rounds_without_progress
            if not self.baseline_settled and (
                cp.workgroup_name == checkpoint.baseline_workgroup or cp.item_id == BASELINE_ID
            ):
                self.baseline_group = group

            if cp.dormant and not self.workflow.force_search_slots:
                slot.dormant = True
            elif cp.idle_search and not self.workflow.force_search_slots:
                slot.idle_search_state = search_state_now
            elif cp.stage == "await_experiment" and cp.item_id is not None:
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

    def snapshot_group_checkpoints(self) -> list[ExplorationGroupCheckpoint]:
        """Return updated `ExplorationGroupCheckpoint` entries for all persistent exploration groups."""
        snapshots: list[ExplorationGroupCheckpoint] = []
        ordered = sorted(
            (
                (group, slot)
                for group, slot in self.slots.items()
                if slot.checkpoint is not None
            ),
            key=lambda pair: workgroup_sort_key(pair[0].workgroup_name),
        )
        for group, slot in ordered:
            cp = slot.checkpoint
            assert cp is not None
            if ExplorerAgent.role_name in group.saved_agent_names:
                cp.explorer_name = group.saved_agent_names[ExplorerAgent.role_name]
            cp.dormant = slot.dormant
            cp.idle_search = slot.idle_search_state is not None
            cp.finish_review_attempts = slot.finish_review_attempts
            cp.rounds_without_progress = slot.rounds_without_progress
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
        submitted_evaluation_mode: EvaluationMode | None = None,
        continuation_conclusion: str | None = None,
        continuation_publish: bool = False,
    ) -> None:
        """Update `group`'s in-flight stage metadata and flush `checkpoint.json`."""
        slot = self.slot(group)
        cp = slot.checkpoint
        if cp is None:
            cp = ExplorationGroupCheckpoint(workgroup_name=group.workgroup_name)
            slot.checkpoint = cp
        cp.stage = stage
        cp.item_id = item_id
        completed_stages: int | None = None
        if item_id is not None:
            try:
                completed_stages = len(
                    self.workflow.exploration_pool.get(item_id).prior_stage_durations
                )
            except FileNotFoundError:
                completed_stages = None
        cp.completed_stages = completed_stages
        cp.awaiting_implementation_review = awaiting_implementation_review
        cp.suggested_direction = suggested_direction
        cp.required_parent_exploration_id = required_parent_exploration_id
        cp.direction_feedback = direction_feedback
        cp.submitted_parent_entries = dict(submitted_parent_entries or {})
        cp.submitted_evaluation_mode = submitted_evaluation_mode
        cp.continuation_conclusion = continuation_conclusion
        cp.continuation_publish = continuation_publish
        cp.dormant = slot.dormant
        cp.idle_search = slot.idle_search_state is not None
        self.workflow.save_checkpoint()

    @property
    def has_work(self) -> bool:
        """Return True while any active step, pending experiment, queued round, or cooldown remains."""
        return bool(
            self.running_steps
            or self.waiting_for_experiment
            or self.exploration_items_ready_for_analysis
            or self.resumed_rounds
            or self.directions_to_select
            or self.requested_directions
            or self.earliest_pause_retry_at() is not None
        )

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

    def active_continuation_parent_ids(self) -> set[str]:
        """Return `required_parent_exploration_id`s held by active, queued, resumed, or paused rounds."""
        ids = {
            slot.checkpoint.required_parent_exploration_id
            for slot in self.slots.values()
            if slot.checkpoint is not None
            and not slot.dormant
            and slot.idle_search_state is None
            and slot.checkpoint.required_parent_exploration_id is not None
        }
        ids.update(
            cp.required_parent_exploration_id
            for cp in self.resumed_rounds.values()
            if cp.required_parent_exploration_id is not None
        )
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
            or self.slot(group).paused_error is not None
        )

    def can_conclude_item(self, exploration_item_id: str) -> bool:
        """Return False only when a candidate with valid metrics reaches conclusion before `#0` settles."""
        if self.baseline_settled or exploration_item_id == BASELINE_ID:
            return True
        if not self.has_active_baseline():
            self.mark_baseline_settled()
            return True
        return not self.workflow.exploration_pool.get(exploration_item_id).adoptable_conditions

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
        while self.explorer_workgroup_quota() == 0:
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


def workgroup_sort_key(workgroup_name: str) -> tuple[int, int | str]:
    """Order `workgroup-1..N` numerically ahead of custom workgroup names."""
    if match := re.fullmatch(r"workgroup-(\d+)", workgroup_name):
        return (0, int(match[1]))
    return (1, workgroup_name)
