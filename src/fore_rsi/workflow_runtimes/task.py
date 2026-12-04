# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Versioned task declarations, monotonic time/token/cost budgets, and latched stop decisions.

`Task` is the single runtime owner of `<session>/runtime/task/revision_<N>.json`,
`<session>/runtime/task/elapsed.json`, and `<session>/runtime/task/stop.json`. The
Coordinator publishes revisions via `publish_task()`, subflows subscribe to updates via
`wait_for_revision()`, and workflow supervision awaits the terminal deadline, token/cost
budget cap, or Checker-confirmed stop condition via `wait_for_stop()`.
"""

import asyncio
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, PositiveInt

from fore_rsi.agent_runtimes.usage import (
    format_token_count,
    format_usd,
    read_saved_session_usage,
)
from fore_rsi.config import WorkflowConfig
from fore_rsi.utils.paths import write_private_text
from fore_rsi.workflow_runtimes.agent_scheduler import AgentAllocation
from fore_rsi.workflow_runtimes.types import RequiredText

TASK_DIR_NAME = "task"
TASK_STOP_FILENAME = "stop.json"
TASK_ELAPSED_FILENAME = "elapsed.json"
DEFAULT_WATCHDOG_INTERVAL_SECONDS = 3600


class ExperimentResources(BaseModel):
    """Total measurement budget and independently assignable resource units shared by Experimenters."""

    model_config = ConfigDict(extra="allow", strict=True)
    units: dict[RequiredText, RequiredText] = Field(default_factory=dict, description=(
        "Map each independently assignable resource to its scope, using one stable ID per unit across the team. "
        "Derive units from the authorized capacity, not from team size. For fixed devices use device slots; "
        "for a shared pool with an explicit concurrency limit use permits for that many concurrent allocations. "
        "A permit is not a physical lease. Keep availability checks and shared limits in the budget. "
        "If no independent units are known, the team shares one exclusive allocation."
    ))


class Resource(BaseModel):
    """Declared resource budgets for deployment and the complete experiment set."""

    deployment_resources: dict[str, object]
    experiment_resources: ExperimentResources


class TaskConstraints(BaseModel):
    """Task constraints, resource budgets, whole-task stop conditions, and time/token/cost budgets."""

    common_constraints: dict[str, object]
    resources: Resource
    stop_conditions: list[RequiredText] = Field(description=(
        "User-declared conditions that end the whole task once confirmed with evidence. "
        "Do not include branch-local finish criteria or time, token, or cost budgets."
    ))
    time_budget: Annotated[FiniteFloat, Field(strict=True, gt=0)] | None = Field(
        default=None,
        description=(
            "Total elapsed seconds from the first accepted task. Revisions do not restart the clock. "
            "Use null for no deadline."
        ),
    )
    token_budget: PositiveInt | None = Field(
        default=None,
        description=(
            "Maximum cumulative LLM tokens (input + output across all roles, deduplicated across forks) "
            "for the entire session. Revisions do not reset prior usage. Use null for no token limit."
        ),
    )
    cost_budget: Annotated[FiniteFloat, Field(strict=True, gt=0)] | None = Field(
        default=None,
        description=(
            "Maximum cumulative estimated LLM cost in USD across all roles for the entire session. "
            "Revisions do not reset prior spend. Use null for no USD cost limit."
        ),
    )


class AgentTeam(BaseModel):
    """Role model/quota allocations, Watchdog cadence, and collaboration guidance for the agent team."""

    roles: dict[RequiredText, list[AgentAllocation]]
    watchdog_interval_seconds: PositiveInt | None = Field(
        default=DEFAULT_WATCHDOG_INTERVAL_SECONDS,
        description=(
            "Seconds between Watchdog progress reviews (defaults to 3600 when Watchdog is enabled; "
            "use null only when Watchdog is disabled or paused with quota 0)."
        ),
    )
    team_comments: list[str]


class TaskSubmission(BaseModel):
    """Complete structured task declaration submitted by the Coordinator via `submit_task`."""

    # Pydantic validation policy; this is not part of the submitted task payload.
    model_config = ConfigDict(extra="forbid", strict=True)

    goal: RequiredText = Field(description="What the task should achieve.")
    constraints: TaskConstraints
    agent_team: AgentTeam
    environment_variables: dict[RequiredText, str] = Field(
        description="Environment variable names and values required by the task."
    )
    task_comments: list[str]


@dataclass(frozen=True)
class TaskRevision:
    """Immutable snapshot of one accepted task submission and its persisted JSON file path."""

    revision_number: int
    revision_file_path: Path
    task_submission: TaskSubmission


@dataclass(frozen=True)
class TaskBudgets:
    """Declared whole-task time, token, and USD cost caps projected for read-only viewers/reports."""

    time_budget: float | None = None
    token_budget: int | None = None
    cost_budget: float | None = None

    @property
    def has_any(self) -> bool:
        """Return whether at least one whole-task budget cap is configured."""
        return (
            self.time_budget is not None
            or self.token_budget is not None
            or self.cost_budget is not None
        )


@dataclass(frozen=True)
class TaskStop:
    """Latched task-wide stop decision (`deadline`, `budget`, `condition`, or `operator`) persisted to `stop.json`."""

    cause: Literal["deadline", "budget", "condition", "operator"]
    reason: str
    revision_number: int
    evidence: str | None = None

    @property
    def is_budget_limit(self) -> bool:
        """Return whether this stop represents a resumable time, token, or cost budget cap."""
        return self.cause in ("deadline", "budget")


class Task:
    """Own task revision history, monotonic time/token/cost budgets, and stop latching for one session.

    Task lifecycle:
        publish_task() [revision 1 starts monotonic clock]
            --> wait_for_revision() wakes workflow & revision-relay listeners
            --> publish_task() [revision N updates goal/quotas/budgets without resetting usage or clock]
            --> confirm_stop_condition() OR deadline/token_budget/cost_budget reached
                --> record_stop() (`runtime/task/stop.json`)
            --> close_submissions() --> all `wait_for_revision()` / `wait_for_stop()` callers settle
    """

    def __init__(self, session_directory: Path, *, auto_start_clock: bool = True) -> None:
        """Load any saved task revisions, stop latch, cumulative usage, and elapsed runtime."""
        self.session_directory = session_directory
        self.directory = (
            session_directory / WorkflowConfig.RUNTIME_DIR_NAME / TASK_DIR_NAME
        )
        self.task_revisions: list[TaskRevision] = []
        self.changed = asyncio.Event()
        self.submissions_closed = False
        self.base_elapsed_seconds = 0.0
        self.used_tokens = 0
        self.used_cost_usd = 0.0
        self.active_since: float | None = None
        self.auto_start_clock = auto_start_clock
        self.recorded_stop: TaskStop | None = None
        self.load_persisted_state()

    # ------------------------------------------------------------------
    # Core lifecycle operations: publication, observation, and stop latch
    # ------------------------------------------------------------------

    def publish_task(
        self,
        task_submission: TaskSubmission,
        *,
        allow_clear_stop: bool = False,
    ) -> TaskRevision:
        """Validate intake state, persist a new revision if changed, and wake revision observers.

        Called by the Coordinator's `submit_task` MCP tool inside `role_quota_update`.

        Publication flow:
            [intake closed]                              --> raise ValueError
            [time/token/cost budget already exhausted]   --> raise ValueError with accumulated usage
            [task stopped & !allow_clear]                --> raise ValueError
            [identical to current & live]                --> return `current_task` (idempotent replay)
            [first, modified, or unstopped]              --> clear `runtime/task/stop.json` if needed
                                                         --> write `runtime/task/revision_<N>.json`
                                                         --> start active clock (when `auto_start_clock`)
                                                         --> append revision & wake observers
        """
        if self.submissions_closed:
            raise ValueError("This workflow is no longer accepting task submissions.")
        had_stop = self.recorded_stop is not None
        if not allow_clear_stop and (reason := self.stop_reason) is not None:
            raise ValueError(reason)
        budget = task_submission.constraints.time_budget
        elapsed = self.elapsed_seconds
        if budget is not None and elapsed >= budget:
            raise ValueError(
                f"Active runtime has already reached {elapsed:.1f}s; increase "
                f"constraints.time_budget above {elapsed:.1f} or set it to null to continue."
            )
        token_budget = task_submission.constraints.token_budget
        if token_budget is not None and self.used_tokens >= token_budget:
            raise ValueError(
                f"Session token usage has already reached {self.used_tokens:,} tokens; increase "
                f"constraints.token_budget above {self.used_tokens} or set it to null to continue."
            )
        cost_budget = task_submission.constraints.cost_budget
        if cost_budget is not None and self.used_cost_usd >= cost_budget:
            bound = format_usd_bound(self.used_cost_usd)
            raise ValueError(
                f"Session estimated cost has already reached ${bound}; increase "
                f"constraints.cost_budget above {bound} or set it to null to continue."
            )
        current = self.current_task
        if current is not None and not had_stop and current.task_submission == task_submission:
            return current
        if had_stop:
            self.clear_stop()
        revision = self.write_task_revision(len(self.task_revisions) + 1, task_submission)
        self.task_revisions.append(revision)
        if self.auto_start_clock:
            self.start_clock()
        self.flush_elapsed()
        self.notify_observers()
        return revision

    async def wait_for_revision(self, after: TaskRevision | None = None) -> TaskRevision | None:
        """Wait for a revision newer than `after`, returning `None` once intake closes or stop latches.

        Called by `DefaultWorkflow.run_workflow` for initial task acceptance and by
        `DefaultWorkflow.relay_task_revisions` for subsequent live edits.
        """
        while not self.submissions_closed and not self.should_stop:
            revision = self.current_task
            if revision is not None and revision is not after:
                return revision
            await self.changed.wait()
        return None

    async def wait_for_stop(self) -> TaskStop | None:
        """Block until a stop condition is confirmed, `time_budget` elapses, or intake closes.

        Supervised by `DefaultWorkflow.run_workflow` alongside exploration execution:
            [loop while intake is open and `stop_decision` is None]
                +-- `time_budget` set  --> wait on `self.changed` up to remaining deadline
                +-- `time_budget` null --> wait indefinitely on `self.changed`
                +-- woken by revision  --> recompute deadline from updated `time_budget`
                +-- woken by stop / timeout --> `stop_decision` latches `TaskStop` --> return
                +-- `close_submissions()`   --> return `self.stop_decision` (`None` if completed)
        """
        while not self.submissions_closed and (stop := self.stop_decision) is None:
            changed = self.changed
            deadline = self.deadline
            try:
                async with asyncio.timeout(None if deadline is None else max(0, deadline - monotonic())):
                    await changed.wait()
            except TimeoutError:
                pass  # Re-evaluate `stop_decision` against the latest revision's deadline.
        return stop if not self.submissions_closed else self.stop_decision

    def confirm_stop_condition(self, revision: TaskRevision, condition: str, reason: str) -> bool:
        """Latch a Checker-verified stop condition if `revision` is still current and not yet stopped.

        Called by `CheckerAgent.apply_task_stop` after the reviewing branch writes its
        item outcome to `ExplorationPool`. Returns True iff this call latched the stop.
        """
        if (self.should_stop or revision is not self.current_task
                or condition not in revision.task_submission.constraints.stop_conditions or not reason.strip()):
            return False
        self.record_stop(TaskStop("condition", f"Confirmed task stop condition: {condition}", revision.revision_number, reason))
        return True

    def record_operator_stop(self, reason: str) -> TaskStop:
        """Latch an explicit user-requested whole-task stop routed via the Coordinator or UI `Terminate`."""
        cleaned = reason.strip()
        if not cleaned:
            raise ValueError("A non-empty stop reason is required.")
        if self.recorded_stop is not None and not self.recorded_stop.is_budget_limit:
            return self.recorded_stop
        revision_number = self.current_task.revision_number if self.current_task is not None else 0
        stop = TaskStop("operator", f"Stopped by user request: {cleaned}", revision_number)
        self.record_stop(stop)
        return stop

    def sync_usage(self, *, total_tokens: int, cost_usd: float) -> None:
        """Sync cumulative session token count and USD spend without evaluating `stop_decision`."""
        self.used_tokens = max(self.used_tokens, int(total_tokens))
        self.used_cost_usd = max(self.used_cost_usd, float(cost_usd))

    def record_usage(self, *, total_tokens: int, cost_usd: float) -> TaskStop | None:
        """Update cumulative session token/USD usage and latch a `budget` stop if exceeded.

        Called on the event loop thread by `DefaultWorkflow.on_usage_updated` after each settled
        turn or live report refresh so `wait_for_stop()` wakes immediately when a cap is reached.
        """
        self.sync_usage(total_tokens=total_tokens, cost_usd=cost_usd)
        return self.stop_decision

    def close_submissions(self) -> None:
        """Pause the active clock, close task intake, and wake pending `wait_for_revision` callers."""
        self.pause_clock()
        if not self.submissions_closed:
            self.submissions_closed = True
            self.notify_observers()

    def start_clock(self) -> None:
        """Start or resume accumulating active runtime seconds once a task revision is active."""
        self.auto_start_clock = True
        if self.current_task is not None and self.recorded_stop is None and self.active_since is None:
            self.active_since = monotonic()

    def pause_clock(self) -> None:
        """Freeze `base_elapsed_seconds`, stop ticking, and persist `runtime/task/elapsed.json`."""
        if self.active_since is not None:
            self.base_elapsed_seconds = self.elapsed_seconds
            self.active_since = None
        self.flush_elapsed()

    def flush_elapsed(self) -> None:
        """Persist total accumulated active seconds to `<session>/runtime/task/elapsed.json`."""
        if not self.task_revisions or not self.directory.is_dir():
            return
        write_private_text(
            self.directory / TASK_ELAPSED_FILENAME,
            json.dumps({"elapsed_seconds": round(self.elapsed_seconds, 3)}, indent=2) + "\n",
        )

    def clear_stop(self) -> None:
        """Clear a latched `TaskStop` and remove `runtime/task/stop.json` when resuming with an updated task."""
        self.recorded_stop = None
        (self.directory / TASK_STOP_FILENAME).unlink(missing_ok=True)

    # ------------------------------------------------------------------
    # Current revision and deadline/stop inspection properties
    # ------------------------------------------------------------------

    @property
    def elapsed_seconds(self) -> float:
        """Return total active runtime seconds accumulated across runs for this session."""
        if self.active_since is None:
            return self.base_elapsed_seconds
        return self.base_elapsed_seconds + max(0.0, monotonic() - self.active_since)

    @property
    def current_task(self) -> TaskRevision | None:
        """Return the latest accepted `TaskRevision`, or `None` before the first submission."""
        return self.task_revisions[-1] if self.task_revisions else None

    @property
    def current_revision_file(self) -> Path:
        """Return the resolved path of the latest `runtime/task/revision_<N>.json` for agent prompts."""
        revision = self.current_task
        assert revision is not None  # Team prompts are rendered only after revision 1 is published.
        return revision.revision_file_path.resolve()

    @property
    def deadline(self) -> float | None:
        """Return the monotonic deadline for the active revision's remaining `time_budget`, or `None`."""
        revision = self.current_task
        if (
            revision is None
            or self.active_since is None
            or (budget := revision.task_submission.constraints.time_budget) is None
        ):
            return None
        return monotonic() + (budget - self.elapsed_seconds)

    @property
    def remaining_time_budget_seconds(self) -> float | None:
        """Return unrounded time left for experiment estimates, or `None` without a time cap."""
        revision = self.current_task
        if revision is None or (budget := revision.task_submission.constraints.time_budget) is None:
            return None
        return max(0.0, budget - self.elapsed_seconds)

    def budget_status(self) -> dict[str, object] | None:
        """Return live elapsed and remaining time, token, and USD budget telemetry when configured.

        Workflow prompts use this read-only snapshot with time displayed in whole seconds.
        Returns `None` before revision 1 is published or when no budget caps are set.
        """
        revision = self.current_task
        if revision is None:
            return None
        constraints = revision.task_submission.constraints
        status: dict[str, object] = {}
        if constraints.time_budget is not None:
            remaining = self.remaining_time_budget_seconds
            assert remaining is not None
            status["elapsed_seconds"] = round(self.elapsed_seconds)
            status["time_budget_seconds"] = round(constraints.time_budget)
            status["remaining_seconds"] = round(remaining)
        if constraints.token_budget is not None:
            status["used_tokens"] = self.used_tokens
            status["token_budget"] = constraints.token_budget
            status["remaining_tokens"] = max(0, constraints.token_budget - self.used_tokens)
        if constraints.cost_budget is not None:
            status["used_cost_usd"] = round(self.used_cost_usd, 2)
            status["cost_budget_usd"] = round(constraints.cost_budget, 2)
            status["remaining_cost_usd"] = round(
                max(0.0, constraints.cost_budget - self.used_cost_usd), 2
            )
        return status or None

    @property
    def stop_decision(self) -> TaskStop | None:
        """Return the latched `TaskStop`, recording a `deadline` or `budget` stop first if reached."""
        if self.recorded_stop is None and self.active_since is not None and (revision := self.current_task) is not None:
            constraints = revision.task_submission.constraints
            if (deadline := self.deadline) is not None and monotonic() >= deadline:
                budget = constraints.time_budget
                assert budget is not None
                self.record_stop(TaskStop(
                    "deadline", f"Task time budget exhausted ({budget:g} seconds).", revision.revision_number,
                ))
            elif constraints.cost_budget is not None and self.used_cost_usd >= constraints.cost_budget:
                self.record_stop(TaskStop(
                    "budget",
                    (
                        "Task cost budget exhausted "
                        f"({format_usd(self.used_cost_usd)} / {format_usd(constraints.cost_budget)})."
                    ),
                    revision.revision_number,
                ))
            elif constraints.token_budget is not None and self.used_tokens >= constraints.token_budget:
                self.record_stop(TaskStop(
                    "budget",
                    (
                        "Task token budget exhausted "
                        f"({format_token_count(self.used_tokens)} / {format_token_count(constraints.token_budget)} tokens)."
                    ),
                    revision.revision_number,
                ))
        return self.recorded_stop

    @property
    def should_stop(self) -> bool:
        """Return True once a deadline or confirmed stop condition prohibits admitting new work."""
        return self.stop_decision is not None

    @property
    def stop_reason(self) -> str | None:
        """Return the human-readable stop reason if the task has stopped, or `None` otherwise."""
        stop = self.stop_decision
        return stop.reason if stop is not None else None

    # ------------------------------------------------------------------
    # State notification and file persistence helpers
    # ------------------------------------------------------------------

    def load_persisted_state(self) -> None:
        """Populate revisions, `recorded_stop`, cumulative usage, and `base_elapsed_seconds` from disk."""
        revision_number = 1
        while (path := self.directory / f"revision_{revision_number}.json").is_file():
            submission = TaskSubmission.model_validate_json(path.read_text(encoding="utf-8"))
            self.task_revisions.append(TaskRevision(revision_number, path, submission))
            revision_number += 1
        self.recorded_stop = read_task_stop(self.session_directory)
        saved_usage = read_saved_session_usage(self.session_directory)
        if saved_usage is not None:
            self.used_tokens = saved_usage.total.total_tokens
            self.used_cost_usd = saved_usage.total.cost_usd
        elapsed_path = self.directory / TASK_ELAPSED_FILENAME
        if elapsed_path.is_file():
            data = json.loads(elapsed_path.read_text(encoding="utf-8"))
            elapsed = data.get("elapsed_seconds", 0.0)
            if isinstance(elapsed, (int, float)) and elapsed > 0:
                self.base_elapsed_seconds = float(elapsed)
        if self.auto_start_clock and self.task_revisions and self.recorded_stop is None:
            self.active_since = monotonic()

    def record_stop(self, stop: TaskStop) -> None:
        """Latch `stop`, pause the active clock, wake observers, and persist `runtime/task/stop.json`."""
        self.recorded_stop = stop
        self.pause_clock()
        self.notify_observers()
        if not self.session_directory.is_dir():
            return
        write_private_text(
            self.directory / TASK_STOP_FILENAME, json.dumps(asdict(stop), indent=2) + "\n"
        )

    def notify_observers(self) -> None:
        """Signal all coroutines awaiting `self.changed` and replace the event for future transitions."""
        self.changed.set()
        self.changed = asyncio.Event()

    def write_task_revision(
        self, revision_number: int, task_submission: TaskSubmission
    ) -> TaskRevision:
        """Write `<session>/runtime/task/revision_<revision_number>.json` and return its descriptor."""
        destination = self.directory / f"revision_{revision_number}.json"
        write_private_text(destination, task_submission.model_dump_json(indent=2) + "\n")
        return TaskRevision(
            revision_number=revision_number,
            revision_file_path=destination,
            task_submission=task_submission,
        )


def format_usd_bound(amount: float) -> str:
    """Format `amount` without rounding down so values strictly above the text exceed `amount`."""
    for decimals in (2, 4, 6):
        rounded = round(amount, decimals)
        if rounded >= amount:
            return f"{rounded:.{decimals}f}"
    return f"{amount:.6g}"


def parse_task_budgets(payload: Mapping[str, object]) -> TaskBudgets:
    """Extract `TaskBudgets` from a raw `revision_<N>.json` dictionary without full validation."""
    raw_constraints = payload.get("constraints")
    constraints = raw_constraints if isinstance(raw_constraints, Mapping) else {}
    raw_time = constraints.get("time_budget")
    raw_tokens = constraints.get("token_budget")
    raw_cost = constraints.get("cost_budget")
    return TaskBudgets(
        time_budget=(
            float(raw_time)
            if isinstance(raw_time, (int, float)) and not isinstance(raw_time, bool) and raw_time > 0
            else None
        ),
        token_budget=(
            int(raw_tokens)
            if isinstance(raw_tokens, int) and not isinstance(raw_tokens, bool) and raw_tokens > 0
            else None
        ),
        cost_budget=(
            float(raw_cost)
            if isinstance(raw_cost, (int, float)) and not isinstance(raw_cost, bool) and raw_cost > 0
            else None
        ),
    )


def read_task_budgets(session_directory: Path) -> TaskBudgets:
    """Read `TaskBudgets` from the latest `<session>/runtime/task/revision_<N>.json`, if present."""
    task_dir = session_directory / WorkflowConfig.RUNTIME_DIR_NAME / TASK_DIR_NAME
    revision_number = 1
    latest: Path | None = None
    while (candidate := task_dir / f"revision_{revision_number}.json").is_file():
        latest = candidate
        revision_number += 1
    if latest is None:
        return TaskBudgets()
    try:
        payload = json.loads(latest.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return TaskBudgets()
    return parse_task_budgets(payload) if isinstance(payload, Mapping) else TaskBudgets()


def read_task_stop(session_directory: Path) -> TaskStop | None:
    """Load `<session>/runtime/task/stop.json` for read-only viewers (`WorkProgressApp`), or `None` if absent."""
    stop_file = (
        session_directory / WorkflowConfig.RUNTIME_DIR_NAME / TASK_DIR_NAME / TASK_STOP_FILENAME
    )
    try:
        contents = stop_file.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    return TaskStop(**json.loads(contents))
