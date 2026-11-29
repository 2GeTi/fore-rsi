# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Track task revisions, the elapsed time budget, and the task-wide stop decision."""

import asyncio
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, PositiveInt

from fore_rsi.utils.paths import write_private_text
from fore_rsi.workflow_runtimes.agent_scheduler import AgentAllocation
from fore_rsi.workflow_runtimes.types import RequiredText

TASK_STOP_FILENAME = "task_stop.json"


class ExperimentResources(BaseModel):
    """Total measurement budget and the individual resources the team can divide among its members."""

    model_config = ConfigDict(extra="allow", strict=True)
    units: dict[RequiredText, RequiredText] = Field(default_factory=dict, description=(
        "Map each independently assignable resource to its scope, using one stable ID per unit across the team. "
        "Derive units from the machine description, not from team size: eight GPUs on one host give eight "
        "device slots, not three preassigned environments. Keep shared limits here as part of the total budget. "
        "If no independent units are known, the team shares one exclusive allocation."
    ))


class Resource(BaseModel):
    """Declared resource budgets for deployment and the complete experiment set."""

    deployment_resources: dict[str, object]
    experiment_resources: ExperimentResources


class TaskConstraints(BaseModel):
    """Task constraints grouped by their purpose."""

    common_constraints: dict[str, object]
    resources: Resource
    stop_conditions: list[RequiredText] = Field(description=(
        "User-declared conditions that end the whole task once confirmed with evidence. "
        "Do not include branch-local finish criteria or the time budget."
    ))
    time_budget: Annotated[FiniteFloat, Field(strict=True, ge=0)] | None = Field(description=(
        "Total elapsed seconds from the first accepted task. Revisions do not restart the clock. "
        "Use null for no deadline."
    ))


class AgentTeam(BaseModel):
    """Role allocations and collaboration notes requested for the task's Agent team."""

    roles: dict[RequiredText, list[AgentAllocation]]
    watchdog_interval_seconds: PositiveInt | None = Field(description=(
        "Seconds between Watchdog progress reviews. Use a positive interval when the Watchdog is enabled; "
        "null is allowed when the role is absent or paused."
    ))
    team_comments: list[str]


class TaskSubmission(BaseModel):
    """The task parsed by the Coordinator."""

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
    """One published task and the file that continues to identify it after later submissions."""

    revision_number: int
    revision_file_path: Path
    task_submission: TaskSubmission


@dataclass(frozen=True)
class TaskStop:
    """The latched terminal decision applied to a particular task revision."""

    cause: Literal["deadline", "condition"]
    reason: str
    revision_number: int
    evidence: str | None = None


def read_task_stop(session_directory: Path) -> TaskStop | None:
    """Read the decision for a session viewer, returning None until a task-wide stop is recorded."""
    try:
        contents = (session_directory / TASK_STOP_FILENAME).read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    return TaskStop(**json.loads(contents))


class Task:
    """Own the task's declaration history and terminal decision for one workflow run."""

    def __init__(self, session_directory: Path) -> None:
        """Create task history state for one new workflow session."""
        self.session_directory = session_directory
        self.task_revisions: list[TaskRevision] = []
        self.changed = asyncio.Event()
        self.submissions_closed = False
        self.started_at: float | None = None
        self.recorded_stop: TaskStop | None = None

    @property
    def current_task(self) -> TaskRevision | None:
        """Return the latest revision submitted during this workflow run."""
        return self.task_revisions[-1] if self.task_revisions else None

    @property
    def current_revision_file(self) -> Path:
        """Return the current task file for a team member starting a new turn."""
        revision = self.current_task
        assert revision is not None  # Team execution starts after task acceptance.
        return revision.revision_file_path.resolve()

    def notify_observers(self) -> None:
        """Wake all observers of the old state; the next change gets a fresh event."""
        self.changed.set()
        self.changed = asyncio.Event()

    async def wait_for_revision(self, after: TaskRevision | None = None) -> TaskRevision | None:
        """Return the latest revision not yet seen by this listener, or None when intake ends."""
        while not self.submissions_closed and not self.should_stop:
            revision = self.current_task
            if revision is not None and revision is not after:
                return revision
            await self.changed.wait()
        return None

    def close_submissions(self) -> None:
        """Close task intake and wake listeners before the workflow drains its workers."""
        if not self.submissions_closed:
            self.submissions_closed = True
            self.notify_observers()

    @property
    def deadline(self) -> float | None:
        revision = self.current_task
        if revision is None or (budget := revision.task_submission.constraints.time_budget) is None:
            return None
        assert self.started_at is not None
        return self.started_at + budget

    @property
    def stop_decision(self) -> TaskStop | None:
        """Return the terminal decision, checking the deadline before any new admission."""
        if self.recorded_stop is None and (deadline := self.deadline) is not None and monotonic() >= deadline:
            revision = self.current_task
            assert revision is not None
            budget = revision.task_submission.constraints.time_budget
            assert budget is not None
            self.record_stop(TaskStop(
                "deadline", f"Task time budget exhausted ({budget:g} seconds).", revision.revision_number,
            ))
        return self.recorded_stop

    @property
    def should_stop(self) -> bool:
        """Tell callers whether this task may still admit work."""
        return self.stop_decision is not None

    @property
    def stop_reason(self) -> str | None:
        """Explain the terminal decision to callers retiring work, if one has been made."""
        stop = self.stop_decision
        return stop.reason if stop is not None else None

    def confirm_stop_condition(self, revision: TaskRevision, condition: str, reason: str) -> bool:
        """Apply a Checker's evidence only to the current task's exact declared condition."""
        if (self.should_stop or revision is not self.current_task
                or condition not in revision.task_submission.constraints.stop_conditions or not reason.strip()):
            return False
        self.record_stop(TaskStop("condition", f"Confirmed task stop condition: {condition}", revision.revision_number, reason))
        return True

    def record_stop(self, stop: TaskStop) -> None:
        """Close admission and preserve the terminal reason for session viewers."""
        self.recorded_stop = stop
        self.notify_observers()
        write_private_text(self.session_directory / TASK_STOP_FILENAME, json.dumps(asdict(stop), indent=2) + "\n")

    async def wait_for_stop(self) -> TaskStop:
        """Wake the workflow supervisor at the current deadline or when a condition is confirmed."""
        while (stop := self.stop_decision) is None:
            changed = self.changed
            deadline = self.deadline
            try:
                async with asyncio.timeout(None if deadline is None else max(0, deadline - monotonic())):
                    await changed.wait()
            except TimeoutError:
                pass  # Re-read the latest deadline and latch its outcome only if it has elapsed.
        return stop

    def publish_task(self, task_submission: TaskSubmission) -> TaskRevision:
        """Persist a changed submission, or return the current revision on an identical replay."""
        if self.submissions_closed:
            raise ValueError("This workflow is no longer accepting task submissions.")
        if (reason := self.stop_reason) is not None:
            raise ValueError(reason)
        current = self.current_task
        if current is not None and current.task_submission == task_submission:
            return current
        revision = self.write_task_revision(len(self.task_revisions) + 1, task_submission)
        if self.started_at is None:
            self.started_at = monotonic()
        self.task_revisions.append(revision)
        self.notify_observers()
        return revision

    def write_task_revision(
        self, revision_number: int, task_submission: TaskSubmission
    ) -> TaskRevision:
        """Write one TaskRevision file for this workflow session."""
        self.session_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        destination = self.session_directory / f"task_revision_{revision_number}.json"
        destination.write_text(
            task_submission.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )
        return TaskRevision(
            revision_number=revision_number,
            revision_file_path=destination,
            task_submission=task_submission,
        )
