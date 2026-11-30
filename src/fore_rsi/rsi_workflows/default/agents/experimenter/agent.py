# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Experimenter role executing approved experiment commands and reporting measured evidence.

The first resident `ExperimenterAgent` studies the task's deployment and measurement setup
and captures a `ForkSnapshot` for additional teammates; all resident Experimenters claim
resource units, run assigned commands without modifying checkouts, and submit `experiment_report.json`.
"""

from pathlib import Path
from typing import TYPE_CHECKING

from fore_rsi.agent_runtimes.tool_mcp import register_agent_tool
from fore_rsi.config import AgentConfig
from fore_rsi.rsi_workflows.default import PROMPTS_DIR
from fore_rsi.utils.prompt_renderer import merge_prompts, render_prompt
from fore_rsi.workflow_runtimes.base_agent import (
    AgentState,
    AgentTransientTurnError,
    BaseAgent,
    ExpectedToolCalls,
)
from fore_rsi.workflow_runtimes.experiment_report import (
    EXPERIMENT_REPORT_FILENAME,
    ExperimentReport,
)
from fore_rsi.workflow_runtimes.task import TaskRevision
from fore_rsi.workflow_runtimes.workgroup import Workgroup

from .tools import (
    list_experiments,
    set_experiment_resources,
    submit_experiment_report,
    track_experiment,
)

if TYPE_CHECKING:
    from ...workflow import DefaultWorkflow


class ExperimenterAgent(BaseAgent):
    """Execute assigned measurements concurrently in authorized resource shares and report outcomes.

    Session lifecycle managed by `ExperimentSubflow`:
        [first Experimenter]    `study_framework` --> `snapshot_fork_source` --> joins resident pool
        [resident Experimenter] `choose_resources`
            --> [loop: `run_experiment` | `check_experiments` | `reply_to_teammates`]
    """

    role_name = "Experimenter"
    resource_request_tools = ExpectedToolCalls(
        step="set_experiment_resources", tools=frozenset({set_experiment_resources.__name__}),
    )
    dispatch_tools = ExpectedToolCalls(
        step="run_experiment",
        tools=frozenset({track_experiment.__name__, submit_experiment_report.__name__}),
        require_all=False,
    )
    check_tools = ExpectedToolCalls(
        step="check_experiments",
        tools=frozenset({track_experiment.__name__, submit_experiment_report.__name__}),
        require_all=False,
    )

    def __init__(
        self, agent_name: str, workgroup: Workgroup, agent_config: AgentConfig, *, workflow: "DefaultWorkflow",
    ) -> None:
        """Bind resource-claim, background-tracking, status-query, and report MCP tools to `self`."""
        self.workflow = workflow
        self.choosing_for: TaskRevision | None = None
        self.allow_resource_changes = False
        self.turn_settled_ids: set[str] = set()
        tools = [
            register_agent_tool(tool, experimenter=self)
            for tool in (
                set_experiment_resources,
                track_experiment,
                list_experiments,
                submit_experiment_report,
            )
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.system_prompt = merge_prompts([
            render_prompt(PROMPTS_DIR / "common/system.j2"),
            (
                "You are the Experimenter. Keep each candidate checkout unchanged and measure only "
                "the exploration items assigned to you within your held resources. When an experiment "
                "runs beyond a brief command, launch it cleanly in the background with isolated devices, "
                "ports, and log files, then call `track_experiment` so your turn ends immediately and "
                "non-conflicting experiments can run in parallel. Use `list_experiments` to inspect "
                "active runs and `submit_experiment_report` to publish verified results."
            ),
        ])

    # ------------------------------------------------------------------
    # Seed study, resource selection, launch, and status-check turns
    # ------------------------------------------------------------------

    async def study_framework(self, task_file: Path) -> None:
        """Study the task's build, deployment, and benchmark scripts before snapshotting for teammates.

        Called once on the first resident Experimenter by `ExperimentSubflow.prepare_experiment_team`.
        """
        prompt = render_prompt(PROMPTS_DIR / "experimenter/study_framework.j2", {
            "task_file": task_file,
        })
        await self.run_unstructured_turn(prompt, step="study_framework")

    async def choose_resources(
        self, allocation_revision: TaskRevision, *, queued_record: Path | None,
    ) -> str | None:
        """Claim this member's resource unit share for `allocation_revision`; return `None` or blocker text.

        Called sequentially across resident Experimenters by `ExperimentSubflow.coordinate_resources`:
            render `choose_resources.j2` (inventory + prior teammate claims + optional queued item)
                --> `request_submission(set_experiment_resources)`
                +-- submitted       --> return `None`
                +-- missing/error   --> mark `FAILED` on transient error & return diagnostic blocker
        """
        team = self.workflow.experiments
        self.choosing_for = allocation_revision
        try:
            prompt = render_prompt(PROMPTS_DIR / "experimenter/choose_resources.j2", {
                "task_file": self.workflow.task.current_revision_file,
                "inventory": team.resource_units,
                "allocations": team.resource_assignments(),
                "queued_record": queued_record,
            })
            submitted = await self.request_submission(
                prompt,
                self.resource_request_tools,
                retry_prompt="Complete your choice using `set_experiment_resources`.",
            )
            return None if submitted else "No resource allocation was submitted."
        except AgentTransientTurnError as error:
            await self.set_state(AgentState.FAILED)
            return f"Resource selection interrupted: {error}"
        finally:
            self.choosing_for = None

    async def run_experiment(self, exploration_item_id: str, resource_grant: str) -> str | None:
        """Start, defer, or complete `exploration_item_id`; return `None` when settled or failure text.

        Called by `ExperimentSubflow.measure_exploration_item`.

        Execution and retry safety flow:
            [attempt 1: `run_experiment.j2`]
                +-- quick run finished           --> `submit_experiment_report(exploration_id)`
                +-- launched in background       --> `track_experiment(exploration_id, state="running", ...)`
                +-- held resources currently full -> `track_experiment(exploration_id, state="waiting_for_capacity", ...)`
                +-- target item still unsettled  --> retry prompt collects existing run/artifacts ONLY (never reruns!)
        """
        team = self.workflow.experiments
        self.turn_settled_ids = set()
        report_tool = submit_experiment_report.__name__
        track_tool = track_experiment.__name__
        exploration_pool = self.workflow.exploration_pool
        exploration_item = exploration_pool.get(exploration_item_id)
        report_path = exploration_pool.item_file(
            exploration_item_id, EXPERIMENT_REPORT_FILENAME, name=exploration_item.name,
        )
        ancestors = sorted(
            exploration_pool.ancestor_ids(exploration_item_id),
            key=lambda key: (0, int(key)) if key.isdecimal() else (1, key),
        )
        interrupted_run = team.interrupted_runs.get(exploration_item_id)
        resumed_interrupted = interrupted_run is not None
        interrupted_note = interrupted_run.note if interrupted_run is not None and interrupted_run.note else None
        current_prompt = render_prompt(PROMPTS_DIR / "experimenter/run_experiment.j2", {
            "task_file": self.workflow.task.current_revision_file,
            "exploration_item": exploration_item,
            "ancestor_ids": ancestors,
            "exploration_record_path": exploration_pool.exploration_record_path(
                exploration_item_id, name=exploration_item.name,
            ),
            "report_path": report_path,
            "resource_grant": resource_grant,
            "allocations": team.resource_assignments(),
            "active_experiments": team.describe_member_runs(self, exclude_id=exploration_item_id),
            "comparison_catalog": exploration_pool.comparison_catalog(),
            "resumed_interrupted": resumed_interrupted,
            "interrupted_note": interrupted_note,
            "tool": report_tool,
            "track_tool": track_tool,
        })

        # Invariant: Only the initial prompt may issue experiment commands; retry prompts inspect
        # existing processes/artifacts so an unsettled turn never double-launches hardware jobs.
        settle_only = (
            f"Settle item {exploration_item_id} without starting or repeating commands: "
            f"if its job is actively running in the background, register it with "
            f"`{track_tool}(exploration_id={exploration_item_id!r}, state='running', note=..., pid=..., check_after_seconds=...)`; "
            f"if you have not started it and your other active runs occupy the needed capacity, defer it with "
            f"`{track_tool}(exploration_id={exploration_item_id!r}, state='waiting_for_capacity', note=...)`; "
            f"otherwise write or correct `{report_path}` from existing artifacts only and call "
            f"`{report_tool}(exploration_id={exploration_item_id!r})`. Set resources_released only if reuse is confirmed safe."
        )
        limit = max(1, self.workflow_config.max_attempts)
        attempts_used = 0
        first_turn = True
        try:
            while attempts_used < limit:
                self.allow_resource_changes = first_turn
                first_turn = False
                submitted = await self.request_submission(
                    current_prompt,
                    self.dispatch_tools,
                    max_attempts=limit - attempts_used,
                    retry_prompt=settle_only,
                    is_step_complete=lambda: exploration_item_id in self.turn_settled_ids,
                )
                if exploration_item_id in self.turn_settled_ids:
                    return None
                attempts_used += self.step_tool_calls.attempt_number if self.step_tool_calls else 1
                if not submitted:
                    break
                current_prompt = settle_only
        except AgentTransientTurnError as error:
            await self.set_state(AgentState.FAILED)
            return f"Native turn did not settle: {error}"
        finally:
            self.allow_resource_changes = False
        return "Report or tracking submission attempts exhausted."

    async def check_experiments(self, due_ids: tuple[str, ...]) -> str | None:
        """Inspect due or exited background experiments and settle or refresh each one.

        Called by `ExperimentSubflow.check_member_experiments` when a tracked PID exits or
        `next_check_at` elapses.
        """
        team = self.workflow.experiments
        self.turn_settled_ids = set()
        all_runs = team.describe_member_runs(self)
        due_set = set(due_ids)
        due_runs = [entry for entry in all_runs if str(entry["exploration_id"]) in due_set]
        if not due_runs:
            return None
        other_active_runs = [entry for entry in all_runs if str(entry["exploration_id"]) not in due_set]
        report_tool = submit_experiment_report.__name__
        track_tool = track_experiment.__name__
        current_prompt = render_prompt(PROMPTS_DIR / "experimenter/check_experiments.j2", {
            "task_file": self.workflow.task.current_revision_file,
            "due_runs": due_runs,
            "other_active_runs": other_active_runs,
            "your_resources": list(team.member_resources.get(self) or ()),
            "allocations": team.resource_assignments(),
            "comparison_catalog": self.workflow.exploration_pool.comparison_catalog(),
            "tool": report_tool,
            "track_tool": track_tool,
        })

        limit = max(1, self.workflow_config.max_attempts)
        attempts_used = 0
        first_turn = True
        try:
            while attempts_used < limit:
                remaining = [
                    item_id
                    for item_id in due_ids
                    if item_id in team.running_experiments and item_id not in self.turn_settled_ids
                ]
                if not remaining:
                    return None
                previous_remaining = len(remaining)
                self.allow_resource_changes = first_turn
                first_turn = False
                retry_prompt = (
                    f"Account for due experiment(s) {remaining} without starting duplicate jobs: "
                    f"for each item, either write its `experiment_report.json` after verifying cleanup and call "
                    f"`{report_tool}(exploration_id=...)`, or refresh its live progress and next reminder with "
                    f"`{track_tool}(exploration_id=..., state='running', note=..., pid=..., check_after_seconds=...)`."
                )
                submitted = await self.request_submission(
                    current_prompt,
                    self.check_tools,
                    max_attempts=limit - attempts_used,
                    retry_prompt=retry_prompt,
                    is_step_complete=lambda: all(
                        item_id not in team.running_experiments or item_id in self.turn_settled_ids
                        for item_id in due_ids
                    ),
                )
                remaining = [
                    item_id
                    for item_id in due_ids
                    if item_id in team.running_experiments and item_id not in self.turn_settled_ids
                ]
                if not remaining:
                    return None
                if len(remaining) < previous_remaining:
                    attempts_used = 0
                else:
                    attempts_used += self.step_tool_calls.attempt_number if self.step_tool_calls else 1
                    if not submitted:
                        break
                current_prompt = (
                    f"Account for the remaining due experiment(s) {remaining} without starting duplicate jobs: "
                    f"for each item, either write its `experiment_report.json` after verifying cleanup and call "
                    f"`{report_tool}(exploration_id=...)`, or refresh its live progress and next reminder with "
                    f"`{track_tool}(exploration_id=..., state='running', note=..., pid=..., check_after_seconds=...)`."
                )
        except AgentTransientTurnError as error:
            await self.set_state(AgentState.FAILED)
            return f"Native status-check turn did not settle: {error}"
        finally:
            self.allow_resource_changes = False
        return "Experiment status-check attempts exhausted."

    async def reply_to_teammates(self) -> None:
        """Answer unread peer messages and coordinate unit handoffs without starting a measurement.

        Called by `ExperimentSubflow.handle_team_question` when `has_reply_request` is set.
        """
        self.allow_resource_changes = True
        try:
            await self.run_unstructured_turn(
                "Answer the pending teammate questions using `send_team_message`. Do not start an experiment. "
                "Coordinate resource changes with their owners; keep units pinned by your active background "
                "runs, and record your own full set with `set_experiment_resources` before confirming a "
                "release or using newly claimed units.",
                step="reply_to_teammates",
            )
        except AgentTransientTurnError:
            await self.set_state(AgentState.FAILED)
        finally:
            self.allow_resource_changes = False

    # ------------------------------------------------------------------
    # Wakeup hook and unsettled cleanup fallback
    # ------------------------------------------------------------------

    def on_reply_requested(self) -> None:
        """Wake `ExperimentSubflow` when a teammate sends a message requesting a reply."""
        self.workflow.experiments.dispatch_requested.set()

    def unsettled_report(self, reason: str) -> ExperimentReport:
        """Return an `ExperimentReport` with `resources_released=False` for an unsettled measurement."""
        return ExperimentReport(
            f"No experiment report was received.\n\n{reason}\nResource cleanup is unconfirmed.",
            "No report",
            resources_released=False,
        )
