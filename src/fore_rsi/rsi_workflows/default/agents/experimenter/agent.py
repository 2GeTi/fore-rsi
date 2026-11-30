# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Experimenter role executing approved experiment commands and reporting measured evidence.

The first resident `ExperimenterAgent` studies the task's deployment and measurement setup
and captures a `ForkSnapshot` for additional teammates; all resident Experimenters claim
resource units, run assigned commands without modifying checkouts, and submit `experiment_report.json`.
"""

from dataclasses import replace
from pathlib import Path
from subprocess import CalledProcessError
from typing import TYPE_CHECKING

import httpx2
from websockets.exceptions import ConnectionClosed

from fore_rsi.agent_runtimes.tool_mcp import register_agent_tool
from fore_rsi.config import AgentConfig
from fore_rsi.rsi_workflows.default import PROMPTS_DIR
from fore_rsi.utils.prompt_renderer import merge_prompts, render_prompt
from fore_rsi.workflow_runtimes.base_agent import (
    AgentState,
    BaseAgent,
    ExpectedToolCalls,
)
from fore_rsi.workflow_runtimes.experiment_report import (
    EXPERIMENT_REPORT_FILENAME,
    ExperimentReport,
)
from fore_rsi.workflow_runtimes.task import TaskRevision
from fore_rsi.workflow_runtimes.workgroup import Workgroup

from .tools import set_experiment_resources, submit_experiment_report

if TYPE_CHECKING:
    from ...workflow import DefaultWorkflow


NATIVE_TURN_ERRORS = (RuntimeError, OSError, CalledProcessError, httpx2.HTTPError, ConnectionClosed)


class ExperimenterAgent(BaseAgent):
    """Execute assigned measurements in authorized resource shares and report observed outcomes.

    Session lifecycle managed by `ExperimentSubflow`:
        [first Experimenter]    `study_framework` --> `snapshot_fork_source` --> joins resident pool
        [resident Experimenter] `choose_resources` --> [loop: `run_experiment` | `reply_to_teammates`]
    """

    role_name = "Experimenter"
    resource_request_tools = ExpectedToolCalls(
        step="set_experiment_resources", tools=frozenset({set_experiment_resources.__name__}),
    )
    report_tools = ExpectedToolCalls(step="run_experiment", tools=frozenset({submit_experiment_report.__name__}))

    def __init__(
        self, agent_name: str, workgroup: Workgroup, agent_config: AgentConfig, *, workflow: "DefaultWorkflow",
    ) -> None:
        """Bind `set_experiment_resources` and `submit_experiment_report` MCP tools to `self`."""
        self.workflow = workflow
        self.choosing_for: TaskRevision | None = None
        self.report: ExperimentReport | None = None
        tools = [
            register_agent_tool(tool, experimenter=self)
            for tool in (
                set_experiment_resources,
                submit_experiment_report,
            )
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.system_prompt = merge_prompts([
            render_prompt(PROMPTS_DIR / "common/system.j2"),
            (
                "You are the Experimenter. Keep the candidate unchanged and measure only the exploration item "
                "assigned to you. Use the task's authorized environment and report what actually happened."
            ),
        ])

    # ------------------------------------------------------------------
    # Seed study, resource selection, and measurement turns
    # ------------------------------------------------------------------

    async def study_framework(self, task_file: Path) -> None:
        """Study the task's build, deployment, and benchmark scripts before snapshotting for teammates.

        Called once on the first resident Experimenter by `ExperimentSubflow.prepare_experiment_team`.
        """
        await self.send_message(render_prompt(PROMPTS_DIR / "experimenter/study_framework.j2", {
            "task_file": task_file,
        }))
        await self.wait_for_settle()

    async def choose_resources(
        self, allocation_revision: TaskRevision, *, queued_record: Path | None,
    ) -> str | None:
        """Claim this member's resource unit share for `allocation_revision`; return `None` or blocker text.

        Called sequentially across resident Experimenters by `ExperimentSubflow.coordinate_resources`:
            render `choose_resources.j2` (inventory + prior teammate claims + optional queued item)
                --> `request_submission(set_experiment_resources)`
                +-- submitted       --> return `None`
                +-- missing/error   --> mark `FAILED` on native error & return diagnostic blocker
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
        except NATIVE_TURN_ERRORS as error:
            await self.set_state(AgentState.FAILED)
            return f"Resource selection interrupted: {error}"
        finally:
            self.choosing_for = None

    async def run_experiment(self, exploration_item_id: str, resource_grant: str) -> ExperimentReport:
        """Run approved commands for `exploration_item_id` and return its `ExperimentReport`.

        Called by `ExperimentSubflow.measure_exploration_item`.

        Execution and retry safety flow:
            [attempt 1: `run_experiment.j2`] --> execute approved commands & write `experiment_report.json`
                +-- `submit_experiment_report` called --> return validated `ExperimentReport`
                +-- missing report, retries left      --> prompt for existing artifacts ONLY (never rerun!)
                +-- attempts exhausted / turn error   --> `unsettled_report` (`resources_released=False`)
        """
        self.report = None
        tool = submit_experiment_report.__name__
        exploration_pool = self.workflow.exploration_pool
        exploration_item = exploration_pool.get(exploration_item_id)
        report_path = exploration_pool.item_file(
            exploration_item_id, EXPERIMENT_REPORT_FILENAME, name=exploration_item.name,
        )
        ancestors = sorted(
            exploration_pool.ancestor_ids(exploration_item_id),
            key=lambda key: (0, int(key)) if key.isdecimal() else (1, key),
        )
        resumed_interrupted = (
            exploration_item_id in self.workflow.experiments.interrupted_experiments
        )
        prompt = render_prompt(PROMPTS_DIR / "experimenter/run_experiment.j2", {
            "task_file": self.workflow.task.current_revision_file,
            "exploration_item": exploration_item,
            "ancestor_ids": ancestors,
            "exploration_record_path": exploration_pool.exploration_record_path(
                exploration_item_id, name=exploration_item.name,
            ),
            "report_path": report_path,
            "resource_grant": resource_grant,
            "allocations": self.workflow.experiments.resource_assignments(),
            "comparison_catalog": exploration_pool.comparison_catalog(),
            "resumed_interrupted": resumed_interrupted,
            "tool": tool,
        })

        # Invariant: Only the initial prompt may issue experiment commands; retry prompts collect
        # existing logs/artifacts so an interrupted submission never double-launches hardware jobs.
        report_only = (
            f"Write or correct `{report_path}` for item {exploration_item_id}, then call `{tool}` without arguments. "
            "Do not start or repeat the measurement. Use only evidence from the existing job or artifacts; "
            "if the outcome or cleanup is unknown, say so. Set resources_released only if reuse is confirmed safe."
        )
        try:
            submitted = await self.request_submission(prompt, self.report_tools, retry_prompt=report_only)
        except NATIVE_TURN_ERRORS as error:
            # Preserve any `self.report` already recorded via MCP before the native CLI errored out.
            await self.set_state(AgentState.FAILED)
            return self.unsettled_report(f"Native turn did not settle: {error}")
        if submitted:
            assert self.report is not None
            return self.report
        return self.unsettled_report("Report submission attempts exhausted.")

    async def reply_to_teammates(self) -> None:
        """Answer unread peer messages and coordinate unit handoffs without starting a measurement.

        Called by `ExperimentSubflow.handle_team_question` when `has_reply_request` is set.
        """
        try:
            await self.send_message(
                "Answer the pending teammate questions using `send_team_message`. Do not start an experiment. "
                "Coordinate resource changes with their owners; record your own full set with "
                "`set_experiment_resources` before confirming a release or using newly claimed units."
            )
            await self.wait_for_settle()
        except NATIVE_TURN_ERRORS:
            await self.set_state(AgentState.FAILED)

    # ------------------------------------------------------------------
    # Wakeup hook and unsettled cleanup fallback
    # ------------------------------------------------------------------

    def on_reply_requested(self) -> None:
        """Wake `ExperimentSubflow` when a teammate sends a message requesting a reply."""
        self.workflow.experiments.dispatch_requested.set()

    def unsettled_report(self, reason: str) -> ExperimentReport:
        """Return an `ExperimentReport` with `resources_released=False`, preserving any partial metrics."""
        report = self.report or ExperimentReport(
            "No experiment report was received.", "No report", resources_released=False,
        )
        return replace(
            report,
            text=f"{report.text}\n\n{reason}\nResource cleanup is unconfirmed.",
            resources_released=False,
        )
