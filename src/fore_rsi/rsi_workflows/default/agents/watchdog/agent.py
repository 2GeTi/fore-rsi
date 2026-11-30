# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Watchdog role auditing exploration records and native transcripts on a periodic schedule.

`WatchdogAgent` observes `ExplorationPool` snapshots and live/retired agent transcript
files without controlling workflow dispatch, alerting peers via `send_team_message` and
publishing Markdown audit reports to `WatchdogReports`.
"""

from pathlib import Path
from typing import TYPE_CHECKING

from mcp.server.mcpserver.exceptions import ToolError

from fore_rsi.agent_runtimes.tool_mcp import register_agent_tool
from fore_rsi.config import AgentConfig
from fore_rsi.rsi_workflows.default import PROMPTS_DIR
from fore_rsi.utils.prompt_renderer import merge_prompts, render_prompt
from fore_rsi.workflow_runtimes.base_agent import BaseAgent, ExpectedToolCalls
from fore_rsi.workflow_runtimes.task import TaskRevision
from fore_rsi.workflow_runtimes.watchdog_reports import WatchdogReports
from fore_rsi.workflow_runtimes.workgroup import Workgroup

from .tools import submit_watchdog_report

if TYPE_CHECKING:
    from ...workflow import DefaultWorkflow


class WatchdogAgent(BaseAgent):
    """Audit session progress against task constraints and publish timestamped Markdown reviews."""

    role_name = "Watchdog"
    review_tools = ExpectedToolCalls("review_workflow", frozenset({submit_watchdog_report.__name__}))

    def __init__(
        self, agent_name: str, workgroup: Workgroup, agent_config: AgentConfig, *, workflow: "DefaultWorkflow",
    ) -> None:
        """Bind `submit_watchdog_report` and session `WatchdogReports` store to `self`."""
        self.workflow = workflow
        self.reports = WatchdogReports(workflow.session_directory)
        self.review_number = 0
        self.review_directory: Path
        self.review_revision: TaskRevision | None = None
        tool = register_agent_tool(submit_watchdog_report, watchdog=self)
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=[tool])
        self.system_prompt = merge_prompts([
            render_prompt(PROMPTS_DIR / "common/system.j2"),
            render_prompt(PROMPTS_DIR / "watchdog/system.j2"),
        ])

    async def review_progress(self, revision: TaskRevision) -> bool:
        """Create a fresh review directory, prompt `watchdog/review.j2`, and await report publication.

        Called by `run_watchdog_subflow` when `watchdog_interval_seconds` elapses.

        Review turn flow:
            `reports.start_review` --> index transcript paths (`conversation_records`)
                --> render `watchdog/review.j2` --> `request_submission(submit_watchdog_report)`
                +-- report published --> return True
                +-- retries left     --> prompt to finish report without resending reminders
        """
        self.review_number += 1
        self.review_directory = self.reports.start_review(self.agent_name, self.review_number)
        prompt = render_prompt(PROMPTS_DIR / "watchdog/review.j2", {
            "revision": revision.revision_number,
            "task_file": revision.revision_file_path.resolve(),
            "pool": self.workflow.exploration_pool,
            "members": self.conversation_records(),
            "reports": self.reports.list(),
            "review_directory": self.review_directory,
            "tool": submit_watchdog_report.__name__,
        })
        self.review_revision = revision
        try:
            return await self.request_submission(
                prompt,
                self.review_tools,
                retry_prompt=(
                    f"Finish the Markdown report under `{self.review_directory}` and submit its absolute path with "
                    f"`{submit_watchdog_report.__name__}`. Do not resend reminders already delivered."
                ),
            )
        finally:
            self.review_revision = None

    async def live_teammates(self) -> dict[str, BaseAgent]:
        """Resolve live recipients for `send_team_message`, blocking reminders if the task revision changed.

        Invariant: Prevents the Watchdog from nudging teammates based on constraints from a
        superseded `TaskRevision` when the Coordinator updates the task mid-audit.
        """
        revision = self.review_revision
        teammates = await super().live_teammates()
        if revision is not None and self.workflow.task.current_task is not revision:
            raise ToolError(
                "The task changed during this review. Submit your report for the reviewed revision without reminders."
            )
        return teammates

    def conversation_records(self) -> dict[str, tuple[str, tuple[Path, ...]]]:
        """Index `{full_member_name: (state_label, transcript_file_paths)}` across active and retired groups."""
        records: dict[str, tuple[str, tuple[Path, ...]]] = {}
        for group in self.workflow.workgroups.values():
            for name, paths in group.retired_records.items():
                prior_state, prior_paths = records.get(name, ("retired", ()))
                merged = tuple(
                    dict.fromkeys((*prior_paths, *(path for path in paths if path.is_file())))
                )
                records[name] = (prior_state, merged)
            for member in group.agents.values():
                name = member.get_full_name()
                _, prior_paths = records.get(name, ("retired", ()))
                merged = tuple(
                    dict.fromkeys((*prior_paths, *member.agent_runtime.conversation_files()))
                )
                records[name] = (member.state.value, merged)
        return records
