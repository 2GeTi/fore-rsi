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
from fore_rsi.utils.prompt_renderer import merge_prompts
from fore_rsi.workflow_runtimes.base_agent import BaseAgent, ExpectedToolCalls
from fore_rsi.workflow_runtimes.knowledge_base import record_knowledge_entry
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
        self.review_path: Path
        self.review_revision: TaskRevision | None = None
        tools = [
            register_agent_tool(submit_watchdog_report, watchdog=self),
            register_agent_tool(record_knowledge_entry, knowledge_base=workflow.knowledge_base),
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.system_prompt = merge_prompts([
            workflow.render_role_prompt("common/system.j2"),
            workflow.render_role_prompt("watchdog/system.j2"),
        ])

    async def study_framework(self, task_file: Path) -> None:
        """Study the task, knowledge base, codebase, and evaluation harness from Watchdog's oversight perspective.

        Called once per Watchdog session by `run_watchdog_subflow` when `self.needs_seed_study`
        is `True` (persisted via `mark_seed_study_completed()` so resumed sessions skip repeating it).
        """
        prompt = merge_prompts([
            self.workflow.render_role_prompt("common/user.j2"),
            self.workflow.render_role_prompt(
                "watchdog/study_framework.j2",
                {
                    "task_file": task_file,
                    "shared_cache": self.workflow.shared_cache,
                },
            ),
        ])
        await self.run_unstructured_turn(prompt, step="study_framework")

    async def review_progress(
        self,
        revision: TaskRevision,
        *,
        wake_reasons: tuple[str, ...] = (),
    ) -> bool:
        """Allocate `<session>/watchdog/<agent>-review-<n>.md`, prompt `watchdog/review.j2`, and await publication.

        Called by `run_watchdog_subflow` when `watchdog_interval_seconds` elapses or an anomaly
        wake triggers an early inspection.

        Review turn flow:
            `reports.start_review` --> index transcript paths (`conversation_records`)
                --> render `watchdog/review.j2` (with any `wake_reasons`) --> `request_submission(submit_watchdog_report)`
                +-- report published --> return True
                +-- retries left     --> prompt to finish report without resending reminders
        """
        self.review_number += 1
        self.review_path = self.reports.start_review(self.agent_name, self.review_number)
        await self.workflow.ensure_fresh_report()
        usage = self.workflow.flush_usage(
            active_seconds=self.workflow.task.elapsed_seconds,
            items=self.workflow.exploration_pool.list(),
        )
        prompt = self.workflow.render_role_prompt("watchdog/review.j2", {
            "revision": revision.revision_number,
            "task_file": revision.revision_file_path.resolve(),
            "wake_reasons": wake_reasons,
            "pool": self.workflow.exploration_pool,
            "experiment_runtime": self.workflow.experiments.watchdog_snapshot(),
            "usage_summary": {
                "total": usage.total.to_dict(),
                "by_role": {role: u.to_dict() for role, u in usage.by_role.items()},
                "by_model": {model: u.to_dict() for model, u in usage.by_model.items()},
                "unpriced_models": list(usage.unpriced_models),
                "active_seconds": round(usage.active_seconds, 1) if usage.active_seconds else 0,
                "experiment_seconds": usage.experiment_seconds,
                "experiment_unit_seconds": usage.experiment_unit_seconds,
            },
            "members": self.conversation_records(),
            "reports": self.reports.list(),
            "review_path": self.review_path,
            "tool": submit_watchdog_report.__name__,
        })
        self.review_revision = revision
        try:
            return await self.request_submission(
                prompt,
                self.review_tools,
                retry_prompt=(
                    f"Finish the Markdown report at `{self.review_path}` and submit its absolute path with "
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
