# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Watchdog role auditing exploration records, transcripts, and session knowledge on a schedule.

`WatchdogAgent` observes `ExplorationPool` snapshots and live/retired agent transcript files
from an objective cross-branch perspective, curating verified domain `knowledge/` and team
`meta-knowledge/` entries and publishing diagnostic Markdown reviews to `WatchdogReports`.
"""

from pathlib import Path
from typing import TYPE_CHECKING

from forersi.agent_runtimes.tool_mcp import register_agent_tool
from forersi.config import AgentConfig
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.agent_scheduler import infer_model_tier
from forersi.workflow_runtimes.base_agent import BaseAgent, ExpectedToolCalls
from forersi.workflow_runtimes.knowledge_base import (
    record_knowledge_entry,
    remove_knowledge_entry,
)
from forersi.workflow_runtimes.task import TaskRevision
from forersi.workflow_runtimes.trajectory_digest import inspect_session_trajectories
from forersi.workflow_runtimes.watchdog_reports import WatchdogReports
from forersi.workflow_runtimes.workgroup import Workgroup

from ...subflows.experiment_leases import watchdog_snapshot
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
            register_agent_tool(remove_knowledge_entry, knowledge_base=workflow.knowledge_base),
            register_agent_tool(inspect_session_trajectories, caller=self),
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.system_prompt = merge_prompts([
            workflow.render_role_prompt("common/system.j2"),
            workflow.render_role_prompt("watchdog/system.j2"),
        ])

    async def review_progress(
        self,
        revision: TaskRevision,
        *,
        wake_reasons: tuple[str, ...] = (),
        shard_focus: str | None = None,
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
        default_harness = self.workflow.config.harness_or_default
        role_quotas_snapshot: dict[str, int | str] = {}
        role_allocations_snapshot: dict[str, list[dict[str, object]]] = {}
        for role_name, allocs in revision.task_submission.agent_team.roles.items():
            if any(alloc.quota == "unlimited" for alloc in allocs):
                role_quotas_snapshot[role_name] = "unlimited"
            else:
                role_quotas_snapshot[role_name] = sum(int(alloc.quota) for alloc in allocs)
            role_allocations_snapshot[role_name] = [
                {
                    "harness": alloc.harness or default_harness,
                    "model": alloc.model or "default",
                    "effort": alloc.effort,
                    "tier": infer_model_tier(
                        alloc.harness or default_harness,
                        alloc.model,
                        alloc.effort,
                        alloc.tier,
                    ),
                    "quota": alloc.quota,
                }
                for alloc in allocs
            ]
        prompt = self.workflow.render_role_prompt("watchdog/review.j2", {
            "revision": revision.revision_number,
            "task_file": revision.revision_file_path.resolve(),
            "wake_reasons": wake_reasons,
            "shard_focus": shard_focus,
            "pool": self.workflow.exploration_pool,
            "comparison_catalog": self.workflow.exploration_pool.comparison_catalog(),
            "team_configuration": {
                "role_quotas": role_quotas_snapshot,
                "role_allocations": role_allocations_snapshot,
                "experiment_resource_units": dict(self.workflow.experiments.resource_units),
            },
            "experiment_runtime": watchdog_snapshot(self.workflow.experiments),
            "budget_status": self.workflow.task.budget_status(),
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
