# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Continuous warm `AuditorAgent` monitoring session telemetry and staging blind-checked interventions."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from forersi.agent_runtimes.tool_mcp import register_agent_tool
from forersi.config import AgentConfig
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.knowledge_base import (
    KNOWLEDGE_KIND,
    META_KNOWLEDGE_KIND,
    knowledge_template_path,
)
from forersi.workflow_runtimes.knowledge_trees import KnowledgeTreeDiff
from forersi.workflow_runtimes.session_monitor import (
    SessionSnapshot,
    build_monitored_session_context,
)
from forersi.workflow_runtimes.task import TaskRevision
from forersi.workflow_runtimes.watchdog_reports import WatchdogReports
from forersi.workflow_runtimes.workgroup import Workgroup

from .tools import (
    WatchdogAuditDecision,
    commit_watchdog_audit,
    stage_knowledge_intervention,
)

if TYPE_CHECKING:
    from ...workflow import SidecarWatchdogWorkflow

__all__ = ["AuditorAgent"]


class AuditorAgent(BaseAgent):
    """Stateful oversight lead diagnosing bottlenecks, steering peers, and staging verified repairs.

    `Auditor` maintains one continuous auto-compacted conversation across the session's lifetime:
    - Observational pulses (`action='observe'`) publish `<target_session>/watchdog/<agent>-review-<n>.md`
      and deliver low-impact peer `nudges` in 1 turn without waking `Checker`.
    - High-impact interventions (`action='intervene'` — staged `knowledge_base/` edits, measurement
      invalidations, queued experiment cancellations, quota/resource rebalancing, or stagnation
      `requested_directions`) route through blind cross-family `Checker` verification before commit.
    """

    role_name = "Auditor"
    step_models = (WatchdogAuditDecision,)

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: SidecarWatchdogWorkflow,
    ) -> None:
        """Bind `stage_knowledge_intervention` and `WatchdogAuditDecision` tools and render prompt."""
        self.workflow = workflow
        self.review_number = workflow.checkpoint.review_number
        self.current_draft_report_path: Path | None = None
        self.last_validated_diff: KnowledgeTreeDiff | None = None
        tools = [
            register_agent_tool(stage_knowledge_intervention, auditor=self),
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.refresh_system_prompt()

    def refresh_system_prompt(self) -> None:
        """Render or refresh `Auditor` system instructions against active prompt directories."""
        self.update_system_prompt(
            merge_prompts(
                [
                    self.workflow.render_role_prompt("common/system.j2"),
                    self.workflow.render_role_prompt(
                        "auditor/system.j2",
                        {
                            "role_name": self.role_name,
                            "domain_template_path": knowledge_template_path(
                                KNOWLEDGE_KIND, language="en"
                            ),
                            "meta_template_path": knowledge_template_path(
                                META_KNOWLEDGE_KIND, language="en"
                            ),
                        },
                    ),
                ]
            )
        )

    async def run_audit_turn(
        self,
        revision: TaskRevision,
        *,
        target_session_dir: Path,
        wake_reasons: tuple[str, ...],
        target_snapshot: SessionSnapshot | None,
        feedback: str | None = None,
    ) -> tuple[WatchdogAuditDecision, Path, dict[str, object]]:
        """Execute one `Auditor` review turn and return `(decision, draft_report_path, target_context)`."""
        self.review_number = self.workflow.checkpoint.review_number + 1
        draft_report_path = WatchdogReports(self.workflow.session_directory).start_review(
            self.agent_name,
            self.review_number,
        )
        self.current_draft_report_path = draft_report_path
        target_context = (
            build_monitored_session_context(
                target_session_dir.parent,
                str(target_session_dir),
            )
            or {}
        )
        parent = self.workflow.attached_parent
        target_task_file = revision.revision_file_path.resolve()
        live_queues: dict[str, object] = {}
        if parent is not None:
            if parent.task.current_task is not None:
                target_task_file = parent.task.current_task.revision_file_path.resolve()
            exp_subflow = getattr(parent, "experiments", None)
            if exp_subflow is not None and hasattr(exp_subflow, "entries"):
                live_queues["experiment_entries"] = [
                    {
                        "item_id": cid,
                        "phase": entry.phase,
                        "leased_units": list(entry.leased_units),
                    }
                    for cid, entry in exp_subflow.entries.items()
                ]
            expl_subflow = getattr(parent, "exploration", None)
            if expl_subflow is not None:
                live_queues["settled_candidates_total"] = getattr(
                    expl_subflow, "settled_candidates_total", 0
                )
                live_queues["unpromoted_settled_streak"] = getattr(
                    expl_subflow, "unpromoted_settled_streak", 0
                )
                live_queues["ready_to_conclude"] = list(
                    getattr(expl_subflow, "ready_to_conclude", ())
                )

        context = {
            "revision": revision.revision_number,
            "task_file": target_task_file,
            "review_number": self.review_number,
            "draft_report_path": draft_report_path.resolve(),
            "target_session_dir": target_session_dir.resolve(),
            "is_attached": parent is not None,
            "wake_reasons": wake_reasons,
            "target_snapshot": target_snapshot.to_dict() if target_snapshot else None,
            "target_context": target_context,
            "live_queues": live_queues,
            "active_staged_candidate_id": self.workflow.checkpoint.active_candidate_id,
            "staged_items": self.workflow.exploration_pool.list(),
            "feedback": feedback,
            "stage_tool": stage_knowledge_intervention.__name__,
            "tool": WatchdogAuditDecision.tool_name,
        }
        prompt = merge_prompts(
            [
                self.workflow.render_role_prompt(
                    "common/user.j2",
                    {
                        "viewer_workgroup": self.workgroup.workgroup_name,
                        "viewer_member": self.get_full_name(),
                    },
                ),
                self.workflow.render_role_prompt("auditor/review.j2", context),
            ]
        )
        decision = await self.ask(
            prompt,
            WatchdogAuditDecision,
            step=f"watchdog_review_{self.review_number}",
            validate=lambda item: commit_watchdog_audit(self, item),
            retry_prompt=(
                f"Write your review to `{draft_report_path}` and submit via `{WatchdogAuditDecision.tool_name}`."
            ),
        )
        self.workflow.checkpoint.review_number = self.review_number
        return decision, draft_report_path, target_context
