# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Independent blind `CheckerAgent` verifying high-impact `Auditor` interventions before commit."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from forersi.config import AgentConfig
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.knowledge_trees import KnowledgeTreeDiff
from forersi.workflow_runtimes.task import TaskRevision
from forersi.workflow_runtimes.workgroup import Workgroup

from ..auditor.tools import WatchdogAuditDecision
from .tools import InterventionCheckDecision, validate_intervention_check

if TYPE_CHECKING:
    from ...workflow import SidecarWatchdogWorkflow

__all__ = ["CheckerAgent"]


class CheckerAgent(BaseAgent):
    """Independent blind auditor gating high-impact `Auditor` interventions (`action='intervene'`).

    `Checker` resets its conversation before every intervention review (`reset_conversation`) so
    overstated `knowledge_base/` impossibility claims, false-positive measurement invalidations,
    premature experiment cancellations, or unbalanced quota changes are blocked before they touch
    the live target session.
    """

    role_name = "Checker"
    step_models = (InterventionCheckDecision,)

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: SidecarWatchdogWorkflow,
    ) -> None:
        """Pre-declare `InterventionCheckDecision` and render Checker instructions."""
        self.workflow = workflow
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow)
        self.system_prompt = merge_prompts(
            [
                workflow.render_role_prompt("common/system.j2"),
                workflow.render_role_prompt(
                    "checker/system.j2",
                    {"role_name": self.role_name},
                ),
            ]
        )

    async def review_intervention(
        self,
        *,
        revision: TaskRevision,
        target_session_dir: Path,
        draft_report_path: Path,
        decision: WatchdogAuditDecision,
        staged_kb_dir: Path | None,
        target_kb_dir: Path | None,
        tree_diff: KnowledgeTreeDiff | None,
        target_context: dict[str, object],
    ) -> InterventionCheckDecision:
        """Run a fresh-context blind audit on `decision` (`action='intervene'`)."""
        await self.agent_runtime.reset_conversation()
        context = {
            "revision": revision.revision_number,
            "task_file": revision.revision_file_path.resolve(),
            "target_session_dir": target_session_dir.resolve(),
            "draft_report_path": draft_report_path.resolve(),
            "decision": decision.model_dump(mode="json", exclude_none=True),
            "staged_kb_dir": staged_kb_dir.resolve() if staged_kb_dir is not None else None,
            "target_kb_dir": target_kb_dir.resolve() if target_kb_dir is not None else None,
            "tree_diff": tree_diff,
            "target_context": target_context,
            "tool": InterventionCheckDecision.tool_name,
        }
        prompt = merge_prompts(
            [
                self.workflow.render_role_prompt(
                    "common/user.j2",
                    {
                        "viewer_workgroup": self.workgroup.workgroup_name,
                        "viewer_member": self.get_full_name(),
                        "include_shared_messages": False,
                    },
                ),
                self.workflow.render_role_prompt("checker/check_intervention.j2", context),
            ]
        )
        return await self.ask(
            prompt,
            InterventionCheckDecision,
            step="check_watchdog_intervention",
            validate=lambda item: validate_intervention_check(
                staged_kb_dir=staged_kb_dir,
                decision=item,
            ),
            retry_prompt=(
                f"Complete your independent intervention audit and submit via `{InterventionCheckDecision.tool_name}`."
            ),
        )
