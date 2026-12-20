# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""`CuratorAgent` driving primary-source research, empirical distillation, and knowledge consolidation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from forersi.agent_runtimes.tool_mcp import register_agent_tool
from forersi.config import AgentConfig
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.knowledge_base import (
    KNOWLEDGE_KIND,
    META_KNOWLEDGE_KIND,
    knowledge_template_path,
)
from forersi.workflow_runtimes.task import TaskRevision
from forersi.workflow_runtimes.workgroup import Workgroup

from .tools import (
    CurationTurnDecision,
    commit_curation_turn,
    create_knowledge_batch,
)

if TYPE_CHECKING:
    from forersi.workflow_runtimes.knowledge_trees import KnowledgeTreeDiff

    from ...workflow import SidecarKnowledgeWorkflow

__all__ = ["CuratorAgent"]


class CuratorAgent(BaseAgent):
    """Stateful knowledge architect and primary-source researcher in `SidecarKnowledgeWorkflow`.

    `Curator` keeps a continuous conversation across `#0` inventory, thematic primary-source
    research (external repositories, PRs, papers, and `--reference` session records), and iterative
    `knowledge_base/` consolidation (`add` / `upgrade & merge` / `prune`) under
    `workspaces/<id>-<slug>/knowledge_base/` (rotating cleanly via an on-disk handoff card only at
    settled cycle boundaries on accumulated degradation) before independent blind `Checker` verification:

        `#0` snapshot formal target or cold-start `knowledge_base/` (`create_knowledge_batch`)
            --> branch thematic batch `workspaces/<id>-<slug>/knowledge_base/`
            --> inspect primary code/papers/`--reference` trajectories & edit `.md` + `index.md`
            --> `ask(CurationTurnDecision)` (`promote_batch` / `continue_curation` / `retire_batch` / `finish`)
    """

    role_name = "Curator"
    step_models = (CurationTurnDecision,)

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: SidecarKnowledgeWorkflow,
    ) -> None:
        """Bind batch creation and typed curation turn submission tools."""
        self.workflow = workflow
        self.active_candidate_id: str | None = None
        self.last_validated_diff: KnowledgeTreeDiff | None = None
        tools = [
            register_agent_tool(create_knowledge_batch, curator=self),
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.system_prompt = merge_prompts(
            [
                workflow.render_role_prompt("common/system.j2"),
                workflow.render_role_prompt(
                    "curator/system.j2",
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

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Attribute curation token spend to the active batch `#ID`."""
        cid = self.active_candidate_id or self.workflow.checkpoint.active_candidate_id
        return (cid,) if cid else ()

    async def run_curation_turn(
        self,
        revision: TaskRevision,
        *,
        wake_reasons: tuple[str, ...],
        feedback: str | None = None,
    ) -> CurationTurnDecision:
        """Execute one continuous curation turn to create, refine, promote, or finish knowledge batches."""
        self.active_candidate_id = self.workflow.checkpoint.active_candidate_id
        await self.workflow.ensure_fresh_report()
        pool_items: list[ExplorationItem] = self.workflow.exploration_pool.list()
        latest_mature = self.workflow.latest_mature_item()
        context = {
            "revision": revision.revision_number,
            "task_file": revision.revision_file_path.resolve(),
            "wake_reasons": wake_reasons,
            "feedback": feedback,
            "active_candidate_id": self.workflow.checkpoint.active_candidate_id,
            "sync_target_dir": self.workflow.checkpoint.sync_target_dir,
            "latest_mature": latest_mature,
            "latest_mature_kb_dir": (
                self.workflow.item_knowledge_dir(latest_mature)
                if latest_mature is not None
                else None
            ),
            "pool_items": pool_items,
            "workspaces_directory": self.workflow.workspaces_directory,
            "session_knowledge_dir": (self.workflow.session_directory / "knowledge_base").resolve(),
            "reference_sessions": self.workflow.reference_sessions,
            "stop_conditions": tuple(revision.task_submission.constraints.stop_conditions),
            "budget_status": self.workflow.task.budget_status(),
            "create_tool": create_knowledge_batch.__name__,
            "tool": CurationTurnDecision.tool_name,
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
                self.workflow.render_role_prompt("curator/curate.j2", context),
            ]
        )
        return await self.ask(
            prompt,
            CurationTurnDecision,
            step="curate_knowledge",
            validate=lambda item: commit_curation_turn(self, item),
            retry_prompt=(
                f"Resolve the validation issue above and submit your turn via `{CurationTurnDecision.tool_name}`."
            ),
        )
