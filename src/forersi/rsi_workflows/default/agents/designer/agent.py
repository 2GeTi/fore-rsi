# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""`DesignerAgent` authoring cold-start `v1` and iterative candidate workflow directories."""

from __future__ import annotations

from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.agent_runtimes.tool_mcp import register_agent_tool
from forersi.config import AgentConfig
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent, ExpectedToolCalls
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.knowledge_base import (
    record_knowledge_entry,
    remove_knowledge_entry,
)
from forersi.workflow_runtimes.task import TaskRevision
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflow_runtimes.workspace_provisioning import read_bounded_markdown

from ...inner_session import build_compact_inner_forensics
from .tools import DesignerSubmission, submit_workflow_candidate

if TYPE_CHECKING:
    from ...checkpoint import DesignOrder
    from ...workflow import DefaultRsiWorkflow

__all__ = ["DesignerAgent"]


class DesignerAgent(BaseAgent):
    """Lead workflow designer authoring cold-start `v1` and iterative candidate workflow directories.

    `Designer` uses native shell and file tools to inspect inner transcripts/code, copy or create
    isolated candidate directories under `<session>/workspaces/`, edit Python hooks/prompts/KB
    entries, and run `forersi.preflight_workflow_directory`, binding only one workflow submission
    MCP tool (`submit_workflow_candidate`) alongside knowledge-base tools:

        receive `DesignOrder` (`D1..Dn`) from `Supervisor`
            --> inspect cited primary inner artifacts, `shared/workflow_profile.md`, & KB directly
            --> trace live upstream callers, downstream consumers, & symmetric paths
            --> copy parent workflow (or author cold-start `v1`) under `workspaces/` via Bash & file tools
            --> run `<5s` `forersi.preflight_workflow_directory` (`ruff`, templates, overlay, replay)
            --> `submit_workflow_candidate` (registers/updates `#ID`, archives `archive/rev-<k>/` + `workspace.patch`)
            --> `Supervisor` pre-cut-in review (`review_workflow_candidate`)
    """

    role_name = "Designer"
    design_tools = ExpectedToolCalls(
        step="design_workflow",
        tools=frozenset({submit_workflow_candidate.__name__}),
    )

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: DefaultRsiWorkflow,
    ) -> None:
        """Bind `submit_workflow_candidate` and knowledge-base MCP tools."""
        self.workflow = workflow
        self.active_order_id: str | None = None
        self.active_candidate_id: str | None = None
        self.last_submission: DesignerSubmission | None = None
        tools = [
            register_agent_tool(submit_workflow_candidate, designer=self),
            register_agent_tool(record_knowledge_entry, knowledge_base=workflow.knowledge_base),
            register_agent_tool(remove_knowledge_entry, knowledge_base=workflow.knowledge_base),
            *workflow.extra_role_tools(self),
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.system_prompt = merge_prompts(
            [
                workflow.render_role_prompt("common/system.j2"),
                workflow.render_role_prompt(
                    "designer/system.j2",
                    {"role_name": self.role_name},
                ),
            ]
        )

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Attribute `Designer` authoring token spend directly to the active candidate `#ID`."""
        return (self.active_candidate_id,) if self.active_candidate_id else ()

    async def run_design_turn(
        self,
        revision: TaskRevision,
        *,
        order: DesignOrder,
        review_feedback: str | None = None,
    ) -> DesignerSubmission:
        """Execute one workflow-design or `Supervisor`-rework turn on `Designer`'s warm conversation."""
        reset_limit = (
            self.workflow.role_conversation_reset_tokens(self.role_name, continuous=True)
            or BaseAgent.CONTINUOUS_CONVERSATION_RESET_TOKENS
        )
        await self.reset_conversation_if_bloated(max_prompt_tokens=reset_limit, continuous=True)
        self.active_order_id = order.order_id
        self.active_candidate_id = order.candidate_id
        self.last_submission = None

        existing_candidate: ExplorationItem | None = None
        archive_dir: Path | None = None
        if order.candidate_id:
            with suppress(FileNotFoundError):
                existing_candidate = self.workflow.exploration_pool.get(order.candidate_id)
                archive_dir = (
                    self.workflow.exploration_pool.item_directory(
                        order.candidate_id, existing_candidate.name
                    )
                    / "archive"
                )

        inner_digest = build_compact_inner_forensics(
            self.workflow.session_directory.parent,
            self.workflow.checkpoint.active_inner_session,
        )
        context = {
            "revision": revision.revision_number,
            "task_file": revision.revision_file_path.resolve(),
            "order": order.model_dump(mode="json"),
            "is_cold_start_order": (
                not order.parent_exploration_ids and self.workflow.exploration_pool.is_empty()
            ),
            "existing_candidate": existing_candidate,
            "existing_archive_dir": archive_dir,
            "review_feedback": review_feedback,
            "baseline_path": self.workflow.baseline_workspace_path(),
            "workspaces_directory": self.workflow.workspaces_directory,
            "active_inner_session": self.workflow.checkpoint.active_inner_session,
            "inner_digest": inner_digest,
            "profile_path": self.workflow.profile_path,
            "profile_excerpt": read_bounded_markdown(self.workflow.profile_path, max_chars=8_000),
            "pool_items": self.workflow.exploration_pool.list(),
            "reference_sessions": self.workflow.reference_sessions,
            "tool": submit_workflow_candidate.__name__,
        }
        prompt = merge_prompts(
            [
                self.workflow.render_role_prompt("common/user.j2"),
                self.workflow.render_role_prompt("designer/design_workflow.j2", context),
            ]
        )
        submitted = await self.request_submission(
            prompt,
            self.design_tools,
            retry_prompt=(
                "Complete your workflow directory edits and submit via "
                f"`{submit_workflow_candidate.__name__}` now."
            ),
        )
        if not submitted or self.last_submission is None:
            raise RuntimeError(
                f"{self.agent_name} failed to complete `{submit_workflow_candidate.__name__}` "
                f"for order {order.order_id}."
            )
        return self.last_submission
