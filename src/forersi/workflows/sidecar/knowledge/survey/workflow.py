# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `sidecar-knowledge-survey` workflow for multi-source deep survey and wiki authoring."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from typing import ClassVar

from pydantic import Field

from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.handoffs.turn_errors import AgentStepSubmissionError
from forersi.workflow_runtimes.state_graph import StateGraph, StepSpec

from ..agents import (
    DRAFT_KNOWLEDGE_SUBDIR,
    DRAFT_OVERLAY_SUBDIR,
    KnowledgeCheckpointBase,
    KnowledgeCoordinatorAgent,
    KnowledgeWorkflowBase,
    SurveyKnowledgeAgent,
)
from . import COMMON_PROMPTS_DIR, PROMPTS_DIR

__all__ = [
    "SURVEY_KNOWLEDGE_GRAPH",
    "SidecarKnowledgeSurveyCheckpoint",
    "SidecarKnowledgeSurveyWorkflow",
    "SurveyStep",
]


class SidecarKnowledgeSurveyCheckpoint(KnowledgeCheckpointBase):
    """Durable checkpoint persisted at `<session>/runtime/workflow/checkpoint.json`."""

    screening_completed: bool = False
    screened_topics: list[str] = Field(default_factory=list)
    cached_repos: list[str] = Field(default_factory=list)
    cached_literature: list[str] = Field(default_factory=list)
    credibility_plan: str = ""


class SurveyStep(StrEnum):
    """Declarative two-stage survey pipeline for `SurveyKnowledgeAgent`."""

    SURVEY_AND_SCREEN = "survey_and_screen"
    AUTHOR_KNOWLEDGE = "author_knowledge"


SURVEY_KNOWLEDGE_GRAPH: StateGraph[SurveyStep] = StateGraph(
    name="sidecar-knowledge-survey/knowledge",
    reset_origins=frozenset({SurveyStep.SURVEY_AND_SCREEN}),
    specs={
        SurveyStep.SURVEY_AND_SCREEN: StepSpec(
            SurveyStep.SURVEY_AND_SCREEN,
            template="knowledge/survey_and_screen.j2",
            purpose=(
                "Pull full papers, official docs, cloned open-source repositories, and failure-boundary "
                "Issues/PRs into `<session>/runtime/research/{literature,repos}/` and audit credibility."
            ),
            exit_tools=frozenset({"complete_survey_screening"}),
            allowed_next=frozenset({SurveyStep.AUTHOR_KNOWLEDGE}),
        ),
        SurveyStep.AUTHOR_KNOWLEDGE: StepSpec(
            SurveyStep.AUTHOR_KNOWLEDGE,
            template="knowledge/author_knowledge.j2",
            purpose=(
                "Merge, rewrite, retire, or author 9-section Markdown cards in the private draft "
                "workspace and publish incrementally with recursive per-directory indexes."
            ),
            exit_tools=frozenset({"submit_knowledge_turn"}),
            allowed_next=frozenset({SurveyStep.SURVEY_AND_SCREEN}),
        ),
    },
)


class SidecarKnowledgeSurveyWorkflow(
    KnowledgeWorkflowBase[SidecarKnowledgeSurveyCheckpoint, SurveyKnowledgeAgent]
):
    """Run one-shot multi-source literature + OSS code survey into a 9-section knowledge package."""

    workflow_name = "sidecar-knowledge-survey"
    prompts_dirs: ClassVar[tuple[Path, ...]] = (PROMPTS_DIR, COMMON_PROMPTS_DIR)
    agent_roles: ClassVar[Mapping[str, type[BaseAgent]]] = {
        KnowledgeCoordinatorAgent.role_name: KnowledgeCoordinatorAgent,
        SurveyKnowledgeAgent.role_name: SurveyKnowledgeAgent,
    }
    checkpoint_cls = SidecarKnowledgeSurveyCheckpoint
    lead_role_cls = SurveyKnowledgeAgent
    checker_role_cls = SurveyKnowledgeAgent
    session_concluded_reason = "Multi-source knowledge survey completed."

    async def run_lead_subflow(self, workspace_id: str) -> None:
        """Execute `SURVEY_AND_SCREEN` -> `AUTHOR_KNOWLEDGE` (private-draft atomic publish), then exit."""
        agent = await self.ensure_lead_member(workspace_id)
        target_kb_dir = self.resolve_target_knowledge_dir()

        if not self.checkpoint.screening_completed:
            await self._execute_screening_step(agent, target_kb_dir)
        if await self.rotate_lead_if_needed(agent):
            agent = await self.ensure_lead_member(workspace_id)

        await self.execute_knowledge_turn(
            agent,
            template_name="knowledge/author_knowledge.j2",
            expected_tools=agent.curation_tools,
            prompt_context={
                "screened_topics": list(self.checkpoint.screened_topics),
                "cached_repos": list(self.checkpoint.cached_repos),
                "cached_literature": list(self.checkpoint.cached_literature),
                "credibility_plan": self.checkpoint.credibility_plan,
                "literature_cache_dir": self.research_literature_dir.resolve(),
                "repos_cache_dir": self.research_repos_dir.resolve(),
            },
            register_lines=(
                f"- Screened topics (`{len(self.checkpoint.screened_topics)}`): "
                + ", ".join(self.checkpoint.screened_topics[:6]),
                f"- Cached repos: `{len(self.checkpoint.cached_repos)}` | "
                f"Cached literature: `{len(self.checkpoint.cached_literature)}`",
            ),
        )

    async def _execute_screening_step(
        self,
        agent: SurveyKnowledgeAgent,
        target_kb_dir: Path,
    ) -> None:
        """Run Phase 1 (`SURVEY_AND_SCREEN`) pulling multi-source evidence into session research."""
        paired_overlay_dir = self.resolve_paired_overlay_dir(target_kb_dir)
        draft_root = self.draft_root_directory()
        draft_kb_dir = (draft_root / DRAFT_KNOWLEDGE_SUBDIR).resolve()
        draft_overlay_dir = (
            (draft_root / DRAFT_OVERLAY_SUBDIR).resolve()
            if paired_overlay_dir is not None
            else None
        )
        lit_dir = self.research_literature_dir.resolve()
        repos_dir = self.research_repos_dir.resolve()
        screening_lines = [f"- Target knowledge directory: `{target_kb_dir}`"]
        if paired_overlay_dir is not None:
            screening_lines.append(
                f"- Paired local companion overlay directory: `{paired_overlay_dir}`"
            )
        screening_lines.extend(
            (f"- Literature cache: `{lit_dir}`", f"- Repository cache: `{repos_dir}`")
        )
        outbound, feedback = await self._build_knowledge_step_prompt(
            agent,
            template_name="knowledge/survey_and_screen.j2",
            tool_name="complete_survey_screening",
            active_step=SurveyStep.SURVEY_AND_SCREEN.value,
            target_dir=target_kb_dir,
            draft_dir=draft_kb_dir,
            draft_overlay_dir=draft_overlay_dir,
            paired_overlay_dir=paired_overlay_dir,
            prompt_context={"literature_cache_dir": lit_dir, "repos_cache_dir": repos_dir},
            section_title="Multi-Source Survey & Credibility Screening",
            section_lines=screening_lines,
            default_topics=("eval", "ui_copy", "code_style"),
        )
        agent.pending_screening = None
        ok = await agent.request_submission(
            outbound,
            agent.screening_tools,
            retry_prompt=(
                "Your multi-source screening notes are already in context: call "
                "`complete_survey_screening` directly now."
            ),
        )
        if not ok or agent.pending_screening is None:
            raise AgentStepSubmissionError(
                f"{agent.get_full_name()} did not call `complete_survey_screening`.",
                agent=agent,
                step=SurveyStep.SURVEY_AND_SCREEN.value,
            )
        sc = agent.pending_screening
        async with self._steering_lock:
            self.consume_pending_feedback_blocks(feedback)
            self.checkpoint.screening_completed = True
            self.checkpoint.screened_topics = list(sc.topics)
            self.checkpoint.cached_repos = list(sc.cached_repos)
            self.checkpoint.cached_literature = list(sc.cached_literature)
            self.checkpoint.credibility_plan = sc.credibility_plan
            self.save_checkpoint()
        await self.rotate_lead_if_needed(agent, allow_active_worktree_relay=True)
