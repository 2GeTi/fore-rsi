# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `sidecar-knowledge-survey` workflow for multi-source deep survey and credibility probing."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from typing import ClassVar

from pydantic import Field

from forersi.utils.paths import safe_expanduser
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.handoffs.turn_errors import AgentStepSubmissionError
from forersi.workflow_runtimes.knowledge.shared_docs import resolve_scoped_cache_namespace
from forersi.workflow_runtimes.state_graph import StateGraph, StepSpec

from ..agents import (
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
    credibility_and_probe_plan: str = ""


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
                "Pull full papers, cloned open-source repositories, and failure-boundary Issues/PRs "
                "into `cache/{literature,repos}/`, audit weak-baseline inflation, and plan `<15s` probes."
            ),
            exit_tools=frozenset({"complete_survey_screening"}),
            allowed_next=frozenset({SurveyStep.AUTHOR_KNOWLEDGE}),
        ),
        SurveyStep.AUTHOR_KNOWLEDGE: StepSpec(
            SurveyStep.AUTHOR_KNOWLEDGE,
            template="knowledge/author_knowledge.j2",
            purpose=(
                "Run `<15s` verification probes, author/merge/revise 9-section Markdown cards "
                "inside private staging, and pass single-owner `sidecar-checker` blind review "
                "before atomic publication to `target_knowledge_dir`."
            ),
            exit_tools=frozenset({"submit_knowledge_turn"}),
            allowed_next=frozenset({SurveyStep.SURVEY_AND_SCREEN}),
        ),
    },
)


class SidecarKnowledgeSurveyWorkflow(
    KnowledgeWorkflowBase[SidecarKnowledgeSurveyCheckpoint, SurveyKnowledgeAgent]
):
    """Run one-shot multi-source literature + OSS code survey into a verified 9-section knowledge package."""

    workflow_name = "sidecar-knowledge-survey"
    prompts_dirs: ClassVar[tuple[Path, ...]] = (PROMPTS_DIR, COMMON_PROMPTS_DIR)
    agent_roles: ClassVar[Mapping[str, type[BaseAgent]]] = {
        KnowledgeCoordinatorAgent.role_name: KnowledgeCoordinatorAgent,
        SurveyKnowledgeAgent.role_name: SurveyKnowledgeAgent,
    }
    checkpoint_cls = SidecarKnowledgeSurveyCheckpoint
    lead_role_cls = SurveyKnowledgeAgent
    checker_role_cls = SurveyKnowledgeAgent
    knowledge_review_mode = "survey"
    session_concluded_reason = "Multi-source knowledge survey completed."

    async def run_lead_subflow(self, workspace_id: str) -> None:
        """Execute `SURVEY_AND_SCREEN` -> `AUTHOR_KNOWLEDGE` + `sidecar-checker` review, then exit."""
        if await self.resume_pending_blind_review(workspace_id=workspace_id) is not None:
            return
        agent = await self.ensure_lead_member(workspace_id)
        target_kb_dir = self.resolve_target_knowledge_dir()

        if not self.checkpoint.screening_completed:
            await self._execute_screening_step(agent, target_kb_dir)
        if await self.rotate_lead_if_needed(agent):
            agent = await self.ensure_lead_member(workspace_id)

        evidence_paths: list[Path] = []
        for raw in (*self.checkpoint.cached_repos, *self.checkpoint.cached_literature):
            expanded = safe_expanduser(raw)
            if expanded is not None and expanded.exists():
                evidence_paths.append(expanded.resolve())
        for cache_sub in (self.shared_cache.repos_dir, self.shared_cache.literature_dir):
            if cache_sub.is_dir() and cache_sub.resolve() not in evidence_paths:
                evidence_paths.append(cache_sub.resolve())

        scope_ns = resolve_scoped_cache_namespace(self.session_directory)
        lit_cache_dir = self.shared_cache.literature_dir.resolve() / scope_ns
        repos_cache_dir = self.shared_cache.repos_dir.resolve() / scope_ns
        await self.execute_knowledge_turn_with_review(
            agent,
            template_name="knowledge/author_knowledge.j2",
            expected_tools=agent.curation_tools,
            prompt_context={
                "screened_topics": list(self.checkpoint.screened_topics),
                "cached_repos": list(self.checkpoint.cached_repos),
                "cached_literature": list(self.checkpoint.cached_literature),
                "credibility_and_probe_plan": self.checkpoint.credibility_and_probe_plan,
                "literature_cache_dir": lit_cache_dir,
                "repos_cache_dir": repos_cache_dir,
            },
            evidence_paths=tuple(evidence_paths),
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
        """Run Phase 1 (`SURVEY_AND_SCREEN`) pulling multi-source evidence into `SharedCache`."""
        paired_overlay_dir = self.resolve_paired_overlay_dir(target_kb_dir)
        scope_ns = resolve_scoped_cache_namespace(self.session_directory)
        lit_dir = self.shared_cache.literature_dir.resolve() / scope_ns
        repos_dir = self.shared_cache.repos_dir.resolve() / scope_ns
        screening_lines = [f"- Target knowledge directory: `{target_kb_dir}`"]
        if paired_overlay_dir is not None:
            screening_lines.append(
                f"- Paired local companion overlay directory: `{paired_overlay_dir}`"
            )
        screening_lines.extend(
            (f"- Literature cache: `{lit_dir}`", f"- Repository cache: `{repos_dir}`")
        )
        _, _, resolved_probe_py = self.apply_probe_shell_environment(agent)
        outbound, feedback = await self._build_knowledge_step_prompt(
            agent,
            template_name="knowledge/survey_and_screen.j2",
            tool_name="complete_survey_screening",
            active_step=SurveyStep.SURVEY_AND_SCREEN.value,
            target_dir=target_kb_dir,
            paired_overlay_dir=paired_overlay_dir,
            published_dir=target_kb_dir,
            published_overlay_dir=paired_overlay_dir,
            probe_python_path=resolved_probe_py,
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
            self.checkpoint.credibility_and_probe_plan = sc.credibility_and_probe_plan
            self.save_checkpoint()
        await self.rotate_lead_if_needed(agent, allow_active_worktree_relay=True)
