# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `sidecar-knowledge-survey` workflow for multi-source deep survey and credibility probing."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from typing import ClassVar

from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.state_graph import StateGraph, StepSpec
from forersi.workflow_runtimes.turn_errors import AgentStepSubmissionError
from forersi.workflow_runtimes.working_register import append_working_register_reminder
from forersi.workflows.principles import resolve_principle_paths

from ..agents import (
    KNOWLEDGE_WORKGROUP_NAME,
    KnowledgeCoordinatorAgent,
    KnowledgeWorkflowBase,
    SurveyKnowledgeAgent,
)
from . import COMMON_PROMPTS_DIR, PROMPTS_DIR
from .checkpoint import SidecarKnowledgeSurveyCheckpoint

__all__ = [
    "SURVEY_KNOWLEDGE_GRAPH",
    "SidecarKnowledgeSurveyCheckpoint",
    "SidecarKnowledgeSurveyWorkflow",
    "SurveyStep",
]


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
                "Run `<15s` verification probes, author/merge/revise 9-section Markdown cards in place "
                "on `target_knowledge_dir`, and pass single-owner `sidecar-checker` blind review."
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
    lead_workgroup_name = KNOWLEDGE_WORKGROUP_NAME
    checker_workgroup_name = KNOWLEDGE_WORKGROUP_NAME
    knowledge_review_mode = "survey"
    session_concluded_reason = "Multi-source knowledge survey completed."

    async def run_lead_subflow(self, workspace_id: str) -> None:
        """Execute `SURVEY_AND_SCREEN` -> `AUTHOR_KNOWLEDGE` + `sidecar-checker` review, then exit."""
        agent = await self.ensure_lead_member(workspace_id)
        target_kb_dir = self.resolve_target_knowledge_dir()

        if not self.checkpoint.screening_completed:
            await self._execute_screening_step(agent, target_kb_dir)
        if await self.rotate_lead_if_needed(agent):
            agent = await self.ensure_lead_member(workspace_id)

        evidence_paths = [
            Path(raw).expanduser().resolve()
            for raw in (*self.checkpoint.cached_repos, *self.checkpoint.cached_literature)
            if Path(raw).expanduser().exists()
        ]
        for cache_sub in (self.shared_cache.repos_dir, self.shared_cache.literature_dir):
            if cache_sub.is_dir() and cache_sub.resolve() not in evidence_paths:
                evidence_paths.append(cache_sub.resolve())

        await self.execute_knowledge_turn_with_review(
            agent,
            template_name="knowledge/author_knowledge.j2",
            expected_tools=agent.curation_tools,
            prompt_context={
                "screened_topics": list(self.checkpoint.screened_topics),
                "cached_repos": list(self.checkpoint.cached_repos),
                "cached_literature": list(self.checkpoint.cached_literature),
                "credibility_and_probe_plan": self.checkpoint.credibility_and_probe_plan,
                "literature_cache_dir": self.shared_cache.literature_dir.resolve(),
                "repos_cache_dir": self.shared_cache.repos_dir.resolve(),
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
        agent.refresh_system_prompt()
        agent.sync_accessible_directories()
        register_reanchor_due = agent.reanchor_due
        compacted_now = agent.compaction_reanchor_due
        feedback = (self.checkpoint.pending_feedback or "").strip() or None
        paired_overlay_dir = self.resolve_paired_overlay_dir(target_kb_dir)
        extra_ctx = self.extra_prompt_context()
        standards = [str(p) for p in resolve_principle_paths(("eval", "ui_copy", "code_style"))]
        reanchor_paths = [
            *(
                [str(extra_ctx["local_operator_intent_path"])]
                if extra_ctx.get("local_operator_intent_path") is not None
                else []
            ),
            str(extra_ctx["operator_intent_path"]),
            *standards,
        ]
        rendered_body = self.render_role_prompt(
            "knowledge/survey_and_screen.j2",
            {
                "target_knowledge_dir": target_kb_dir,
                "target_index_path": (target_kb_dir / "index.md").resolve(),
                "paired_overlay_dir": paired_overlay_dir,
                "literature_cache_dir": self.shared_cache.literature_dir.resolve(),
                "repos_cache_dir": self.shared_cache.repos_dir.resolve(),
                "steering_feedback": feedback,
                "compaction_reanchor_due": compacted_now,
                "principle_paths": standards,
                "principle_reanchor_paths": reanchor_paths,
                "tool": "complete_survey_screening",
            },
        )
        user_hdr = self.render_role_prompt(
            "common/user.j2",
            {
                "viewer_workgroup": agent.workgroup.workgroup_name,
                "viewer_member": agent.get_full_name(),
            },
        )
        screening_lines = [f"- Target knowledge directory: `{target_kb_dir}`"]
        if paired_overlay_dir is not None:
            screening_lines.append(
                f"- Paired local companion overlay directory: `{paired_overlay_dir}`"
            )
        screening_lines.extend(
            (
                f"- Literature cache: `{self.shared_cache.literature_dir.resolve()}`",
                f"- Repository cache: `{self.shared_cache.repos_dir.resolve()}`",
            )
        )
        outbound = await asyncio.to_thread(
            append_working_register_reminder,
            merge_prompts([user_hdr, rendered_body]),
            self.session_directory,
            target_session_directory=self.resolve_target_session_dir(),
            active_step=SurveyStep.SURVEY_AND_SCREEN.value,
            active_member=agent.get_full_name(),
            compaction_events=agent.observed_compaction_events,
            compaction_reanchor_due=register_reanchor_due,
            latest_steers=[feedback] if feedback else (),
            dynamic_sections=(("Multi-Source Survey & Credibility Screening", screening_lines),),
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
            agent.note_unit_settled_in_window()
            self.save_checkpoint()
