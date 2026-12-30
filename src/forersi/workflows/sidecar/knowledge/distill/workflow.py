# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `sidecar-knowledge-distill` workflow for one-shot `--reference` distillation."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import ClassVar

from pydantic import Field

from forersi.config import WorkflowConfig

from ..agents import (
    KnowledgeAgent,
    KnowledgeCheckpointBase,
    KnowledgeWorkflowBase,
    collect_primary_node_coordinates,
)
from . import COMMON_PROMPTS_DIR, PROMPTS_DIR

__all__ = ["SidecarKnowledgeDistillCheckpoint", "SidecarKnowledgeDistillWorkflow"]


class SidecarKnowledgeDistillCheckpoint(KnowledgeCheckpointBase):
    """Durable checkpoint persisted at `<session>/runtime/workflow/checkpoint.json`."""

    distilled_session_dirs: list[str] = Field(default_factory=list)


class SidecarKnowledgeDistillWorkflow(
    KnowledgeWorkflowBase[SidecarKnowledgeDistillCheckpoint, KnowledgeAgent]
):
    """Distill `--reference` session primary evidence into a 5-tier knowledge package and exit."""

    workflow_name = "sidecar-knowledge-distill"
    prompts_dirs: ClassVar[tuple[Path, ...]] = (PROMPTS_DIR, COMMON_PROMPTS_DIR)
    checkpoint_cls = SidecarKnowledgeDistillCheckpoint
    session_concluded_reason = "Reference knowledge distillation completed."

    def __init__(
        self,
        config: WorkflowConfig,
        session_directory: Path,
        *,
        cache_directory: Path | None = None,
    ) -> None:
        if not config.references:
            raise ValueError(
                "`sidecar-knowledge-distill` requires at least one `--reference <session>` to distill."
            )
        super().__init__(config, session_directory, cache_directory=cache_directory)

    async def run_lead_subflow(self, workspace_id: str) -> None:
        """Distill `--reference` sessions once via private draft into `target_knowledge_dir` and exit."""
        ref_dirs = self.resolve_all_reference_session_dirs()
        ref_kb_dirs = [
            (rdir / "knowledge").resolve() for rdir in ref_dirs if (rdir / "knowledge").is_dir()
        ]
        primary_lines: list[str] = []
        record_lines: list[str] = []
        for rdir in ref_dirs:
            p_lines, r_lines = await asyncio.to_thread(
                collect_primary_node_coordinates,
                rdir,
                max_recent=20,
            )
            if p_lines:
                primary_lines.append(f"Session `{rdir.name}` (`{rdir}`):")
                primary_lines.extend(p_lines)
            if r_lines:
                record_lines.append(f"Session `{rdir.name}`:")
                record_lines.extend(r_lines)

        agent = await self.ensure_lead_member(workspace_id)
        await self.execute_knowledge_turn(
            agent,
            template_name="knowledge/distill_reference.j2",
            prompt_context={
                "reference_session_dirs": list(ref_dirs),
                "reference_knowledge_dirs": ref_kb_dirs,
                "primary_node_lines": primary_lines,
                "record_claim_lines": record_lines,
            },
            register_lines=(f"- Reference session(s): {', '.join(f'`{d}`' for d in ref_dirs)}",),
        )
        async with self._steering_lock:
            self.checkpoint.distilled_session_dirs = [str(d) for d in ref_dirs]
            self.save_checkpoint()
