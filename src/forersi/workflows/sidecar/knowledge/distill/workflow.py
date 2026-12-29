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
)
from ..dossier import write_empirical_dossier
from . import COMMON_PROMPTS_DIR, PROMPTS_DIR

__all__ = ["SidecarKnowledgeDistillCheckpoint", "SidecarKnowledgeDistillWorkflow"]


class SidecarKnowledgeDistillCheckpoint(KnowledgeCheckpointBase):
    """Durable checkpoint persisted at `<session>/runtime/workflow/checkpoint.json`."""

    distilled_session_dirs: list[str] = Field(default_factory=list)


class SidecarKnowledgeDistillWorkflow(
    KnowledgeWorkflowBase[SidecarKnowledgeDistillCheckpoint, KnowledgeAgent]
):
    """Distill `--reference` session `0..N` all-role evidence into a 5-tier knowledge package and exit."""

    workflow_name = "sidecar-knowledge-distill"
    prompts_dirs: ClassVar[tuple[Path, ...]] = (PROMPTS_DIR, COMMON_PROMPTS_DIR)
    checkpoint_cls = SidecarKnowledgeDistillCheckpoint
    knowledge_review_mode = "distill"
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
        """Distill `--reference` sessions once into `target_knowledge_dir`, verify via `Checker`, and exit."""
        ref_dirs = self.resolve_all_reference_session_dirs()
        if (resumed := await self.resume_pending_blind_review(workspace_id=workspace_id)) is not None:
            _, resumed_outcome = resumed
            if resumed_outcome.approved:
                async with self._steering_lock:
                    self.checkpoint.distilled_session_dirs = [str(d) for d in ref_dirs]
                    self.save_checkpoint()
            return
        target_kb_dir = self.resolve_target_knowledge_dir()
        dossier_file = self.workflow_runtime_directory / "dossiers" / "distill-reference-dossier.md"
        dossier_path, evidence_paths = await asyncio.to_thread(
            write_empirical_dossier,
            dossier_file,
            target_sessions=ref_dirs,
            target_knowledge_dir=target_kb_dir,
            mode_label="distill",
        )
        ref_kb_dirs = [
            (rdir / "knowledge").resolve() for rdir in ref_dirs if (rdir / "knowledge").is_dir()
        ]
        agent = await self.ensure_lead_member(workspace_id)
        outcome = await self.execute_knowledge_turn_with_review(
            agent,
            template_name="knowledge/distill_reference.j2",
            prompt_context={
                "reference_session_dirs": list(ref_dirs),
                "reference_knowledge_dirs": ref_kb_dirs,
                "dossier_path": dossier_path,
            },
            dossier_path=dossier_path,
            evidence_paths=(*evidence_paths, *ref_kb_dirs),
            register_lines=(
                f"- Reference session(s): {', '.join(f'`{d}`' for d in ref_dirs)}",
                f"- Dossier on disk: `{dossier_path}`",
            ),
        )
        if outcome.approved:
            async with self._steering_lock:
                self.checkpoint.distilled_session_dirs = [str(d) for d in ref_dirs]
                self.save_checkpoint()
