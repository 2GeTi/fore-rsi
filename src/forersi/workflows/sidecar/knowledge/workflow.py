# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `sidecar-knowledge` workflow for community SOTA curation and formal knowledge promotion."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import ClassVar

from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.utils.paths import prune_covered_directories
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.base_workflow import ReferenceSession
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.knowledge_base import KNOWLEDGE_BASE_DIR_NAME
from forersi.workflow_runtimes.lead_checker_workflow import LeadCheckerPoolWorkflow
from forersi.workflow_runtimes.subworkflows import (
    read_persisted_session_references,
    resolve_enclosing_parent_session_dir,
)

from . import PROMPTS_DIR
from .checkpoint import (
    CHECKERS_WORKGROUP_NAME,
    CHECKPOINT_FILENAME,
    CURATORS_WORKGROUP_NAME,
    KnowledgeCheckpoint,
)
from .curation_loop import run_curation_subflow
from .tools import CheckerAgent, CoordinatorAgent, CuratorAgent, resolve_curator_kb_footprint

__all__ = [
    "CHECKERS_WORKGROUP_NAME",
    "CHECKPOINT_FILENAME",
    "CURATORS_WORKGROUP_NAME",
    "KnowledgeCheckpoint",
    "SidecarKnowledgeWorkflow",
]


class SidecarKnowledgeWorkflow(
    LeadCheckerPoolWorkflow[KnowledgeCheckpoint, CuratorAgent, CheckerAgent]
):
    """Orchestrate primary-source knowledge curation (`Curator`) and blind verification (`Checker`)."""

    workflow_name = "sidecar-knowledge"
    prompts_dirs: ClassVar[tuple[Path, ...]] = (PROMPTS_DIR,)
    agent_roles: ClassVar[Mapping[str, type[BaseAgent]]] = {
        CoordinatorAgent.role_name: CoordinatorAgent,
        CuratorAgent.role_name: CuratorAgent,
        CheckerAgent.role_name: CheckerAgent,
    }
    checkpoint_cls = KnowledgeCheckpoint
    coordinator_role_cls = CoordinatorAgent
    lead_role_cls = CuratorAgent
    checker_role_cls = CheckerAgent
    lead_workgroup_name = CURATORS_WORKGROUP_NAME
    checker_workgroup_name = CHECKERS_WORKGROUP_NAME
    lead_checkpoint_field = "curator_name"
    session_concluded_reason = "Knowledge curation session concluded."

    def __init__(
        self,
        config: WorkflowConfig,
        session_directory: Path,
        *,
        cache_directory: Path | None = None,
    ) -> None:
        super().__init__(config, session_directory, cache_directory=cache_directory)
        self.pending_review_sync_target_dir: str | None = None
        self.bind_reference_sessions(())

    async def run_lead_subflow(self, workspace_id: str) -> None:
        """Drive the continuous `Curator` + blind `Checker` curation loop."""
        await run_curation_subflow(self, workspace_id)

    # ------------------------------------------------------------------
    # Read-only batch, directory, and checkpoint-reset queries
    # ------------------------------------------------------------------

    @classmethod
    def extra_paused_checkpoint_reset(cls) -> dict[str, object]:
        """Clear `active_candidate_id` and its unsettled turn counter on offline finalization."""
        return {
            "active_candidate_id": None,
            "active_candidate_continue_turns": 0,
        }

    def workflow_accessible_directories(self) -> tuple[Path, ...]:
        """Include committed and pending-review `sync_target_dir` roots for `Curator` and `Checker`."""
        base_dirs = list(super().workflow_accessible_directories())
        for raw_candidate in (
            self.checkpoint.sync_target_dir,
            self.pending_review_sync_target_dir,
        ):
            raw_sync = (raw_candidate or "").strip()
            if not raw_sync:
                continue
            sync_path = Path(raw_sync).expanduser().resolve()
            target_root = sync_path if sync_path.is_dir() else sync_path.parent
            if target_root.is_dir() and target_root not in base_dirs:
                base_dirs.append(target_root)
        return prune_covered_directories(base_dirs)

    def baseline_item(self) -> ExplorationItem | None:
        """Return `#0` from `ExplorationPool` when registered, else `None`."""
        try:
            return self.exploration_pool.get(BASELINE_ID)
        except FileNotFoundError:
            return None

    def latest_mature_item(self) -> ExplorationItem | None:
        """Return the unconsumed `'mature'` knowledge leaf batch (including `#0` fallback), or `None`."""
        mature = [it for it in self.exploration_pool.list() if it.status == "mature"]
        if not mature:
            return None
        consumed_parent_ids = {pid for it in mature for pid in it.parent_exploration_ids}
        unconsumed = [it for it in mature if it.exploration_id not in consumed_parent_ids]
        return unconsumed[-1] if unconsumed else mature[-1]

    def item_knowledge_dir(self, item: ExplorationItem) -> Path | None:
        """Return `<item.code_workspace_path>/knowledge_base` when present on disk, else `None`."""
        if not item.code_workspace_path:
            return None
        ws = Path(item.code_workspace_path).resolve()
        if ws.name == KNOWLEDGE_BASE_DIR_NAME and ws.is_dir():
            return ws
        kb = ws / KNOWLEDGE_BASE_DIR_NAME
        return kb.resolve() if kb.is_dir() else None

    def telemetry_progress_lines(self) -> tuple[str, ...]:
        """Format single-owner curation batch continuation and knowledge-tree footprint bullets."""
        active_cid = self.checkpoint.active_candidate_id
        cont = self.checkpoint.active_candidate_continue_turns if active_cid else 0
        latest_mature = self.latest_mature_item()
        latest_kb = self.item_knowledge_dir(latest_mature) if latest_mature is not None else None
        fp = resolve_curator_kb_footprint(
            self,
            active_candidate_id=active_cid,
            latest_mature=latest_mature,
            latest_mature_kb_dir=latest_kb,
        )
        batch_txt = (
            f"batch `#{active_cid}` (`{cont}` consecutive `continue_curation` turn(s) unsettled)"
            if active_cid
            else "no open batch right now"
        )
        sync_txt = self.checkpoint.sync_target_dir or "session knowledge_base/"
        return (
            f"- Knowledge curation batch and tree footprint: {batch_txt}; "
            f"`{fp.article_count}` article(s) (`{fp.net_article_delta}` net vs {fp.reference_label}), "
            f"lines `+{fp.added_lines} / -{fp.removed_lines}` (`{fp.net_line_delta}` net); "
            f"sync target: `{sync_txt}`.",
        )

    # ------------------------------------------------------------------
    # Reference binding and member provisioning mutations
    # ------------------------------------------------------------------

    def bind_reference_sessions(self, reference_sessions: Sequence[ReferenceSession]) -> None:
        """Bind `--reference` sessions, defaulting to the enclosing parent session under `run_subworkflow`."""
        if not reference_sessions:
            enclosing_parent = resolve_enclosing_parent_session_dir(self.session_directory)
            if enclosing_parent is not None and not read_persisted_session_references(
                self.session_directory
            ):
                super().bind_reference_sessions(
                    (ReferenceSession(name=enclosing_parent.name, directory=enclosing_parent),)
                )
                return
        super().bind_reference_sessions(reference_sessions)

    def extra_retire_cleanup(self) -> None:
        """Clear `active_candidate_id` and its unsettled turn counter when retiring open batches."""
        self.checkpoint.active_candidate_id = None
        self.checkpoint.active_candidate_continue_turns = 0
