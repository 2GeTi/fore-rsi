# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `sidecar-knowledge` workflow for community SOTA curation and formal knowledge promotion.

`SidecarKnowledgeWorkflow` (`--workflow sidecar-knowledge`) runs on `LeadCheckerPoolWorkflow` with a
focused 3-role team (`Coordinator`, `Curator`, `Checker`) to solve two unified knowledge goals:
1. External community & primary-source distillation: survey upstream repositories, PRs, papers, and
   first-principles domain bounds—treating community SOTA as the starting floor while identifying
   legacy compromises and the real remaining headroom toward the task's true ceiling.
2. Session & workflow knowledge promotion: consolidate empirical findings scattered across prior
   `--reference` sessions or evolved workflows into a clean, deduplicated formal repository or
   workflow `knowledge_base/` directory without single-incident bloat.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import ClassVar, cast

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
from .agents import CheckerAgent, CoordinatorAgent, CuratorAgent
from .checkpoint import (
    CHECKERS_WORKGROUP_NAME,
    CHECKPOINT_FILENAME,
    CURATORS_WORKGROUP_NAME,
    KnowledgeCheckpoint,
    knowledge_checkpoint_path,
    load_knowledge_checkpoint,
    save_knowledge_checkpoint,
)
from .subflows import run_curation_subflow

__all__ = [
    "CHECKERS_WORKGROUP_NAME",
    "CHECKPOINT_FILENAME",
    "CURATORS_WORKGROUP_NAME",
    "KnowledgeCheckpoint",
    "SidecarKnowledgeWorkflow",
    "knowledge_checkpoint_path",
    "load_knowledge_checkpoint",
    "save_knowledge_checkpoint",
]


class SidecarKnowledgeWorkflow(LeadCheckerPoolWorkflow[KnowledgeCheckpoint]):
    """Orchestrate primary-source knowledge curation (`Curator`) and blind verification (`Checker`).

    End-to-end 3-role knowledge-curation flow:
        Coordinator (`global`)     --> `submit_task` (`Curator` + `Checker`)
            --> [Continuous Curation & Consolidation Loop (`Curator`, warm conversation)]
                  turn 1: `create_knowledge_batch` (`#0` snapshots existing formal `knowledge_base/`
                          or initializes clean empty indices) + branch `#1` thematic batch
                  each batch:
                    - inspect primary upstream code/papers and/or `--reference` session trajectories
                    - add missing mechanisms, merge/upgrade overlapping articles, prune low-signal bloat
                      under `workspaces/<id>-<slug>/knowledge_base/`
                    - `promote_batch` (deterministic `validate_knowledge_tree` + entry diff) --+
                    - `finish` (holistic audit + optional formal `sync_target_dir` mirror) ----+
                                                                                               v
            <-- [Lazy Blind Verification (`Checker`, fresh context, cross-family)] <-----------+
                  - audit full diff, primary evidence, signal-to-noise, and preserved invariants
                  - `submit_knowledge_check`:
                      +-- `approved=True`  --> settle `mature` + mirror `<session>/knowledge_base/`
                                               (+ mirror `sync_target_dir` when authorized)
                      +-- `approved=False` --> wake `Curator` immediately with rework findings
    """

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
        """Initialize knowledge curation state and auto-bind any enclosing `run_subworkflow` parent."""
        super().__init__(config, session_directory, cache_directory=cache_directory)
        self.bind_reference_sessions(())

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

    async def run_lead_subflow(self, workspace_id: str) -> None:
        """Drive the continuous `Curator` + blind `Checker` curation loop."""
        await run_curation_subflow(self, workspace_id)

    def workflow_accessible_directories(self) -> tuple[Path, ...]:
        """Include `checkpoint.sync_target_dir` when curating into an external formal knowledge tree."""
        base_dirs = list(super().workflow_accessible_directories())
        raw_sync = (self.checkpoint.sync_target_dir or "").strip()
        if raw_sync:
            sync_path = Path(raw_sync).expanduser().resolve()
            target_root = sync_path if sync_path.is_dir() else sync_path.parent
            if target_root.is_dir() and target_root not in base_dirs:
                base_dirs.append(target_root)
        return prune_covered_directories(base_dirs)

    @classmethod
    def extra_paused_checkpoint_reset(cls) -> dict[str, object]:
        """Clear `active_candidate_id` when a paused curation session is finalized offline."""
        return {"active_candidate_id": None}

    def extra_retire_cleanup(self) -> None:
        """Clear `active_candidate_id` when retiring unfinished candidate batches."""
        self.checkpoint.active_candidate_id = None

    async def ensure_curator_member(self, workspace_id: str) -> CuratorAgent:
        """Ensure one live quota-eligible `CuratorAgent` in `curators` (preferring cross-family)."""
        return cast("CuratorAgent", await self.ensure_lead_member(workspace_id))

    async def ensure_checker_member(self, workspace_id: str) -> CheckerAgent:
        """Ensure one live quota-eligible `CheckerAgent` in `checkers` (preferring cross-family)."""
        return cast("CheckerAgent", await super().ensure_checker_member(workspace_id))

    def baseline_item(self) -> ExplorationItem | None:
        """Return `#0` from `ExplorationPool` when registered, else `None`."""
        try:
            return self.exploration_pool.get(BASELINE_ID)
        except FileNotFoundError:
            return None

    def latest_mature_item(self) -> ExplorationItem | None:
        """Return the most recently settled `'mature'` batch (including `#0` fallback), or `None`."""
        mature = [it for it in self.exploration_pool.list() if it.status == "mature"]
        return mature[-1] if mature else None

    def item_knowledge_dir(self, item: ExplorationItem) -> Path | None:
        """Return `<item.code_workspace_path>/knowledge_base` when present on disk, else `None`."""
        if not item.code_workspace_path:
            return None
        ws = Path(item.code_workspace_path).resolve()
        if ws.name == KNOWLEDGE_BASE_DIR_NAME and ws.is_dir():
            return ws
        kb = ws / KNOWLEDGE_BASE_DIR_NAME
        return kb.resolve() if kb.is_dir() else None
