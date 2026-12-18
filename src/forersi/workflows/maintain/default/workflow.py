# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `forersi-maintain` workflow for Layer-3 ForeRSI repository maintenance and multi-pass PR review.

`ForersiMaintainWorkflow` (`--workflow forersi-maintain`, paired 1-to-1 with the standalone cross-agent
skill `.agents/skills/forersi-maintain/SKILL.md`) consolidates discoveries from `--reference` sessions
or user requests into blank-slate upstream ForeRSI code inside isolated Git worktrees, runs an 8-step
Maintainer pipeline (separating implementation, full-module dead-code/ownership review, 5-dimension
craft/symmetry self-audit, and full local verification gates), enforces strict explicit user
authorization before any remote `git push` or GitHub PR action, and runs a mandatory 4-pass
full-module blind `Checker` review.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import ClassVar, cast

from forersi.config import WorkflowConfig
from forersi.utils.paths import prune_covered_directories
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.lead_checker_workflow import LeadCheckerPoolWorkflow

from . import KNOWLEDGE_BASE_DIR, PROMPTS_DIR
from .agents import CheckerAgent, CoordinatorAgent, MaintainerAgent
from .checkpoint import (
    CHECKERS_WORKGROUP_NAME,
    CHECKPOINT_FILENAME,
    MAINTAINERS_WORKGROUP_NAME,
    ForersiMaintainCheckpoint,
    forersi_maintain_checkpoint_path,
    load_forersi_maintain_checkpoint,
    save_forersi_maintain_checkpoint,
)
from .subflows import run_maintenance_subflow

__all__ = [
    "CHECKERS_WORKGROUP_NAME",
    "CHECKPOINT_FILENAME",
    "MAINTAINERS_WORKGROUP_NAME",
    "ForersiMaintainCheckpoint",
    "ForersiMaintainWorkflow",
    "forersi_maintain_checkpoint_path",
    "load_forersi_maintain_checkpoint",
    "save_forersi_maintain_checkpoint",
]


class ForersiMaintainWorkflow(LeadCheckerPoolWorkflow[ForersiMaintainCheckpoint]):
    """Orchestrate 8-step `Maintainer` repository maintenance/PR review and 4-pass blind `Checker` verification.

    End-to-end Layer-3 `forersi-maintain` flow:
        Coordinator (`global`)     --> `submit_task` (`Maintainer` + `Checker`, `allow_remote_pr_actions=False`)
            --> [8-Step Maintainer State Machine (`Maintainer`)]
                  Step 1: `git log -S/-L`, `--reference` transcripts, & live symmetric Impact sweep
                  +-- any defect / PR review / correction --> Step 2 `MaintenanceDeepIssueExcavation`
                  Step 3: 3-route comparison, protected invariants, & blank-slate deletion plan (`BlankSlateDesignPlan`)
                  Step 4: `create_maintenance_candidate` (`git worktree add`) + implementation (`WorktreeImplementationReport`)
                  Step 5: full-module reading, dead-code/retired-concept subtraction & single-owner review (`ModuleArchitectureSelfAudit`)
                  Step 6: command-backed 5-dimension craft/symmetry/task-agnostic self-audit (`CraftAndSymmetrySelfAudit`)
                  Step 7: full local verification gates & build-artifact cleanup (`WorktreeVerificationReport`)
                  Step 8: `promote_candidate` / `finish` (`MaintenanceTurnDecision`) --------+
                                                                                             v
            <-- [Four-Pass Zero-Poisoning Blind Audit (`Checker`, fresh context)] <----------+
                  Pass 1: raw-intent premise check, full modified/caller/consumer file reads, failure & symmetric paths
                  Pass 2: `git log -S/-L` invariants, causal bounds, repo-wide dead-code/retired-concept subtraction, task-agnosticism
                  Pass 3: command-backed `_foo`/naming/ordering/SPDX/ASCII-docstring, UI/copy, anti-buzzword, bold-free EN/ZH docs
                  Pass 4: local verification gates, PR auth boundary, & deterministic zero-defect verdict
    """

    workflow_name = "forersi-maintain"
    prompts_dirs: ClassVar[tuple[Path, ...]] = (PROMPTS_DIR,)
    knowledge_base_dirs: ClassVar[tuple[Path, ...]] = (KNOWLEDGE_BASE_DIR,)
    agent_roles: ClassVar[Mapping[str, type[BaseAgent]]] = {
        CoordinatorAgent.role_name: CoordinatorAgent,
        MaintainerAgent.role_name: MaintainerAgent,
        CheckerAgent.role_name: CheckerAgent,
    }
    checkpoint_cls = ForersiMaintainCheckpoint
    coordinator_role_cls = CoordinatorAgent
    lead_role_cls = MaintainerAgent
    checker_role_cls = CheckerAgent
    lead_workgroup_name = MAINTAINERS_WORKGROUP_NAME
    checker_workgroup_name = CHECKERS_WORKGROUP_NAME
    lead_checkpoint_field = "maintainer_name"
    session_concluded_reason = "ForeRSI repository maintenance and review session concluded."

    def __init__(
        self,
        config: WorkflowConfig,
        session_directory: Path,
        *,
        cache_directory: Path | None = None,
    ) -> None:
        """Initialize shared stores for `forersi-maintain`."""
        super().__init__(config, session_directory, cache_directory=cache_directory)

    @classmethod
    def extra_paused_checkpoint_reset(cls) -> dict[str, object]:
        """Clear `active_candidate_id` when a paused maintenance session is finalized offline."""
        return {"active_candidate_id": None}

    def extra_retire_cleanup(self) -> None:
        """Clear `active_candidate_id` when retiring unfinished maintenance worktree candidates."""
        self.checkpoint.active_candidate_id = None

    async def run_lead_subflow(self, workspace_id: str) -> None:
        """Drive the 8-step `Maintainer` + 4-pass blind `Checker` loop."""
        await run_maintenance_subflow(self, workspace_id)

    def workflow_accessible_directories(self) -> tuple[Path, ...]:
        """Include `checkpoint.repository_root` when maintaining an external checkout."""
        base_dirs = list(super().workflow_accessible_directories())
        raw_repo = (self.checkpoint.repository_root or "").strip()
        if raw_repo:
            repo_path = Path(raw_repo).expanduser().resolve()
            if repo_path.is_dir() and repo_path not in base_dirs:
                base_dirs.append(repo_path)
        return prune_covered_directories(base_dirs)

    async def ensure_maintainer_member(self, workspace_id: str) -> MaintainerAgent:
        """Ensure one live quota-eligible `MaintainerAgent` in `maintainers`."""
        return cast("MaintainerAgent", await self.ensure_lead_member(workspace_id))
