# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Role agents (`CoordinatorAgent`, `MaintainerAgent`, `CheckerAgent`) and candidate provisioning for `forersi-maintain`.

Owns agent role bindings, blind `CheckerAgent` team-chat isolation (`allows_team_messaging = False`),
and isolated Git worktree allocation (`create_maintenance_candidate`). Structured schemas and
deterministic stage/blind-review validators live directly in `validators.py`.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import ValidationError

from forersi.agent_runtimes.tools.tool_mcp import register_agent_tool
from forersi.config import AgentConfig
from forersi.reporting import BASELINE_ID
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationNameInput,
    ExplorationSubmission,
    validate_and_select_parent_anchors,
)
from forersi.workflow_runtimes.exploration_pool.coordinator import BaseCoordinatorAgent
from forersi.workflow_runtimes.exploration_pool.lead_tools import (
    steer_lead_member_tool,
    submit_lead_checker_task,
)
from forersi.workflow_runtimes.exploration_pool.task_submission import (
    SubmissionFileInput,
    TaskSubmissionInput,
    resolve_coordinator_task_submission,
)
from forersi.workflow_runtimes.monitoring.watchdog_reports import WatchdogReports
from forersi.workflow_runtimes.types import RequiredText
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflow_runtimes.workspaces.provisioning import compute_workspace_fingerprint
from forersi.workflows.rsi.change_ledger import run_git_query

from .validators import (
    BlindTechnicalReview,
    MaintenanceCheckDecision,
    MaintenanceMode,
    MaintenanceTurnDecision,
    ScopeAndDesignPlan,
    SliceExecutionReport,
)
from .worktree import (
    provision_candidate_git_worktree,
    refresh_maintenance_codebase_hotspots,
    require_maintenance_candidate_item,
    resolve_git_repository_root,
    slugify_candidate_name,
)

if TYPE_CHECKING:
    from .workflow import ForersiMaintainWorkflow

__all__ = [
    "CheckerAgent",
    "CoordinatorAgent",
    "MaintainerAgent",
    "create_maintenance_candidate",
]


# ------------------------------------------------------------------
# Role agents (`CoordinatorAgent`, `MaintainerAgent`, `CheckerAgent`)
# ------------------------------------------------------------------


class CoordinatorAgent(BaseCoordinatorAgent):
    """User-facing entry agent publishing `forersi-maintain` declarations and remote PR authorization."""

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: ForersiMaintainWorkflow,
    ) -> None:
        super().__init__(
            agent_name,
            workgroup,
            agent_config,
            workflow=workflow,
            coordinator_tools=(
                self.submit_task,
                self.steer_maintainer,
                self.authorize_remote_pr_actions,
            ),
        )

    async def submit_task(
        self,
        task_submission: TaskSubmissionInput = None,
        submission_file: SubmissionFileInput = None,
        *,
        maintenance_mode: MaintenanceMode | None = None,
        allow_remote_pr_actions: bool | None = None,
        flush_knowledge_curation: bool = False,
        knowledge_scout_focus: str | None = None,
        workflow: ForersiMaintainWorkflow,
    ) -> dict[str, object]:
        """Publish or revise a repository maintenance or PR review task (`Maintainer` + `Checker` + `Watchdog` + optional `Knowledge`)."""
        prior_revision = workflow.task.current_task
        prior_watchdog_auto = workflow.checkpoint.watchdog_auto_allocation
        prior_allow_remote = workflow.checkpoint.allow_remote_pr_actions
        prior_active_mode = workflow.checkpoint.active_mode
        prior_locked_mode = workflow.checkpoint.locked_mode
        if prior_revision is not None:
            resolved = resolve_coordinator_task_submission(
                task_submission,
                submission_file,
                session_directory=workflow.session_directory,
            )
            workflow.sync_watchdog_override_on_revision(
                prior_revision.task_submission.agent_team.roles,
                resolved.agent_team.roles,
            )
        if maintenance_mode is not None:
            workflow.checkpoint.active_mode = maintenance_mode
            workflow.checkpoint.locked_mode = maintenance_mode
        if allow_remote_pr_actions is not None:
            workflow.checkpoint.allow_remote_pr_actions = bool(allow_remote_pr_actions)
        elif prior_revision is None:
            workflow.checkpoint.allow_remote_pr_actions = False
        try:
            result = await submit_lead_checker_task(
                task_submission,
                submission_file,
                workflow=workflow,
                role_guidance=(
                    "(allocate `Maintainer` and `Checker`, plus `Watchdog` on `major_structural` "
                    "runs; `Knowledge` via `sidecar-knowledge-live` is auto-derived when omitted "
                    "and `knowledge_curation_interval > 0`)."
                ),
            )
        except BaseException:
            workflow.checkpoint.watchdog_auto_allocation = prior_watchdog_auto
            workflow.checkpoint.allow_remote_pr_actions = prior_allow_remote
            workflow.checkpoint.active_mode = prior_active_mode
            workflow.checkpoint.locked_mode = prior_locked_mode
            raise
        workflow.save_checkpoint()
        return {
            **result,
            "maintenance_mode": workflow.checkpoint.active_mode,
            "locked_mode": workflow.checkpoint.locked_mode,
            "allow_remote_pr_actions": workflow.checkpoint.allow_remote_pr_actions,
            **workflow.apply_coordinator_knowledge_curation_directive(
                reason="Coordinator requested live knowledge curation or blind-spot scouting.",
                flush_knowledge_curation=flush_knowledge_curation,
                knowledge_scout_focus=knowledge_scout_focus,
            ),
        }

    async def authorize_remote_pr_actions(
        self,
        *,
        authorized: bool,
        note: RequiredText,
        workflow: ForersiMaintainWorkflow,
    ) -> dict[str, object]:
        """Enable or revoke permission for `Maintainer` to push branches or create/update/review GitHub PRs."""
        workflow.checkpoint.allow_remote_pr_actions = bool(authorized)
        workflow.save_checkpoint()
        interpreted = (
            "User explicitly authorized remote Git push / GitHub PR actions."
            if authorized
            else "User revoked remote Git push / GitHub PR actions; keep work local."
        )
        await steer_lead_member_tool(
            note,
            interpreted_intent=interpreted,
            workflow=workflow,
        )
        return {
            "allow_remote_pr_actions": workflow.checkpoint.allow_remote_pr_actions,
            "status": "updated",
        }

    async def steer_maintainer(
        self,
        note: RequiredText,
        interpreted_intent: str | None = None,
        expanded_checks: list[str] | None = None,
        urgent: bool = False,
        *,
        workflow: ForersiMaintainWorkflow,
    ) -> dict[str, str]:
        """Deliver an operator steering instruction and expanded checks to `Maintainer` (`urgent=True` preempts active turn)."""
        return await steer_lead_member_tool(
            note,
            interpreted_intent=interpreted_intent,
            expanded_checks=expanded_checks,
            urgent=urgent,
            workflow=workflow,
        )


class MaintainerAgent(BaseAgent):
    """Primary Infrastructure-layer maintainer executing `MAINTAIN_STATE_GRAPH` with slice relay."""

    role_name = "Maintainer"
    step_models = (ScopeAndDesignPlan, SliceExecutionReport, MaintenanceTurnDecision)

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: ForersiMaintainWorkflow,
    ) -> None:
        self.workflow = workflow
        self.reports = WatchdogReports(workflow.session_directory)
        self.review_number = workflow.checkpoint.review_number
        self.review_path: Path | None = None
        self.active_candidate_id: str | None = workflow.checkpoint.active_candidate_id
        self.awaiting_blind_check: bool = False
        self.blind_check_candidate_id: str | None = None
        self.current_plan: ScopeAndDesignPlan | None = None
        self.current_execution: SliceExecutionReport | None = None
        tools = [register_agent_tool(create_maintenance_candidate, maintainer=self)]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.refresh_system_prompt()

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Attribute maintainer token spend and team state to the active or blind-checked candidate."""
        if self.awaiting_blind_check and self.blind_check_candidate_id:
            return (self.blind_check_candidate_id,)
        cid = self.active_candidate_id or self.workflow.checkpoint.active_candidate_id
        return (cid,) if cid else ()

    def has_inflight_external_wait(self) -> bool:
        """Return `True` while waiting at zero tokens on 2-pass blind review or closeout verdict."""
        return self.awaiting_blind_check or bool(self.workflow.checkpoint.pending_closeout_due)


class CheckerAgent(BaseAgent):
    """Independent cross-family reviewer executing zero-poisoning 2-pass blind reviews."""

    role_name = "Checker"
    mounts_session_skills = False
    mounts_session_knowledge = False
    allows_team_messaging = False
    workspace_permission = "read_exec"
    activity_kind = "reviewing"
    step_models = (BlindTechnicalReview, MaintenanceCheckDecision)

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: ForersiMaintainWorkflow,
    ) -> None:
        self.workflow = workflow
        self.active_candidate_id: str | None = None
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow)
        self.update_system_prompt(
            merge_prompts(
                [
                    workflow.render_role_prompt("common/system.j2", {"role_name": self.role_name}),
                    workflow.render_role_prompt("checker/system.j2", {"role_name": self.role_name}),
                ]
            )
        )

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Attribute audit token spend to the candidate worktree currently under review."""
        return (self.active_candidate_id,) if self.active_candidate_id else ()


# ------------------------------------------------------------------
# Transactional candidate Git worktree provisioning MCP tool
# ------------------------------------------------------------------


async def create_maintenance_candidate(
    name: ExplorationNameInput,
    description: RequiredText,
    repository_path: str | None = None,
    git_revision: str = "HEAD",
    parent_exploration_ids: list[str] | None = None,
    primary_parent_id: str | None = None,
    *,
    maintainer: MaintainerAgent,
) -> dict[str, object]:
    """Allocate `#0` baseline reference or an isolated Git worktree candidate under `workspaces/<id>-<slug>/`.

    Called by `MaintainerAgent` in Stage 2 (`IMPLEMENT_SLICE_AND_VERIFY`). Registers `#0` if the
    pool is empty, provisions an isolated worktree anchored to `primary_parent_id`, records its
    base SHA in `checkpoint.candidate_base_revisions`, refreshes `codebase_hotspots.md`, and
    raises `ToolError` if called prematurely in Stage 1 or with invalid anchors.
    """
    workflow = maintainer.workflow
    revision = workflow.task.current_task
    if revision is None:
        raise ToolError("Cannot allocate a candidate before a task revision is active.")
    if maintainer.active_step_name == "scope_and_design":
        raise ToolError(
            "Complete Stage 1 (`submit_scope_and_design_plan`) before calling "
            "`create_maintenance_candidate`."
        )
    effective_mode = (
        maintainer.current_plan.mode
        if maintainer.current_plan is not None
        else workflow.checkpoint.active_mode
    )
    if effective_mode == "audit" or workflow.checkpoint.locked_mode == "audit":
        raise ToolError(
            "Read-only `audit` mode cannot allocate `#1+` candidate worktrees; use `mode='evolve'` "
            "for repository modifications."
        )

    raw_repo = (
        repository_path.strip()
        if repository_path and repository_path.strip()
        else (workflow.checkpoint.repository_root or str(Path.cwd()))
    )
    repository_root = await asyncio.to_thread(resolve_git_repository_root, Path(raw_repo))
    workflow.checkpoint.repository_root = str(repository_root)

    if workflow.exploration_pool.is_empty():
        repo_head = (
            await asyncio.to_thread(run_git_query, repository_root, ["rev-parse", "HEAD"])
        ).strip()
        baseline_fp = (
            f"git:{repo_head}"
            if repo_head
            else await asyncio.to_thread(compute_workspace_fingerprint, repository_root)
        )
        workflow.exploration_pool.add(
            ExplorationItem(
                exploration_id=BASELINE_ID,
                name="ForeRSI repository baseline",
                description=f"Clean `HEAD` baseline of `{repository_root}`.",
                status="mature",
                parent_exploration_ids=[],
                code_workspace_path=str(repository_root),
                verified_workspace_fingerprint=baseline_fp,
                experiment_result="succeeded",
                experiment_summary=f"Repository root `{repository_root.name}`.",
                analysis_summary="Registered ForeRSI repository baseline `#0`.",
                workgroup_name=maintainer.workgroup.workgroup_name,
                explorer_name=maintainer.agent_name,
                explorer_model=maintainer.agent_runtime.agent_config.model,
            ),
            task_revision_number=revision.revision_number,
            record_entry=f"# Baseline #0\n\n- Repository: `{repository_root}`\n",
        )

    try:
        parent_ids, chosen_primary = validate_and_select_parent_anchors(
            workflow.exploration_pool,
            parent_exploration_ids or [BASELINE_ID],
            primary_parent_id=primary_parent_id,
        )
        submission = ExplorationSubmission(
            name=name.strip(),
            description=description.strip(),
            parent_exploration_ids=parent_ids,
        )
    except (ValidationError, ValueError) as error:
        raise ToolError(f"Invalid candidate metadata or parent anchors: {error}") from error

    clean_rev = git_revision.strip() or "HEAD"
    if clean_rev.startswith("-"):
        raise ToolError(f"Invalid `git_revision` {git_revision!r}.")

    existing_ids = [
        int(item.exploration_id)
        for item in workflow.exploration_pool.list()
        if item.exploration_id and item.exploration_id.isdigit()
    ]
    next_id = str((max(existing_ids) + 1) if existing_ids else 1)
    slug = slugify_candidate_name(submission.name)
    worktree_dir = (workflow.workspaces_directory / f"{next_id}-{slug}").resolve()
    workflow.workspaces_directory.mkdir(mode=0o700, parents=True, exist_ok=True)

    primary_parent = require_maintenance_candidate_item(workflow, chosen_primary)
    parent_ws = (
        Path(primary_parent.code_workspace_path).resolve()
        if (
            primary_parent.code_workspace_path and Path(primary_parent.code_workspace_path).is_dir()
        )
        else repository_root
    )
    await asyncio.to_thread(
        provision_candidate_git_worktree,
        repository_root=repository_root,
        worktree_dir=worktree_dir,
        git_revision=clean_rev,
        chosen_primary=chosen_primary,
        parent_workspace=parent_ws,
    )

    cand_item = ExplorationItem(
        exploration_id=next_id,
        name=submission.name,
        description=description.strip(),
        status="exploring",
        parent_exploration_ids=parent_ids,
        provisioned_from_parent_id=chosen_primary,
        code_workspace_path=str(worktree_dir),
        workgroup_name=maintainer.workgroup.workgroup_name,
        explorer_name=maintainer.agent_name,
        explorer_model=maintainer.agent_runtime.agent_config.model,
    )
    created_id = workflow.exploration_pool.add(
        cand_item,
        task_revision_number=revision.revision_number,
        record_entry=f"# Candidate #{next_id}: {submission.name}\n\n{submission.description}\n",
    )
    head_sha = (await asyncio.to_thread(run_git_query, worktree_dir, ["rev-parse", "HEAD"])).strip()
    if head_sha:
        workflow.checkpoint.candidate_base_revisions[created_id] = head_sha
    if effective_mode != "review_pr":
        workflow.checkpoint.active_mode = "evolve"
        workflow.checkpoint.locked_mode = "evolve"
    maintainer.active_candidate_id = created_id
    workflow.checkpoint.active_candidate_id = created_id
    maintainer.sync_turn_active_work_bindings()
    workflow.save_checkpoint()
    await asyncio.to_thread(
        refresh_maintenance_codebase_hotspots,
        workflow,
        maintainer,
    )
    record_path = (
        workflow.exploration_pool.item_directory(created_id, cand_item.name)
        / cand_item.exploration_record_path
    )
    return {
        "candidate_id": created_id,
        "provisioned_from_parent_id": chosen_primary,
        "worktree_path": str(worktree_dir),
        "repository_root": str(repository_root),
        "record_path": str(record_path),
        "allow_remote_pr_actions": workflow.checkpoint.allow_remote_pr_actions,
    }
