# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Role agents, minimal schemas, and MCP tools for `forersi-maintain` (zero slice freezer or 8-bool gates)."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from forersi.agent_runtimes.tools.tool_mcp import register_agent_tool
from forersi.config import AgentConfig
from forersi.reporting import BASELINE_ID
from forersi.utils.paths import AGENT_ACCESSIBLE_DIR_MODE
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.coordinator_agent import (
    BaseCoordinatorAgent,
    SubmissionFileInput,
    TaskSubmissionInput,
)
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationNameInput,
    ExplorationSubmission,
    validate_and_select_parent_anchors,
)
from forersi.workflow_runtimes.exploration_pool.git_lineage import resolve_node_snapshot_ref
from forersi.workflow_runtimes.lead_checker_workflow import (
    steer_lead_member_tool,
    submit_lead_checker_task,
)
from forersi.workflow_runtimes.monitoring.watchdog_reports import WatchdogReports
from forersi.workflow_runtimes.types import RequiredText
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflow_runtimes.workspaces.change_ledger import run_git_query
from forersi.workflow_runtimes.workspaces.provisioning import compute_workspace_fingerprint
from forersi.workflow_runtimes.workspaces.reclamation import provision_workspace_from_parent

from .worktree import (
    compute_candidate_change_ledger,
    enforce_worktree_cleanliness,
    provision_candidate_git_worktree,
    prune_upstream_issue_lines,
    remote_git_push_policy_env,
    require_maintenance_candidate_item,
    resolve_git_repository_root,
    slugify_candidate_name,
    sync_remote_git_push_policy,
)

if TYPE_CHECKING:
    from .workflow import ForersiMaintainWorkflow

__all__ = [
    "REMOTE_PR_COMMAND_RE",
    "CheckerAgent",
    "CoordinatorAgent",
    "MaintainerAgent",
    "MaintenanceAction",
    "MaintenanceCheckDecision",
    "MaintenanceRejectionKind",
    "MaintenanceTurnDecision",
    "commit_maintenance_turn",
    "create_maintenance_candidate",
    "prune_upstream_issue",
    "validate_maintenance_check",
]

REMOTE_PR_COMMAND_RE = re.compile(
    r"(?:^|[;&|]\s*+|\s)(?:git\s++(?:(?!push\b|git\b)\S++\s++)*+push\b"
    r"|gh\s++pr\s++(?:create|edit|merge|review|comment|close|reopen|ready)\b"
    r"|gh\s++api\b[^\n]*?\s(?:-X|--method)\s*+(?:POST|PUT|PATCH|DELETE)\b)",
    re.IGNORECASE,
)

type MaintenanceAction = Literal[
    "continue_iteration", "retire_candidate", "promote_candidate", "finish"
]
type MaintenanceRejectionKind = Literal["premise_or_bloat", "local_defect"]


class MaintenanceTurnDecision(BaseModel):
    """Unified Maintainer turn submission (no `mode='audit'` bypass, no slice freezer)."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_maintenance_turn"
    action: MaintenanceAction
    candidate_id: str | None = None
    commands_executed: list[str] = Field(default_factory=list)
    analysis_summary: RequiredText
    experiment_summary: str | None = None
    report_path: str | None = None
    confirmed_stop_condition: str | None = None
    finalize_session: bool = False


class MaintenanceCheckDecision(BaseModel):
    """Unified zero-history blind `Checker` verdict (no 8-boolean gatekeeping theater)."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_maintenance_check"
    inspected_files: list[str] = Field(min_length=1)
    approved: bool
    rejection_kind: MaintenanceRejectionKind | None = None
    reason: RequiredText
    followup_notes: list[str] = Field(default_factory=list)
    confirmed_stop_condition: str | None = None


class CoordinatorAgent(BaseCoordinatorAgent):
    """Entry agent publishing maintenance tasks and explicit remote PR authorization."""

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
        allow_remote_pr_actions: bool | None = None,
        workflow: ForersiMaintainWorkflow,
    ) -> dict[str, object]:
        """Publish or revise a ForeRSI maintenance task (tri-state `allow_remote_pr_actions`: `None` preserves existing state, default `False`)."""
        result = await submit_lead_checker_task(
            task_submission,
            submission_file,
            workflow=workflow,
            role_guidance="Allocate `Maintainer` and `Checker` quotas >= 1.",
        )
        if allow_remote_pr_actions is not None:
            workflow.checkpoint.allow_remote_pr_actions = bool(allow_remote_pr_actions)
            workflow.save_checkpoint()
        sync_remote_git_push_policy(
            workflow.session_directory,
            allow_remote_pr_actions=workflow.checkpoint.allow_remote_pr_actions,
        )
        return {**result, "allow_remote_pr_actions": workflow.checkpoint.allow_remote_pr_actions}

    async def authorize_remote_pr_actions(
        self, *, authorized: bool, note: RequiredText, workflow: ForersiMaintainWorkflow
    ) -> dict[str, object]:
        """Explicitly grant or revoke permission to run `git push` or GitHub PR mutations."""
        workflow.checkpoint.allow_remote_pr_actions = bool(authorized)
        workflow.save_checkpoint()
        sync_remote_git_push_policy(
            workflow.session_directory,
            allow_remote_pr_actions=workflow.checkpoint.allow_remote_pr_actions,
        )
        interpreted = (
            "User explicitly authorized remote Git push / GitHub PR actions."
            if authorized
            else "User revoked remote Git push / GitHub PR actions; keep commits local."
        )
        await steer_lead_member_tool(note, interpreted_intent=interpreted, workflow=workflow)
        return {"allow_remote_pr_actions": workflow.checkpoint.allow_remote_pr_actions}

    async def steer_maintainer(
        self,
        note: RequiredText,
        interpreted_intent: str | None = None,
        expanded_checks: list[str] | None = None,
        *,
        workflow: ForersiMaintainWorkflow,
    ) -> dict[str, str]:
        """Deliver an operator steering note to `Maintainer`."""
        return await steer_lead_member_tool(
            note,
            interpreted_intent=interpreted_intent,
            expanded_checks=expanded_checks,
            workflow=workflow,
        )


class MaintainerAgent(BaseAgent):
    """Infrastructure-layer maintainer editing isolated Git worktrees with Pass-0 net subtraction."""

    role_name = "Maintainer"
    enables_knowledge_search = True
    step_models = (MaintenanceTurnDecision,)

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
        self.active_candidate_id: str | None = workflow.checkpoint.active_candidate_id
        self.awaiting_blind_check, self.blind_check_candidate_id = False, None
        tools = [
            register_agent_tool(create_maintenance_candidate, maintainer=self),
            register_agent_tool(prune_upstream_issue, maintainer=self),
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.agent_runtime.extra_env_overrides.update(
            remote_git_push_policy_env(
                workflow.session_directory,
                allow_remote_pr_actions=workflow.checkpoint.allow_remote_pr_actions,
            )
        )
        self.refresh_system_prompt()

    def active_usage_node_ids(self) -> tuple[str, ...]:
        cid = (
            self.blind_check_candidate_id
            if self.awaiting_blind_check
            else (self.active_candidate_id or self.workflow.checkpoint.active_candidate_id)
        )
        return (cid,) if cid else ()

    def has_inflight_external_wait(self) -> bool:
        return self.awaiting_blind_check or bool(self.workflow.checkpoint.pending_closeout_due)


class CheckerAgent(BaseAgent):
    """Zero-history cross-family blind `Checker` verifying worktrees under tamper-proof git fingerprints."""

    role_name = "Checker"
    mounts_session_skills = False
    mounts_session_knowledge = False
    allows_team_messaging = False
    activity_kind = "reviewing"
    step_models = (MaintenanceCheckDecision,)

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: ForersiMaintainWorkflow,
    ) -> None:
        self.workflow, self.active_candidate_id = workflow, None
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow)
        self.system_prompt = merge_prompts(
            [
                workflow.render_role_prompt("common/system.j2", {"role_name": self.role_name}),
                workflow.render_role_prompt("checker/system.j2", {"role_name": self.role_name}),
            ]
        )

    def active_usage_node_ids(self) -> tuple[str, ...]:
        return (self.active_candidate_id,) if self.active_candidate_id else ()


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
    """Allocate `#0` repo baseline and an isolated Git worktree `#1+` under `workspaces/<id>-<slug>/`."""
    wf = maintainer.workflow
    if (rev := wf.task.current_task) is None:
        raise ToolError("Cannot allocate a candidate before a task revision is active.")
    raw_repo = (
        repository_path.strip()
        if repository_path and repository_path.strip()
        else (wf.checkpoint.repository_root or str(Path.cwd()))
    )
    repo_root = await asyncio.to_thread(resolve_git_repository_root, Path(raw_repo))
    wf.checkpoint.repository_root = str(repo_root)
    wg_name = maintainer.workgroup.workgroup_name
    actor_name = maintainer.agent_name
    actor_model = maintainer.agent_runtime.agent_config.model

    if wf.exploration_pool.is_empty():
        sha = (await asyncio.to_thread(run_git_query, repo_root, ["rev-parse", "HEAD"])).strip()
        fp = (
            f"git:{sha}"
            if sha
            else await asyncio.to_thread(compute_workspace_fingerprint, repo_root)
        )
        wf.exploration_pool.add(
            ExplorationItem(
                exploration_id=BASELINE_ID,
                name="ForeRSI repository baseline",
                description=f"Clean `HEAD` baseline of `{repo_root}`.",
                status="mature",
                parent_exploration_ids=[],
                code_workspace_path=str(repo_root),
                verified_workspace_fingerprint=fp,
                experiment_result="succeeded",
                experiment_summary=f"Repository root `{repo_root.name}`.",
                analysis_summary="Registered repository baseline `#0`.",
                workgroup_name=wg_name,
                explorer_name=actor_name,
                explorer_model=actor_model,
            ),
            task_revision_number=rev.revision_number,
            record_entry=f"# Baseline #0\n\n- Repository: `{repo_root}`\n",
        )

    try:
        parent_ids, chosen_primary = validate_and_select_parent_anchors(
            wf.exploration_pool,
            parent_exploration_ids or [BASELINE_ID],
            primary_parent_id=primary_parent_id,
            require_mature_anchor=True,
        )
        submission = ExplorationSubmission(
            name=name.strip(), description=description.strip(), parent_exploration_ids=parent_ids
        )
    except (ValidationError, ValueError) as error:
        raise ToolError(f"Invalid candidate metadata or parent anchors: {error}") from error

    if (clean_rev := git_revision.strip() or "HEAD").startswith("-"):
        raise ToolError(f"Invalid `git_revision` {git_revision!r}.")
    ids = [
        int(it.exploration_id)
        for it in wf.exploration_pool.list()
        if it.exploration_id and it.exploration_id.isdigit()
    ]
    next_id = str((max(ids) + 1) if ids else 1)
    wt_dir = (
        wf.workspaces_directory / f"{next_id}-{slugify_candidate_name(submission.name)}"
    ).resolve()
    wf.workspaces_directory.mkdir(mode=AGENT_ACCESSIBLE_DIR_MODE, parents=True, exist_ok=True)
    parent = require_maintenance_candidate_item(wf, chosen_primary)
    parent_live_ws = (
        Path(parent.code_workspace_path).resolve()
        if parent.code_workspace_path and Path(parent.code_workspace_path).is_dir()
        else None
    )
    restored_reclaimed_parent = False
    reclaimed_parent_base_sha: str | None = None
    if clean_rev == "HEAD" and chosen_primary != BASELINE_ID and parent_live_ws is None:
        restored_reclaimed_parent = await asyncio.to_thread(
            provision_workspace_from_parent,
            wf.exploration_pool,
            chosen_primary,
            wt_dir,
            overwrite_non_empty=True,
        )
        if not restored_reclaimed_parent:
            raise ToolError(
                f"Parent candidate #{chosen_primary} worktree is missing on disk and could not be "
                "restored from its Git snapshot ref or archived patch; choose another mature "
                "parent or pass an explicit `git_revision`."
            )
        parent_snap = await asyncio.to_thread(
            resolve_node_snapshot_ref,
            wf.exploration_pool,
            chosen_primary,
            exclude_workspace=wt_dir,
        )
        if parent_snap is not None:
            verified_sha = (
                await asyncio.to_thread(
                    run_git_query,
                    wt_dir,
                    ["rev-parse", "--verify", f"{parent_snap.commit_sha}^{{commit}}"],
                )
            ).strip()
            if verified_sha:
                reclaimed_parent_base_sha = verified_sha
    else:
        await asyncio.to_thread(
            provision_candidate_git_worktree,
            repository_root=repo_root,
            worktree_dir=wt_dir,
            git_revision=clean_rev,
            chosen_primary=chosen_primary,
            parent_workspace=parent_live_ws or repo_root,
        )
    cid = wf.exploration_pool.add(
        ExplorationItem(
            exploration_id=next_id,
            name=submission.name,
            description=submission.description,
            status="exploring",
            parent_exploration_ids=parent_ids,
            provisioned_from_parent_id=chosen_primary,
            code_workspace_path=str(wt_dir),
            workgroup_name=wg_name,
            explorer_name=actor_name,
            explorer_model=actor_model,
        ),
        task_revision_number=rev.revision_number,
        record_entry=f"# Candidate #{next_id}: {submission.name}\n\n{submission.description}\n",
    )
    base_sha = (
        reclaimed_parent_base_sha
        or (await asyncio.to_thread(run_git_query, wt_dir, ["rev-parse", "HEAD"])).strip()
    )
    if base_sha:
        wf.checkpoint.candidate_base_revisions[cid] = base_sha
    maintainer.active_candidate_id = wf.checkpoint.active_candidate_id = cid
    wf.save_checkpoint()
    result: dict[str, object] = {
        "candidate_id": cid,
        "provisioned_from_parent_id": chosen_primary,
        "worktree_path": str(wt_dir),
        "repository_root": str(repo_root),
        "allow_remote_pr_actions": wf.checkpoint.allow_remote_pr_actions,
    }
    if restored_reclaimed_parent:
        result["restored_reclaimed_parent_workspace"] = True
    return result


async def prune_upstream_issue(
    issues_file: RequiredText, match_substrings: list[str], *, maintainer: MaintainerAgent
) -> dict[str, object]:
    """Delete verified-fixed or falsified bullet entries from a writable `upstream_issues.md` file."""
    target = Path(issues_file.strip()).expanduser().resolve()
    if any(
        target.is_relative_to(ref.directory.resolve())
        for ref in maintainer.workflow.reference_sessions
    ):
        raise ToolError(f"Refusing to edit read-only `--reference` file `{target}`.")
    return {
        "issues_file": str(target),
        "removed_lines": await asyncio.to_thread(
            prune_upstream_issue_lines, target, match_substrings
        ),
    }


def commit_maintenance_turn(
    maintainer: MaintainerAgent, decision: MaintenanceTurnDecision
) -> MaintenanceTurnDecision:
    """Validate remote-PR guard, worktree hygiene, and candidate state before blind review."""
    wf = maintainer.workflow
    cmds = [cmd.strip() for cmd in decision.commands_executed if cmd and cmd.strip()]
    if not wf.checkpoint.allow_remote_pr_actions and any(
        REMOTE_PR_COMMAND_RE.search(c) for c in cmds
    ):
        raise ToolError(
            "Remote `git push` / `gh pr` actions are NOT authorized (`allow_remote_pr_actions=False`)."
        )
    cid = (
        decision.candidate_id.strip().lstrip("#")
        if decision.candidate_id and decision.candidate_id.strip()
        else maintainer.active_candidate_id
    )
    if decision.action in ("retire_candidate", "promote_candidate"):
        if not cid or cid == BASELINE_ID:
            raise ToolError(f"`{decision.action}` requires a derived worktree candidate `#1+`.")
        cand = require_maintenance_candidate_item(wf, cid)
        if cand.status in ("mature", "retired"):
            raise ToolError(f"Candidate #{cid} is already settled ({cand.status}).")
        if decision.action == "promote_candidate":
            if not cand.code_workspace_path or not Path(cand.code_workspace_path).is_dir():
                raise ToolError(f"Candidate #{cid} worktree directory is missing on disk.")
            enforce_worktree_cleanliness(wt := Path(cand.code_workspace_path).resolve())
            if not compute_candidate_change_ledger(wf, wt, cand)[2].has_code_or_doc_changes:
                raise ToolError(
                    f"Candidate #{cid} has zero Git diff; verify changes in the isolated worktree or retire the candidate."
                )
    elif decision.action == "finish":
        mature = [
            it
            for it in wf.exploration_pool.list()
            if it.exploration_id != BASELINE_ID and it.status == "mature"
        ]
        if not mature:
            raise ToolError(
                "Promote at least one verified candidate to `mature` before calling `finish`."
            )
        cand = (
            require_maintenance_candidate_item(wf, cid)
            if (
                cid
                and cid != BASELINE_ID
                and require_maintenance_candidate_item(wf, cid).status == "mature"
            )
            else mature[-1]
        )
        cid = cand.exploration_id
        if cand.verified_workspace_fingerprint:
            if not cand.code_workspace_path or not Path(cand.code_workspace_path).is_dir():
                raise ToolError(
                    f"Mature candidate #{cid} worktree directory is missing on disk; "
                    "re-promote a verified candidate before calling `finish`."
                )
            before_fp = compute_workspace_fingerprint(Path(cand.code_workspace_path).resolve())
            if before_fp != cand.verified_workspace_fingerprint:
                raise ToolError(
                    f"Mature candidate #{cid} worktree fingerprint changed since promotion "
                    f"(`verified={cand.verified_workspace_fingerprint}` -> `current={before_fp}`); "
                    "re-promote the updated candidate before calling `finish`."
                )
    pub_report: str | None = None
    if decision.report_path and decision.report_path.strip():
        try:
            pub = maintainer.reports.publish(Path(decision.report_path.strip()))
        except (OSError, ValueError) as error:
            raise ToolError(str(error)) from error
        pub_report = str(pub)
    return decision.model_copy(
        update={
            "candidate_id": cid,
            "commands_executed": cmds,
            "report_path": pub_report,
            "confirmed_stop_condition": _validate_stop_condition(
                wf,
                decision.confirmed_stop_condition,
                valid=decision.action in ("promote_candidate", "finish"),
            ),
        }
    )


def validate_maintenance_check(
    workflow: ForersiMaintainWorkflow,
    decision: MaintenanceCheckDecision,
    *,
    base_directory: Path | None = None,
) -> MaintenanceCheckDecision:
    """Validate zero-history blind `Checker` verdict without multi-boolean gatekeeping theater."""
    for raw in decision.inspected_files:
        p = Path(raw.strip()).expanduser()
        if not (
            p if (p.is_absolute() or base_directory is None) else (base_directory / p)
        ).exists():
            raise ToolError(f"`inspected_files` entry `{raw}` does not exist.")
    if decision.approved and base_directory and base_directory.is_dir():
        enforce_worktree_cleanliness(base_directory)
    return decision.model_copy(
        update={
            "rejection_kind": None
            if decision.approved
            else (decision.rejection_kind or "local_defect"),
            "reason": decision.reason.strip(),
            "followup_notes": [n.strip() for n in decision.followup_notes if n and n.strip()],
            "confirmed_stop_condition": _validate_stop_condition(
                workflow, decision.confirmed_stop_condition, valid=decision.approved
            ),
        }
    )


def _validate_stop_condition(
    workflow: ForersiMaintainWorkflow, raw_stop: str | None, *, valid: bool
) -> str | None:
    if not (clean := raw_stop.strip() if raw_stop and raw_stop.strip() else None):
        return None
    if not valid:
        raise ToolError("`confirmed_stop_condition` cannot be set for this action.")
    declared = (
        workflow.task.current_task.task_submission.constraints.stop_conditions
        if workflow.task.current_task
        else ()
    )
    if declared and clean not in declared:
        raise ToolError(f"`confirmed_stop_condition` {clean!r} not in {list(declared)}.")
    return clean
