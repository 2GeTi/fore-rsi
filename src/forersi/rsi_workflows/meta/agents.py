# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Layer-2 `MetaArchitect` and `MetaChecker` roles and step-scoped MCP tools."""

from typing import TYPE_CHECKING, ClassVar, Literal, cast

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, ValidationError

from forersi.agent_runtimes.tool_mcp import register_agent_tool
from forersi.config import AgentConfig
from forersi.workflow_runtimes.base_agent import BaseAgent, ExpectedToolCalls
from forersi.workflow_runtimes.exploration_pool import query_explorations
from forersi.workflow_runtimes.knowledge_base import KnowledgeBase
from forersi.workflow_runtimes.meta_workflow_store import MetaRevisionStage
from forersi.workflow_runtimes.trajectory_digest import inspect_session_trajectories
from forersi.workflow_runtimes.types import RequiredText, SingleLineText

if TYPE_CHECKING:
    from pathlib import Path

    from forersi.workflow_runtimes.base_workflow import BaseWorkflow
    from forersi.workflow_runtimes.task import TaskRevision
    from forersi.workflow_runtimes.workgroup import Workgroup

    from .workflow import MetaWorkflowMixin

__all__ = [
    "MetaArchitectAgent",
    "MetaCheckerAgent",
    "WorkflowEvolutionSubmission",
]


class WorkflowEvolutionSubmission(BaseModel):
    """Validated payload submitted by `MetaArchitect` at the end of a `bootstrap` or `evolve` step."""

    model_config = ConfigDict(extra="forbid", strict=True)
    summary: RequiredText = Field(
        description="Causal diagnosis of task/trajectory bottlenecks and concise summary of workflow updates."
    )
    changed_files: list[SingleLineText] = Field(
        default_factory=list,
        description="Paths modified relative to `<session>/meta_workflow/<workflow_slug>/`.",
    )
    converged: bool = Field(
        default=False,
        description="Set True when trajectories confirm the workflow is already well-calibrated.",
    )
    nudges: dict[str, str] = Field(
        default_factory=dict,
        description="Optional targeted online notices keyed by `<workgroup>/<agent>`.",
    )
    suggested_directions: list[SingleLineText] = Field(
        default_factory=list,
        description="Optional concrete Layer-1 directions queued for Explorer workgroups.",
    )
    explorer_concurrency_cap: PositiveInt | None = Field(
        default=None,
        description=(
            "Optional online Explorer concurrency cap (>= 1) when trajectories show hardware "
            "queue saturation; omit or pass null to use the full configured Explorer quota."
        ),
    )


class MetaArchitectAgent(BaseAgent):
    """Author and evolve `<session>/meta_workflow/<workflow_slug>/` from task & trajectory evidence."""

    role_name: ClassVar[str] = "MetaArchitect"

    def __init__(
        self,
        agent_name: str,
        workgroup: "Workgroup",
        agent_config: AgentConfig,
        *,
        workflow: "BaseWorkflow",
    ) -> None:
        """Bind trajectory forensics, package validation/submission, and base-patch MCP tools."""
        meta_wf = cast("MetaWorkflowMixin", workflow)
        self.meta_workflow = meta_wf
        self.latest_submission: WorkflowEvolutionSubmission | None = None
        super().__init__(
            agent_name,
            workgroup,
            agent_config,
            workflow=workflow,
            tools=(
                register_agent_tool(inspect_session_trajectories, caller=self),
                register_agent_tool(
                    query_explorations, exploration_pool=meta_wf.exploration_pool
                ),
                register_agent_tool(record_workflow_knowledge_entry, architect=self),
                register_agent_tool(propose_base_patch, architect=self),
                register_agent_tool(submit_workflow_evolution, architect=self),
            ),
        )
        self.system_prompt = meta_wf.render_meta_prompt("architect/system.j2")

    async def bootstrap_workflow(
        self,
        *,
        task_revision: "TaskRevision",
        digest_json: str | None = None,
        digest_path: "Path | None" = None,
        checker_feedback: str | None = None,
    ) -> WorkflowEvolutionSubmission | None:
        """Craft initial workflow revision `v1` before Layer-1 exploration starts."""
        self.latest_submission = None
        prompt = self.meta_workflow.render_meta_prompt(
            "architect/bootstrap.j2",
            {
                "task_file_path": task_revision.revision_file_path.resolve(),
                "digest_json": digest_json,
                "digest_path": digest_path,
                "checker_feedback": checker_feedback,
            },
        )
        expected = ExpectedToolCalls(
            step="bootstrap_workflow",
            tools=frozenset({"submit_workflow_evolution"}),
        )
        if not await self.request_submission(prompt, expected):
            return None
        return self.latest_submission

    async def evolve_workflow(
        self,
        *,
        stage: MetaRevisionStage,
        task_revision: "TaskRevision",
        digest_json: str,
        digest_path: "Path | None" = None,
        checker_feedback: str | None = None,
    ) -> WorkflowEvolutionSubmission | None:
        """Evolve `v2` (`probe`) or `v3` (`co_evolve`) using live session trajectory forensics."""
        self.latest_submission = None
        manifest = self.meta_workflow.meta_store.manifest_or_default()
        prompt = self.meta_workflow.render_meta_prompt(
            "architect/evolve.j2",
            {
                "stage": stage,
                "current_revision": manifest.revision,
                "target_revision": min(manifest.max_revisions, manifest.revision + 1),
                "task_file_path": task_revision.revision_file_path.resolve(),
                "digest_json": digest_json,
                "digest_path": digest_path,
                "checker_feedback": checker_feedback,
            },
        )
        expected = ExpectedToolCalls(
            step=f"evolve_workflow_{stage}",
            tools=frozenset({"submit_workflow_evolution"}),
        )
        if not await self.request_submission(prompt, expected):
            return None
        return self.latest_submission


class MetaCheckerAgent(BaseAgent):
    """Audit `MetaArchitect` evolutions for generality, safety, and causal grounding in trajectories."""

    role_name: ClassVar[str] = "MetaChecker"

    def __init__(
        self,
        agent_name: str,
        workgroup: "Workgroup",
        agent_config: AgentConfig,
        *,
        workflow: "BaseWorkflow",
    ) -> None:
        """Bind trajectory inspection, exploration queries, and `submit_meta_check`."""
        meta_wf = cast("MetaWorkflowMixin", workflow)
        self.meta_workflow = meta_wf
        self.latest_decision: tuple[bool, str] | None = None
        super().__init__(
            agent_name,
            workgroup,
            agent_config,
            workflow=workflow,
            tools=(
                register_agent_tool(inspect_session_trajectories, caller=self),
                register_agent_tool(
                    query_explorations, exploration_pool=meta_wf.exploration_pool
                ),
                register_agent_tool(submit_meta_check, checker=self),
            ),
        )
        self.system_prompt = meta_wf.render_meta_prompt("checker/system.j2")

    async def check_evolution(
        self,
        *,
        stage: MetaRevisionStage,
        task_revision: "TaskRevision",
        submission: WorkflowEvolutionSubmission,
        digest_json: str,
        digest_path: "Path | None" = None,
    ) -> tuple[bool, str] | None:
        """Review `submission` and return `(approved, feedback)` once `submit_meta_check` succeeds."""
        self.latest_decision = None
        manifest = self.meta_workflow.meta_store.manifest_or_default()
        prompt = self.meta_workflow.render_meta_prompt(
            "checker/check_evolution.j2",
            {
                "stage": stage,
                "target_revision": min(manifest.max_revisions, manifest.revision + 1),
                "task_file_path": task_revision.revision_file_path.resolve(),
                "submission": submission,
                "digest_json": digest_json,
                "digest_path": digest_path,
            },
        )
        expected = ExpectedToolCalls(
            step=f"check_evolution_{stage}",
            tools=frozenset({"submit_meta_check"}),
        )
        if not await self.request_submission(prompt, expected):
            return None
        return self.latest_decision


async def submit_workflow_evolution(
    summary: RequiredText,
    changed_files: list[str] | None = None,
    converged: bool = False,
    nudges: dict[str, str] | None = None,
    suggested_directions: list[str] | None = None,
    explorer_concurrency_cap: PositiveInt | None = None,
    *,
    architect: MetaArchitectAgent,
) -> dict[str, object]:
    """Validate `<session>/meta_workflow/<workflow_slug>/` and submit the workflow evolution."""
    architect.require_tool_submission("submit_workflow_evolution")
    try:
        payload = WorkflowEvolutionSubmission(
            summary=summary,
            changed_files=changed_files or [],
            converged=converged,
            nudges=nudges or {},
            suggested_directions=suggested_directions or [],
            explorer_concurrency_cap=explorer_concurrency_cap,
        )
    except ValidationError as error:
        raise ToolError(f"Invalid workflow evolution submission: {error}") from error

    try:
        architect.meta_workflow.validate_candidate_package()
    except (TypeError, ValueError) as error:
        raise ToolError(str(error)) from error

    architect.latest_submission = payload
    return {
        "accepted": True,
        "converged": payload.converged,
        "changed_files": payload.changed_files,
        "explorer_concurrency_cap": payload.explorer_concurrency_cap,
    }


async def record_workflow_knowledge_entry(
    kind: Literal["knowledge", "meta-knowledge"],
    entry_path: RequiredText,
    summary: RequiredText,
    category_title: str | None = None,
    *,
    architect: MetaArchitectAgent,
) -> dict[str, object]:
    """Validate and index `<category>/<slug>.md` inside `<workflow_slug>/knowledge_base/<kind>/`."""
    pkg_dir = architect.meta_workflow.meta_store.package_directory()
    package_kb = KnowledgeBase(pkg_dir)
    try:
        entry = package_kb.record(kind, entry_path, summary, category_title=category_title)
    except (FileNotFoundError, ValueError) as error:
        raise ToolError(str(error)) from error
    return {
        "kind": entry.kind,
        "entry": entry.relative_path,
        "index_path": str(package_kb.session_index_path(kind)),
    }


async def propose_base_patch(
    slug: SingleLineText,
    title: SingleLineText,
    target_files: list[str],
    rationale_markdown: RequiredText,
    unified_diff: RequiredText,
    *,
    architect: MetaArchitectAgent,
) -> dict[str, object]:
    """Record a unified diff `.patch` + rationale `.md` targeting ForeRSI's `base` for human review."""
    store = architect.meta_workflow.meta_store
    manifest = store.ensure_scaffold()
    try:
        record = store.record_base_patch(
            manifest,
            slug=slug,
            title=title,
            target_files=target_files,
            rationale_markdown=rationale_markdown,
            unified_diff=unified_diff,
        )
    except ValueError as error:
        raise ToolError(str(error)) from error
    return {
        "slug": record.slug,
        "patch_path": str(store.directory / record.patch_file),
        "rationale_path": str(store.directory / record.rationale_file),
    }


async def submit_meta_check(
    approved: bool,
    feedback: RequiredText,
    *,
    checker: MetaCheckerAgent,
) -> dict[str, object]:
    """Record `MetaChecker`'s approval or actionable revision feedback for the candidate evolution."""
    checker.require_tool_submission("submit_meta_check")
    clean_feedback = feedback.strip()
    if not clean_feedback:
        raise ToolError("`feedback` must not be empty.")
    checker.latest_decision = (approved, clean_feedback)
    return {"approved": approved}
