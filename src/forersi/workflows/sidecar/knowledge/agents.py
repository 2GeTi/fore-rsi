# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner `Coordinator` and `Knowledge` role agents and MCP submission schemas for knowledge sidecars."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from forersi.agent_runtimes.tools.tool_mcp import register_agent_tool
from forersi.config import AgentConfig
from forersi.utils.paths import safe_expanduser
from forersi.workflow_runtimes.base_agent import BaseAgent, ExpectedToolCalls
from forersi.workflow_runtimes.exploration_pool.coordinator import BaseCoordinatorAgent
from forersi.workflow_runtimes.exploration_pool.cycle_checkpoint import LeadCheckerCheckpoint
from forersi.workflow_runtimes.exploration_pool.lead_tools import (
    steer_lead_member_tool,
    submit_lead_checker_task,
)
from forersi.workflow_runtimes.exploration_pool.task import TaskSubmission
from forersi.workflow_runtimes.exploration_pool.task_submission import SubmissionFileInput
from forersi.workflow_runtimes.knowledge.probes import verify_knowledge_turn_precheck
from forersi.workflow_runtimes.knowledge.publication import (
    cleanup_knowledge_bytecode_artifacts,
    compute_knowledge_tree_digest,
    diff_knowledge_snapshots,
    initialize_empty_knowledge_tree,
    snapshot_knowledge_files,
)
from forersi.workflow_runtimes.knowledge.resolver import (
    KnowledgeOutputScope,
    SnapshottedKnowledge,
    parse_knowledge_slice_spec,
    resolve_knowledge_output_target,
)
from forersi.workflow_runtimes.knowledge.store import resolve_knowledge_tree_visibility
from forersi.workflow_runtimes.monitoring.session_monitor import resolve_inspected_primary_path
from forersi.workflow_runtimes.types import RequiredText
from forersi.workflow_runtimes.workgroup import Workgroup

from .staging import ActiveStagingTurn, KnowledgeTurnSubmission

if TYPE_CHECKING:
    from .workflow_base import KnowledgeWorkflowBase

KNOWLEDGE_WORKGROUP_NAME = "knowledge"
KNOWLEDGE_OUTPUT_ENV_VAR = "FORERSI_KNOWLEDGE_OUTPUT"
DEFAULT_META_KNOWLEDGE_PACKAGE = "general"
_DEFAULT_META_KNOWLEDGE_SUBTOPIC = "research-and-learning"
DEFAULT_META_KNOWLEDGE_SLICE = (
    f"{DEFAULT_META_KNOWLEDGE_PACKAGE}/{_DEFAULT_META_KNOWLEDGE_SUBTOPIC}"
)

__all__ = [
    "DEFAULT_META_KNOWLEDGE_PACKAGE",
    "DEFAULT_META_KNOWLEDGE_SLICE",
    "KNOWLEDGE_OUTPUT_ENV_VAR",
    "KNOWLEDGE_WORKGROUP_NAME",
    "KnowledgeAgent",
    "KnowledgeCheckpointBase",
    "KnowledgeCoordinatorAgent",
    "KnowledgeTaskSubmission",
    "SurveyKnowledgeAgent",
    "SurveyScreeningSubmission",
]


class KnowledgeTaskSubmission(TaskSubmission):
    """Structured task declaration for `sidecar-knowledge-{live,distill,survey}` with optional `output_dir`."""

    output_dir: str | None = Field(
        default=None,
        description=(
            "Optional 5-tier target knowledge package directory or scope specification "
            "(`local/knowledge/<pkg>`, `knowledge/<pkg>`, `~/.config/forersi/knowledge/<pkg>`, "
            "`local:<pkg>`, `project:<pkg>`, `user:<pkg>`, `/abs/path/to/pkg`, or `'session'`). "
            "Defaults to `<session>/knowledge/` when omitted."
        ),
    )


class KnowledgeCheckpointBase(LeadCheckerCheckpoint):
    """Shared durable checkpoint fields for `live`, `distill`, and `survey` knowledge workflows."""

    model_config = ConfigDict(extra="ignore")

    knowledge_name: str | None = None
    target_session: str | None = None
    output_target_dir: str | None = None
    curation_turn_number: int = 0
    last_context_reset_turn: int = 0


class SurveyScreeningSubmission(BaseModel):
    """Structured Phase-1 screening exit payload submitted via `complete_survey_screening`."""

    model_config = ConfigDict(extra="forbid")

    topics: list[RequiredText] = Field(
        min_length=1,
        description="Concrete sub-topics selected for 9-section multi-source knowledge synthesis.",
    )
    cached_repos: list[RequiredText] = Field(
        default_factory=list,
        description="On-disk cloned repository directories under `cache/repos/` inspected firsthand.",
    )
    cached_literature: list[RequiredText] = Field(
        default_factory=list,
        description="On-disk unpacked full-text papers, manuals, or writeups under `cache/literature/`.",
    )
    credibility_and_probe_plan: RequiredText = Field(
        description=(
            "Two-layer credibility & migration feasibility assessment: baseline strength vs "
            "weak-baseline inflation, cross-source discrepancies resolved in code/Issues/PRs, "
            "and `<15s` local probes planned or executed for each card."
        ),
    )


class KnowledgeCoordinatorAgent(BaseCoordinatorAgent):
    """Entry `Coordinator` for standalone `sidecar-knowledge-{live,distill,survey}` sessions."""

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: KnowledgeWorkflowBase[Any, Any],
    ) -> None:
        super().__init__(
            agent_name,
            workgroup,
            agent_config,
            workflow=workflow,
            coordinator_tools=(
                self.submit_task,
                self.steer_knowledge,
            ),
        )

    async def submit_task(
        self,
        task_submission: Annotated[
            KnowledgeTaskSubmission | None,
            Field(
                description=(
                    "Inline `KnowledgeTaskSubmission` payload (omit or leave null when passing `submission_file`)."
                )
            ),
        ] = None,
        submission_file: SubmissionFileInput = None,
        output_dir: str | None = None,
        output_scope: KnowledgeOutputScope | None = None,
        *,
        workflow: KnowledgeWorkflowBase[Any, Any],
    ) -> dict[str, object]:
        """Publish or update the knowledge task declaration and explicit 5-tier `output_dir`."""
        parsed_submission, file_output_dir = _extract_knowledge_task_submission(
            task_submission,
            submission_file,
            session_directory=workflow.session_directory,
        )
        effective_output_dir = output_dir if output_dir is not None else file_output_dir
        env_output_dir = (
            parsed_submission.environment_variables.get(KNOWLEDGE_OUTPUT_ENV_VAR) or ""
        ).strip()
        resolved_out: Path | None = None
        if effective_output_dir is not None or output_scope is not None or env_output_dir:
            raw_spec = (effective_output_dir or "").strip() or env_output_dir
            try:
                _, resolved_out = resolve_knowledge_output_target(
                    raw_spec or None,
                    output_scope=output_scope,
                    working_directory=workflow.repository_root_or_cwd(),
                    session_directory=workflow.session_directory,
                )
            except ValueError as error:
                raise ToolError(str(error)) from error
        result = await submit_lead_checker_task(
            parsed_submission,
            None,
            workflow=workflow,
            role_guidance="Allocate `Knowledge` quota >= 1 (blind verification reuses `Checker`).",
        )
        target_session = workflow.resolve_target_session_dir()
        async with workflow.mutate_checkpoint():
            workflow.checkpoint.target_session = str(target_session)
            if resolved_out is not None:
                workflow.checkpoint.output_target_dir = str(resolved_out)
        return {
            **result,
            "target_knowledge_dir": str(workflow.resolve_target_knowledge_dir()),
        }

    async def steer_knowledge(
        self,
        note: RequiredText,
        interpreted_intent: str | None = None,
        expanded_checks: list[str] | None = None,
        urgent: bool = False,
        *,
        workflow: KnowledgeWorkflowBase[Any, Any],
    ) -> dict[str, str]:
        """Deliver an operator topic focus or boundary correction note to `Knowledge` (queued by default; set `urgent=True` to preempt)."""
        return await steer_lead_member_tool(
            note,
            interpreted_intent=interpreted_intent,
            expanded_checks=expanded_checks,
            urgent=urgent,
            workflow=workflow,
        )


class KnowledgeAgent(BaseAgent):
    """Stateful `Knowledge` architect authoring and revising 9-section Markdown cards in private staging."""

    role_name = "Knowledge"
    curation_tools = ExpectedToolCalls(
        step="curate_knowledge",
        tools=frozenset({"submit_knowledge_turn"}),
    )

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: KnowledgeWorkflowBase[Any, Any],
        extra_tools: Sequence[Any] = (),
    ) -> None:
        self.workflow = workflow
        self._active_staging_turn: ActiveStagingTurn | None = None
        self.pending_turn_submission: KnowledgeTurnSubmission | None = None
        tools = [
            register_agent_tool(self.submit_knowledge_turn),
            *extra_tools,
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.refresh_system_prompt()

    def mounted_knowledge_slices(
        self,
    ) -> tuple[tuple[SnapshottedKnowledge, str | None, Path], ...]:
        """Mount built-in `general/research-and-learning` meta-knowledge alongside domain packages.

        Ensures `knowledge-1` always carries the three-pillar meta-knowledge toolbox even when
        the user did not pass `--knowledge general`, while deduplicating any domain knowledge
        packages mounted on the sidecar, `attached_parent`, or `--reference` sessions without
        polluting `target_knowledge_dir`.
        """
        if not self.mounts_session_knowledge:
            return ()
        own_kbs = self.workflow.session_knowledge
        inherited_kbs = self.workflow.inherited_domain_knowledge()
        all_kbs = tuple(dict.fromkeys((*own_kbs, *inherited_kbs)))
        if not all_kbs:
            return ()

        slices: list[tuple[SnapshottedKnowledge, str | None, Path]] = []
        seen: set[tuple[str, str | None]] = set()

        def add_slice(kb: SnapshottedKnowledge, subtopic: str | None) -> None:
            key = (kb.slug, subtopic)
            if key in seen:
                return
            if subtopic and not (kb.directory / subtopic).is_dir():
                return
            focus_dir = kb.resolve_focus_directory(subtopic) if subtopic else kb.directory
            seen.add(key)
            slices.append((kb, subtopic, focus_dir))

        meta_kb = next(
            (
                kb
                for kb in all_kbs
                if kb.slug == DEFAULT_META_KNOWLEDGE_PACKAGE
                or kb.name == DEFAULT_META_KNOWLEDGE_PACKAGE
            ),
            None,
        )
        if (
            meta_kb is not None
            and _DEFAULT_META_KNOWLEDGE_SUBTOPIC in meta_kb.available_categories()
        ):
            add_slice(meta_kb, _DEFAULT_META_KNOWLEDGE_SUBTOPIC)

        requested = (
            self.agent_runtime.agent_config.knowledge
            if hasattr(self, "agent_runtime")
            else self._allocated_knowledge_names
        )
        if requested:
            for raw_spec in requested:
                pkg_tok, subtopic = parse_knowledge_slice_spec(raw_spec)
                pkg_low = pkg_tok.lower()
                matched = next(
                    (
                        kb
                        for kb in all_kbs
                        if kb.slug == pkg_tok
                        or kb.name == pkg_tok
                        or kb.slug.lower() == pkg_low
                        or kb.name.lower() == pkg_low
                    ),
                    None,
                )
                if matched is not None:
                    add_slice(matched, subtopic)
        else:
            explicit_general = self.workflow.explicitly_mounted_full_general_knowledge()
            for kb in all_kbs:
                if meta_kb is not None and kb.slug == meta_kb.slug and not explicit_general:
                    continue
                add_slice(kb, None)
        return tuple(slices)

    def extra_system_prompt_context(self) -> dict[str, Any]:
        """Inject `meta_knowledge_dir` on top of `BaseAgent.refresh_system_prompt` and `extra_prompt_context`."""
        kb_ctx = self.seat_prompt_knowledge_context(self.workflow.knowledge_store)
        meta_dir = next(
            (
                entry["focus_directory"]
                for entry in kb_ctx.get("mounted_knowledge_slices", ())
                if entry.get("slug") == DEFAULT_META_KNOWLEDGE_PACKAGE
                and entry.get("subtopic") == _DEFAULT_META_KNOWLEDGE_SUBTOPIC
            ),
            None,
        )
        return {"meta_knowledge_dir": meta_dir}

    async def run_staged_submission(
        self,
        *,
        staging_turn: ActiveStagingTurn,
        prompt: str,
        expected_tools: ExpectedToolCalls,
        retry_prompt: str,
    ) -> KnowledgeTurnSubmission | None:
        """Bind `staging_turn` onto this agent for one turn and guarantee bytecode cleanup on exit.

        Called by `execute_staged_knowledge_turn` (authoring) and `_run_staged_blind_review_and_publish`
        (rework).

        Output and side effects:
            Returns the validated `KnowledgeTurnSubmission` when `submit_knowledge_turn` succeeded,
            or `None` if the turn ended without submission.
        Failure invariants:
            Unconditionally clears `_active_staging_turn` and `pending_turn_submission` and strips
            `__pycache__`/`.pyc` residue inside staging on normal return, exception, or cancellation.
        """
        self._active_staging_turn = staging_turn
        self.pending_turn_submission = None
        try:
            ok = await self.request_submission(
                prompt,
                expected_tools,
                retry_prompt=retry_prompt,
            )
            return self.pending_turn_submission if ok else None
        finally:
            self._active_staging_turn = None
            self.pending_turn_submission = None
            with suppress(OSError):
                cleanup_knowledge_bytecode_artifacts(staging_turn.staging_dir)
            if (
                staging_turn.staging_overlay_dir is not None
                and staging_turn.staging_overlay_dir.is_dir()
            ):
                with suppress(OSError):
                    cleanup_knowledge_bytecode_artifacts(staging_turn.staging_overlay_dir)

    async def submit_knowledge_turn(
        self,
        summary: str,
        inspected_primary_paths: list[str],
    ) -> dict[str, object]:
        """Validate private `staging_knowledge/`, rebuild staged `index.md`, and latch `pending_review` atomically."""
        self.require_tool_submission("submit_knowledge_turn")
        try:
            submission = KnowledgeTurnSubmission(
                summary=summary,
                inspected_primary_paths=inspected_primary_paths,
            )
        except ValidationError as error:
            raise ToolError(str(error)) from error

        target_sessions = (
            self.workflow.resolve_target_session_dir(),
            *self.workflow.resolve_all_reference_session_dirs(),
        )
        for raw_path in submission.inspected_primary_paths:
            if (
                resolve_inspected_primary_path(
                    raw_path,
                    session_dirs=target_sessions,
                )
                is None
            ):
                raise ToolError(
                    f"`inspected_primary_paths` entry `{raw_path}` does not exist on disk."
                )

        active = self._active_staging_turn
        published_dir = (
            active.target_dir
            if active is not None
            else self.workflow.resolve_target_knowledge_dir()
        )
        staging_dir = (
            active.staging_dir if active is not None else self.workflow.staging.knowledge_dir
        )
        staging_overlay = active.staging_overlay_dir if active is not None else None
        before_files = active.before_files if active is not None else None

        target_visibility = resolve_knowledge_tree_visibility(published_dir)
        if not staging_dir.is_dir():
            await asyncio.to_thread(initialize_empty_knowledge_tree, staging_dir)
        await asyncio.to_thread(cleanup_knowledge_bytecode_artifacts, staging_dir)
        if staging_overlay is not None and staging_overlay.is_dir():
            await asyncio.to_thread(cleanup_knowledge_bytecode_artifacts, staging_overlay)

        resolved_probe = self.workflow.resolve_probe_environment()
        try:
            changed_rels: tuple[str, ...] | None = None
            if before_files is not None:
                after_now = await asyncio.to_thread(
                    snapshot_knowledge_files,
                    staging_dir,
                    overlay_root=staging_overlay,
                )
                turn_diff = diff_knowledge_snapshots(before_files, after_now)
                changed_rels = (*turn_diff.added, *turn_diff.modified)
            articles, executed_probes = await asyncio.to_thread(
                verify_knowledge_turn_precheck,
                staging_dir,
                overlay_root=staging_overlay,
                visibility=target_visibility,
                changed_rel_paths=changed_rels,
                probe_python=resolved_probe.probe_python,
                task_env=resolved_probe.task_env,
                working_directory=resolved_probe.working_directory,
            )
            post_files = await asyncio.to_thread(
                snapshot_knowledge_files,
                staging_dir,
                overlay_root=staging_overlay,
            )
            post_diff = (
                diff_knowledge_snapshots(before_files, post_files)
                if before_files is not None
                else None
            )
            post_changed = (
                (*post_diff.added, *post_diff.modified) if post_diff is not None else changed_rels
            )
            verified_digest = compute_knowledge_tree_digest(
                post_files,
                changed_rel_paths=post_changed,
                probe_python=resolved_probe.probe_python,
            )
        except ValueError as error:
            precheck_error = str(error)[:1200]
            existing_state = await asyncio.to_thread(self.workflow.staging.read_state)
            if existing_state is not None:
                updated_draft = existing_state.model_copy(
                    update={"status": "drafting", "last_precheck_error": precheck_error}
                )
                await asyncio.to_thread(self.workflow.staging.write_state, updated_draft)
            raise ToolError(
                f"9-section knowledge validation failed in `{staging_dir}`: {error}. "
                "Fix the flagged files, citation index, `verify_probe.py` probe, or broken "
                "relative links directly inside staging with your native tools and call "
                "`submit_knowledge_turn` again."
            ) from error

        # Immediately latch `pending_review` on disk inside the tool so any crash or pause
        # between tool return and turn settlement preserves precheck-validated staged cards (and
        # clears `drafting` even when rework removed all rejected drafts leaving zero net delta).
        existing_state = await asyncio.to_thread(self.workflow.staging.read_state)
        if existing_state is not None and post_diff is not None:
            changed_list = (
                list(dict.fromkeys((*post_diff.added, *post_diff.modified, *post_diff.removed)))
                if post_diff.has_changes
                else []
            )
            latched_state = existing_state.model_copy(
                update={
                    "status": "pending_review",
                    "submission": submission,
                    "changed_files": changed_list,
                    "verified_tree_digest": verified_digest if post_diff.has_changes else "",
                    "verified_executed_probes": (
                        list(executed_probes) if post_diff.has_changes else []
                    ),
                    "pending_verdict": None,
                    "pending_verdict_digest": "",
                    "last_precheck_error": "",
                }
            )
            await asyncio.to_thread(self.workflow.staging.write_state, latched_state)

        self.pending_turn_submission = submission
        return {
            "recorded": True,
            "staging_knowledge_dir": str(staging_dir),
            "target_knowledge_dir": str(published_dir),
            "validated_articles": len(articles),
            "executed_probes": list(executed_probes),
        }


class SurveyKnowledgeAgent(KnowledgeAgent):
    """Two-step `Knowledge` researcher for `sidecar-knowledge-survey` (`SURVEY_AND_SCREEN` -> `AUTHOR_KNOWLEDGE`)."""

    screening_tools = ExpectedToolCalls(
        step="survey_and_screen",
        tools=frozenset({"complete_survey_screening"}),
    )
    curation_tools = ExpectedToolCalls(
        step="author_knowledge",
        tools=frozenset({"submit_knowledge_turn"}),
    )

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: KnowledgeWorkflowBase[Any, Any],
    ) -> None:
        self.pending_screening: SurveyScreeningSubmission | None = None
        super().__init__(
            agent_name,
            workgroup,
            agent_config,
            workflow=workflow,
            extra_tools=(register_agent_tool(self.complete_survey_screening),),
        )

    async def complete_survey_screening(
        self,
        topics: list[str],
        credibility_and_probe_plan: str,
        cached_repos: list[str] | None = None,
        cached_literature: list[str] | None = None,
    ) -> dict[str, object]:
        """Record multi-source screening (`cache/{repos,literature}/`) and credibility/probe plan."""
        self.require_tool_submission("complete_survey_screening")
        try:
            screening = SurveyScreeningSubmission(
                topics=topics,
                cached_repos=cached_repos or [],
                cached_literature=cached_literature or [],
                credibility_and_probe_plan=credibility_and_probe_plan,
            )
        except ValidationError as error:
            raise ToolError(str(error)) from error

        for field_label, raw_list in (
            ("cached_repos", screening.cached_repos),
            ("cached_literature", screening.cached_literature),
        ):
            for raw_path in raw_list:
                expanded = safe_expanduser(raw_path)
                if expanded is None or not expanded.exists():
                    raise ToolError(f"`{field_label}` entry `{raw_path}` does not exist on disk.")

        self.pending_screening = screening
        return {
            "recorded": True,
            "topics": len(screening.topics),
            "cached_repos": len(screening.cached_repos),
            "cached_literature": len(screening.cached_literature),
        }


def _extract_knowledge_task_submission(
    task_submission: KnowledgeTaskSubmission | TaskSubmission | Mapping[str, Any] | None,
    submission_file: str | None,
    *,
    session_directory: Path,
) -> tuple[TaskSubmission, str | None]:
    """Validate `KnowledgeTaskSubmission` from inline args or `submission_file` at the tool boundary."""
    if task_submission is not None and submission_file is not None:
        raise ToolError("Pass either `task_submission` or `submission_file`, not both.")
    if task_submission is None and not submission_file:
        raise ToolError("Provide `task_submission` or `submission_file` to `submit_task`.")

    parsed: KnowledgeTaskSubmission
    if submission_file:
        raw_path = safe_expanduser(submission_file.strip())
        if raw_path is None:
            raise ToolError(f"`submission_file` does not exist on disk: `{submission_file}`.")
        target_path = (
            raw_path.resolve()
            if raw_path.is_absolute()
            else (session_directory.resolve() / raw_path).resolve()
        )
        if not target_path.is_file():
            raise ToolError(f"`submission_file` does not exist on disk: `{target_path}`.")
        try:
            payload = json.loads(target_path.read_text(encoding="utf-8"))
            parsed = KnowledgeTaskSubmission.model_validate(payload)
        except (OSError, UnicodeError, json.JSONDecodeError, ValidationError) as error:
            raise ToolError(f"Invalid `submission_file` `{target_path}`: {error}") from error
    elif isinstance(task_submission, KnowledgeTaskSubmission):
        parsed = task_submission
    elif isinstance(task_submission, TaskSubmission):
        parsed = KnowledgeTaskSubmission.model_validate(task_submission.model_dump())
    else:
        try:
            parsed = KnowledgeTaskSubmission.model_validate(task_submission)
        except ValidationError as error:
            raise ToolError(str(error)) from error

    base_submission = TaskSubmission.model_validate(parsed.model_dump(exclude={"output_dir"}))
    return base_submission, parsed.output_dir
