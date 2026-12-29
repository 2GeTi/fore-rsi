# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Shared `Knowledge` role agents, 5-tier output resolution, and `<1ms` snapshot-rollback blind review."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shlex
import sqlite3
import sys
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Annotated, Any, ClassVar

from loguru import logger
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from forersi.agent_runtimes.tools.tool_mcp import register_agent_tool
from forersi.config import AgentConfig, WorkflowConfig
from forersi.utils.paths import (
    prune_covered_directories,
    remove_directory_tree,
    replace_path,
    write_private_text,
)
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent, ExpectedToolCalls
from forersi.workflow_runtimes.base_workflow import ReferenceSession
from forersi.workflow_runtimes.exploration_pool.coordinator import BaseCoordinatorAgent
from forersi.workflow_runtimes.exploration_pool.cycle_checkpoint import LeadCheckerCheckpoint
from forersi.workflow_runtimes.exploration_pool.lead_checker_workflow import (
    LeadCheckerPoolWorkflow,
)
from forersi.workflow_runtimes.exploration_pool.lead_tools import (
    steer_lead_member_tool,
    submit_lead_checker_task,
)
from forersi.workflow_runtimes.exploration_pool.operator_intent import (
    format_operator_steering_directive,
    operator_intent_file_path,
    record_operator_intent,
)
from forersi.workflow_runtimes.exploration_pool.sqlite_store import read_only_sqlite_uri
from forersi.workflow_runtimes.exploration_pool.task import TaskSubmission
from forersi.workflow_runtimes.exploration_pool.task_state import read_latest_task_revision
from forersi.workflow_runtimes.exploration_pool.task_submission import SubmissionFileInput
from forersi.workflow_runtimes.handoffs.register import append_working_register_reminder
from forersi.workflow_runtimes.handoffs.turn_errors import AgentStepSubmissionError
from forersi.workflow_runtimes.knowledge.resolver import (
    KnowledgeOutputScope,
    SnapshottedKnowledge,
    load_snapshotted_session_knowledge,
    parse_knowledge_slice_spec,
    resolve_knowledge_output_target,
)
from forersi.workflow_runtimes.knowledge.store import (
    INDEX_FILENAME,
    KNOWLEDGE_DIR_NAME,
    KNOWLEDGE_PROBE_PYTHON_ENV_VAR,
    LOCAL_OVERLAY_SNAPSHOT_PREFIX,
    KnowledgeTurnDiff,
    cleanup_knowledge_bytecode_artifacts,
    compute_knowledge_tree_digest,
    diff_knowledge_snapshots,
    initialize_empty_knowledge_tree,
    is_companion_overlay_only_dir,
    knowledge_template_path,
    locate_public_knowledge_anchor,
    resolve_knowledge_probe_python,
    resolve_sibling_local_overlay_dir,
    resolve_sibling_local_overlay_path,
    restore_knowledge_files,
    snapshot_knowledge_files,
    verify_knowledge_turn_precheck,
)
from forersi.workflow_runtimes.monitoring.session_monitor import (
    collect_target_accessible_directories,
    resolve_monitored_session_target,
)
from forersi.workflow_runtimes.runtime.run_settlement import run_teardown_sequence
from forersi.workflow_runtimes.runtime.subworkflows import (
    read_persisted_session_references,
    resolve_enclosing_parent_session_dir,
    resolve_sidecar_target_session_dir,
)
from forersi.workflow_runtimes.standards import PrincipleTopic, resolve_principle_paths
from forersi.workflow_runtimes.types import RequiredText
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflows.sidecar.checker.attach import AttachedCheckerSidecar
from forersi.workflows.sidecar.checker.checker import KnowledgeReviewMode, KnowledgeReviewSpec

KNOWLEDGE_WORKGROUP_NAME = "knowledge"
KNOWLEDGE_OUTPUT_ENV_VAR = "FORERSI_KNOWLEDGE_OUTPUT"
DEFAULT_META_KNOWLEDGE_PACKAGE = "general"
DEFAULT_META_KNOWLEDGE_SUBTOPIC = "research-and-learning"
DEFAULT_META_KNOWLEDGE_SLICE = f"{DEFAULT_META_KNOWLEDGE_PACKAGE}/{DEFAULT_META_KNOWLEDGE_SUBTOPIC}"
PENDING_REVIEW_DIR_NAME = "pending_review"
PENDING_DRAFT_DIR_NAME = "pending_draft"
PENDING_REVIEW_MANIFEST_FILENAME = "manifest.json"
PENDING_REVIEW_CANDIDATE_SUBDIR = "candidate_files"
PENDING_REVIEW_OVERLAY_SUBDIR = "overlay_files"
_MAX_BLIND_REWORK_ROUNDS = 1

__all__ = [
    "DEFAULT_META_KNOWLEDGE_SLICE",
    "KNOWLEDGE_OUTPUT_ENV_VAR",
    "KNOWLEDGE_WORKGROUP_NAME",
    "PENDING_DRAFT_DIR_NAME",
    "PENDING_REVIEW_CANDIDATE_SUBDIR",
    "PENDING_REVIEW_DIR_NAME",
    "PENDING_REVIEW_MANIFEST_FILENAME",
    "PENDING_REVIEW_OVERLAY_SUBDIR",
    "KnowledgeAgent",
    "KnowledgeCheckpointBase",
    "KnowledgeCoordinatorAgent",
    "KnowledgeTaskSubmission",
    "KnowledgeTurnOutcome",
    "KnowledgeTurnSubmission",
    "KnowledgeWorkflowBase",
    "PendingKnowledgeDraft",
    "PendingKnowledgeReview",
    "SurveyKnowledgeAgent",
    "SurveyScreeningSubmission",
    "read_pending_knowledge_draft_manifest",
    "read_pending_knowledge_review_manifest",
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


class KnowledgeTurnSubmission(BaseModel):
    """Structured turn exit payload submitted via `submit_knowledge_turn`."""

    model_config = ConfigDict(extra="forbid")

    summary: RequiredText = Field(
        description=(
            "Concise factual summary of 9-section articles added, revised, merged, or deleted "
            "(or why zero durable cards warranted change), including exact experimental setup "
            "boundaries and any prior cards updated or removed due to primary counter-evidence."
        )
    )
    inspected_primary_paths: list[RequiredText] = Field(
        min_length=1,
        description=(
            "Primary on-disk evidence files inspected firsthand during this turn (raw `artifacts/`, "
            "workspace diffs/sources, transcripts, or unpacked papers and cloned repos in `cache/`)."
        ),
    )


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


class KnowledgeTurnOutcome(BaseModel):
    """Outcome of one `execute_knowledge_turn_with_review` cycle."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    submission: KnowledgeTurnSubmission
    turn_diff: KnowledgeTurnDiff
    approved: bool
    checker_reason: str


class PendingKnowledgeReview(BaseModel):
    """Precheck-validated knowledge candidate staged when budget/shutdown interrupts blind review."""

    model_config = ConfigDict(extra="ignore")

    mode: KnowledgeReviewMode
    target_knowledge_dir: str
    overlay_knowledge_dir: str | None = None
    before_tree_digest: str
    submission: KnowledgeTurnSubmission
    changed_files: list[str] = Field(default_factory=list)
    batch_node_ids: list[str] = Field(default_factory=list)
    scout_trigger_signatures: list[str] = Field(default_factory=list)
    scout_explicit_focuses: list[str] = Field(default_factory=list)
    dossier_path: str | None = None
    evidence_paths: list[str] = Field(default_factory=list)
    interrupted_reason: str = ""
    verified_tree_digest: str = ""
    verified_executed_probes: list[str] = Field(default_factory=list)


class PendingKnowledgeDraft(BaseModel):
    """Unsettled or precheck-failing knowledge draft staged on interruption so authored work is never wiped."""

    model_config = ConfigDict(extra="ignore")

    mode: KnowledgeReviewMode
    target_knowledge_dir: str
    overlay_knowledge_dir: str | None = None
    before_tree_digest: str
    changed_files: list[str] = Field(default_factory=list)
    last_precheck_error: str = ""
    interrupted_reason: str = ""
    batch_node_ids: list[str] = Field(default_factory=list)
    scout_trigger_signatures: list[str] = Field(default_factory=list)
    scout_explicit_focuses: list[str] = Field(default_factory=list)


def _write_staged_knowledge_bundle_sync(
    staging_target_dir: Path,
    *,
    manifest: BaseModel,
    candidate_files: Mapping[str, bytes],
) -> Path:
    """Atomically persist `manifest.json` and candidate/overlay files into `staging_target_dir`."""
    resolved_dir = staging_target_dir.expanduser().resolve()
    resolved_dir.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    staging_dir = resolved_dir.with_name(f".{resolved_dir.name}.tmp-{os.getpid()}")
    if staging_dir.exists():
        remove_directory_tree(staging_dir, ignore_errors=True)
    staging_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        base_dir = staging_dir / PENDING_REVIEW_CANDIDATE_SUBDIR
        overlay_dir = staging_dir / PENDING_REVIEW_OVERLAY_SUBDIR
        for rel_posix, payload in sorted(candidate_files.items()):
            if rel_posix.startswith(LOCAL_OVERLAY_SNAPSHOT_PREFIX):
                dest = overlay_dir / rel_posix.removeprefix(LOCAL_OVERLAY_SNAPSHOT_PREFIX)
            else:
                dest = base_dir / rel_posix
            dest.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
            dest.write_bytes(payload)
            with suppress(OSError):
                dest.chmod(0o644)
        manifest_path = staging_dir / PENDING_REVIEW_MANIFEST_FILENAME
        write_private_text(
            manifest_path,
            json.dumps(manifest.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        )
        if resolved_dir.exists():
            remove_directory_tree(resolved_dir, ignore_errors=True)
        replace_path(staging_dir, resolved_dir)
    except BaseException:
        remove_directory_tree(staging_dir, ignore_errors=True)
        raise
    return resolved_dir / PENDING_REVIEW_MANIFEST_FILENAME


def _load_staged_knowledge_bundle_files_sync(bundle_dir: Path) -> dict[str, bytes]:
    """Read staged candidate and overlay files from `bundle_dir` into a knowledge snapshot mapping."""
    resolved_dir = bundle_dir.expanduser().resolve()
    files: dict[str, bytes] = {}
    base_dir = resolved_dir / PENDING_REVIEW_CANDIDATE_SUBDIR
    if base_dir.is_dir():
        for entry in sorted(base_dir.rglob("*")):
            if entry.is_file() and not entry.is_symlink():
                files[entry.relative_to(base_dir).as_posix()] = entry.read_bytes()
    overlay_dir = resolved_dir / PENDING_REVIEW_OVERLAY_SUBDIR
    if overlay_dir.is_dir():
        for entry in sorted(overlay_dir.rglob("*")):
            if entry.is_file() and not entry.is_symlink():
                rel = entry.relative_to(overlay_dir).as_posix()
                files[f"{LOCAL_OVERLAY_SNAPSHOT_PREFIX}{rel}"] = entry.read_bytes()
    return files


def read_pending_knowledge_review_manifest(
    manifest_path: Path,
) -> PendingKnowledgeReview | None:
    """Read and validate one staged `PendingKnowledgeReview` manifest, returning `None` if absent/invalid."""
    if not manifest_path.is_file():
        return None
    try:
        return PendingKnowledgeReview.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValidationError):
        return None


def read_pending_knowledge_draft_manifest(
    manifest_path: Path,
) -> PendingKnowledgeDraft | None:
    """Read and validate one staged `PendingKnowledgeDraft` manifest, returning `None` if absent/invalid."""
    if not manifest_path.is_file():
        return None
    try:
        return PendingKnowledgeDraft.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValidationError):
        return None


def _list_snapshot_card_paths(files: Mapping[str, bytes]) -> list[str]:
    """Return sorted `<category>/<slug>.md` article paths present in a knowledge snapshot."""
    cards: list[str] = []
    for rel_posix in sorted(files):
        if rel_posix.startswith(LOCAL_OVERLAY_SNAPSHOT_PREFIX):
            continue
        parts = rel_posix.split("/")
        if len(parts) == 2 and parts[1].endswith(".md") and parts[1] != INDEX_FILENAME:
            cards.append(rel_posix)
    return cards


# ------------------------------------------------------------------
# Entry `Coordinator` and `Knowledge` role agents
# ------------------------------------------------------------------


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
        workflow.checkpoint.target_session = str(target_session)
        if resolved_out is not None:
            workflow.checkpoint.output_target_dir = str(resolved_out)
        workflow.save_checkpoint()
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
    """Stateful `Knowledge` architect authoring and revising 9-section Markdown cards in place."""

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
        self.active_target_knowledge_dir: Path | None = None
        self.active_paired_overlay_dir: Path | None = None
        self.active_before_files: Mapping[str, bytes] | None = None
        self.pending_turn_submission: KnowledgeTurnSubmission | None = None
        self.last_precheck_error: str = ""
        self.last_verified_precheck: tuple[str, tuple[str, ...]] | None = None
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
            and DEFAULT_META_KNOWLEDGE_SUBTOPIC in meta_kb.available_categories()
        ):
            add_slice(meta_kb, DEFAULT_META_KNOWLEDGE_SUBTOPIC)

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
                and entry.get("subtopic") == DEFAULT_META_KNOWLEDGE_SUBTOPIC
            ),
            None,
        )
        return {"meta_knowledge_dir": meta_dir}

    async def submit_knowledge_turn(
        self,
        summary: str,
        inspected_primary_paths: list[str],
    ) -> dict[str, object]:
        """Rebuild `index.md`, run `<3ms` 9-section + full-tree link validation, and submit turn."""
        self.require_tool_submission("submit_knowledge_turn")
        try:
            submission = KnowledgeTurnSubmission(
                summary=summary,
                inspected_primary_paths=inspected_primary_paths,
            )
        except ValidationError as error:
            raise ToolError(str(error)) from error

        for raw_path in submission.inspected_primary_paths:
            if not Path(raw_path).expanduser().exists():
                raise ToolError(
                    f"`inspected_primary_paths` entry `{raw_path}` does not exist on disk."
                )

        target_dir = (
            self.active_target_knowledge_dir or self.workflow.resolve_target_knowledge_dir()
        )
        paired_overlay = (
            self.active_paired_overlay_dir
            if self.active_target_knowledge_dir is not None
            else resolve_sibling_local_overlay_dir(target_dir)
        )
        if not target_dir.is_dir():
            await asyncio.to_thread(initialize_empty_knowledge_tree, target_dir)
        await asyncio.to_thread(cleanup_knowledge_bytecode_artifacts, target_dir)
        if paired_overlay is not None and paired_overlay.is_dir():
            await asyncio.to_thread(cleanup_knowledge_bytecode_artifacts, paired_overlay)
        self.last_precheck_error = ""
        self.last_verified_precheck = None
        task_env, working_dir = self.workflow.resolve_probe_environment()
        resolved_probe_py = resolve_knowledge_probe_python(
            task_env=task_env,
            working_directory=working_dir,
        )
        try:
            changed_rels: tuple[str, ...] | None = None
            if self.active_before_files is not None:
                after_now = await asyncio.to_thread(
                    snapshot_knowledge_files,
                    target_dir,
                    overlay_root=paired_overlay,
                )
                turn_diff = diff_knowledge_snapshots(self.active_before_files, after_now)
                changed_rels = (*turn_diff.added, *turn_diff.modified)
            articles, executed_probes = await asyncio.to_thread(
                verify_knowledge_turn_precheck,
                target_dir,
                overlay_root=paired_overlay,
                changed_rel_paths=changed_rels,
                probe_python=resolved_probe_py,
                task_env=task_env,
                working_directory=working_dir,
            )
            post_files = await asyncio.to_thread(
                snapshot_knowledge_files,
                target_dir,
                overlay_root=paired_overlay,
            )
            post_changed = (
                tuple(
                    (
                        *diff_knowledge_snapshots(self.active_before_files, post_files).added,
                        *diff_knowledge_snapshots(self.active_before_files, post_files).modified,
                    )
                )
                if self.active_before_files is not None
                else changed_rels
            )
            verified_digest = compute_knowledge_tree_digest(
                post_files,
                changed_rel_paths=post_changed,
                probe_python=resolved_probe_py,
            )
            self.last_verified_precheck = (verified_digest, executed_probes)
        except ValueError as error:
            self.last_precheck_error = str(error)[:1200]
            raise ToolError(
                f"9-section knowledge validation failed in `{target_dir}`: {error}. "
                "Fix the flagged files, citation index, `verify_probe.py` probe, or broken "
                "relative links directly in place with your native tools and call "
                "`submit_knowledge_turn` again."
            ) from error

        self.pending_turn_submission = submission
        return {
            "recorded": True,
            "target_knowledge_dir": str(target_dir),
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
                if not Path(raw_path).expanduser().exists():
                    raise ToolError(f"`{field_label}` entry `{raw_path}` does not exist on disk.")

        self.pending_screening = screening
        return {
            "recorded": True,
            "topics": len(screening.topics),
            "cached_repos": len(screening.cached_repos),
            "cached_literature": len(screening.cached_literature),
        }


# ------------------------------------------------------------------
# Shared `KnowledgeWorkflowBase` with single-owner `sidecar-checker` reuse
# ------------------------------------------------------------------


class KnowledgeWorkflowBase[
    CheckpointT: KnowledgeCheckpointBase,
    LeadT: KnowledgeAgent,
](LeadCheckerPoolWorkflow[CheckpointT, LeadT, LeadT]):
    """Shared base for `sidecar-knowledge-live`, `sidecar-knowledge-distill`, and `sidecar-knowledge-survey`.

    In-place memory-snapshot turn flow:
        `snapshot_knowledge_files(target_dir)` (< 0.5 ms `before_files`)
            --> `knowledge-1` edits `target_dir` directly via native CLI tools
            --> `submit_knowledge_turn` rebuilds `index.md` + validates 9 sections & links (< 3 ms)
            --> `diff_knowledge_snapshots(before_files, after_files)`
                +-- [no changes] --> return immediately (0 Checker tokens)
                +-> [has changes] --> `sidecar-checker` blind diff review
                                        +-- [approved] --> refresh knowledge index & commit
                                        +-> [rejected] --> at most 1 rework round, else `<1ms`
                                                           `restore_knowledge_files(before_files)`
    """

    coordinator_role_cls = KnowledgeCoordinatorAgent
    lead_role_cls: ClassVar[type[BaseAgent]] = KnowledgeAgent
    checker_role_cls: ClassVar[type[BaseAgent]] = KnowledgeAgent
    agent_roles: ClassVar[Mapping[str, type[BaseAgent]]] = {
        KnowledgeCoordinatorAgent.role_name: KnowledgeCoordinatorAgent,
        KnowledgeAgent.role_name: KnowledgeAgent,
    }
    lead_workgroup_name = KNOWLEDGE_WORKGROUP_NAME
    checker_workgroup_name = KNOWLEDGE_WORKGROUP_NAME
    lead_checkpoint_field = "knowledge_name"
    owns_exploration_pool: ClassVar[bool] = False
    companion_role_names: ClassVar[frozenset[str]] = frozenset({"Checker"})
    knowledge: ClassVar[tuple[str | Path, ...]] = (DEFAULT_META_KNOWLEDGE_SLICE,)
    knowledge_review_mode: ClassVar[KnowledgeReviewMode] = "live"

    def __init__(
        self,
        config: WorkflowConfig,
        session_directory: Path,
        *,
        cache_directory: Path | None = None,
    ) -> None:
        self.parent_checker_sidecar: AttachedCheckerSidecar | None = None
        self._owned_checker_sidecar: AttachedCheckerSidecar | None = None
        self._steering_lock = asyncio.Lock()
        super().__init__(config, session_directory, cache_directory=cache_directory)
        self.bind_reference_sessions(())
        self.on_session_knowledge_refreshed()

    def bind_reference_sessions(self, reference_sessions: Sequence[ReferenceSession]) -> None:
        """Bind `--reference` sessions, defaulting to the enclosing parent session under `subworkflows/`."""
        if not reference_sessions:
            enclosing_parent = resolve_enclosing_parent_session_dir(self.session_directory)
            if enclosing_parent is not None and not read_persisted_session_references(
                self.session_directory
            ):
                super().bind_reference_sessions(
                    (ReferenceSession(name=enclosing_parent.name, directory=enclosing_parent),)
                )
                if hasattr(self, "knowledge_store"):
                    self.knowledge_store.package_roots = (
                        self.effective_knowledge_roots() or self.knowledge_dirs
                    )
                return
        super().bind_reference_sessions(reference_sessions)
        if hasattr(self, "knowledge_store"):
            self.knowledge_store.package_roots = (
                self.effective_knowledge_roots() or self.knowledge_dirs
            )

    async def after_lead_subflow(self) -> None:
        """Shut down standalone `AttachedCheckerSidecar` cleanly when owned by this session."""
        await self._close_owned_checker_sidecar()

    async def close_workflow(self) -> None:
        """Ensure any owned `AttachedCheckerSidecar` is drained before closing workflow stores."""
        await run_teardown_sequence(
            self._close_owned_checker_sidecar,
            super().close_workflow,
        )

    async def _close_owned_checker_sidecar(self) -> None:
        """Idempotently close `_owned_checker_sidecar` propagating this session's completion outcome."""
        owned_checker = self._owned_checker_sidecar
        self._owned_checker_sidecar = None
        if owned_checker is not None:
            await owned_checker.close(completed=self.is_concluding_as_completed())

    def active_checker_sidecar(self) -> AttachedCheckerSidecar:
        """Return parent's single `sidecar-checker` when attached, else lazy-mount one standalone."""
        if self.parent_checker_sidecar is not None:
            return self.parent_checker_sidecar
        parent_sidecar = getattr(self.attached_parent, "checker_sidecar", None)
        if isinstance(parent_sidecar, AttachedCheckerSidecar):
            return parent_sidecar
        if self._owned_checker_sidecar is None:
            self._owned_checker_sidecar = AttachedCheckerSidecar(self)
        return self._owned_checker_sidecar

    def repository_root_or_cwd(self) -> Path:
        """Return enclosing repository root when detectable, else `Path.cwd()`."""
        for anchor in (self.session_directory, Path.cwd()):
            cur = anchor.expanduser().resolve()
            for candidate in (cur, *cur.parents):
                if (candidate / "pyproject.toml").is_file() or (candidate / ".git").exists():
                    return candidate
        return Path.cwd().resolve()

    def resolve_target_session_dir(self) -> Path:
        """Resolve attached parent, `--reference` session, enclosing parent, or own session without mutating state."""
        resolved = resolve_sidecar_target_session_dir(
            self,
            persist_checkpoint=False,
            fallback_own_session=True,
        )
        assert resolved is not None
        return resolved

    def resolve_all_reference_session_dirs(self) -> tuple[Path, ...]:
        """Return all bound `--reference` session directories (or `resolve_target_session_dir()`)."""
        if self.attached_parent is not None:
            return (self.attached_parent.session_directory.resolve(),)
        enclosing = resolve_enclosing_parent_session_dir(self.session_directory)
        sibling_root = enclosing.parent if enclosing is not None else self.session_directory.parent
        if self.reference_sessions:
            dirs: list[Path] = []
            for ref in self.reference_sessions:
                _, _, resolved = resolve_monitored_session_target(sibling_root, str(ref.directory))
                if resolved not in dirs:
                    dirs.append(resolved)
            if dirs:
                return tuple(dirs)
        fallback_refs = read_persisted_session_references(self.session_directory) or tuple(
            r.strip() for r in self.config.references if r and r.strip()
        )
        if fallback_refs:
            ref_dirs: list[Path] = []
            for raw_ref in fallback_refs:
                _, _, resolved = resolve_monitored_session_target(sibling_root, raw_ref)
                if resolved.is_dir() and resolved not in ref_dirs:
                    ref_dirs.append(resolved)
            if ref_dirs:
                return tuple(ref_dirs)
        target = self.resolve_target_session_dir()
        return (target,) if target.is_dir() else ()

    def resolve_target_knowledge_dir(self) -> Path:
        """Resolve the 5-tier target knowledge directory purely read-only without mutating checkpoint state."""
        if self.attached_parent is not None:
            return self.attached_parent.knowledge_store.directory.resolve()
        if saved_out := (self.checkpoint.output_target_dir or "").strip():
            return Path(saved_out).expanduser().resolve()

        rev = self.task.current_task
        env_out = (
            (rev.task_submission.environment_variables.get(KNOWLEDGE_OUTPUT_ENV_VAR) or "").strip()
            if rev is not None
            else ""
        ) or os.environ.get(KNOWLEDGE_OUTPUT_ENV_VAR, "").strip()
        if env_out:
            _, resolved = resolve_knowledge_output_target(
                env_out,
                working_directory=self.repository_root_or_cwd(),
                session_directory=self.session_directory,
            )
            return resolved

        return (self.session_directory / KNOWLEDGE_DIR_NAME).resolve()

    def resolve_paired_overlay_dir(self, target_dir: Path | None = None) -> Path | None:
        """Return the absolute `<base>/local/knowledge/[<group>/]<pkg>` companion overlay path for a public `target_dir`, or `None`."""
        effective_target = (
            target_dir.expanduser().resolve()
            if target_dir is not None
            else self.resolve_target_knowledge_dir()
        )
        cand = resolve_sibling_local_overlay_path(effective_target)
        if cand is None:
            return None
        resolved_cand = Path(os.path.abspath(cand.expanduser()))
        if resolved_cand.exists() or resolved_cand.is_symlink():
            return resolved_cand.resolve() if is_companion_overlay_only_dir(resolved_cand) else None
        cur = resolved_cand.parent
        while True:
            if cur.is_symlink() or cur.is_file():
                return None
            if cur.is_dir() and (
                (cur / INDEX_FILENAME).exists() or (cur / INDEX_FILENAME).is_symlink()
            ):
                return None
            if cur.name == KNOWLEDGE_DIR_NAME and cur.parent.name == "local":
                break
            if cur.parent == cur:
                break
            cur = cur.parent
        return resolved_cand

    def explicitly_mounted_full_general_knowledge(self) -> bool:
        """Return `True` when CLI `--knowledge`, parent session, or `extra_knowledge` mounted full `general`."""
        raw_specs: list[str] = [*(str(s) for s in self.config.knowledge)]
        if self.task.current_task is not None:
            raw_specs.extend(self.task.current_task.task_submission.extra_knowledge)
        if self.attached_parent is not None:
            raw_specs.extend(str(s) for s in self.attached_parent.config.knowledge)
            if self.attached_parent.task.current_task is not None:
                raw_specs.extend(
                    self.attached_parent.task.current_task.task_submission.extra_knowledge
                )
        for raw in raw_specs:
            for token in raw.split(","):
                cleaned = token.strip().strip("/\\").lower()
                if cleaned == DEFAULT_META_KNOWLEDGE_PACKAGE or cleaned.endswith(
                    f"/{DEFAULT_META_KNOWLEDGE_PACKAGE}"
                ):
                    return True
        return False

    def inherited_domain_knowledge(self) -> tuple[SnapshottedKnowledge, ...]:
        """Return read-only domain knowledge packages snapshotted on `attached_parent` or `--reference` sessions."""
        seen_slugs = {kb.slug.lower() for kb in self.session_knowledge}
        inherited: list[SnapshottedKnowledge] = []
        if self.attached_parent is not None:
            for kb in self.attached_parent.session_knowledge:
                key = kb.slug.lower()
                if key not in seen_slugs and kb.directory.is_dir():
                    seen_slugs.add(key)
                    inherited.append(kb)
            return tuple(inherited)

        for ref_dir in self.resolve_all_reference_session_dirs():
            if ref_dir == self.session_directory.resolve() or not ref_dir.is_dir():
                continue
            for kb in load_snapshotted_session_knowledge(ref_dir):
                key = kb.slug.lower()
                if key not in seen_slugs and kb.directory.is_dir():
                    seen_slugs.add(key)
                    inherited.append(kb)
        return tuple(inherited)

    def effective_knowledge_roots(self) -> tuple[Path, ...]:
        """Include built-in meta-knowledge snapshot plus any `attached_parent` / `--reference` domain snapshots."""
        return tuple(
            dict.fromkeys(
                (
                    *super().effective_knowledge_roots(),
                    *(kb.directory for kb in self.inherited_domain_knowledge()),
                )
            )
        )

    def workflow_accessible_directories(self) -> tuple[Path, ...]:
        """Grant native tool access to `<session>`, `<target_knowledge_dir>`, `--reference`, and `cache/`."""
        dirs: list[Path] = [
            *super().workflow_accessible_directories(),
            *(kb.directory for kb in self.inherited_domain_knowledge()),
        ]
        if self.attached_parent is not None:
            dirs.extend(self.attached_parent.workflow_accessible_directories())
        for ref_dir in self.resolve_all_reference_session_dirs():
            if ref_dir.is_dir():
                dirs.extend(
                    collect_target_accessible_directories(
                        ref_dir,
                        pool=(
                            self.attached_parent.exploration_pool
                            if self.attached_parent is not None
                            else None
                        ),
                    )
                )
        target_kb = self.resolve_target_knowledge_dir()
        dirs.append(target_kb if target_kb.is_dir() else target_kb.parent)
        if anchor := locate_public_knowledge_anchor(target_kb):
            base_dir, _ = anchor
            paired_local_root = base_dir / "local"
            if (
                (base_dir / ".git").exists()
                or (base_dir / "pyproject.toml").is_file()
                or paired_local_root.is_dir()
            ):
                dirs.append(paired_local_root)
        return prune_covered_directories(dirs)

    def extra_prompt_context(self) -> dict[str, Any]:
        """Expose target knowledge path, paired local overlay path, reference sessions, and principle guides to `.j2` prompts."""
        parent = self.attached_parent
        inherited: dict[str, Any] = {}
        if parent is not None:
            hook = getattr(parent, "active_prompt_context", None)
            raw = hook() if callable(hook) else parent.extra_prompt_context()
            if isinstance(raw, Mapping):
                inherited.update(raw)
        local_session = self.session_directory.expanduser().resolve()
        target_session = self.resolve_target_session_dir()
        target_kb = self.resolve_target_knowledge_dir()
        paired_overlay_dir = self.resolve_paired_overlay_dir(target_kb)
        local_intent_candidate = operator_intent_file_path(local_session)
        local_operator_intent_path = (
            local_intent_candidate
            if (target_session != local_session and local_intent_candidate.is_file())
            else None
        )
        standards = [
            str(p)
            for p in resolve_principle_paths(("ui_copy", "code_style", "eval", "code_review"))
        ]
        reanchor_paths = [
            *([str(local_operator_intent_path)] if local_operator_intent_path is not None else []),
            str(operator_intent_file_path(target_session)),
            *standards,
        ]
        return {
            **inherited,
            "session_directory": self.session_directory,
            "workspaces_directory": (target_session / "workspaces").resolve(),
            "target_session_directory": target_session,
            "target_knowledge_dir": target_kb,
            "target_index_path": (target_kb / "index.md").resolve(),
            "paired_overlay_dir": paired_overlay_dir,
            "shared_directory": (target_session / "shared").resolve(),
            "shared_docs": self.target_shared_docs(),
            "target_profile_path": (target_session / "shared" / "target_profile.md").resolve(),
            "runbook_path": (target_session / "shared" / "experiment_runbook.md").resolve(),
            "frontier_brief_path": (
                target_session / "explorations" / "frontier_brief.md"
            ).resolve(),
            "operator_intent_path": operator_intent_file_path(target_session),
            "local_operator_intent_path": local_operator_intent_path,
            "article_template_path": knowledge_template_path(language="en"),
            "article_zh_template_path": knowledge_template_path(language="zh"),
            "principle_paths": standards,
            "principle_reanchor_paths": reanchor_paths,
        }

    def render_role_prompt(
        self,
        template: str,
        context: Mapping[str, Any] | None = None,
        *,
        exploration_id: str | None = None,
    ) -> str:
        """Render `template` across optional parent overlay roots and own `prompts_dirs` with `<1ms` fault rollback."""
        return self.render_attached_sidecar_prompt(
            template,
            context,
            allowed_prefixes=("common/", "knowledge/"),
            exploration_id=exploration_id,
            shared_docs=self.target_shared_docs(),
        )

    async def deliver_lead_steering(
        self,
        note: str,
        *,
        interpreted_intent: str | None = None,
        expanded_checks: list[str] | None = None,
        urgent: bool = False,
    ) -> None:
        """Persist `steer_knowledge` intent; queue for next boundary by default or steer in place when `urgent=True`."""
        from forersi.workflow_runtimes.base_agent import AgentState
        from forersi.workflow_runtimes.handoffs.turn_errors import TURN_RUNTIME_EXCEPTIONS
        from forersi.workflow_runtimes.state_graph import format_direct_speaker_note

        cleaned = note.strip()
        merged_msg = format_operator_steering_directive(
            cleaned,
            interpreted_intent=interpreted_intent,
            expanded_checks=expanded_checks,
        )
        steered_in_place = False
        lead_group = self.workgroups.workgroups_by_name.get(self.lead_workgroup_name)
        leads = lead_group.members_of_role(self.lead_role_cls) if lead_group is not None else []
        if urgent and merged_msg and leads:
            lead = leads[0]
            if lead.state == AgentState.RUNNING:
                sender_label = BaseAgent.sender_label(self.coordinator)
                steered_msg = format_direct_speaker_note(
                    sender_label,
                    merged_msg,
                    multi_speaker=False,
                )
                try:
                    async with asyncio.timeout(5.0):
                        if await lead.send_message(
                            steered_msg,
                            mode="steer",
                            sender=self.coordinator,
                        ):
                            steered_in_place = True
                except (TimeoutError, *TURN_RUNTIME_EXCEPTIONS) as error:
                    logger.warning(
                        "Could not steer {} in place; buffering for next turn: {}",
                        lead.get_full_name(),
                        error,
                    )
        async with self._steering_lock:
            self.checkpoint.steering_revision += 1
            await asyncio.to_thread(
                record_operator_intent,
                self.session_directory,
                source="User note (`Coordinator`)",
                note=cleaned,
                interpreted_intent=interpreted_intent,
                expanded_checks=expanded_checks,
            )
            if merged_msg and not steered_in_place:
                existing = (self.checkpoint.pending_feedback or "").strip()
                existing_blocks = {blk.strip() for blk in existing.split("\n\n") if blk.strip()}
                if merged_msg not in existing_blocks:
                    self.checkpoint.pending_feedback = (
                        f"{existing}\n\n{merged_msg}".strip() if existing else merged_msg
                    )
            if "operator_steering" not in self.checkpoint.pending_wake_reasons:
                self.checkpoint.pending_wake_reasons.append("operator_steering")
            self.save_checkpoint()
        self.notify_operator_interrupt()

    async def _build_knowledge_step_prompt(
        self,
        agent: LeadT,
        *,
        template_name: str,
        tool_name: str,
        active_step: str,
        target_dir: Path,
        paired_overlay_dir: Path | None,
        prompt_context: Mapping[str, Any],
        section_title: str,
        section_lines: Sequence[str],
        inline_sync_lines: Sequence[str] = (),
        default_topics: Sequence[PrincipleTopic] = ("ui_copy", "code_style", "eval"),
    ) -> tuple[str, str | None]:
        """Render a `Knowledge` step prompt with `common/user.j2` and working-register reminder."""
        agent.refresh_system_prompt()
        agent.sync_accessible_directories()
        register_reanchor_due = agent.reanchor_due
        compacted_now = agent.compaction_reanchor_due
        refresh_reason = agent.principles_refresh_reason(active_step)
        feedback = (self.checkpoint.pending_feedback or "").strip() or None
        merged_ctx = {
            **prompt_context,
            "target_knowledge_dir": target_dir,
            "target_index_path": (target_dir / "index.md").resolve(),
            "paired_overlay_dir": paired_overlay_dir,
            "steering_feedback": feedback,
            "compaction_reanchor_due": compacted_now,
            "principles_refresh_due": refresh_reason is not None,
            "principles_refresh_reason": refresh_reason or "",
            "tool": tool_name,
        }
        rendered_body = self.render_role_prompt(template_name, merged_ctx)
        if inline_sync_lines:
            sync_block = "Disk & draft sync:\n" + "\n".join(inline_sync_lines)
            rendered_body = f"{sync_block}\n\n{rendered_body}"
        user_hdr = self.render_role_prompt(
            "common/user.j2",
            {
                "viewer_workgroup": agent.workgroup.workgroup_name,
                "viewer_member": agent.get_full_name(),
            },
        )
        outbound = await asyncio.to_thread(
            append_working_register_reminder,
            merge_prompts([user_hdr, rendered_body]),
            self.session_directory,
            target_session_directory=self.resolve_target_session_dir(),
            active_step=active_step,
            active_member=agent.get_full_name(),
            compaction_events=agent.observed_compaction_events,
            compaction_reanchor_due=register_reanchor_due,
            latest_steers=[feedback] if feedback else (),
            dynamic_sections=((section_title, list(section_lines)),),
            default_topics=default_topics,
        )
        return outbound, feedback

    def resolve_probe_environment(self) -> tuple[dict[str, str], Path | None]:
        """Return `(task_env, working_directory)` resolved from the true target task session.

        Works symmetrically for attached sidecars AND standalone `--reference <task_session>` runs
        (`sidecar-knowledge-distill` / `sidecar-knowledge-live`) by reading `target_session`'s
        latest task revision (`read_latest_task_revision`), read-only `explorations` commands
        (`read_only_sqlite_uri(..., zero_touch=True)`), and `shared/experiment_runbook.md`,
        populating `FORERSI_PROBE_PYTHON` when a task-scoped Python environment is discovered.
        """
        target_session = self.resolve_target_session_dir()
        env_vars: dict[str, str] = {}
        task_texts: list[str] = []

        target_rev_raw = read_latest_task_revision(target_session)
        if isinstance(target_rev_raw, Mapping):
            sub_map = (
                target_rev_raw.get("task_submission")
                if isinstance(target_rev_raw.get("task_submission"), Mapping)
                else target_rev_raw
            )
            if isinstance(sub_map, Mapping):
                raw_env = sub_map.get("environment_variables")
                if isinstance(raw_env, Mapping):
                    for k, v in raw_env.items():
                        if isinstance(k, str) and k.strip() and isinstance(v, str):
                            env_vars[k.strip()] = v
                constraints = sub_map.get("constraints")
                if isinstance(constraints, Mapping):
                    _collect_nested_strings(constraints.get("resources"), task_texts)
                    _collect_nested_strings(constraints.get("common_constraints"), task_texts)
                _collect_nested_strings(sub_map.get("goal"), task_texts)
                _collect_nested_strings(sub_map.get("task_comments"), task_texts)

        live_rev = (
            self.attached_parent.task.current_task
            if self.attached_parent is not None
            else self.task.current_task
        )
        if live_rev is not None and live_rev.task_submission.environment_variables:
            for k, v in live_rev.task_submission.environment_variables.items():
                if k.strip():
                    env_vars[k.strip()] = v

        if not env_vars.get(KNOWLEDGE_PROBE_PYTHON_ENV_VAR, "").strip():
            discovered_py = _discover_target_session_python(
                target_session,
                env_vars=env_vars,
                task_texts=task_texts,
            )
            if discovered_py:
                env_vars[KNOWLEDGE_PROBE_PYTHON_ENV_VAR] = discovered_py

        working_dir: Path | None = None
        with suppress(OSError, ValueError):
            from forersi.workflow_runtimes.runtime.workflow_runner import WorkflowRunner

            rec = WorkflowRunner.read_workflow_session(target_session)
            raw_wd = (
                str(rec.get("working_directory") or "").strip()
                if isinstance(rec, Mapping)
                else ""
            )
            if raw_wd:
                cand = Path(raw_wd).expanduser()
                if cand.is_dir():
                    working_dir = cand.resolve()
        if working_dir is None:
            fallback_wd = self.repository_root_or_cwd()
            if fallback_wd.is_dir():
                working_dir = fallback_wd
        return env_vars, working_dir

    def pending_review_directory(self) -> Path:
        """Return `<sidecar>/runtime/workflow/pending_review` holding interrupted precheck-validated cards."""
        return (self.workflow_runtime_directory / PENDING_REVIEW_DIR_NAME).resolve()

    def pending_draft_directory(self) -> Path:
        """Return `<sidecar>/runtime/workflow/pending_draft` holding interrupted unfinished drafts."""
        return (self.workflow_runtime_directory / PENDING_DRAFT_DIR_NAME).resolve()

    def read_pending_review(self) -> PendingKnowledgeReview | None:
        """Return any staged `PendingKnowledgeReview` awaiting blind `Checker` verification."""
        return read_pending_knowledge_review_manifest(
            self.pending_review_directory() / PENDING_REVIEW_MANIFEST_FILENAME
        )

    def read_pending_draft(self) -> PendingKnowledgeDraft | None:
        """Return any staged `PendingKnowledgeDraft` preserved after precheck/turn interruption."""
        return read_pending_knowledge_draft_manifest(
            self.pending_draft_directory() / PENDING_REVIEW_MANIFEST_FILENAME
        )

    def clear_pending_review(self) -> None:
        """Remove any staged `pending_review/` bundle after approval, explicit rejection, or rebase."""
        pending_dir = self.pending_review_directory()
        if pending_dir.exists():
            remove_directory_tree(pending_dir, ignore_errors=True)

    def clear_pending_draft(self) -> None:
        """Remove any staged `pending_draft/` bundle once a turn commits cleanly or reaches blind review."""
        draft_dir = self.pending_draft_directory()
        if draft_dir.exists():
            remove_directory_tree(draft_dir, ignore_errors=True)

    async def resume_pending_blind_review(
        self,
        *,
        author: LeadT | None = None,
    ) -> tuple[PendingKnowledgeReview, KnowledgeTurnOutcome] | None:
        """Complete blind `Checker` review on a precheck-validated staged bundle at 0 re-authoring tokens."""
        pending_dir = self.pending_review_directory()
        manifest = await asyncio.to_thread(
            read_pending_knowledge_review_manifest,
            pending_dir / PENDING_REVIEW_MANIFEST_FILENAME,
        )
        if manifest is None:
            return None
        staged_files = await asyncio.to_thread(
            _load_staged_knowledge_bundle_files_sync, pending_dir
        )
        if not staged_files:
            await asyncio.to_thread(self.clear_pending_review)
            return None

        expected_target_dir = self.resolve_target_knowledge_dir()
        expected_overlay_dir = self.resolve_paired_overlay_dir(expected_target_dir)
        target_dir = Path(manifest.target_knowledge_dir).expanduser().resolve()
        paired_overlay_dir = (
            Path(manifest.overlay_knowledge_dir).expanduser().resolve()
            if manifest.overlay_knowledge_dir
            else None
        )
        if target_dir != expected_target_dir or paired_overlay_dir != expected_overlay_dir:
            logger.warning(
                "Clearing staged pending knowledge review under {} because target changed ({} -> {}).",
                pending_dir,
                target_dir,
                expected_target_dir,
            )
            await asyncio.to_thread(self.clear_pending_review)
            self._refresh_mounted_knowledge_stores()
            return None
        if not target_dir.is_dir():
            if manifest.before_tree_digest != compute_knowledge_tree_digest({}):
                logger.warning(
                    "Clearing stale staged pending knowledge review under {} because {} no longer exists.",
                    pending_dir,
                    target_dir,
                )
                await asyncio.to_thread(self.clear_pending_review)
                self._refresh_mounted_knowledge_stores()
                return None
            await asyncio.to_thread(initialize_empty_knowledge_tree, target_dir)
        before_files = await asyncio.to_thread(
            snapshot_knowledge_files,
            target_dir,
            overlay_root=paired_overlay_dir,
        )
        if compute_knowledge_tree_digest(before_files) != manifest.before_tree_digest:
            logger.warning(
                "Clearing stale staged pending knowledge review under {} because {} changed on disk.",
                pending_dir,
                target_dir,
            )
            await asyncio.to_thread(self.clear_pending_review)
            self._refresh_mounted_knowledge_stores()
            return None

        turn_diff = diff_knowledge_snapshots(before_files, staged_files)
        if not turn_diff.has_changes:
            await asyncio.to_thread(self.clear_pending_review)
            self._refresh_mounted_knowledge_stores()
            return None

        task_env, working_dir = self.resolve_probe_environment()
        committed_cleanly = False
        try:
            await asyncio.to_thread(
                restore_knowledge_files,
                target_dir,
                staged_files,
                overlay_root=paired_overlay_dir,
            )
            checker_sidecar = self.active_checker_sidecar()
            verdict, _, _ = await checker_sidecar.review_knowledge_turn(
                KnowledgeReviewSpec(
                    mode=manifest.mode,
                    target_knowledge_dir=target_dir,
                    overlay_knowledge_dir=paired_overlay_dir,
                    turn_diff=turn_diff,
                    author_summary=manifest.submission.summary,
                    evidence_paths=tuple(Path(p) for p in manifest.evidence_paths),
                    dossier_path=Path(manifest.dossier_path) if manifest.dossier_path else None,
                    verified_tree_digest=manifest.verified_tree_digest,
                    verified_executed_probes=tuple(manifest.verified_executed_probes),
                    task_env=task_env,
                    working_directory=working_dir,
                    target_session_dir=self.resolve_target_session_dir(),
                ),
                author=author,
            )
            if verdict.approved:
                committed_cleanly = True
                await asyncio.to_thread(self.clear_pending_review)
                await asyncio.to_thread(self.clear_pending_draft)
                self._refresh_mounted_knowledge_stores()
                turn_num = self.checkpoint.curation_turn_number + 1
                await self._consume_feedback_and_bump_turn(None, turn_num)
                return manifest, KnowledgeTurnOutcome(
                    submission=manifest.submission,
                    turn_diff=turn_diff,
                    approved=True,
                    checker_reason=verdict.reason,
                )

            await asyncio.to_thread(
                restore_knowledge_files,
                target_dir,
                before_files,
                overlay_root=paired_overlay_dir,
            )
            await asyncio.to_thread(self.clear_pending_review)
            await asyncio.to_thread(self.clear_pending_draft)
            self._refresh_mounted_knowledge_stores()
            committed_cleanly = True
            logger.warning(
                "Explicitly rejected resumed pending knowledge review on {} in <1ms: {}",
                target_dir,
                verdict.reason,
            )
            return manifest, KnowledgeTurnOutcome(
                submission=manifest.submission,
                turn_diff=turn_diff,
                approved=False,
                checker_reason=verdict.reason,
            )
        finally:
            if not committed_cleanly:
                with suppress(OSError):
                    restore_knowledge_files(
                        target_dir,
                        before_files,
                        overlay_root=paired_overlay_dir,
                    )
            with suppress(OSError):
                cleanup_knowledge_bytecode_artifacts(target_dir)
            if paired_overlay_dir is not None and paired_overlay_dir.is_dir():
                with suppress(OSError):
                    cleanup_knowledge_bytecode_artifacts(paired_overlay_dir)

    async def execute_knowledge_turn_with_review(
        self,
        agent: LeadT,
        *,
        template_name: str,
        prompt_context: Mapping[str, Any],
        expected_tools: ExpectedToolCalls | None = None,
        dossier_path: Path | None = None,
        evidence_paths: Sequence[Path] = (),
        register_lines: Sequence[str] = (),
        batch_node_ids: Sequence[str] = (),
        scout_trigger_signatures: Sequence[str] = (),
        scout_explicit_focuses: Sequence[str] = (),
    ) -> KnowledgeTurnOutcome:
        """Run one in-place `knowledge-1` turn with `<0.5ms` memory snapshot, draft preservation, blind review, and `<1ms` rollback.

        Distinguishes three exit outcomes cleanly:
            1. Explicit blind `Checker` rejection (after rework) -> `<1ms` rollback to `before_files`
               and clear staged bundles.
            2. Interruption *after* `submit_knowledge_turn` precheck passed -> stage validated tree
               in `pending_review/` while restoring `target_dir` to `before_files` so `forersi resume`
               finishes blind verification at 0 re-authoring tokens.
            3. Interruption *before* precheck settled (precheck failure, timeout, pause, crash) ->
               preserve modified/created draft files in `pending_draft/` while restoring `target_dir`
               to `before_files` so live readers never see unvalidated files and the next turn
               reloads the draft into `target_dir` for in-place repair instead of losing all work.
        """
        target_dir = self.resolve_target_knowledge_dir()
        if not target_dir.is_dir():
            await asyncio.to_thread(initialize_empty_knowledge_tree, target_dir)
        paired_overlay_dir = self.resolve_paired_overlay_dir(target_dir)

        paired_local_root: Path | None = None
        created_local_root = False
        if paired_overlay_dir is not None and (
            anchor := locate_public_knowledge_anchor(target_dir)
        ):
            base_dir, _ = anchor
            cand_local_root = base_dir / "local"
            if (
                (base_dir / ".git").exists()
                or (base_dir / "pyproject.toml").is_file()
                or cand_local_root.is_dir()
            ):
                paired_local_root = cand_local_root
                if not cand_local_root.exists() and not cand_local_root.is_symlink():
                    await asyncio.to_thread(cand_local_root.mkdir, 0o755, True, True)
                    created_local_root = True

        before_files = await asyncio.to_thread(
            snapshot_knowledge_files,
            target_dir,
            overlay_root=paired_overlay_dir,
        )
        before_digest = compute_knowledge_tree_digest(before_files)
        published_cards_on_disk = _list_snapshot_card_paths(before_files)

        # Stage: restore any matching interrupted draft into `target_dir` while keeping `before_files`
        # as the pre-draft baseline so blind diff review covers the full draft cleanly.
        draft_status_lines: list[str] = []
        pending_draft_dir = self.pending_draft_directory()
        draft_manifest = await asyncio.to_thread(
            read_pending_knowledge_draft_manifest,
            pending_draft_dir / PENDING_REVIEW_MANIFEST_FILENAME,
        )
        if draft_manifest is not None:
            draft_target = Path(draft_manifest.target_knowledge_dir).expanduser().resolve()
            draft_overlay = (
                Path(draft_manifest.overlay_knowledge_dir).expanduser().resolve()
                if draft_manifest.overlay_knowledge_dir
                else None
            )
            staged_draft_files = await asyncio.to_thread(
                _load_staged_knowledge_bundle_files_sync,
                pending_draft_dir,
            )
            if (
                staged_draft_files
                and draft_target == target_dir
                and draft_overlay == paired_overlay_dir
            ):
                if draft_manifest.before_tree_digest == before_digest:
                    await asyncio.to_thread(
                        restore_knowledge_files,
                        target_dir,
                        staged_draft_files,
                        overlay_root=paired_overlay_dir,
                    )
                    preview = ", ".join(f"`{p}`" for p in draft_manifest.changed_files[:8])
                    more = (
                        f" (+{len(draft_manifest.changed_files) - 8} more)"
                        if len(draft_manifest.changed_files) > 8
                        else ""
                    )
                    draft_status_lines.append(
                        f"- Restored interrupted draft into `{target_dir}` "
                        f"({len(draft_manifest.changed_files)} file(s): {preview}{more}); "
                        "repair directly in place rather than rewriting from scratch."
                    )
                    if draft_manifest.last_precheck_error:
                        draft_status_lines.append(
                            f"- Prior precheck failure to fix: {draft_manifest.last_precheck_error[:500]}"
                        )
                    elif draft_manifest.interrupted_reason:
                        draft_status_lines.append(
                            f"- Prior interruption reason: {draft_manifest.interrupted_reason[:300]}"
                        )
                else:
                    draft_status_lines.append(
                        f"- Earlier interrupted draft preserved read-only at "
                        f"`{pending_draft_dir / PENDING_REVIEW_CANDIDATE_SUBDIR}` "
                        f"({len(draft_manifest.changed_files)} file(s); not auto-applied because "
                        f"`{target_dir}` changed on disk since interruption — inspect and reuse selectively)."
                    )
            else:
                await asyncio.to_thread(self.clear_pending_draft)

        turn_num = self.checkpoint.curation_turn_number + 1
        active_gate = expected_tools or agent.curation_tools
        if published_cards_on_disk:
            shown_cards = ", ".join(f"`{c}`" for c in published_cards_on_disk[:16])
            more_cards = (
                f" (+{len(published_cards_on_disk) - 16} more in `index.md`)"
                if len(published_cards_on_disk) > 16
                else ""
            )
            disk_truth_line = (
                f"- Verified on-disk published cards in `{target_dir}` "
                f"({len(published_cards_on_disk)}): {shown_cards}{more_cards}"
            )
        else:
            disk_truth_line = (
                f"- Verified on-disk published cards in `{target_dir}`: `0` (empty on disk; "
                "rely on this disk truth rather than any earlier working-register memory of "
                "uncommitted or rolled-back cards)"
            )
        dynamic_kb_lines = [
            f"- Target knowledge directory: `{target_dir}`",
            f"- Auto-rebuilt index file: `{target_dir / 'index.md'}`",
            disk_truth_line,
            *draft_status_lines,
        ]
        if paired_overlay_dir is not None:
            dynamic_kb_lines.append(
                "- Paired local companion overlay directory (write private `<category>/<slug>/` "
                f"files here by absolute path; never create `{paired_overlay_dir / 'index.md'}`): "
                f"`{paired_overlay_dir}`"
            )
        dynamic_kb_lines.extend(register_lines)
        outbound_prompt, feedback = await self._build_knowledge_step_prompt(
            agent,
            template_name=template_name,
            tool_name="submit_knowledge_turn",
            active_step=active_gate.step,
            target_dir=target_dir,
            paired_overlay_dir=paired_overlay_dir,
            prompt_context={**prompt_context, "curation_turn_number": turn_num},
            section_title="Active Knowledge Directory & Turn Context",
            section_lines=dynamic_kb_lines,
            inline_sync_lines=(disk_truth_line, *draft_status_lines),
        )

        task_env, working_dir = self.resolve_probe_environment()
        resolved_probe_py = resolve_knowledge_probe_python(
            task_env=task_env,
            working_directory=working_dir,
        )

        def _verified_precheck_for_snapshot(
            snap_files: Mapping[str, bytes],
            diff: KnowledgeTurnDiff,
        ) -> tuple[str, tuple[str, ...]]:
            if agent.last_verified_precheck is None:
                return "", ()
            saved_digest, saved_probes = agent.last_verified_precheck
            current_digest = compute_knowledge_tree_digest(
                snap_files,
                changed_rel_paths=(*diff.added, *diff.modified),
                probe_python=resolved_probe_py,
            )
            if saved_digest == current_digest:
                return saved_digest, saved_probes
            return "", ()

        agent.active_target_knowledge_dir = target_dir
        agent.active_paired_overlay_dir = paired_overlay_dir
        agent.active_before_files = before_files
        agent.pending_turn_submission = None
        agent.last_precheck_error = ""
        agent.last_verified_precheck = None
        committed_cleanly = False
        precheck_passed = False
        checker_verdict_decided = False
        validated_after_files: dict[str, bytes] | None = None
        validated_submission: KnowledgeTurnSubmission | None = None
        validated_diff: KnowledgeTurnDiff | None = None
        validated_precheck_digest = ""
        validated_precheck_probes: tuple[str, ...] = ()
        try:
            ok = await agent.request_submission(
                outbound_prompt,
                active_gate,
                retry_prompt=(
                    "Your analysis and in-place edits are already in context: ensure any validation "
                    "message is resolved and call `submit_knowledge_turn` directly now."
                ),
            )
            if not ok or agent.pending_turn_submission is None:
                raise AgentStepSubmissionError(
                    f"{agent.get_full_name()} did not call `submit_knowledge_turn`.",
                    agent=agent,
                    step=active_gate.step,
                )
            submission = agent.pending_turn_submission
            after_files = await asyncio.to_thread(
                snapshot_knowledge_files,
                target_dir,
                overlay_root=paired_overlay_dir,
            )
            turn_diff = diff_knowledge_snapshots(before_files, after_files)

            if not turn_diff.has_changes:
                committed_cleanly = True
                await asyncio.to_thread(self.clear_pending_draft)
                await self._consume_feedback_and_bump_turn(feedback, turn_num)
                return KnowledgeTurnOutcome(
                    submission=submission,
                    turn_diff=turn_diff,
                    approved=True,
                    checker_reason="No durable knowledge card changes required on this turn.",
                )

            precheck_passed = True
            validated_after_files = after_files
            validated_submission = submission
            validated_diff = turn_diff
            validated_precheck_digest, validated_precheck_probes = _verified_precheck_for_snapshot(
                after_files,
                turn_diff,
            )

            checker_sidecar = self.active_checker_sidecar()
            verdict, _, _ = await checker_sidecar.review_knowledge_turn(
                KnowledgeReviewSpec(
                    mode=self.knowledge_review_mode,
                    target_knowledge_dir=target_dir,
                    overlay_knowledge_dir=paired_overlay_dir,
                    turn_diff=turn_diff,
                    author_summary=submission.summary,
                    evidence_paths=tuple(evidence_paths),
                    dossier_path=dossier_path,
                    verified_tree_digest=validated_precheck_digest,
                    verified_executed_probes=validated_precheck_probes,
                    task_env=task_env,
                    working_directory=working_dir,
                    target_session_dir=self.resolve_target_session_dir(),
                ),
                author=agent,
            )
            if verdict.approved:
                checker_verdict_decided = True
                committed_cleanly = True
                await asyncio.to_thread(self.clear_pending_review)
                await asyncio.to_thread(self.clear_pending_draft)
                self._refresh_mounted_knowledge_stores()
                await self._consume_feedback_and_bump_turn(feedback, turn_num)
                return KnowledgeTurnOutcome(
                    submission=submission,
                    turn_diff=turn_diff,
                    approved=True,
                    checker_reason=verdict.reason,
                )

            # Stage: allow at most 1 in-place rework round before `<1ms` lossless memory rollback.
            precheck_passed = False
            validated_after_files = None
            validated_submission = None
            validated_diff = None
            validated_precheck_digest = ""
            validated_precheck_probes = ()
            overlay_rework_clause = (
                f" (and any private local companion files under `{paired_overlay_dir}/<category>/<slug>/`)"
                if paired_overlay_dir is not None
                else ""
            )
            for _ in range(_MAX_BLIND_REWORK_ROUNDS):
                rework_prompt = (
                    f"Blind `Checker` rejected your knowledge turn on `{target_dir}`.\n\n"
                    f"- Independent reconstruction: {verdict.independent_reconstruction}\n"
                    f"- Required fixes: {verdict.reason}\n\n"
                    "Repair or remove the flagged sections/cards directly in place inside "
                    f"`{target_dir}`{overlay_rework_clause} (verifying primary `artifacts/` or "
                    "`cache/` sources, `<15s` runnable Section-4 code per `code_quality.md`, "
                    "natural mental-model-first prose with clickable `- [1] ...` Section-9 "
                    "references matching inline `[1]` citations per `ui_and_copy.md`, and valid "
                    "relative links), then call `submit_knowledge_turn` at the end of this turn."
                )
                agent.pending_turn_submission = None
                agent.last_precheck_error = ""
                agent.last_verified_precheck = None
                rework_ok = await agent.request_submission(
                    rework_prompt,
                    active_gate,
                    retry_prompt=(
                        "Call `submit_knowledge_turn` directly now after completing your in-place fixes."
                    ),
                )
                if not rework_ok or agent.pending_turn_submission is None:
                    break
                submission = agent.pending_turn_submission
                rework_after = await asyncio.to_thread(
                    snapshot_knowledge_files,
                    target_dir,
                    overlay_root=paired_overlay_dir,
                )
                turn_diff = diff_knowledge_snapshots(before_files, rework_after)
                if not turn_diff.has_changes:
                    checker_verdict_decided = True
                    committed_cleanly = True
                    await asyncio.to_thread(self.clear_pending_review)
                    await asyncio.to_thread(self.clear_pending_draft)
                    await self._consume_feedback_and_bump_turn(feedback, turn_num)
                    return KnowledgeTurnOutcome(
                        submission=submission,
                        turn_diff=turn_diff,
                        approved=True,
                        checker_reason="Rework reverted unverified card additions cleanly.",
                    )
                precheck_passed = True
                validated_after_files = rework_after
                validated_submission = submission
                validated_diff = turn_diff
                validated_precheck_digest, validated_precheck_probes = (
                    _verified_precheck_for_snapshot(rework_after, turn_diff)
                )
                verdict, _, _ = await checker_sidecar.review_knowledge_turn(
                    KnowledgeReviewSpec(
                        mode=self.knowledge_review_mode,
                        target_knowledge_dir=target_dir,
                        overlay_knowledge_dir=paired_overlay_dir,
                        turn_diff=turn_diff,
                        author_summary=submission.summary,
                        evidence_paths=tuple(evidence_paths),
                        dossier_path=dossier_path,
                        verified_tree_digest=validated_precheck_digest,
                        verified_executed_probes=validated_precheck_probes,
                        task_env=task_env,
                        working_directory=working_dir,
                        target_session_dir=self.resolve_target_session_dir(),
                    ),
                    author=agent,
                )
                if verdict.approved:
                    checker_verdict_decided = True
                    committed_cleanly = True
                    await asyncio.to_thread(self.clear_pending_review)
                    await asyncio.to_thread(self.clear_pending_draft)
                    self._refresh_mounted_knowledge_stores()
                    await self._consume_feedback_and_bump_turn(feedback, turn_num)
                    return KnowledgeTurnOutcome(
                        submission=submission,
                        turn_diff=turn_diff,
                        approved=True,
                        checker_reason=verdict.reason,
                    )
                precheck_passed = False

            checker_verdict_decided = True
            await asyncio.to_thread(
                restore_knowledge_files,
                target_dir,
                before_files,
                overlay_root=paired_overlay_dir,
            )
            await asyncio.to_thread(self.clear_pending_review)
            await asyncio.to_thread(self.clear_pending_draft)
            committed_cleanly = True
            logger.warning(
                "Rolled back unapproved knowledge turn on {} in <1ms from memory snapshot: {}",
                target_dir,
                verdict.reason,
            )
            await self._consume_feedback_and_bump_turn(feedback, turn_num)
            return KnowledgeTurnOutcome(
                submission=submission,
                turn_diff=turn_diff,
                approved=False,
                checker_reason=verdict.reason,
            )
        finally:
            active_exc = sys.exc_info()[1]
            last_precheck_err = agent.last_precheck_error
            agent.active_target_knowledge_dir = None
            agent.active_paired_overlay_dir = None
            agent.active_before_files = None
            agent.last_verified_precheck = None
            if not committed_cleanly:
                reason_text = (
                    f"{type(active_exc).__name__}: {active_exc}".strip(": ")
                    if active_exc is not None
                    else "Session interrupted before knowledge turn settled"
                )
                if (
                    precheck_passed
                    and not checker_verdict_decided
                    and validated_after_files is not None
                    and validated_submission is not None
                    and validated_diff is not None
                ):
                    changed_list = list(
                        dict.fromkeys(
                            (
                                *validated_diff.added,
                                *validated_diff.modified,
                                *validated_diff.removed,
                            )
                        )
                    )
                    pending_manifest = PendingKnowledgeReview(
                        mode=self.knowledge_review_mode,
                        target_knowledge_dir=str(target_dir),
                        overlay_knowledge_dir=(
                            str(paired_overlay_dir) if paired_overlay_dir is not None else None
                        ),
                        before_tree_digest=before_digest,
                        submission=validated_submission,
                        changed_files=changed_list,
                        batch_node_ids=[str(n).strip() for n in batch_node_ids if str(n).strip()],
                        scout_trigger_signatures=[
                            str(s).strip() for s in scout_trigger_signatures if str(s).strip()
                        ],
                        scout_explicit_focuses=[
                            str(f).strip() for f in scout_explicit_focuses if str(f).strip()
                        ],
                        dossier_path=str(dossier_path) if dossier_path is not None else None,
                        evidence_paths=[str(p) for p in evidence_paths],
                        interrupted_reason=reason_text[:400],
                        verified_tree_digest=validated_precheck_digest,
                        verified_executed_probes=list(validated_precheck_probes),
                    )
                    with suppress(OSError):
                        _write_staged_knowledge_bundle_sync(
                            self.pending_review_directory(),
                            manifest=pending_manifest,
                            candidate_files=validated_after_files,
                        )
                        self.clear_pending_draft()
                        logger.info(
                            "Preserved {} precheck-validated knowledge file(s) under {} after interruption during blind review ({}); restoring {} to last approved snapshot until `forersi resume` completes verification.",
                            len(changed_list),
                            self.pending_review_directory(),
                            reason_text,
                            target_dir,
                        )
                elif not checker_verdict_decided:
                    with suppress(OSError):
                        interrupted_files = snapshot_knowledge_files(
                            target_dir,
                            overlay_root=paired_overlay_dir,
                        )
                        draft_diff = diff_knowledge_snapshots(before_files, interrupted_files)
                        if draft_diff.has_changes:
                            draft_changed = list(
                                dict.fromkeys(
                                    (
                                        *draft_diff.added,
                                        *draft_diff.modified,
                                        *draft_diff.removed,
                                    )
                                )
                            )
                            draft_manifest_out = PendingKnowledgeDraft(
                                mode=self.knowledge_review_mode,
                                target_knowledge_dir=str(target_dir),
                                overlay_knowledge_dir=(
                                    str(paired_overlay_dir)
                                    if paired_overlay_dir is not None
                                    else None
                                ),
                                before_tree_digest=before_digest,
                                changed_files=draft_changed,
                                last_precheck_error=last_precheck_err[:1200],
                                interrupted_reason=reason_text[:400],
                                batch_node_ids=[
                                    str(n).strip() for n in batch_node_ids if str(n).strip()
                                ],
                                scout_trigger_signatures=[
                                    str(s).strip()
                                    for s in scout_trigger_signatures
                                    if str(s).strip()
                                ],
                                scout_explicit_focuses=[
                                    str(f).strip()
                                    for f in scout_explicit_focuses
                                    if str(f).strip()
                                ],
                            )
                            _write_staged_knowledge_bundle_sync(
                                self.pending_draft_directory(),
                                manifest=draft_manifest_out,
                                candidate_files=interrupted_files,
                            )
                            logger.info(
                                "Preserved {} unfinished knowledge draft file(s) under {} after interruption before settlement ({}); restoring {} to last approved snapshot until the next turn resumes repair.",
                                len(draft_changed),
                                self.pending_draft_directory(),
                                reason_text,
                                target_dir,
                            )
                with suppress(OSError):
                    restore_knowledge_files(
                        target_dir,
                        before_files,
                        overlay_root=paired_overlay_dir,
                    )
            with suppress(OSError):
                cleanup_knowledge_bytecode_artifacts(target_dir)
            if paired_overlay_dir is not None and paired_overlay_dir.is_dir():
                with suppress(OSError):
                    cleanup_knowledge_bytecode_artifacts(paired_overlay_dir)
            if created_local_root and paired_local_root is not None:
                for empty_cand in (paired_local_root / KNOWLEDGE_DIR_NAME, paired_local_root):
                    with suppress(OSError):
                        if (
                            not empty_cand.is_symlink()
                            and empty_cand.is_dir()
                            and not any(empty_cand.iterdir())
                        ):
                            empty_cand.rmdir()

    def _refresh_mounted_knowledge_stores(self) -> None:
        """Refresh session `KnowledgeStore` views and trigger `report.md` / `frontier_brief.md` republish."""
        self.refresh_session_knowledge()
        self.on_session_knowledge_refreshed()
        if self.attached_parent is not None:
            self.attached_parent.refresh_session_knowledge()
            self.attached_parent.on_session_knowledge_refreshed()
            if callable(
                refresh_hook := getattr(self.attached_parent, "request_report_refresh", None)
            ):
                refresh_hook()

    def consume_pending_feedback_blocks(self, consumed_feedback: str | None) -> bool:
        """Subtract `consumed_feedback` paragraph blocks in place without clobbering mid-turn steers."""
        if not consumed_feedback or not self.checkpoint.pending_feedback:
            return False
        consumed_blocks = {blk.strip() for blk in consumed_feedback.split("\n\n") if blk.strip()}
        if not consumed_blocks:
            return False
        current = self.checkpoint.pending_feedback.strip()
        if not current:
            return False
        remaining = [
            blk.strip()
            for blk in current.split("\n\n")
            if blk.strip() and blk.strip() not in consumed_blocks
        ]
        next_feedback = "\n\n".join(remaining) or None
        if next_feedback == self.checkpoint.pending_feedback:
            return False
        self.checkpoint.pending_feedback = next_feedback
        return True

    async def _consume_feedback_and_bump_turn(
        self,
        consumed_feedback: str | None,
        turn_num: int,
    ) -> None:
        """Advance `curation_turn_number` and clear consumed steering blocks under `_steering_lock`."""
        async with self._steering_lock:
            self.checkpoint.curation_turn_number = max(
                self.checkpoint.curation_turn_number,
                turn_num,
            )
            self.consume_pending_feedback_blocks(consumed_feedback)
            self.save_checkpoint()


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
        raw_path = Path(submission_file.strip()).expanduser()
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


_TASK_PYTHON_EXE_RE = re.compile(r"^python(?:\d+(?:\.\d+)*)?(?:\.exe)?$", re.IGNORECASE)
_TASK_PYTHON_PATH_RE = re.compile(
    r"(?:[A-Za-z]:)?[^\s'\"`=,;()<>|&]+[/\\](?:bin|Scripts)[/\\]python(?:\d+(?:\.\d+)*)?(?:\.exe)?",
    re.IGNORECASE,
)
_TASK_VENV_ASSIGN_RE = re.compile(
    r"""(?:VIRTUAL_ENV|CONDA_PREFIX)=(?:"([^"\r\n]+)"|'([^'\r\n]+)'|([^\s'"`,;()<>|&]+))"""
)


def _collect_nested_strings(value: object, out: list[str]) -> None:
    if isinstance(value, str):
        if value.strip():
            out.append(value)
    elif isinstance(value, Mapping):
        for v in value.values():
            _collect_nested_strings(v, out)
    elif isinstance(value, Sequence) and not isinstance(value, bytes | bytearray):
        for item in value:
            _collect_nested_strings(item, out)


def _normalize_task_python(path: Path) -> Path:
    expanded = Path(os.path.abspath(path.expanduser()))
    with suppress(OSError):
        return expanded.parent.resolve() / expanded.name
    return expanded


def _is_usable_task_python(candidate: Path) -> bool:
    with suppress(OSError):
        return (
            candidate.is_file()
            and bool(_TASK_PYTHON_EXE_RE.fullmatch(candidate.name))
            and (os.name == "nt" or os.access(candidate, os.X_OK))
        )
    return False


def _is_isolated_task_python(python_exe: Path) -> bool:
    bin_dir = python_exe.parent
    env_root = bin_dir.parent
    return bin_dir.name.lower() in ("bin", "scripts") and (
        (env_root / "pyvenv.cfg").is_file() or (env_root / "conda-meta").is_dir()
    )


def _venv_python_for_root(env_root: Path) -> Path | None:
    expanded = env_root.expanduser()
    candidates = (
        (
            expanded / "Scripts" / "python.exe",
            expanded / "python.exe",
            expanded / "bin" / "python3",
            expanded / "bin" / "python",
        )
        if os.name == "nt"
        else (
            expanded / "bin" / "python3",
            expanded / "bin" / "python",
            expanded / "Scripts" / "python.exe",
        )
    )
    for cand in candidates:
        if _is_usable_task_python(cand):
            return _normalize_task_python(cand)
    return None


def _extract_python_from_texts(
    texts: Sequence[str],
    *,
    prefer_isolated_only: bool = False,
) -> Path | None:
    """Extract a task-scoped Python binary from command strings or structured task metadata."""
    host_python = str(_normalize_task_python(Path(sys.executable)))
    fallback_system: Path | None = None
    for raw_text in texts:
        if not raw_text or not raw_text.strip():
            continue
        tokens: list[str] = []
        try:
            tokens.extend(shlex.split(raw_text, posix=(os.name != "nt")))
        except ValueError:
            tokens.extend(raw_text.split())
        candidate_paths: list[str] = []
        for tok in tokens:
            cleaned = tok.strip("`'\",;()[]{}")
            if not cleaned:
                continue
            if "=" in cleaned:
                _, rhs = cleaned.split("=", 1)
                cleaned = rhs.strip("`'\",;()[]{}")
            if cleaned:
                candidate_paths.append(cleaned)
        for match in _TASK_PYTHON_PATH_RE.finditer(raw_text):
            candidate_paths.append(match.group(0).rstrip(".,;:)]}'\"`"))

        for raw_path in candidate_paths:
            cand = Path(raw_path).expanduser()
            if not cand.is_absolute() or not _is_usable_task_python(cand):
                continue
            normalized = _normalize_task_python(cand)
            if _is_isolated_task_python(normalized):
                if os.path.normcase(str(normalized)) != os.path.normcase(host_python):
                    return normalized
                if fallback_system is None:
                    fallback_system = normalized
            elif (
                fallback_system is None
                and not prefer_isolated_only
                and os.path.normcase(str(normalized)) != os.path.normcase(host_python)
            ):
                fallback_system = normalized

        for match in _TASK_VENV_ASSIGN_RE.finditer(raw_text):
            raw_dir = (match.group(1) or match.group(2) or match.group(3) or "").rstrip(".,;:)]}")
            if not raw_dir:
                continue
            venv_dir = Path(raw_dir).expanduser()
            if venv_dir.is_absolute() and (found := _venv_python_for_root(venv_dir)) is not None:
                return found
    return fallback_system


def _discover_target_session_python(
    target_session_dir: Path,
    *,
    env_vars: Mapping[str, str],
    task_texts: Sequence[str],
) -> str | None:
    """Discover a task-scoped Python binary strictly from `target_session_dir` metadata and commands."""
    if not target_session_dir.is_dir():
        return None
    # Explicit env bindings win even when ForeRSI is editable-installed in the same venv.
    for env_key in ("FRSI_PYTHON", "PYTHON"):
        if raw_py := env_vars.get(env_key, "").strip():
            cand = Path(raw_py).expanduser()
            if cand.is_absolute() and _is_usable_task_python(cand):
                return str(_normalize_task_python(cand))
    for env_key in ("VIRTUAL_ENV", "CONDA_PREFIX"):
        if raw_dir := env_vars.get(env_key, "").strip():
            venv_dir = Path(raw_dir).expanduser()
            if venv_dir.is_absolute() and (found := _venv_python_for_root(venv_dir)) is not None:
                return str(found)

    if py_from_task := _extract_python_from_texts(task_texts, prefer_isolated_only=True):
        return str(py_from_task)

    db_path = target_session_dir / "explorations" / "lineage.sqlite3"
    if db_path.is_file():
        pool_cmds: list[str] = []
        with suppress(OSError, sqlite3.Error, json.JSONDecodeError, ValueError):
            conn = sqlite3.connect(
                read_only_sqlite_uri(db_path, zero_touch=True),
                uri=True,
                timeout=1.0,
            )
            try:
                rows = conn.execute(
                    "SELECT experiment_commands FROM explorations "
                    "ORDER BY CASE WHEN exploration_id = '0' THEN 0 ELSE 1 END, "
                    "CAST(exploration_id AS INTEGER) ASC LIMIT 12"
                ).fetchall()
            finally:
                conn.close()
            for (raw_cmds,) in rows:
                cmds = json.loads(raw_cmds) if isinstance(raw_cmds, str) else raw_cmds
                if isinstance(cmds, list):
                    pool_cmds.extend(str(c) for c in cmds if isinstance(c, str) and c.strip())
        if py_from_pool := _extract_python_from_texts(pool_cmds):
            return str(py_from_pool)

    runbook_path = target_session_dir / "shared" / "experiment_runbook.md"
    if runbook_path.is_file():
        with suppress(OSError, UnicodeError):
            rb_text = runbook_path.read_text(encoding="utf-8", errors="ignore")[:65_536]
            if py_from_runbook := _extract_python_from_texts(
                (rb_text,),
                prefer_isolated_only=True,
            ):
                return str(py_from_runbook)

    if py_from_task_any := _extract_python_from_texts(task_texts, prefer_isolated_only=False):
        return str(py_from_task_any)
    return None
