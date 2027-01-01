# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Shared `Knowledge` role agents, 5-tier output resolution, and private-draft atomic wiki publishing."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import sqlite3
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal

from loguru import logger
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from forersi.agent_runtimes.tools.tool_mcp import register_agent_tool
from forersi.config import AgentConfig, WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.utils.paths import (
    AGENT_ACCESSIBLE_DIR_MODE,
    prune_covered_directories,
    remove_directory_tree,
    write_private_text,
)
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent, ExpectedToolCalls
from forersi.workflow_runtimes.base_workflow import ReferenceSession
from forersi.workflow_runtimes.coordinator_agent import (
    BaseCoordinatorAgent,
    SubmissionFileInput,
    format_operator_steering_directive,
    operator_intent_file_path,
    record_operator_intent,
)
from forersi.workflow_runtimes.exploration_pool import (
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
    ExplorationItem,
    ExplorationPool,
)
from forersi.workflow_runtimes.exploration_pool.record_markdown import (
    resolve_item_knowledge_refs,
)
from forersi.workflow_runtimes.exploration_pool.task import TaskSubmission
from forersi.workflow_runtimes.handoffs.register import append_working_register_reminder
from forersi.workflow_runtimes.handoffs.turn_errors import AgentStepSubmissionError
from forersi.workflow_runtimes.knowledge.resolver import (
    KnowledgeOutputScope,
    SnapshottedKnowledge,
    load_snapshotted_session_knowledge,
    parse_knowledge_slice_spec,
    resolve_knowledge_output_target,
)
from forersi.workflow_runtimes.knowledge.search import (
    resolve_knowledge_search_session_dir,
    sync_knowledge_search_index,
)
from forersi.workflow_runtimes.knowledge.shared_docs import (
    TARGET_PROFILE_FILENAME,
    resolve_session_brief_path,
)
from forersi.workflow_runtimes.knowledge.store import (
    INDEX_FILENAME,
    KNOWLEDGE_DIR_NAME,
    LOCAL_OVERLAY_SNAPSHOT_PREFIX,
    KnowledgeTurnDiff,
    _ignore_knowledge_noise,
    _is_auto_index_rel,
    _is_card_rel,
    cleanup_knowledge_bytecode_artifacts,
    copy_knowledge_tree,
    diff_knowledge_snapshots,
    initialize_empty_knowledge_tree,
    is_companion_overlay_only_dir,
    knowledge_template_path,
    locate_public_knowledge_anchor,
    mirror_companion_overlay_tree,
    mirror_knowledge_tree,
    prune_orphan_companion_overlays,
    rebuild_knowledge_index,
    resolve_sibling_local_overlay_path,
    stat_knowledge_files,
    validate_companion_overlay_tree,
    validate_knowledge_tree,
)
from forersi.workflow_runtimes.lead_checker_workflow import (
    LeadCheckerCheckpoint,
    LeadCheckerPoolWorkflow,
    steer_lead_member_tool,
    submit_lead_checker_task,
)
from forersi.workflow_runtimes.monitoring.session_snapshot import (
    collect_target_accessible_directories,
    resolve_monitored_session_target,
)
from forersi.workflow_runtimes.standards import PrincipleTopic, resolve_principle_paths
from forersi.workflow_runtimes.subworkflows import (
    read_persisted_session_references,
    resolve_enclosing_parent_session_dir,
    resolve_sidecar_target_session_dir,
)
from forersi.workflow_runtimes.types import RequiredText
from forersi.workflow_runtimes.workgroup import Workgroup

KNOWLEDGE_WORKGROUP_NAME = "knowledge"
KNOWLEDGE_OUTPUT_ENV_VAR = "FORERSI_KNOWLEDGE_OUTPUT"
DEFAULT_META_KNOWLEDGE_PACKAGE = "general"
DEFAULT_META_KNOWLEDGE_SUBTOPIC = "research-and-learning"
DEFAULT_META_KNOWLEDGE_SLICE = f"{DEFAULT_META_KNOWLEDGE_PACKAGE}/{DEFAULT_META_KNOWLEDGE_SUBTOPIC}"
DRAFT_DIR_NAME = "draft"
DRAFT_KNOWLEDGE_SUBDIR = "knowledge"
DRAFT_OVERLAY_SUBDIR = "local_overlay"
DRAFT_META_FILENAME = "meta.json"

__all__ = [
    "DEFAULT_META_KNOWLEDGE_SLICE",
    "DRAFT_DIR_NAME",
    "DRAFT_KNOWLEDGE_SUBDIR",
    "DRAFT_OVERLAY_SUBDIR",
    "KNOWLEDGE_OUTPUT_ENV_VAR",
    "KNOWLEDGE_WORKGROUP_NAME",
    "KnowledgeAgent",
    "KnowledgeCheckpointBase",
    "KnowledgeCoordinatorAgent",
    "KnowledgeTaskSubmission",
    "KnowledgeTurnOutcome",
    "KnowledgeTurnSubmission",
    "KnowledgeWorkflowBase",
    "SurveyKnowledgeAgent",
    "SurveyScreeningSubmission",
    "collect_primary_node_coordinates",
]


class KnowledgeTaskSubmission(TaskSubmission):
    """Structured task declaration for `sidecar-knowledge-{live,distill,survey}` with optional `output_dir`."""

    output_dir: str | None = Field(
        default=None,
        description=(
            "Optional 5-tier target knowledge package directory or scope specification "
            "(`local/knowledge/<pkg>`, `knowledge/<pkg>`, `~/.config/forersi/knowledge/<pkg>`, "
            "`local:<pkg>`, `project:<pkg>`, `user:<pkg>`, `/abs/path/to/pkg`, or `'session'`)."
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
            "Concise factual summary of 9-section articles merged, rewritten, added, or deleted "
            "(or why zero durable cards warranted change), noting conditioned failure premises "
            "and any teammates notified via direct message."
        )
    )
    inspected_primary_paths: list[RequiredText] = Field(
        min_length=1,
        description=(
            "Primary on-disk evidence files inspected firsthand during this turn (workspace source "
            "modules, raw `artifacts/`, raw transcripts, or unpacked papers/cloned repos in "
            "`<session>/runtime/research/{literature,repos}/`)."
        ),
    )


class SurveyScreeningSubmission(BaseModel):
    """Structured Phase-1 screening exit payload submitted via `complete_survey_screening`."""

    model_config = ConfigDict(extra="forbid")

    topics: list[RequiredText] = Field(
        min_length=1,
        description="Concrete sub-topics selected for 9-section multi-source knowledge synthesis.",
    )
    cached_repos: list[RequiredText] = Field(default_factory=list)
    cached_literature: list[RequiredText] = Field(default_factory=list)
    credibility_plan: RequiredText = Field(
        description=(
            "Credibility and migration assessment: baseline strength vs weak-baseline inflation, "
            "cross-source discrepancies resolved in code/Issues/PRs, and key assumptions to verify."
        ),
    )


class KnowledgeTurnOutcome(BaseModel):
    """Outcome of one `execute_knowledge_turn` private-draft atomic publish cycle."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    submission: KnowledgeTurnSubmission
    turn_diff: KnowledgeTurnDiff
    published: bool


class _DraftWorkspaceMeta(BaseModel):
    """Metadata tracking an active private draft so restarts preserve unfinished edits."""

    model_config = ConfigDict(extra="forbid")

    target_dir: str
    overlay_dir: str | None = None
    base_digest: str
    in_progress: bool = True


type _FileStatMap = Mapping[str, tuple[int, int, int]]


def _compute_stat_digest(stats: _FileStatMap) -> str:
    """Compute a lightweight deterministic SHA-256 digest over `(rel_posix, size, mtime_ns)`."""
    digest = hashlib.sha256()
    for rel_posix, (size_bytes, mtime_ns, _) in sorted(stats.items()):
        digest.update(rel_posix.encode("utf-8"))
        digest.update(f"\0{size_bytes}:{mtime_ns}\n".encode("ascii"))
    return digest.hexdigest()


MAX_KNOWLEDGE_CARD_UTF8_BYTES = 25 * 1024


def _find_oversized_knowledge_cards(
    draft_kb_dir: Path,
    dirty_kb_rels: Sequence[str],
    *,
    max_bytes: int = MAX_KNOWLEDGE_CARD_UTF8_BYTES,
) -> list[tuple[str, int]]:
    """Return `(rel_path, utf8_bytes)` for any touched non-index card `.md` exceeding `max_bytes`."""
    oversized: list[tuple[str, int]] = []
    for rel in dirty_kb_rels:
        if not rel.endswith(".md") or _is_auto_index_rel(rel):
            continue
        candidate = draft_kb_dir / rel
        if not candidate.is_file():
            continue
        # Companion Markdown docs inside `<category>/<slug>/` (when `<category>/<slug>.md` exists)
        # hold long code coordinates or reference extracts and are exempt from the 25 KiB card cap.
        if candidate.parent != draft_kb_dir and candidate.parent.with_suffix(".md").is_file():
            continue
        size = candidate.stat().st_size
        if size > max_bytes:
            oversized.append((rel, size))
    return oversized


def _diff_stat_maps(
    before_stats: _FileStatMap,
    after_stats: _FileStatMap,
    *,
    compare_inode: bool,
    include_auto_index: bool = False,
) -> tuple[list[str], list[str], list[str]]:
    """Return sorted `(added, modified, removed)` relative paths across two stat maps."""
    added: list[str] = []
    modified: list[str] = []
    removed: list[str] = []
    for rel, after_meta in after_stats.items():
        if not include_auto_index and _is_auto_index_rel(rel):
            continue
        before_meta = before_stats.get(rel)
        if before_meta is None:
            added.append(rel)
        elif (
            after_meta[0] != before_meta[0]
            or after_meta[1] != before_meta[1]
            or (compare_inode and after_meta[2] != before_meta[2])
        ):
            modified.append(rel)
    for rel in before_stats:
        if (include_auto_index or not _is_auto_index_rel(rel)) and rel not in after_stats:
            removed.append(rel)
    added.sort()
    modified.sort()
    removed.sort()
    return added, modified, removed


def _read_rel_bytes_subset(
    kb_root: Path,
    overlay_root: Path | None,
    rel_paths: Sequence[str],
) -> dict[str, bytes]:
    """Read raw bytes strictly for the small subset of touched relative paths."""
    subset: dict[str, bytes] = {}
    for rel in rel_paths:
        if rel.startswith(LOCAL_OVERLAY_SNAPSHOT_PREFIX):
            if overlay_root is None:
                continue
            target = overlay_root / rel.removeprefix(LOCAL_OVERLAY_SNAPSHOT_PREFIX)
        else:
            target = kb_root / rel
        if target.is_file() and not target.is_symlink():
            with suppress(OSError):
                subset[rel] = target.read_bytes()
    return subset


def _resolve_existing_primary_path(raw_path: str, search_roots: Sequence[Path]) -> Path | None:
    """Resolve `raw_path` directly or relative to `search_roots`."""
    cand = Path(raw_path).expanduser()
    if cand.is_absolute():
        return cand if cand.exists() else None
    for root in search_roots:
        resolved = (root / cand).resolve()
        if resolved.exists():
            return resolved
    cwd_resolved = cand.resolve()
    return cwd_resolved if cwd_resolved.exists() else None


def _research_search_roots(workflow: KnowledgeWorkflowBase[Any, Any]) -> tuple[Path, ...]:
    """Return ordered session-scoped `runtime/research/` roots ahead of `shared_cache.root`."""
    effective_owner = workflow.attached_parent or workflow
    target_session = workflow.resolve_target_session_dir()
    target_research = (target_session / WorkflowConfig.RUNTIME_DIR_NAME / "research").resolve()
    return tuple(
        dict.fromkeys(
            (
                effective_owner.research_repos_dir.resolve(),
                effective_owner.research_literature_dir.resolve(),
                effective_owner.research_directory.resolve(),
                workflow.research_repos_dir.resolve(),
                workflow.research_literature_dir.resolve(),
                workflow.research_directory.resolve(),
                (target_research / "repos").resolve(),
                (target_research / "literature").resolve(),
                target_research,
                workflow.shared_cache.root.resolve(),
            )
        )
    )


def collect_primary_node_coordinates(
    session_dir: Path,
    *,
    max_recent: int = 12,
) -> tuple[list[str], list[str]]:
    """Return `(primary_lines, record_lines)` putting raw code/artifacts first and `record.md` last."""
    resolved = session_dir.expanduser().resolve()
    db_file = resolved / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME
    if not db_file.is_file():
        return [], []
    try:
        pool = ExplorationPool(resolved, read_only=True)
        items = pool.list()
    except (OSError, sqlite3.Error, ValueError):
        return [], []

    settled: list[ExplorationItem] = [
        it
        for it in items
        if (it.exploration_id or "").strip() == BASELINE_ID
        or it.status in ("mature", "reference", "retired")
    ]
    baseline = [it for it in settled if (it.exploration_id or "").strip() == BASELINE_ID]
    others = [
        it
        for _, it in sorted(
            enumerate(it for it in settled if (it.exploration_id or "").strip() != BASELINE_ID),
            key=lambda pair: (
                pair[1].completed_at_seconds if pair[1].completed_at_seconds is not None else -1.0,
                pair[0],
            ),
        )
    ]
    if len(others) <= max_recent:
        selected_others = others
    else:
        disproved_indices = [
            idx
            for idx, it in enumerate(others)
            if any(is_disproved for _, is_disproved in resolve_item_knowledge_refs(it))
        ]
        positive_quota = max(1, max_recent // 2)
        positive_indices = [
            idx for idx, it in enumerate(others) if it.status in ("mature", "reference")
        ][-positive_quota:]
        chosen_indices = set(disproved_indices) | set(positive_indices)
        for idx in range(len(others) - 1, -1, -1):
            if len(chosen_indices) >= max_recent:
                break
            chosen_indices.add(idx)
        selected_others = [others[idx] for idx in sorted(chosen_indices)]

    primary_lines: list[str] = []
    record_lines: list[str] = []
    for item in [*baseline, *selected_others]:
        eid = (item.exploration_id or "?").strip()
        item_dir = pool.item_directory(eid)
        coords: list[str] = []
        if item.code_workspace_path and Path(item.code_workspace_path).is_dir():
            coords.append(f"workspace `{Path(item.code_workspace_path).resolve()}`")
        for label, rel in (
            ("patch", "workspace.patch"),
            ("artifacts", "artifacts"),
        ):
            p = item_dir / rel
            if p.exists():
                coords.append(f"{label} `{p.resolve()}`")
        disproved_cards = [
            card_path
            for card_path, is_disproved in resolve_item_knowledge_refs(item)
            if is_disproved
        ]
        if coords or disproved_cards:
            verdict_clause = ""
            if item.checker_conclusion and item.checker_conclusion.strip():
                conc = " ".join(item.checker_conclusion.split())
                if len(conc) > 280:
                    conc = conc[:277].rstrip() + "..."
                verdict_clause = f"; verified Checker conclusion: {conc}"
            disproof_clause = (
                "; author claimed disproved knowledge card(s) (verify firsthand in raw code and "
                "artifacts before narrowing or repairing): "
                + ", ".join(f"`{path}`" for path in disproved_cards)
                if disproved_cards
                else ""
            )
            primary_lines.append(
                f"- `#{eid}` `{item.name}` ({item.status}): "
                + (", ".join(coords) if coords else "recorded node")
                + verdict_clause
                + disproof_clause
            )
        rec_path = item_dir / item.exploration_record_path
        if rec_path.is_file():
            record_lines.append(f"- `#{eid}` `{item.name}` claim note: `{rec_path.resolve()}`")
    return primary_lines, record_lines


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
            coordinator_tools=(self.submit_task, self.steer_knowledge),
        )

    async def submit_task(
        self,
        task_submission: Annotated[
            KnowledgeTaskSubmission | None,
            Field(
                description="Inline `KnowledgeTaskSubmission` payload (omit when passing `submission_file`)."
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
            role_guidance="Allocate `Knowledge` quota >= 1.",
        )
        workflow.checkpoint.target_session = str(workflow.resolve_target_session_dir())
        if resolved_out is not None:
            workflow.checkpoint.output_target_dir = str(resolved_out)
        workflow.save_checkpoint()
        return {**result, "target_knowledge_dir": str(workflow.resolve_target_knowledge_dir())}

    async def steer_knowledge(
        self,
        note: RequiredText,
        interpreted_intent: str | None = None,
        expanded_checks: list[str] | None = None,
        *,
        workflow: KnowledgeWorkflowBase[Any, Any],
    ) -> dict[str, str]:
        """Deliver an operator topic focus or boundary correction note to `Knowledge`."""
        return await steer_lead_member_tool(
            note,
            interpreted_intent=interpreted_intent,
            expanded_checks=expanded_checks,
            workflow=workflow,
        )


class KnowledgeAgent(BaseAgent):
    """Sole `Knowledge` writer authoring in a private draft workspace and publishing atomically."""

    role_name = "Knowledge"
    enables_knowledge_search = True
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
        self.active_draft_knowledge_dir: Path | None = None
        self.active_draft_overlay_dir: Path | None = None
        self.active_before_stats: dict[str, tuple[int, int, int]] | None = None
        self.active_draft_before_stats: dict[str, tuple[int, int, int]] | None = None
        self.active_before_digest: str | None = None
        self.active_resumed_draft: bool = False
        self._conflict_reported_at_ns: int | None = None
        self.pending_turn_submission: KnowledgeTurnSubmission | None = None
        self.pending_turn_diff: KnowledgeTurnDiff | None = None
        super().__init__(
            agent_name,
            workgroup,
            agent_config,
            workflow=workflow,
            tools=[register_agent_tool(self.submit_knowledge_turn), *extra_tools],
        )
        self.refresh_system_prompt()

    def knowledge_search_roots(self) -> tuple[Path, ...]:
        """Search published target wiki plus mounted reference packages (never private `draft/`)."""
        roots: list[Path] = []
        primary = self.active_target_knowledge_dir or self.workflow.resolve_target_knowledge_dir()
        for cand in (primary, *self.mounted_knowledge_directories()):
            resolved = cand.expanduser().resolve()
            if resolved.is_dir() and not resolved.is_symlink() and resolved not in roots:
                roots.append(resolved)
        return tuple(roots)

    def mounted_knowledge_slices(
        self,
    ) -> tuple[tuple[SnapshottedKnowledge, str | None, Path], ...]:
        """Mount built-in `general/research-and-learning` meta-knowledge alongside domain packages."""
        if not self.mounts_session_knowledge:
            return ()
        all_kbs = tuple(
            dict.fromkeys(
                (*self.workflow.session_knowledge, *self.workflow.inherited_domain_knowledge())
            )
        )
        if not all_kbs:
            return ()

        slices: list[tuple[SnapshottedKnowledge, str | None, Path]] = []
        seen: set[tuple[str, str | None]] = set()

        def add_slice(kb: SnapshottedKnowledge, subtopic: str | None) -> None:
            if (kb.slug, subtopic) in seen:
                return
            seen.add((kb.slug, subtopic))
            slices.append(
                (kb, subtopic, kb.resolve_focus_directory(subtopic) if subtopic else kb.directory)
            )

        meta_kb = next(
            (kb for kb in all_kbs if DEFAULT_META_KNOWLEDGE_PACKAGE in (kb.slug, kb.name)),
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
                        if pkg_tok in (kb.slug, kb.name)
                        or pkg_low in (kb.slug.lower(), kb.name.lower())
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
        """Inject `meta_knowledge_dir` on top of `BaseAgent.refresh_system_prompt`."""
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
        """Incrementally rebuild recursive indexes, verify dirty paths/links, and publish atomically."""
        self.require_tool_submission("submit_knowledge_turn")
        try:
            submission = KnowledgeTurnSubmission(
                summary=summary,
                inspected_primary_paths=inspected_primary_paths,
            )
        except ValidationError as error:
            raise ToolError(str(error)) from error

        target_dir = (
            self.active_target_knowledge_dir or self.workflow.resolve_target_knowledge_dir()
        )
        paired_overlay = self.active_paired_overlay_dir
        draft_kb_dir = self.active_draft_knowledge_dir or target_dir
        draft_overlay_dir = self.active_draft_overlay_dir
        search_roots = tuple(
            dict.fromkeys(
                (
                    self.workflow.resolve_target_session_dir(),
                    *_research_search_roots(self.workflow),
                    draft_kb_dir,
                    target_dir,
                    self.workflow.session_directory,
                    Path.cwd(),
                )
            )
        )
        for raw_path in submission.inspected_primary_paths:
            if _resolve_existing_primary_path(raw_path, search_roots) is None:
                raise ToolError(
                    f"`inspected_primary_paths` entry `{raw_path}` does not exist on disk."
                )

        # Guard against accidental direct writes to `target_dir` being silently overwritten by `draft/`.
        reconciled_conflict_rels: tuple[str, ...] = ()
        if draft_kb_dir.resolve() != target_dir.resolve() and self.active_before_digest is not None:
            current_published_stats = await asyncio.to_thread(
                stat_knowledge_files,
                target_dir,
                overlay_root=paired_overlay,
            )
            current_digest = _compute_stat_digest(current_published_stats)
            if current_digest != self.active_before_digest:
                d_add, d_mod, d_rem = _diff_stat_maps(
                    self.active_before_stats or {},
                    current_published_stats,
                    compare_inode=False,
                )
                conflicted_rels = (*d_add, *d_mod, *d_rem)
                if conflicted_rels:
                    draft_now_stats = await asyncio.to_thread(
                        stat_knowledge_files,
                        draft_kb_dir,
                        overlay_root=draft_overlay_dir,
                    )
                    baseline_for_conflict = (
                        self.active_before_stats or {}
                        if self.active_resumed_draft or self.active_draft_before_stats is None
                        else self.active_draft_before_stats
                    )
                    pub_conflict_bytes = await asyncio.to_thread(
                        _read_rel_bytes_subset,
                        target_dir,
                        paired_overlay,
                        (*d_add, *d_mod),
                    )
                    draft_conflict_bytes = await asyncio.to_thread(
                        _read_rel_bytes_subset,
                        draft_kb_dir,
                        draft_overlay_dir,
                        (*d_add, *d_mod),
                    )
                    unreconciled: list[str] = []
                    for rel in (*d_add, *d_mod):
                        pub_meta = current_published_stats[rel]
                        draft_meta = draft_now_stats.get(rel)
                        if draft_meta is None:
                            unreconciled.append(rel)
                            continue
                        if pub_conflict_bytes.get(rel) == draft_conflict_bytes.get(rel):
                            continue
                        min_merge_ns = max(pub_meta[1], self._conflict_reported_at_ns or 0)
                        if (
                            draft_meta != baseline_for_conflict.get(rel)
                            and draft_meta[1] >= min_merge_ns
                        ):
                            continue
                        unreconciled.append(rel)
                    for rel in d_rem:
                        draft_meta = draft_now_stats.get(rel)
                        if draft_meta is None:
                            continue
                        if (
                            self._conflict_reported_at_ns is not None
                            and draft_meta != baseline_for_conflict.get(rel)
                            and draft_meta[1] >= self._conflict_reported_at_ns
                        ):
                            continue
                        unreconciled.append(rel)
                    if unreconciled:
                        if self._conflict_reported_at_ns is None:
                            self._conflict_reported_at_ns = time.time_ns()
                        changed = ", ".join(f"`{p}`" for p in unreconciled[:6])
                        raise ToolError(
                            f"Published directory `{target_dir}` changed during this turn ({changed}). "
                            f"Edit only inside private draft `{draft_kb_dir}`; merge or copy any intended "
                            f"changes from `{target_dir}` into `{draft_kb_dir}` and call `submit_knowledge_turn` again."
                        )
                    reconciled_conflict_rels = conflicted_rels
                self.active_before_stats = current_published_stats
                self.active_before_digest = current_digest
                self._conflict_reported_at_ns = None

        if not draft_kb_dir.is_dir():
            await asyncio.to_thread(initialize_empty_knowledge_tree, draft_kb_dir)
        await asyncio.to_thread(cleanup_knowledge_bytecode_artifacts, draft_kb_dir)
        if draft_overlay_dir is not None and draft_overlay_dir.is_dir():
            await asyncio.to_thread(cleanup_knowledge_bytecode_artifacts, draft_overlay_dir)

        before_target_stats = self.active_before_stats or {}
        baseline_draft_stats = (
            before_target_stats
            if self.active_resumed_draft or self.active_draft_before_stats is None
            else self.active_draft_before_stats
        )
        try:
            draft_after_stats = await asyncio.to_thread(
                stat_knowledge_files,
                draft_kb_dir,
                overlay_root=draft_overlay_dir,
                reject_symlinks=True,
            )
        except ValueError as error:
            raise ToolError(
                f"Knowledge path/link validation failed in `{draft_kb_dir}`: {error}. "
                "Remove the symlink inside the draft directory and call `submit_knowledge_turn` again."
            ) from error

        compare_ino = not self.active_resumed_draft and self.active_draft_before_stats is not None
        added_rels, modified_rels, removed_rels = _diff_stat_maps(
            baseline_draft_stats,
            draft_after_stats,
            compare_inode=compare_ino,
            include_auto_index=False,
        )
        idx_add, idx_mod, idx_rem = _diff_stat_maps(
            baseline_draft_stats,
            draft_after_stats,
            compare_inode=compare_ino,
            include_auto_index=True,
        )
        hand_edited_indexes = [
            rel for rel in (*idx_add, *idx_mod, *idx_rem) if _is_auto_index_rel(rel)
        ]
        all_dirty_rels = sorted(
            {*added_rels, *modified_rels, *removed_rels, *reconciled_conflict_rels}
        )
        dirty_kb_rels = sorted(
            {
                *(
                    rel
                    for rel in all_dirty_rels
                    if not rel.startswith(LOCAL_OVERLAY_SNAPSHOT_PREFIX)
                ),
                *hand_edited_indexes,
            }
        )
        dirty_overlay_rels = [
            rel for rel in all_dirty_rels if rel.startswith(LOCAL_OVERLAY_SNAPSHOT_PREFIX)
        ]

        if oversized_cards := await asyncio.to_thread(
            _find_oversized_knowledge_cards,
            draft_kb_dir,
            dirty_kb_rels,
        ):
            details = ", ".join(f"`{rel}` ({sz:,} UTF-8 bytes)" for rel, sz in oversized_cards)
            raise ToolError(
                f"Knowledge card size limit ({MAX_KNOWLEDGE_CARD_UTF8_BYTES:,} UTF-8 bytes / 25 KB) "
                f"exceeded by: {details}. Measure UTF-8 bytes (`len(text.encode('utf-8'))`, not "
                "character count). Split distinct sub-mechanisms, paradigms, or failure families "
                "into focused single-topic sibling cards cross-linked via `Related Work` (and prune "
                "superseded trial chronicles) inside the draft directory rather than compressing "
                "unrelated topics into one dense card, then call `submit_knowledge_turn` again."
            )

        # Capture raw bytes strictly for touched non-index files before publish for `KnowledgeTurnDiff`.
        before_subset = await asyncio.to_thread(
            _read_rel_bytes_subset,
            target_dir,
            paired_overlay,
            all_dirty_rels,
        )

        is_workflow_embedded_public = (
            target_dir.name == KNOWLEDGE_DIR_NAME
            and (target_dir.parent / "workflow.py").is_file()
            and "outputs" not in target_dir.parts
            and "local" not in target_dir.parts
        )
        visibility: Literal["auto", "public", "private", "session"] = (
            "public"
            if (
                locate_public_knowledge_anchor(target_dir) is not None
                or is_workflow_embedded_public
            )
            else (
                "session"
                if self.workflow.attached_parent is not None
                or target_dir == (self.workflow.session_directory / KNOWLEDGE_DIR_NAME).resolve()
                else "private"
            )
        )
        source_kind: Literal["session", "builtin"] = (
            "session" if visibility == "session" else "builtin"
        )
        try:
            validated_count = await asyncio.to_thread(
                self._validate_and_publish_draft_sync,
                draft_kb_dir=draft_kb_dir,
                target_dir=target_dir,
                draft_overlay_dir=draft_overlay_dir,
                paired_overlay_dir=paired_overlay,
                source_kind=source_kind,
                visibility=visibility,
                dirty_kb_rels=dirty_kb_rels,
                dirty_overlay_rels=dirty_overlay_rels,
            )
        except ValueError as error:
            raise ToolError(
                f"Knowledge path/link validation failed in `{draft_kb_dir}`: {error}. "
                "Fix the broken relative link, symlink, or path issue inside the draft directory "
                "and call `submit_knowledge_turn` again."
            ) from error

        after_subset = await asyncio.to_thread(
            _read_rel_bytes_subset,
            target_dir,
            paired_overlay,
            all_dirty_rels,
        )
        subset_diff = diff_knowledge_snapshots(before_subset, after_subset)
        cards_before = sum(
            1 for rel in before_target_stats if _is_card_rel(rel, before_target_stats)
        )
        cards_after = sum(1 for rel in draft_after_stats if _is_card_rel(rel, draft_after_stats))
        turn_diff = KnowledgeTurnDiff(
            added=subset_diff.added,
            modified=subset_diff.modified,
            removed=subset_diff.removed,
            cards_before=cards_before,
            cards_after=cards_after,
            added_lines=subset_diff.added_lines,
            removed_lines=subset_diff.removed_lines,
            unified_diff=subset_diff.unified_diff,
        )

        if dirty_kb_rels:
            with suppress(OSError, sqlite3.Error, ValueError):
                await asyncio.to_thread(
                    sync_knowledge_search_index,
                    target_dir,
                    session_directory=resolve_knowledge_search_session_dir(self.workflow),
                    dirty_paths=dirty_kb_rels,
                )

        await asyncio.to_thread(
            self.workflow.mark_draft_published_sync,
            target_dir,
            paired_overlay,
        )
        self.workflow.refresh_mounted_knowledge_stores()

        self.pending_turn_submission = submission
        self.pending_turn_diff = turn_diff
        return {
            "recorded": True,
            "published": turn_diff.has_changes,
            "target_knowledge_dir": str(target_dir),
            "validated_articles": validated_count,
            "added": list(turn_diff.added),
            "modified": list(turn_diff.modified),
            "removed": list(turn_diff.removed),
        }

    @staticmethod
    def _validate_and_publish_draft_sync(
        *,
        draft_kb_dir: Path,
        target_dir: Path,
        draft_overlay_dir: Path | None,
        paired_overlay_dir: Path | None,
        source_kind: Literal["session", "builtin"],
        visibility: Literal["auto", "public", "private", "session"],
        dirty_kb_rels: Sequence[str] = (),
        dirty_overlay_rels: Sequence[str] = (),
    ) -> int:
        """Incrementally rebuild recursive indexes, verify dirty cards/links, and publish atomically."""
        has_root_index = (draft_kb_dir / INDEX_FILENAME).is_file()
        effective_dirty: Sequence[str] | None = (
            dirty_kb_rels if (dirty_kb_rels and has_root_index) else None
        )
        validated_count = 0
        should_publish_kb = bool(dirty_kb_rels or not has_root_index)
        if should_publish_kb:
            rebuild_knowledge_index(draft_kb_dir, dirty_paths=effective_dirty)
            entries = validate_knowledge_tree(
                draft_kb_dir,
                source=source_kind,
                visibility=visibility,
                dirty_paths=effective_dirty,
            )
            validated_count = len(entries)

        overlay_action: Literal["none", "mirror", "remove"] = "none"
        if paired_overlay_dir is not None and draft_overlay_dir is not None:
            has_overlay_files = draft_overlay_dir.is_dir() and any(draft_overlay_dir.iterdir())
            if dirty_overlay_rels or (dirty_kb_rels and has_overlay_files):
                all_entries = validate_knowledge_tree(
                    draft_kb_dir,
                    source=source_kind,
                    visibility=visibility,
                )
                valid_pairs = {(entry.category, entry.slug) for entry in all_entries}
                if prune_orphan_companion_overlays(draft_overlay_dir, valid_pairs):
                    validate_companion_overlay_tree(
                        draft_overlay_dir,
                        base_package_root=draft_kb_dir,
                    )
                    overlay_action = "mirror"
                elif paired_overlay_dir.exists():
                    overlay_action = "remove"

        if should_publish_kb and draft_kb_dir.resolve() != target_dir.resolve():
            mirror_knowledge_tree(
                draft_kb_dir,
                target_dir,
                dirty_paths=effective_dirty if target_dir.is_dir() else None,
            )
        if overlay_action == "mirror":
            assert draft_overlay_dir is not None and paired_overlay_dir is not None
            mirror_companion_overlay_tree(
                draft_overlay_dir,
                paired_overlay_dir,
                base_package_root=target_dir,
            )
        elif overlay_action == "remove":
            assert paired_overlay_dir is not None
            remove_directory_tree(paired_overlay_dir, ignore_errors=True)
        return validated_count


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
        credibility_plan: str,
        cached_repos: list[str] | None = None,
        cached_literature: list[str] | None = None,
    ) -> dict[str, object]:
        """Record multi-source screening (`<session>/runtime/research/{literature,repos}/`) and credibility plan."""
        self.require_tool_submission("complete_survey_screening")
        try:
            screening = SurveyScreeningSubmission(
                topics=topics,
                cached_repos=cached_repos or [],
                cached_literature=cached_literature or [],
                credibility_plan=credibility_plan,
            )
        except ValidationError as error:
            raise ToolError(str(error)) from error

        search_roots = tuple(
            dict.fromkeys(
                (
                    *_research_search_roots(self.workflow),
                    self.workflow.resolve_target_session_dir(),
                    self.workflow.session_directory,
                    Path.cwd(),
                )
            )
        )
        for field_label, raw_list in (
            ("cached_repos", screening.cached_repos),
            ("cached_literature", screening.cached_literature),
        ):
            for raw_path in raw_list:
                if _resolve_existing_primary_path(raw_path, search_roots) is None:
                    raise ToolError(f"`{field_label}` entry `{raw_path}` does not exist on disk.")

        self.pending_screening = screening
        return {
            "recorded": True,
            "topics": len(screening.topics),
            "cached_repos": len(screening.cached_repos),
            "cached_literature": len(screening.cached_literature),
        }


# ------------------------------------------------------------------
# Shared `KnowledgeWorkflowBase` with private-draft atomic publish
# ------------------------------------------------------------------


class KnowledgeWorkflowBase[
    CheckpointT: KnowledgeCheckpointBase,
    LeadT: KnowledgeAgent,
](LeadCheckerPoolWorkflow[CheckpointT, LeadT, LeadT]):
    """Shared base for `sidecar-knowledge-live`, `sidecar-knowledge-distill`, and `sidecar-knowledge-survey`."""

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
    companion_role_names: ClassVar[frozenset[str]] = frozenset()
    knowledge: ClassVar[tuple[str | Path, ...]] = (DEFAULT_META_KNOWLEDGE_SLICE,)

    def __init__(
        self,
        config: WorkflowConfig,
        session_directory: Path,
        *,
        cache_directory: Path | None = None,
    ) -> None:
        self._steering_lock = asyncio.Lock()
        super().__init__(config, session_directory, cache_directory=cache_directory)
        self.bind_reference_sessions(())
        self.on_session_knowledge_refreshed()

    def bind_reference_sessions(self, reference_sessions: Sequence[ReferenceSession]) -> None:
        """Bind `--reference` sessions, defaulting to the enclosing parent session under `subworkflows/`."""
        if not reference_sessions:
            enclosing = resolve_enclosing_parent_session_dir(self.session_directory)
            if enclosing is not None and not read_persisted_session_references(
                self.session_directory
            ):
                reference_sessions = (ReferenceSession(name=enclosing.name, directory=enclosing),)
        super().bind_reference_sessions(reference_sessions)
        if hasattr(self, "knowledge_store"):
            self.knowledge_store.package_roots = (
                self.effective_knowledge_roots() or self.knowledge_dirs
            )

    def repository_root_or_cwd(self) -> Path:
        """Return enclosing repository root when detectable, else `Path.cwd()`."""
        for anchor in (self.session_directory, Path.cwd()):
            cur = anchor.expanduser().resolve()
            for candidate in (cur, *cur.parents):
                if (candidate / "pyproject.toml").is_file() or (candidate / ".git").exists():
                    return candidate
        return Path.cwd().resolve()

    def resolve_target_session_dir(self) -> Path:
        """Resolve attached parent, `--reference` session, enclosing parent, or own session."""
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
        raw_refs = (
            [str(ref.directory) for ref in self.reference_sessions]
            or list(read_persisted_session_references(self.session_directory))
            or [r.strip() for r in self.config.references if r and r.strip()]
        )
        dirs: list[Path] = []
        for raw_ref in raw_refs:
            _, _, resolved = resolve_monitored_session_target(sibling_root, raw_ref)
            if resolved.is_dir() and resolved not in dirs:
                dirs.append(resolved)
        if dirs:
            return tuple(dirs)
        target = self.resolve_target_session_dir()
        return (target,) if target.is_dir() else ()

    def resolve_target_knowledge_dir(self) -> Path:
        """Resolve the 5-tier target knowledge directory purely read-only."""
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
        """Return `<base>/local/knowledge/[<group>/]<pkg>` companion overlay path for public `target_dir`."""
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
        while cur.parent != cur:
            if cur.is_symlink() or cur.is_file():
                return None
            if cur.is_dir() and (
                (cur / INDEX_FILENAME).exists() or (cur / INDEX_FILENAME).is_symlink()
            ):
                return None
            if cur.name == KNOWLEDGE_DIR_NAME and cur.parent.name == "local":
                break
            cur = cur.parent
        return resolved_cand

    def draft_root_directory(self) -> Path:
        """Return `<sidecar>/runtime/workflow/draft` holding `knowledge-1`'s private editing workspace."""
        return (self.workflow_runtime_directory / DRAFT_DIR_NAME).resolve()

    def mark_draft_published_sync(
        self,
        target_dir: Path,
        paired_overlay_dir: Path | None,
    ) -> None:
        """Keep the synced draft warm across turns so future turns avoid re-copying the full tree."""
        draft_root = self.draft_root_directory()
        meta_path = draft_root / DRAFT_META_FILENAME
        if not draft_root.is_dir():
            return
        after_stats = stat_knowledge_files(target_dir, overlay_root=paired_overlay_dir)
        meta = _DraftWorkspaceMeta(
            target_dir=str(target_dir),
            overlay_dir=str(paired_overlay_dir) if paired_overlay_dir is not None else None,
            base_digest=_compute_stat_digest(after_stats),
            in_progress=False,
        )
        write_private_text(
            meta_path,
            json.dumps(meta.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        )

    def has_unfinished_draft(self) -> bool:
        """Return `True` when a prior interrupted turn left an unpublished draft (`in_progress=True`)."""
        draft_root = self.draft_root_directory()
        meta_path = draft_root / DRAFT_META_FILENAME
        draft_kb_dir = draft_root / DRAFT_KNOWLEDGE_SUBDIR
        if not (meta_path.is_file() and draft_kb_dir.is_dir()):
            return False
        with suppress(OSError, UnicodeError, ValidationError):
            meta = _DraftWorkspaceMeta.model_validate_json(meta_path.read_text(encoding="utf-8"))
            return bool(meta.in_progress)
        return False

    def prepare_draft_workspace_sync(
        self,
        target_dir: Path,
        paired_overlay_dir: Path | None,
    ) -> tuple[
        Path,
        Path | None,
        dict[str, tuple[int, int, int]],
        dict[str, tuple[int, int, int]],
        bool,
    ]:
        """Prepare or reuse private `draft/` workspace incrementally with zero full-tree recopies."""
        if not target_dir.is_dir():
            initialize_empty_knowledge_tree(target_dir)
        before_stats = stat_knowledge_files(target_dir, overlay_root=paired_overlay_dir)
        base_digest = _compute_stat_digest(before_stats)

        draft_root = self.draft_root_directory()
        draft_kb_dir = draft_root / DRAFT_KNOWLEDGE_SUBDIR
        draft_overlay_dir = (
            draft_root / DRAFT_OVERLAY_SUBDIR if paired_overlay_dir is not None else None
        )
        meta_path = draft_root / DRAFT_META_FILENAME
        expected_ov = str(paired_overlay_dir) if paired_overlay_dir is not None else None

        if meta_path.is_file() and draft_kb_dir.is_dir():
            with suppress(OSError, UnicodeError, ValidationError):
                meta = _DraftWorkspaceMeta.model_validate_json(
                    meta_path.read_text(encoding="utf-8")
                )
                if (
                    meta.target_dir == str(target_dir)
                    and meta.overlay_dir == expected_ov
                    and meta.base_digest == base_digest
                ):
                    if draft_overlay_dir is not None:
                        draft_overlay_dir.mkdir(
                            mode=AGENT_ACCESSIBLE_DIR_MODE, parents=True, exist_ok=True
                        )
                    if meta.in_progress:
                        draft_stats = stat_knowledge_files(
                            draft_kb_dir,
                            overlay_root=draft_overlay_dir,
                        )
                        return draft_kb_dir, draft_overlay_dir, before_stats, draft_stats, True
                    # Warm synced draft from previous published turn: reuse in O(1) without recopying!
                    warm_meta = meta.model_copy(update={"in_progress": True})
                    write_private_text(
                        meta_path,
                        json.dumps(warm_meta.model_dump(mode="json"), ensure_ascii=False, indent=2)
                        + "\n",
                    )
                    draft_stats = stat_knowledge_files(
                        draft_kb_dir,
                        overlay_root=draft_overlay_dir,
                    )
                    return draft_kb_dir, draft_overlay_dir, before_stats, draft_stats, False

        draft_root.mkdir(mode=AGENT_ACCESSIBLE_DIR_MODE, parents=True, exist_ok=True)
        copy_knowledge_tree(
            target_dir,
            draft_kb_dir,
            prefer_reflink=True,
            allow_hardlink=False,
        )
        if draft_overlay_dir is not None:
            if paired_overlay_dir is not None and paired_overlay_dir.is_dir():
                if draft_overlay_dir.exists():
                    remove_directory_tree(draft_overlay_dir, ignore_errors=True)
                shutil.copytree(
                    paired_overlay_dir,
                    draft_overlay_dir,
                    symlinks=False,
                    ignore=_ignore_knowledge_noise,
                )
            else:
                if draft_overlay_dir.exists():
                    remove_directory_tree(draft_overlay_dir, ignore_errors=True)
                draft_overlay_dir.mkdir(mode=AGENT_ACCESSIBLE_DIR_MODE, parents=True, exist_ok=True)
        elif (stale_ov := draft_root / DRAFT_OVERLAY_SUBDIR).exists():
            remove_directory_tree(stale_ov, ignore_errors=True)

        meta = _DraftWorkspaceMeta(
            target_dir=str(target_dir),
            overlay_dir=expected_ov,
            base_digest=base_digest,
            in_progress=True,
        )
        write_private_text(
            meta_path,
            json.dumps(meta.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        )
        draft_stats = stat_knowledge_files(draft_kb_dir, overlay_root=draft_overlay_dir)
        return draft_kb_dir, draft_overlay_dir, before_stats, draft_stats, False

    def explicitly_mounted_full_general_knowledge(self) -> bool:
        """Return `True` when CLI `--knowledge`, parent session, or `extra_knowledge` mounted full `general`."""
        owners = (self, self.attached_parent) if self.attached_parent is not None else (self,)
        raw_specs: list[str] = []
        for wf in owners:
            raw_specs.extend(str(s) for s in wf.config.knowledge)
            if wf.task.current_task is not None:
                raw_specs.extend(wf.task.current_task.task_submission.extra_knowledge)
        return any(
            (tok := piece.strip().strip("/\\").lower()) == DEFAULT_META_KNOWLEDGE_PACKAGE
            or tok.endswith(f"/{DEFAULT_META_KNOWLEDGE_PACKAGE}")
            for raw in raw_specs
            for piece in raw.split(",")
        )

    def inherited_domain_knowledge(self) -> tuple[SnapshottedKnowledge, ...]:
        """Return read-only domain packages from `runtime/knowledge/` (never auto-mounting prior session `knowledge/`)."""
        seen_slugs = {kb.slug.lower() for kb in self.session_knowledge}
        candidates = (
            self.attached_parent.session_knowledge
            if self.attached_parent is not None
            else tuple(
                kb
                for ref_dir in self.resolve_all_reference_session_dirs()
                if ref_dir != self.session_directory.resolve() and ref_dir.is_dir()
                for kb in load_snapshotted_session_knowledge(ref_dir)
            )
        )
        inherited: list[SnapshottedKnowledge] = []
        for kb in candidates:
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
        """Grant native tool access to private `draft/`, `<session>`, `<target_knowledge_dir>`, and session research."""
        dirs: list[Path] = [
            *super().workflow_accessible_directories(),
            self.draft_root_directory().parent,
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
                        exclude_private_eval=True,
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

    def active_teammate_names(self) -> list[str]:
        """Return active parent `Explorer`/`Experimenter` member targets (`<wg>/<agent>`) for direct tips."""
        parent = self.attached_parent
        if parent is None:
            return []
        return sorted(
            {
                ag.get_full_name()
                for wg in tuple(parent.workgroups.values())
                if wg.workgroup_name not in (parent.config.GLOBAL_WORKGROUP_NAME, "checkers")
                for ag in tuple(wg.agents.values())
                if ag.role_name in ("Explorer", "Experimenter", "Maintainer", "Supervisor")
            }
        )

    def extra_prompt_context(self) -> dict[str, Any]:
        """Expose target/draft knowledge paths, reference sessions, and principle guides to `.j2` prompts."""
        parent = self.attached_parent
        inherited: dict[str, Any] = {}
        if parent is not None:
            raw = parent.extra_prompt_context()
            if isinstance(raw, Mapping):
                inherited.update(raw)
        local_session = self.session_directory.expanduser().resolve()
        target_session = self.resolve_target_session_dir()
        effective_owner = parent or self
        research_dir = effective_owner.research_directory.resolve()
        research_repos_dir = effective_owner.research_repos_dir.resolve()
        research_literature_dir = effective_owner.research_literature_dir.resolve()
        target_kb = self.resolve_target_knowledge_dir()
        paired_overlay_dir = self.resolve_paired_overlay_dir(target_kb)
        draft_root = self.draft_root_directory()
        local_intent_cand = operator_intent_file_path(local_session)
        local_intent = (
            local_intent_cand
            if (target_session != local_session and local_intent_cand.is_file())
            else None
        )
        standards = [
            str(p)
            for p in resolve_principle_paths(("ui_copy", "code_style", "eval", "code_review"))
        ]
        return {
            **inherited,
            "session_directory": self.session_directory,
            "workspaces_directory": self.workspaces_directory,
            "target_session_directory": target_session,
            "target_knowledge_dir": target_kb,
            "target_index_path": (target_kb / INDEX_FILENAME).resolve(),
            "draft_knowledge_dir": (draft_root / DRAFT_KNOWLEDGE_SUBDIR).resolve(),
            "draft_index_path": (draft_root / DRAFT_KNOWLEDGE_SUBDIR / INDEX_FILENAME).resolve(),
            "draft_overlay_dir": (
                (draft_root / DRAFT_OVERLAY_SUBDIR).resolve()
                if paired_overlay_dir is not None
                else None
            ),
            "paired_overlay_dir": paired_overlay_dir,
            "shared_docs": self.target_shared_docs(),
            "research_dir": research_dir,
            "research_repos_dir": research_repos_dir,
            "research_literature_dir": research_literature_dir,
            "repos_cache_dir": research_repos_dir,
            "literature_cache_dir": research_literature_dir,
            "target_profile_path": resolve_session_brief_path(
                target_session, TARGET_PROFILE_FILENAME
            ),
            "eval_workers_directory": (
                target_session / WorkflowConfig.RUNTIME_DIR_NAME / "eval" / "workers"
            ).resolve(),
            "exploration_map_path": (
                target_session / "explorations" / "exploration_map.md"
            ).resolve(),
            "operator_intent_path": operator_intent_file_path(target_session),
            "local_operator_intent_path": local_intent,
            "article_template_path": knowledge_template_path(language="en"),
            "article_zh_template_path": knowledge_template_path(language="zh"),
            "principle_paths": standards,
            "principle_reanchor_paths": [
                *([str(local_intent)] if local_intent is not None else []),
                str(operator_intent_file_path(target_session)),
                *standards,
            ],
        }

    def render_role_prompt(
        self,
        template: str,
        context: Mapping[str, Any] | None = None,
        *,
        exploration_id: str | None = None,
    ) -> str:
        """Render `template` across optional parent overlay roots and own `prompts_dirs`."""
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
    ) -> None:
        """Persist `steer_knowledge` intent, steer an active `knowledge-1` turn in place, or queue once."""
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
        if merged_msg and leads and leads[0].state == AgentState.RUNNING:
            steered_msg = format_direct_speaker_note(
                BaseAgent.sender_label(self.coordinator),
                merged_msg,
                multi_speaker=False,
            )
            try:
                async with asyncio.timeout(5.0):
                    steered_in_place = await leads[0].send_message(
                        steered_msg,
                        mode="steer",
                        sender=self.coordinator,
                    )
            except (TimeoutError, *TURN_RUNTIME_EXCEPTIONS) as error:
                logger.warning("Could not steer {} in place: {}", leads[0].get_full_name(), error)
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
                blocks = {blk.strip() for blk in existing.split("\n\n") if blk.strip()}
                if merged_msg not in blocks:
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
        draft_dir: Path,
        draft_overlay_dir: Path | None,
        paired_overlay_dir: Path | None,
        prompt_context: Mapping[str, Any],
        section_title: str,
        section_lines: Sequence[str],
        default_topics: Sequence[PrincipleTopic] = ("ui_copy", "code_style", "eval"),
    ) -> tuple[str, str | None]:
        agent.refresh_system_prompt()
        agent.sync_accessible_directories()
        feedback = (self.checkpoint.pending_feedback or "").strip() or None
        rendered_body = self.render_role_prompt(
            template_name,
            {
                **prompt_context,
                "target_knowledge_dir": target_dir,
                "target_index_path": (target_dir / INDEX_FILENAME).resolve(),
                "draft_knowledge_dir": draft_dir,
                "draft_index_path": (draft_dir / INDEX_FILENAME).resolve(),
                "draft_overlay_dir": draft_overlay_dir,
                "paired_overlay_dir": paired_overlay_dir,
                "steering_feedback": feedback,
                "compaction_reanchor_due": agent.compaction_reanchor_due,
                "tool": tool_name,
            },
        )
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
            compaction_reanchor_due=agent.reanchor_due,
            latest_steers=[feedback] if feedback else (),
            dynamic_sections=((section_title, list(section_lines)),),
            default_topics=default_topics,
        )
        return outbound, feedback

    async def execute_knowledge_turn(
        self,
        agent: LeadT,
        *,
        template_name: str,
        prompt_context: Mapping[str, Any],
        expected_tools: ExpectedToolCalls | None = None,
        register_lines: Sequence[str] = (),
    ) -> KnowledgeTurnOutcome:
        """Run one `knowledge-1` turn inside its private draft workspace and publish atomically."""
        target_dir = self.resolve_target_knowledge_dir()
        paired_overlay_dir = self.resolve_paired_overlay_dir(target_dir)
        (
            draft_kb_dir,
            draft_overlay_dir,
            before_stats,
            draft_before_stats,
            resumed_draft,
        ) = await asyncio.to_thread(
            self.prepare_draft_workspace_sync,
            target_dir,
            paired_overlay_dir,
        )

        turn_num = self.checkpoint.curation_turn_number + 1
        active_gate = expected_tools or agent.curation_tools
        dynamic_kb_lines = [
            f"- Private draft directory (edit cards here; published incrementally on `submit_knowledge_turn`): `{draft_kb_dir}`",
            f"- Published knowledge directory (do not edit directly): `{target_dir}`",
            f"- Recursive auto-rebuilt index: `{draft_kb_dir / INDEX_FILENAME}` -> `<domain>/.../{INDEX_FILENAME}` (split directories into subtopics once they pass ~30-50 cards)",
            *(
                [
                    "- Resumed unfinished draft from prior interrupted turn inside the private draft directory."
                ]
                if resumed_draft
                else []
            ),
            *(
                [
                    f"- Private local overlay draft (published atomically to `{paired_overlay_dir}`): `{draft_overlay_dir}`"
                ]
                if draft_overlay_dir is not None and paired_overlay_dir is not None
                else []
            ),
            *register_lines,
        ]
        outbound_prompt, feedback = await self._build_knowledge_step_prompt(
            agent,
            template_name=template_name,
            tool_name="submit_knowledge_turn",
            active_step=active_gate.step,
            target_dir=target_dir,
            draft_dir=draft_kb_dir,
            draft_overlay_dir=draft_overlay_dir,
            paired_overlay_dir=paired_overlay_dir,
            prompt_context={
                **prompt_context,
                "curation_turn_number": turn_num,
                "resumed_draft": resumed_draft,
            },
            section_title="Active Private Draft & Knowledge Target",
            section_lines=dynamic_kb_lines,
        )

        agent.active_target_knowledge_dir = target_dir
        agent.active_paired_overlay_dir = paired_overlay_dir
        agent.active_draft_knowledge_dir = draft_kb_dir
        agent.active_draft_overlay_dir = draft_overlay_dir
        agent.active_before_stats = before_stats
        agent.active_draft_before_stats = draft_before_stats
        agent.active_before_digest = _compute_stat_digest(before_stats)
        agent.active_resumed_draft = resumed_draft
        agent._conflict_reported_at_ns = None
        agent.pending_turn_submission = None
        agent.pending_turn_diff = None
        try:
            ok = await agent.request_submission(
                outbound_prompt,
                active_gate,
                retry_prompt=(
                    "Your analysis and draft edits are already in context: ensure any link/path "
                    "issue is resolved in the draft directory and call `submit_knowledge_turn` now."
                ),
            )
            if not ok or agent.pending_turn_submission is None:
                raise AgentStepSubmissionError(
                    f"{agent.get_full_name()} did not call `submit_knowledge_turn`.",
                    agent=agent,
                    step=active_gate.step,
                )
            submission = agent.pending_turn_submission
            turn_diff = agent.pending_turn_diff or KnowledgeTurnDiff((), (), (), 0, 0, 0, 0, "")
            await self._consume_feedback_and_bump_turn(feedback, turn_num)
            return KnowledgeTurnOutcome(
                submission=submission,
                turn_diff=turn_diff,
                published=turn_diff.has_changes,
            )
        finally:
            agent.active_target_knowledge_dir = None
            agent.active_paired_overlay_dir = None
            agent.active_draft_knowledge_dir = None
            agent.active_draft_overlay_dir = None
            agent.active_before_stats = None
            agent.active_draft_before_stats = None
            agent.active_before_digest = None
            agent.active_resumed_draft = False
            agent._conflict_reported_at_ns = None

    def refresh_mounted_knowledge_stores(self) -> None:
        """Refresh session `KnowledgeStore` views and trigger `report.md` / `exploration_map.md` republish."""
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
        remaining = [
            blk.strip()
            for blk in self.checkpoint.pending_feedback.strip().split("\n\n")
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
    if task_submission is not None and submission_file is not None:
        raise ToolError("Pass either `task_submission` or `submission_file`, not both.")
    if task_submission is None and not submission_file:
        raise ToolError("Provide `task_submission` or `submission_file` to `submit_task`.")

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
            parsed = KnowledgeTaskSubmission.model_validate(
                json.loads(target_path.read_text(encoding="utf-8"))
            )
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

    return TaskSubmission.model_validate(
        parsed.model_dump(exclude={"output_dir"})
    ), parsed.output_dir
