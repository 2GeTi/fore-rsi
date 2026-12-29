# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Shared `Knowledge` role agents, 5-tier output resolution, private staging, and atomic blind-review publication."""

from __future__ import annotations

import asyncio
import json
import os
import posixpath
import re
import shlex
import shutil
import sqlite3
import sys
import uuid
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal

from loguru import logger
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from forersi.agent_runtimes.tools.tool_mcp import register_agent_tool
from forersi.config import AgentConfig, WorkflowConfig
from forersi.utils.paths import (
    prune_covered_directories,
    remove_directory_tree,
    safe_expanduser,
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
from forersi.workflow_runtimes.knowledge.markdown import knowledge_template_path
from forersi.workflow_runtimes.knowledge.probes import (
    KNOWLEDGE_PROBE_PYTHON_ENV_VAR,
    build_probe_shell_environment,
    resolve_knowledge_probe_python,
    verify_knowledge_turn_precheck,
)
from forersi.workflow_runtimes.knowledge.publication import (
    KnowledgeTurnDiff,
    cleanup_knowledge_bytecode_artifacts,
    compute_knowledge_tree_digest,
    copy_knowledge_tree,
    diff_knowledge_snapshots,
    initialize_empty_knowledge_tree,
    mirror_companion_overlay_tree,
    mirror_knowledge_tree,
    prune_shadowed_mounted_knowledge,
    snapshot_knowledge_files,
)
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
    LOCAL_OVERLAY_SNAPSHOT_PREFIX,
    is_companion_overlay_only_dir,
    locate_public_knowledge_anchor,
    resolve_knowledge_tree_visibility,
    resolve_sibling_local_overlay_path,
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
STAGING_KNOWLEDGE_DIR_NAME = "staging_knowledge"
STAGING_OVERLAY_DIR_NAME = "staging_overlay"
STAGING_STATE_FILENAME = "staging_state.json"
_MAX_BLIND_REWORK_ROUNDS = 1

__all__ = [
    "DEFAULT_META_KNOWLEDGE_SLICE",
    "KNOWLEDGE_OUTPUT_ENV_VAR",
    "KNOWLEDGE_WORKGROUP_NAME",
    "STAGING_KNOWLEDGE_DIR_NAME",
    "STAGING_OVERLAY_DIR_NAME",
    "STAGING_STATE_FILENAME",
    "KnowledgeAgent",
    "KnowledgeCheckpointBase",
    "KnowledgeCoordinatorAgent",
    "KnowledgeTaskSubmission",
    "KnowledgeTurnOutcome",
    "KnowledgeTurnSubmission",
    "KnowledgeWorkflowBase",
    "StagedKnowledgeState",
    "SurveyKnowledgeAgent",
    "SurveyScreeningSubmission",
    "read_staged_knowledge_state",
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


class StagedKnowledgeState(BaseModel):
    """Single-owner durable state for `<sidecar>/runtime/workflow/staging_knowledge/`."""

    model_config = ConfigDict(extra="ignore")

    status: Literal["drafting", "pending_review"] = "drafting"
    mode: KnowledgeReviewMode
    target_knowledge_dir: str
    overlay_knowledge_dir: str | None = None
    base_tree_digest: str
    submission: KnowledgeTurnSubmission | None = None
    changed_files: list[str] = Field(default_factory=list)
    published_cards: list[str] = Field(default_factory=list)
    batch_node_ids: list[str] = Field(default_factory=list)
    scout_trigger_signatures: list[str] = Field(default_factory=list)
    scout_explicit_focuses: list[str] = Field(default_factory=list)
    dossier_path: str | None = None
    evidence_paths: list[str] = Field(default_factory=list)
    verified_tree_digest: str = ""
    verified_executed_probes: list[str] = Field(default_factory=list)
    rework_rounds_used: int = 0
    last_precheck_error: str = ""
    last_checker_feedback: str = ""


def read_staged_knowledge_state(state_path: Path) -> StagedKnowledgeState | None:
    """Read and validate `<sidecar>/runtime/workflow/staging_state.json`, returning `None` if absent/invalid."""
    if not state_path.is_file():
        return None
    try:
        return StagedKnowledgeState.model_validate_json(state_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValidationError):
        return None


def _write_staged_knowledge_state_sync(state_path: Path, state: StagedKnowledgeState) -> Path:
    """Atomically persist `StagedKnowledgeState` to `state_path`."""
    state_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_private_text(
        state_path,
        json.dumps(state.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
    )
    return state_path


def _seed_staging_workspace_sync(
    *,
    staging_dir: Path,
    target_dir: Path,
    staging_overlay_dir: Path | None,
    paired_overlay_dir: Path | None,
) -> None:
    """Seed private `staging_knowledge/` (and optional `staging_overlay/`) from published targets."""
    if staging_dir.exists() or staging_dir.is_symlink():
        remove_directory_tree(staging_dir, ignore_errors=True)
    if target_dir.is_dir() and (target_dir / INDEX_FILENAME).is_file():
        copy_knowledge_tree(target_dir, staging_dir)
    else:
        initialize_empty_knowledge_tree(staging_dir)

    if staging_overlay_dir is not None:
        if staging_overlay_dir.exists() or staging_overlay_dir.is_symlink():
            remove_directory_tree(staging_overlay_dir, ignore_errors=True)
        if paired_overlay_dir is not None and paired_overlay_dir.is_dir():
            shutil.copytree(
                paired_overlay_dir,
                staging_overlay_dir,
                symlinks=False,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".DS_Store"),
            )
        else:
            staging_overlay_dir.mkdir(mode=0o755, parents=True, exist_ok=True)


def _card_key_for_rel_path(rel_posix: str) -> str | None:
    """Map a knowledge file or companion/overlay path to its owning `<category>/<slug>.md` card key."""
    clean = rel_posix.strip().removeprefix(LOCAL_OVERLAY_SNAPSHOT_PREFIX).lstrip("./")
    if not clean or clean == INDEX_FILENAME:
        return None
    parts = clean.split("/")
    if len(parts) == 2 and parts[1].endswith(".md"):
        return clean
    if len(parts) >= 3:
        return f"{parts[0]}/{parts[1]}.md"
    return None


_PARTIAL_FENCE_RE = re.compile(r"^(`{3,}|~{3,})")
_PARTIAL_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_PARTIAL_INLINE_REL_LINK_RE = re.compile(
    r"`((?:\.\./[a-z0-9][a-z0-9-]*/[a-z0-9][a-z0-9_.-]*(?:/[A-Za-z0-9_.-]+)*)"
    r"|(?:\./[a-z0-9][a-z0-9-]*/[A-Za-z0-9_./-]+))`"
)
_PARTIAL_LINK_OR_CODE_RE = re.compile(
    r"(?P<md>(?P<bang>!?)\[(?P<label>(?:`[^`\n]+`|[^\[\]`\n])*)\]"
    r"\((?P<target>[^()\s]+)(?:\s+[\"'][^\"']*[\"'])?\))"
    r"|(?P<code>`[^`\n]+`)"
)
_PARTIAL_INLINE_CITATION_RE = re.compile(r"(?<![!A-Za-z0-9_`])\[(\d+(?:\s*,\s*\d+)*)\](?!\s*[\(:])")
_PARTIAL_RELATED_HEADINGS: frozenset[str] = frozenset({"Related Work", "相关工作与知识关联"})


def _collect_parent_rel_dirs(relpaths: set[str]) -> set[str]:
    """Return all ancestor relative POSIX directories for `relpaths`."""
    dirs: set[str] = set()
    for rel in relpaths:
        parts = rel.split("/")
        for depth in range(1, len(parts)):
            dirs.add("/".join(parts[:depth]))
    return dirs


def _resolve_deferred_rel_target(
    card_rel: str,
    raw_target: str,
    *,
    deferred_relpaths: set[str],
    deferred_dirs: set[str],
) -> str | None:
    """Return normalized deferred path when `raw_target` resolves into `deferred_relpaths`/`deferred_dirs`."""
    cleaned = raw_target.strip()
    if not cleaned or cleaned.startswith(("http://", "https://", "mailto:", "#", "file://")):
        return None
    path_part = cleaned.split("#", 1)[0].split("?", 1)[0].strip()
    if not path_part or "<" in path_part or ">" in path_part or "{" in path_part:
        return None
    is_dir = path_part.endswith("/")
    card_dir = posixpath.dirname(card_rel)
    norm = posixpath.normpath(posixpath.join(card_dir, path_part))
    if norm in ("", ".") or norm.startswith(("..", "/")):
        return None
    if is_dir:
        return f"{norm}/" if norm in deferred_dirs else None
    return norm if norm in deferred_relpaths else None


def _split_line_html_comments(body: str, in_comment: bool) -> tuple[list[tuple[str, bool]], bool]:
    """Split `body` into `(chunk, is_comment)` spans tracking `<!-- ... -->` across lines."""
    chunks: list[tuple[str, bool]] = []
    pos = 0
    total_len = len(body)
    while pos < total_len:
        if in_comment:
            close_idx = body.find("-->", pos)
            if close_idx < 0:
                chunks.append((body[pos:], True))
                return chunks, True
            end = close_idx + 3
            chunks.append((body[pos:end], True))
            pos = end
            in_comment = False
        else:
            open_idx = body.find("<!--", pos)
            if open_idx < 0:
                chunks.append((body[pos:], False))
                return chunks, False
            if open_idx > pos:
                chunks.append((body[pos:open_idx], False))
            close_idx = body.find("-->", open_idx + 4)
            if close_idx < 0:
                chunks.append((body[open_idx:], True))
                return chunks, True
            end = close_idx + 3
            chunks.append((body[open_idx:end], True))
            pos = end
    return chunks, in_comment


def _rewrite_deferred_inline_rel_codes(
    text: str,
    *,
    card_rel: str,
    deferred_relpaths: set[str],
    deferred_dirs: set[str],
    line_deferred: list[str],
) -> tuple[str, bool]:
    """Rewrite backticked `../`/`./` deferred paths inside `text`, returning `(rewritten, had_surviving_rel)`."""
    had_surviving_rel = False

    def _replace_code(match: re.Match[str]) -> str:
        nonlocal had_surviving_rel
        matched_def = _resolve_deferred_rel_target(
            card_rel,
            match.group(1),
            deferred_relpaths=deferred_relpaths,
            deferred_dirs=deferred_dirs,
        )
        if matched_def is None:
            had_surviving_rel = True
            return match.group(0)
        line_deferred.append(matched_def)
        return f"`{matched_def}`"

    return _PARTIAL_INLINE_REL_LINK_RE.sub(_replace_code, text), had_surviving_rel


def _sanitize_deferred_links_in_chunk(
    chunk: str,
    *,
    card_rel: str,
    deferred_relpaths: set[str],
    deferred_dirs: set[str],
    line_deferred: list[str],
) -> tuple[str, bool]:
    """Single-pass scan protecting inline code while delinking deferred Markdown and backticked rel links."""
    has_surviving_link = False

    def _replace(match: re.Match[str]) -> str:
        nonlocal has_surviving_link
        if match.group("code") is not None:
            code_token = match.group("code")
            m_rel = _PARTIAL_INLINE_REL_LINK_RE.fullmatch(code_token)
            if m_rel is not None:
                matched_def = _resolve_deferred_rel_target(
                    card_rel,
                    m_rel.group(1),
                    deferred_relpaths=deferred_relpaths,
                    deferred_dirs=deferred_dirs,
                )
                if matched_def is not None:
                    line_deferred.append(matched_def)
                    return f"`{matched_def}`"
                has_surviving_link = True
            return code_token

        bang = match.group("bang") or ""
        label = match.group("label") or ""
        target = match.group("target") or ""
        matched_def = _resolve_deferred_rel_target(
            card_rel,
            target,
            deferred_relpaths=deferred_relpaths,
            deferred_dirs=deferred_dirs,
        )
        if matched_def is None:
            has_surviving_link = True
            rewritten_label, _ = _rewrite_deferred_inline_rel_codes(
                label,
                card_rel=card_rel,
                deferred_relpaths=deferred_relpaths,
                deferred_dirs=deferred_dirs,
                line_deferred=line_deferred,
            )
            if rewritten_label == label:
                return match.group(0)
            return match.group(0).replace(f"[{label}](", f"[{rewritten_label}](", 1)

        line_deferred.append(matched_def)
        rewritten_label, label_has_surviving_rel = _rewrite_deferred_inline_rel_codes(
            label,
            card_rel=card_rel,
            deferred_relpaths=deferred_relpaths,
            deferred_dirs=deferred_dirs,
            line_deferred=line_deferred,
        )
        if label_has_surviving_rel:
            has_surviving_link = True
        clean_label = rewritten_label.strip()
        if bang:
            return clean_label
        return clean_label or matched_def

    return _PARTIAL_LINK_OR_CODE_RE.sub(_replace, chunk), has_surviving_link


def _strip_deferred_cross_links_from_card(
    card_rel: str,
    markdown_text: str,
    *,
    deferred_relpaths: set[str],
    deferred_dirs: set[str],
) -> tuple[str, list[str]]:
    """Strip or delink relative links pointing strictly to unapproved same-batch staged files.

    Never touches links to truly missing/hallucinated paths or escaping paths so downstream
    `validate_knowledge_tree` continues catching genuine broken links without weakening checks.
    """
    lines = markdown_text.splitlines(keepends=True)
    out_lines: list[str] = []
    visible_lines: list[str] = []
    stripped_targets: list[str] = []
    section8_line_indices: list[int] = []
    section8_removable_bullets: set[int] = set()

    active_fence: str | None = None
    in_html_comment = False
    current_h2 = ""

    for idx, raw_line in enumerate(lines):
        line_ending = (
            "\r\n" if raw_line.endswith("\r\n") else ("\n" if raw_line.endswith("\n") else "")
        )
        body = raw_line[: len(raw_line) - len(line_ending)] if line_ending else raw_line

        if active_fence is not None:
            stripped = body.strip()
            fence_match = _PARTIAL_FENCE_RE.match(stripped)
            if (
                fence_match is not None
                and stripped.startswith(active_fence[0])
                and len(fence_match.group(1)) >= len(active_fence)
            ):
                active_fence = None
            out_lines.append(raw_line)
            visible_lines.append(body)
            if current_h2 in _PARTIAL_RELATED_HEADINGS:
                section8_line_indices.append(idx)
            continue

        chunks, in_html_comment = _split_line_html_comments(body, in_html_comment)
        visible_body = "".join(chunk for chunk, is_c in chunks if not is_c)
        visible_stripped = visible_body.strip()

        fence_match = _PARTIAL_FENCE_RE.match(visible_stripped)
        if fence_match is not None:
            marker = fence_match.group(1)
            active_fence = marker[0] * len(marker)
            out_lines.append(raw_line)
            visible_lines.append(visible_body)
            if current_h2 in _PARTIAL_RELATED_HEADINGS:
                section8_line_indices.append(idx)
            continue

        if visible_body.startswith("## ") and not visible_body.startswith("### "):
            current_h2 = visible_body[3:].strip()
            out_lines.append(raw_line)
            visible_lines.append(visible_body)
            continue

        if current_h2 in _PARTIAL_RELATED_HEADINGS:
            section8_line_indices.append(idx)

        line_deferred: list[str] = []
        rebuilt_chunks: list[str] = []
        sanitized_visible_parts: list[str] = []
        has_surviving_link = False
        for chunk, is_comment in chunks:
            if is_comment:
                rebuilt_chunks.append(chunk)
                continue
            sanitized_chunk, chunk_has_link = _sanitize_deferred_links_in_chunk(
                chunk,
                card_rel=card_rel,
                deferred_relpaths=deferred_relpaths,
                deferred_dirs=deferred_dirs,
                line_deferred=line_deferred,
            )
            if chunk_has_link:
                has_surviving_link = True
            rebuilt_chunks.append(sanitized_chunk)
            sanitized_visible_parts.append(sanitized_chunk)

        if not line_deferred:
            out_lines.append(raw_line)
            visible_lines.append(visible_body)
            continue

        for target_rel in line_deferred:
            if target_rel not in stripped_targets:
                stripped_targets.append(target_rel)

        sanitized_body = "".join(rebuilt_chunks)
        sanitized_visible = "".join(sanitized_visible_parts)
        out_lines.append(sanitized_body + line_ending)
        visible_lines.append(sanitized_visible)

        # In Section 8 (`Related Work` / `相关工作与知识关联`), mark standalone top-level bullets
        # whose sole reference was the deferred card (no remaining links, no inline `[k]` citations,
        # and no indented continuation lines) for clean removal if other Section 8 content survives.
        if current_h2 in _PARTIAL_RELATED_HEADINGS and re.match(r"^[-*]\s+", visible_body):
            has_indented_child = (idx + 1) < len(lines) and lines[idx + 1].startswith(("  ", "\t"))
            unmasked_visible = _PARTIAL_INLINE_CODE_RE.sub(" ", sanitized_visible)
            has_citation = bool(_PARTIAL_INLINE_CITATION_RE.search(unmasked_visible))
            if not has_indented_child and not has_surviving_link and not has_citation:
                section8_removable_bullets.add(idx)

    if section8_removable_bullets:
        remaining_substantive = [
            idx
            for idx in section8_line_indices
            if idx not in section8_removable_bullets
            and (cleaned := visible_lines[idx].strip())
            and not cleaned.startswith(">")
        ]
        if remaining_substantive:
            out_lines = [
                line for idx, line in enumerate(out_lines) if idx not in section8_removable_bullets
            ]

    return "".join(out_lines), stripped_targets


def _publish_approved_card_subset_sync(
    *,
    before_files: Mapping[str, bytes],
    after_files: Mapping[str, bytes],
    approved_cards: Sequence[str],
    staging_parent_dir: Path,
    target_dir: Path,
    paired_overlay_dir: Path | None,
    target_visibility: Literal["public", "private", "session"],
    probe_python: str,
    task_env: Mapping[str, str],
    working_directory: Path | None,
) -> tuple[bool, str, tuple[str, ...]]:
    """Validate and atomically mirror only `approved_cards` into `target_dir` without touching rejected cards."""
    approved_set = {c.strip() for c in approved_cards if c.strip()}
    if not approved_set:
        return False, "No approved cards specified.", ()

    merged: dict[str, bytes] = {}
    for rel_key, payload in before_files.items():
        if rel_key == INDEX_FILENAME:
            continue
        owner = _card_key_for_rel_path(rel_key)
        if owner is not None and owner in approved_set:
            continue
        merged[rel_key] = payload
    for rel_key, payload in after_files.items():
        if rel_key == INDEX_FILENAME:
            continue
        owner = _card_key_for_rel_path(rel_key)
        if owner is not None and owner in approved_set:
            merged[rel_key] = payload

    after_base_relpaths = {
        rel
        for rel in after_files
        if not rel.startswith(LOCAL_OVERLAY_SNAPSHOT_PREFIX) and rel != INDEX_FILENAME
    }
    merged_base_relpaths = {
        rel
        for rel in merged
        if not rel.startswith(LOCAL_OVERLAY_SNAPSHOT_PREFIX) and rel != INDEX_FILENAME
    }
    deferred_relpaths = after_base_relpaths - merged_base_relpaths
    deferred_dirs = _collect_parent_rel_dirs(deferred_relpaths) - _collect_parent_rel_dirs(
        merged_base_relpaths
    )
    deferred_link_notes: list[str] = []
    if deferred_relpaths:
        for card_rel in sorted(approved_set):
            raw_bytes = merged.get(card_rel)
            if raw_bytes is None:
                continue
            try:
                raw_text = raw_bytes.decode("utf-8")
            except UnicodeDecodeError:
                continue
            sanitized_text, stripped_targets = _strip_deferred_cross_links_from_card(
                card_rel,
                raw_text,
                deferred_relpaths=deferred_relpaths,
                deferred_dirs=deferred_dirs,
            )
            if stripped_targets:
                merged[card_rel] = sanitized_text.encode("utf-8")
                for target_rel in stripped_targets:
                    deferred_link_notes.append(f"`{card_rel}` -> `{target_rel}`")

    subset_diff = diff_knowledge_snapshots(before_files, merged)
    if not subset_diff.has_changes:
        return False, "Approved card subset produced zero file changes.", ()

    nonce = f"{os.getpid()}-{uuid.uuid4().hex[:8]}"
    tmp_root = staging_parent_dir / f".partial-publish-{nonce}"
    if tmp_root.exists():
        remove_directory_tree(tmp_root, ignore_errors=True)
    tmp_base = tmp_root / "knowledge"
    tmp_overlay = tmp_root / "overlay"
    try:
        tmp_base.mkdir(mode=0o755, parents=True, exist_ok=True)
        preserved_index = before_files.get(INDEX_FILENAME) or after_files.get(INDEX_FILENAME)
        if preserved_index is not None:
            index_dest = tmp_base / INDEX_FILENAME
            index_dest.write_bytes(preserved_index)
            with suppress(OSError):
                index_dest.chmod(0o644)
        has_overlay = False
        for rel_key, payload in sorted(merged.items()):
            if rel_key.startswith(LOCAL_OVERLAY_SNAPSHOT_PREFIX):
                dest = tmp_overlay / rel_key.removeprefix(LOCAL_OVERLAY_SNAPSHOT_PREFIX)
                has_overlay = True
            else:
                dest = tmp_base / rel_key
            dest.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
            dest.write_bytes(payload)
            with suppress(OSError):
                dest.chmod(0o644)

        changed_rels = (*subset_diff.added, *subset_diff.modified)
        verify_knowledge_turn_precheck(
            tmp_base,
            overlay_root=tmp_overlay if has_overlay else None,
            visibility=target_visibility,
            changed_rel_paths=changed_rels,
            probe_python=probe_python,
            task_env=task_env,
            working_directory=working_directory,
        )
        mirror_knowledge_tree(tmp_base, target_dir, visibility=target_visibility)
        if paired_overlay_dir is not None:
            mirror_companion_overlay_tree(
                tmp_overlay if has_overlay else None,
                paired_overlay_dir,
                base_package_root=target_dir,
            )
        return True, "", tuple(deferred_link_notes)
    except (OSError, ValueError) as error:
        return False, str(error), ()
    finally:
        if tmp_root.exists():
            remove_directory_tree(tmp_root, ignore_errors=True)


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
        self.active_staging_knowledge_dir: Path | None = None
        self.active_staging_overlay_dir: Path | None = None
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
        """Validate private `staging_knowledge/`, rebuild staged `index.md`, and latch `pending_review` atomically."""
        self.require_tool_submission("submit_knowledge_turn")
        try:
            submission = KnowledgeTurnSubmission(
                summary=summary,
                inspected_primary_paths=inspected_primary_paths,
            )
        except ValidationError as error:
            raise ToolError(str(error)) from error

        for raw_path in submission.inspected_primary_paths:
            expanded = safe_expanduser(raw_path)
            if expanded is None or not expanded.exists():
                raise ToolError(
                    f"`inspected_primary_paths` entry `{raw_path}` does not exist on disk."
                )

        published_dir = (
            self.active_target_knowledge_dir or self.workflow.resolve_target_knowledge_dir()
        )
        staging_dir = (
            self.active_staging_knowledge_dir or self.workflow.staging_knowledge_directory()
        )
        staging_overlay = self.active_staging_overlay_dir
        target_visibility = resolve_knowledge_tree_visibility(published_dir)
        if not staging_dir.is_dir():
            await asyncio.to_thread(initialize_empty_knowledge_tree, staging_dir)
        await asyncio.to_thread(cleanup_knowledge_bytecode_artifacts, staging_dir)
        if staging_overlay is not None and staging_overlay.is_dir():
            await asyncio.to_thread(cleanup_knowledge_bytecode_artifacts, staging_overlay)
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
                    staging_dir,
                    overlay_root=staging_overlay,
                )
                turn_diff = diff_knowledge_snapshots(self.active_before_files, after_now)
                changed_rels = (*turn_diff.added, *turn_diff.modified)
            articles, executed_probes = await asyncio.to_thread(
                verify_knowledge_turn_precheck,
                staging_dir,
                overlay_root=staging_overlay,
                visibility=target_visibility,
                changed_rel_paths=changed_rels,
                probe_python=resolved_probe_py,
                task_env=task_env,
                working_directory=working_dir,
            )
            post_files = await asyncio.to_thread(
                snapshot_knowledge_files,
                staging_dir,
                overlay_root=staging_overlay,
            )
            post_diff = (
                diff_knowledge_snapshots(self.active_before_files, post_files)
                if self.active_before_files is not None
                else None
            )
            post_changed = (
                (*post_diff.added, *post_diff.modified) if post_diff is not None else changed_rels
            )
            verified_digest = compute_knowledge_tree_digest(
                post_files,
                changed_rel_paths=post_changed,
                probe_python=resolved_probe_py,
            )
            self.last_verified_precheck = (verified_digest, executed_probes)
        except ValueError as error:
            self.last_precheck_error = str(error)[:1200]
            existing_state = await asyncio.to_thread(self.workflow.read_staged_state)
            if existing_state is not None:
                updated_draft = existing_state.model_copy(
                    update={"status": "drafting", "last_precheck_error": self.last_precheck_error}
                )
                await asyncio.to_thread(self.workflow.write_staged_state, updated_draft)
            raise ToolError(
                f"9-section knowledge validation failed in `{staging_dir}`: {error}. "
                "Fix the flagged files, citation index, `verify_probe.py` probe, or broken "
                "relative links directly inside staging with your native tools and call "
                "`submit_knowledge_turn` again."
            ) from error

        # Immediately latch `pending_review` on disk inside the tool so any crash or pause
        # between tool return and turn settlement preserves precheck-validated staged cards (and
        # clears `drafting` even when rework removed all rejected drafts leaving zero net delta).
        existing_state = await asyncio.to_thread(self.workflow.read_staged_state)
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
                    "last_precheck_error": "",
                }
            )
            await asyncio.to_thread(self.workflow.write_staged_state, latched_state)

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


# ------------------------------------------------------------------
# Shared `KnowledgeWorkflowBase` with single-owner `sidecar-checker` reuse
# ------------------------------------------------------------------


class KnowledgeWorkflowBase[
    CheckpointT: KnowledgeCheckpointBase,
    LeadT: KnowledgeAgent,
](LeadCheckerPoolWorkflow[CheckpointT, LeadT, LeadT]):
    """Shared base for `sidecar-knowledge-live`, `sidecar-knowledge-distill`, and `sidecar-knowledge-survey`.

    Zero-dirty-read private staging & atomic publication flow:
        seed private `staging_knowledge/` from published `target_dir` (`target_dir` untouched)
            --> `knowledge-1` edits `staging_knowledge/` via native CLI tools (task Python/PYTHONPATH/LD_LIBRARY_PATH injected)
            --> `submit_knowledge_turn` validates 9 sections/links/`<15s` probes & latches `staging_state.json` (`pending_review`)
            --> `diff_knowledge_snapshots(before_files, staged_files)`
                +-- [no changes] --> clear staging & return (0 Checker tokens)
                +-> [has changes] --> unified `sidecar-checker` blind review (whole-batch or per-card `approved_cards`)
                                        +-- [approved] --> `mirror_knowledge_tree()` atomic publish -> clear staging -> refresh
                                        +-- [partial]  --> `mirror_knowledge_tree()` approved subset -> 1 rework round on remaining
                                        +-> [rejected] --> at most 1 rework round in staging (shared with resume), else clear staging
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
        if (saved_out := (self.checkpoint.output_target_dir or "").strip()) and (
            expanded_out := safe_expanduser(saved_out)
        ) is not None:
            return expanded_out.resolve()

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
        staging_kb = self.staging_knowledge_directory()
        paired_overlay_dir = self.resolve_paired_overlay_dir(target_kb)
        staging_overlay_dir = (
            self.staging_overlay_directory() if paired_overlay_dir is not None else None
        )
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
            "target_knowledge_dir": staging_kb,
            "target_index_path": (staging_kb / "index.md").resolve(),
            "published_knowledge_dir": target_kb,
            "published_index_path": (target_kb / "index.md").resolve(),
            "paired_overlay_dir": staging_overlay_dir,
            "published_overlay_dir": paired_overlay_dir,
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
        published_dir: Path | None = None,
        published_overlay_dir: Path | None = None,
        probe_python_path: str | None = None,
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
        effective_published = (
            published_dir.resolve()
            if published_dir is not None
            else self.resolve_target_knowledge_dir()
        )
        merged_ctx = {
            **prompt_context,
            "target_knowledge_dir": target_dir,
            "target_index_path": (target_dir / "index.md").resolve(),
            "published_knowledge_dir": effective_published,
            "published_index_path": (effective_published / "index.md").resolve(),
            "paired_overlay_dir": paired_overlay_dir,
            "published_overlay_dir": published_overlay_dir,
            "probe_python_path": probe_python_path or "$FORERSI_PROBE_PYTHON",
            "steering_feedback": feedback,
            "compaction_reanchor_due": compacted_now,
            "principles_refresh_due": refresh_reason is not None,
            "principles_refresh_reason": refresh_reason or "",
            "tool": tool_name,
        }
        rendered_body = self.render_role_prompt(template_name, merged_ctx)
        if inline_sync_lines:
            sync_block = "Disk & staging sync:\n" + "\n".join(inline_sync_lines)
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

    def apply_probe_shell_environment(
        self,
        agent: BaseAgent,
    ) -> tuple[dict[str, str], Path | None, str]:
        """Inject single-source task Python, `PYTHONPATH`, and `LD_LIBRARY_PATH` into `agent`'s shell."""
        task_env, working_dir = self.resolve_probe_environment()
        resolved_probe_py = resolve_knowledge_probe_python(
            task_env=task_env,
            working_directory=working_dir,
        )
        shell_env = build_probe_shell_environment(
            probe_python=resolved_probe_py,
            task_env=task_env,
            working_directory=working_dir,
        )
        runtime = agent.agent_runtime
        if runtime.agent_config.environment_variables != shell_env:
            runtime.agent_config.environment_variables = shell_env
            if not runtime.dormant and not runtime.closed:
                runtime.config_restart_pending = True
                if not runtime.has_saved_conversation() and not runtime.turn_active:
                    runtime.profile_reload_pending = True
        return task_env, working_dir, resolved_probe_py

    def resolve_probe_environment(self) -> tuple[dict[str, str], Path | None]:
        """Return `(task_env, working_directory)` resolved from the true target task session.

        Works symmetrically for attached sidecars AND standalone `--reference <task_session>` runs
        (`sidecar-knowledge-distill` / `sidecar-knowledge-live`) by reading `target_session`'s
        latest task revision (`read_latest_task_revision`), read-only `explorations` commands
        (`read_only_sqlite_uri(..., zero_touch=True)`), `shared/experiment_runbook.md`, and
        active `#0`/mature checkouts, populating `FORERSI_PROBE_PYTHON`, `PYTHONPATH`, and
        `LD_LIBRARY_PATH`.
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

        pool_cmds, workspace_roots = _inspect_target_session_pool_env_clues(target_session)
        runbook_text = _read_target_runbook_snippet(target_session)

        if not env_vars.get(KNOWLEDGE_PROBE_PYTHON_ENV_VAR, "").strip():
            discovered_py = _discover_target_session_python(
                target_session,
                env_vars=env_vars,
                task_texts=task_texts,
                pool_cmds=pool_cmds,
                runbook_text=runbook_text,
            )
            if discovered_py:
                env_vars[KNOWLEDGE_PROBE_PYTHON_ENV_VAR] = discovered_py

        working_dir: Path | None = None
        with suppress(OSError, ValueError):
            from forersi.workflow_runtimes.runtime.workflow_runner import WorkflowRunner

            rec = WorkflowRunner.read_workflow_session(target_session)
            raw_wd = (
                str(rec.get("working_directory") or "").strip() if isinstance(rec, Mapping) else ""
            )
            if raw_wd:
                cand = safe_expanduser(raw_wd)
                if cand is not None and cand.is_dir():
                    working_dir = cand.resolve()
        if working_dir is None:
            fallback_wd = self.repository_root_or_cwd()
            if fallback_wd.is_dir():
                working_dir = fallback_wd

        discovered_py_paths = _extract_env_var_assignments(
            "PYTHONPATH",
            (*pool_cmds, *([runbook_text] if runbook_text else ()), *task_texts),
        )
        workspace_py_roots: list[str] = []
        for ws_root in workspace_roots:
            src_sub = ws_root / "src"
            if src_sub.is_dir():
                workspace_py_roots.append(str(src_sub))
            workspace_py_roots.append(str(ws_root))
        merged_pythonpath = _merge_path_tokens(
            env_vars.get("PYTHONPATH", ""),
            *discovered_py_paths,
            *workspace_py_roots,
        )
        if merged_pythonpath:
            env_vars["PYTHONPATH"] = merged_pythonpath

        discovered_ld_paths = _extract_env_var_assignments(
            "LD_LIBRARY_PATH",
            (*pool_cmds, *([runbook_text] if runbook_text else ()), *task_texts),
        )
        merged_ld_path = _merge_path_tokens(
            env_vars.get("LD_LIBRARY_PATH", ""),
            *discovered_ld_paths,
        )
        if merged_ld_path:
            env_vars["LD_LIBRARY_PATH"] = merged_ld_path

        return env_vars, working_dir

    def staging_knowledge_directory(self) -> Path:
        """Return private `<sidecar>/runtime/workflow/staging_knowledge` isolated from live readers."""
        return (self.workflow_runtime_directory / STAGING_KNOWLEDGE_DIR_NAME).resolve()

    def staging_overlay_directory(self) -> Path:
        """Return private `<sidecar>/runtime/workflow/staging_overlay` for staged `@local/` overlays."""
        return (self.workflow_runtime_directory / STAGING_OVERLAY_DIR_NAME).resolve()

    def staging_state_path(self) -> Path:
        """Return `<sidecar>/runtime/workflow/staging_state.json`."""
        return (self.workflow_runtime_directory / STAGING_STATE_FILENAME).resolve()

    def read_staged_state(self) -> StagedKnowledgeState | None:
        """Return current `StagedKnowledgeState` when a private staging session is active."""
        return read_staged_knowledge_state(self.staging_state_path())

    def write_staged_state(self, state: StagedKnowledgeState) -> Path:
        """Atomically persist `StagedKnowledgeState` to `<sidecar>/runtime/workflow/staging_state.json`."""
        return _write_staged_knowledge_state_sync(self.staging_state_path(), state)

    def clear_staging_workspace(self) -> None:
        """Remove private `staging_knowledge/`, `staging_overlay/`, `staging_state.json`, and legacy staging dirs."""
        for candidate in (
            self.staging_knowledge_directory(),
            self.staging_overlay_directory(),
            self.workflow_runtime_directory / "pending_draft",
            self.workflow_runtime_directory / "pending_review",
        ):
            if candidate.exists() or candidate.is_symlink():
                remove_directory_tree(candidate, ignore_errors=True)
        with suppress(OSError):
            self.staging_state_path().unlink(missing_ok=True)

    async def resume_pending_blind_review(
        self,
        *,
        workspace_id: str | None = None,
        author: LeadT | None = None,
    ) -> tuple[StagedKnowledgeState, KnowledgeTurnOutcome] | None:
        """Resume any precheck-validated `pending_review` stage through the unified rework/publish loop."""
        state = await asyncio.to_thread(self.read_staged_state)
        if state is None or state.status != "pending_review" or state.submission is None:
            return None
        staging_dir = self.staging_knowledge_directory()
        if not staging_dir.is_dir():
            await asyncio.to_thread(self.clear_staging_workspace)
            return None

        expected_target_dir = self.resolve_target_knowledge_dir()
        expected_overlay_dir = self.resolve_paired_overlay_dir(expected_target_dir)
        expanded_target = safe_expanduser(state.target_knowledge_dir)
        expanded_overlay = (
            safe_expanduser(state.overlay_knowledge_dir) if state.overlay_knowledge_dir else None
        )
        if expanded_target is None or (state.overlay_knowledge_dir and expanded_overlay is None):
            logger.warning(
                "Clearing staged knowledge under {} because persisted target path is invalid.",
                staging_dir,
            )
            await asyncio.to_thread(self.clear_staging_workspace)
            self._refresh_mounted_knowledge_stores()
            return None
        target_dir = expanded_target.resolve()
        paired_overlay_dir = expanded_overlay.resolve() if expanded_overlay is not None else None
        if target_dir != expected_target_dir or paired_overlay_dir != expected_overlay_dir:
            logger.warning(
                "Clearing staged knowledge under {} because target changed ({} -> {}).",
                staging_dir,
                target_dir,
                expected_target_dir,
            )
            await asyncio.to_thread(self.clear_staging_workspace)
            self._refresh_mounted_knowledge_stores()
            return None

        before_files = await asyncio.to_thread(
            snapshot_knowledge_files,
            target_dir,
            overlay_root=paired_overlay_dir,
        )
        if compute_knowledge_tree_digest(before_files) != state.base_tree_digest:
            logger.warning(
                "Clearing stale staged knowledge under {} because {} changed on disk.",
                staging_dir,
                target_dir,
            )
            await asyncio.to_thread(self.clear_staging_workspace)
            self._refresh_mounted_knowledge_stores()
            return None

        staging_overlay_dir = (
            self.staging_overlay_directory() if paired_overlay_dir is not None else None
        )
        turn_num = self.checkpoint.curation_turn_number + 1
        outcome = await self._run_staged_blind_review_and_publish(
            agent=author,
            workspace_id=workspace_id,
            state=state,
            before_files=before_files,
            target_dir=target_dir,
            paired_overlay_dir=paired_overlay_dir,
            staging_dir=staging_dir,
            staging_overlay_dir=staging_overlay_dir,
            active_gate=(
                author.curation_tools if author is not None else KnowledgeAgent.curation_tools
            ),
            feedback=None,
            turn_num=turn_num,
        )
        return state, outcome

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
        """Run one zero-dirty-read `knowledge-1` turn inside `staging_knowledge/` with unified blind review and atomic publish."""
        target_dir = self.resolve_target_knowledge_dir()
        paired_overlay_dir = self.resolve_paired_overlay_dir(target_dir)
        staging_dir = self.staging_knowledge_directory()
        staging_overlay_dir = (
            self.staging_overlay_directory() if paired_overlay_dir is not None else None
        )

        before_files = await asyncio.to_thread(
            snapshot_knowledge_files,
            target_dir,
            overlay_root=paired_overlay_dir,
        )
        before_digest = compute_knowledge_tree_digest(before_files)
        published_cards_on_disk = _list_snapshot_card_paths(before_files)
        active_gate = expected_tools or agent.curation_tools
        turn_num = self.checkpoint.curation_turn_number + 1

        # Stage: reuse matching private staging tree on resume (`pending_review` jumps straight to
        # blind review at 0 authoring tokens; `drafting` repairs in place without losing edits).
        existing_state = await asyncio.to_thread(self.read_staged_state)
        existing_target = (
            safe_expanduser(existing_state.target_knowledge_dir)
            if existing_state is not None
            else None
        )
        existing_overlay = (
            safe_expanduser(existing_state.overlay_knowledge_dir)
            if existing_state is not None and existing_state.overlay_knowledge_dir
            else None
        )
        staging_matches = (
            existing_state is not None
            and staging_dir.is_dir()
            and existing_target is not None
            and existing_target.resolve() == target_dir
            and (
                (existing_overlay.resolve() if existing_overlay is not None else None)
                if existing_state.overlay_knowledge_dir
                else None
            )
            == paired_overlay_dir
            and (not existing_state.overlay_knowledge_dir or existing_overlay is not None)
            and existing_state.base_tree_digest == before_digest
        )
        if (
            staging_matches
            and existing_state is not None
            and existing_state.status == "pending_review"
            and existing_state.submission is not None
        ):
            return await self._run_staged_blind_review_and_publish(
                agent=agent,
                workspace_id=getattr(self, "active_workspace_id", None),
                state=existing_state,
                before_files=before_files,
                target_dir=target_dir,
                paired_overlay_dir=paired_overlay_dir,
                staging_dir=staging_dir,
                staging_overlay_dir=staging_overlay_dir,
                active_gate=active_gate,
                feedback=None,
                turn_num=turn_num,
            )

        draft_status_lines: list[str] = []
        if staging_matches and existing_state is not None and existing_state.status == "drafting":
            current_staged = await asyncio.to_thread(
                snapshot_knowledge_files,
                staging_dir,
                overlay_root=staging_overlay_dir,
            )
            draft_diff = diff_knowledge_snapshots(before_files, current_staged)
            changed_draft = list(
                dict.fromkeys((*draft_diff.added, *draft_diff.modified, *draft_diff.removed))
            )
            if changed_draft:
                preview = ", ".join(f"`{p}`" for p in changed_draft[:8])
                more = f" (+{len(changed_draft) - 8} more)" if len(changed_draft) > 8 else ""
                draft_status_lines.append(
                    f"- Continuing unfinished staged draft in `{staging_dir}` "
                    f"({len(changed_draft)} file(s): {preview}{more}); repair directly inside "
                    "staging rather than rewriting from scratch."
                )
            if existing_state.last_precheck_error:
                draft_status_lines.append(
                    f"- Prior precheck failure to fix: {existing_state.last_precheck_error[:500]}"
                )
            if existing_state.last_checker_feedback:
                draft_status_lines.append(
                    f"- Prior blind Checker feedback: {existing_state.last_checker_feedback[:500]}"
                )
            staged_state = existing_state.model_copy(
                update={
                    "batch_node_ids": [str(n).strip() for n in batch_node_ids if str(n).strip()]
                    or existing_state.batch_node_ids,
                    "scout_trigger_signatures": [
                        str(s).strip() for s in scout_trigger_signatures if str(s).strip()
                    ]
                    or existing_state.scout_trigger_signatures,
                    "scout_explicit_focuses": [
                        str(f).strip() for f in scout_explicit_focuses if str(f).strip()
                    ]
                    or existing_state.scout_explicit_focuses,
                    "dossier_path": (
                        str(dossier_path)
                        if dossier_path is not None
                        else existing_state.dossier_path
                    ),
                    "evidence_paths": [str(p) for p in evidence_paths]
                    or existing_state.evidence_paths,
                }
            )
            await asyncio.to_thread(self.write_staged_state, staged_state)
        else:
            await asyncio.to_thread(
                _seed_staging_workspace_sync,
                staging_dir=staging_dir,
                target_dir=target_dir,
                staging_overlay_dir=staging_overlay_dir,
                paired_overlay_dir=paired_overlay_dir,
            )
            staged_state = StagedKnowledgeState(
                status="drafting",
                mode=self.knowledge_review_mode,
                target_knowledge_dir=str(target_dir),
                overlay_knowledge_dir=(
                    str(paired_overlay_dir) if paired_overlay_dir is not None else None
                ),
                base_tree_digest=before_digest,
                batch_node_ids=[str(n).strip() for n in batch_node_ids if str(n).strip()],
                scout_trigger_signatures=[
                    str(s).strip() for s in scout_trigger_signatures if str(s).strip()
                ],
                scout_explicit_focuses=[
                    str(f).strip() for f in scout_explicit_focuses if str(f).strip()
                ],
                dossier_path=str(dossier_path) if dossier_path is not None else None,
                evidence_paths=[str(p) for p in evidence_paths],
            )
            await asyncio.to_thread(self.write_staged_state, staged_state)

        _, _, resolved_probe_py = self.apply_probe_shell_environment(agent)

        if published_cards_on_disk:
            shown_cards = ", ".join(f"`{c}`" for c in published_cards_on_disk[:16])
            more_cards = (
                f" (+{len(published_cards_on_disk) - 16} more in `index.md`)"
                if len(published_cards_on_disk) > 16
                else ""
            )
            disk_truth_line = (
                f"- Verified published cards currently live in `{target_dir}` "
                f"({len(published_cards_on_disk)}, seeded into staging): {shown_cards}{more_cards}"
            )
        else:
            disk_truth_line = (
                f"- Verified published cards currently live in `{target_dir}`: `0` (empty on disk; "
                "rely on this disk truth rather than earlier memory of uncommitted cards)"
            )
        dynamic_kb_lines = [
            f"- Private writable staging tree (edit all `.md` cards & `<slug>/` probes here; published atomically to `{target_dir}` only after blind review): `{staging_dir}`",
            f"- Auto-rebuilt staged index file: `{staging_dir / 'index.md'}`",
            f"- Live published knowledge tree (read-only during authoring): `{target_dir}`",
            f"- Pre-injected task probe Python (`$FORERSI_PROBE_PYTHON` with task `PYTHONPATH`/`LD_LIBRARY_PATH`): `{resolved_probe_py}`",
            disk_truth_line,
            *draft_status_lines,
        ]
        if staging_overlay_dir is not None and paired_overlay_dir is not None:
            dynamic_kb_lines.append(
                "- Private staged local companion overlay (write private `<category>/<slug>/` "
                f"files here; never create `index.md`; published atomically to `{paired_overlay_dir}`): "
                f"`{staging_overlay_dir}`"
            )
        dynamic_kb_lines.extend(register_lines)
        outbound_prompt, feedback = await self._build_knowledge_step_prompt(
            agent,
            template_name=template_name,
            tool_name="submit_knowledge_turn",
            active_step=active_gate.step,
            target_dir=staging_dir,
            paired_overlay_dir=staging_overlay_dir,
            published_dir=target_dir,
            published_overlay_dir=paired_overlay_dir,
            probe_python_path=resolved_probe_py,
            prompt_context={**prompt_context, "curation_turn_number": turn_num},
            section_title="Active Staged Knowledge Workspace & Turn Context",
            section_lines=dynamic_kb_lines,
            inline_sync_lines=(disk_truth_line, *draft_status_lines),
        )

        agent.active_staging_knowledge_dir = staging_dir
        agent.active_staging_overlay_dir = staging_overlay_dir
        agent.active_target_knowledge_dir = target_dir
        agent.active_paired_overlay_dir = paired_overlay_dir
        agent.active_before_files = before_files
        agent.pending_turn_submission = None
        agent.last_precheck_error = ""
        agent.last_verified_precheck = None
        try:
            ok = await agent.request_submission(
                outbound_prompt,
                active_gate,
                retry_prompt=(
                    "Your analysis and staged edits are already in context: ensure any validation "
                    "message is resolved inside staging and call `submit_knowledge_turn` directly now."
                ),
            )
            if not ok or agent.pending_turn_submission is None:
                raise AgentStepSubmissionError(
                    f"{agent.get_full_name()} did not call `submit_knowledge_turn`.",
                    agent=agent,
                    step=active_gate.step,
                )
            submission = agent.pending_turn_submission
        finally:
            agent.active_staging_knowledge_dir = None
            agent.active_staging_overlay_dir = None
            agent.active_target_knowledge_dir = None
            agent.active_paired_overlay_dir = None
            agent.active_before_files = None
            agent.last_verified_precheck = None
            with suppress(OSError):
                cleanup_knowledge_bytecode_artifacts(staging_dir)
            if staging_overlay_dir is not None and staging_overlay_dir.is_dir():
                with suppress(OSError):
                    cleanup_knowledge_bytecode_artifacts(staging_overlay_dir)

        latest_state = await asyncio.to_thread(self.read_staged_state) or staged_state.model_copy(
            update={"submission": submission}
        )
        if latest_state.submission is None:
            latest_state = latest_state.model_copy(update={"submission": submission})
        return await self._run_staged_blind_review_and_publish(
            agent=agent,
            workspace_id=getattr(self, "active_workspace_id", None),
            state=latest_state,
            before_files=before_files,
            target_dir=target_dir,
            paired_overlay_dir=paired_overlay_dir,
            staging_dir=staging_dir,
            staging_overlay_dir=staging_overlay_dir,
            active_gate=active_gate,
            feedback=feedback,
            turn_num=turn_num,
        )

    async def _run_staged_blind_review_and_publish(
        self,
        *,
        agent: LeadT | None,
        workspace_id: str | None,
        state: StagedKnowledgeState,
        before_files: Mapping[str, bytes],
        target_dir: Path,
        paired_overlay_dir: Path | None,
        staging_dir: Path,
        staging_overlay_dir: Path | None,
        active_gate: ExpectedToolCalls,
        feedback: str | None,
        turn_num: int,
    ) -> KnowledgeTurnOutcome:
        """Unified blind review, partial-batch/atomic publish, and 1-round rework loop for normal and resumed runs."""
        assert state.submission is not None
        current_state = state
        initial_before = dict(before_files)
        current_before = dict(before_files)
        target_visibility = resolve_knowledge_tree_visibility(target_dir)
        task_env, working_dir = self.resolve_probe_environment()
        resolved_probe_py = resolve_knowledge_probe_python(
            task_env=task_env,
            working_directory=working_dir,
        )
        published_cards: list[str] = list(
            dict.fromkeys(c.strip() for c in current_state.published_cards if c.strip())
        )
        checker_sidecar = self.active_checker_sidecar()
        active_agent = agent

        while True:
            submission = current_state.submission
            assert submission is not None
            after_files = await asyncio.to_thread(
                snapshot_knowledge_files,
                staging_dir,
                overlay_root=staging_overlay_dir,
            )
            turn_diff = diff_knowledge_snapshots(current_before, after_files)
            if not turn_diff.has_changes:
                await asyncio.to_thread(self.clear_staging_workspace)
                await self._consume_feedback_and_bump_turn(feedback, turn_num)
                settled_diff = (
                    diff_knowledge_snapshots(initial_before, current_before)
                    if published_cards
                    else turn_diff
                )
                return KnowledgeTurnOutcome(
                    submission=submission,
                    turn_diff=settled_diff,
                    approved=True,
                    checker_reason=(
                        f"Published approved cards ({', '.join(published_cards)}) and reverted remaining unverified drafts cleanly."
                        if published_cards
                        else "No durable knowledge card changes required on this turn."
                    ),
                )

            changed_rels = (*turn_diff.added, *turn_diff.modified)
            live_digest = compute_knowledge_tree_digest(
                after_files,
                changed_rel_paths=changed_rels,
                probe_python=resolved_probe_py,
            )
            verified_digest = (
                current_state.verified_tree_digest
                if current_state.verified_tree_digest == live_digest
                else ""
            )
            verified_probes = (
                tuple(current_state.verified_executed_probes) if verified_digest else ()
            )
            evidence_paths = tuple(Path(p) for p in current_state.evidence_paths)
            dossier_path = Path(current_state.dossier_path) if current_state.dossier_path else None

            verdict, _, _ = await checker_sidecar.review_knowledge_turn(
                KnowledgeReviewSpec(
                    mode=current_state.mode,
                    target_knowledge_dir=staging_dir,
                    published_target_knowledge_dir=target_dir,
                    overlay_knowledge_dir=staging_overlay_dir,
                    visibility=target_visibility,
                    turn_diff=turn_diff,
                    author_summary=submission.summary,
                    evidence_paths=evidence_paths,
                    dossier_path=dossier_path,
                    verified_tree_digest=verified_digest,
                    verified_executed_probes=verified_probes,
                    task_env=task_env,
                    working_directory=working_dir,
                    target_session_dir=self.resolve_target_session_dir(),
                ),
                author=active_agent,
            )
            if verdict.approved:
                await asyncio.to_thread(
                    mirror_knowledge_tree,
                    staging_dir,
                    target_dir,
                    visibility=target_visibility,
                )
                if paired_overlay_dir is not None:
                    await asyncio.to_thread(
                        mirror_companion_overlay_tree,
                        staging_overlay_dir,
                        paired_overlay_dir,
                        base_package_root=target_dir,
                    )
                await self._prune_shadowed_mounted_if_session_target(target_dir)
                await asyncio.to_thread(self.clear_staging_workspace)
                self._refresh_mounted_knowledge_stores()
                await self._consume_feedback_and_bump_turn(feedback, turn_num)
                return KnowledgeTurnOutcome(
                    submission=submission,
                    turn_diff=diff_knowledge_snapshots(initial_before, after_files),
                    approved=True,
                    checker_reason=verdict.reason,
                )

            # Partial-batch approval: atomically publish verified cards immediately so Explorers
            # consume them right away while only rejected cards stay staged for rework.
            partial_note = ""
            if verdict.approved_cards:
                ok_partial, partial_err, deferred_link_notes = await asyncio.to_thread(
                    _publish_approved_card_subset_sync,
                    before_files=current_before,
                    after_files=after_files,
                    approved_cards=verdict.approved_cards,
                    staging_parent_dir=self.workflow_runtime_directory,
                    target_dir=target_dir,
                    paired_overlay_dir=paired_overlay_dir,
                    target_visibility=target_visibility,
                    probe_python=resolved_probe_py,
                    task_env=task_env,
                    working_directory=working_dir,
                )
                if ok_partial:
                    for card in verdict.approved_cards:
                        if card not in published_cards:
                            published_cards.append(card)
                    await self._prune_shadowed_mounted_if_session_target(target_dir)
                    self._refresh_mounted_knowledge_stores()
                    current_before = await asyncio.to_thread(
                        snapshot_knowledge_files,
                        target_dir,
                        overlay_root=paired_overlay_dir,
                    )
                    current_state = current_state.model_copy(
                        update={
                            "base_tree_digest": compute_knowledge_tree_digest(current_before),
                            "published_cards": list(published_cards),
                        }
                    )
                    await asyncio.to_thread(self.write_staged_state, current_state)
                    deferred_clause = (
                        "\n- Cross-links from published card(s) to still-staged unapproved card(s) "
                        "were temporarily omitted/delinked in live output so approved cards could "
                        "publish right away ("
                        + ", ".join(deferred_link_notes[:8])
                        + (
                            f", +{len(deferred_link_notes) - 8} more"
                            if len(deferred_link_notes) > 8
                            else ""
                        )
                        + "); once you fix the rejected card(s) in staging, those staged cross-links "
                        "will be restored automatically on approval (or remove them from staging if "
                        "you drop a rejected card)."
                        if deferred_link_notes
                        else ""
                    )
                    partial_note = (
                        f"\n- Already published approved card(s) to `{target_dir}`: "
                        + ", ".join(f"`{c}`" for c in verdict.approved_cards)
                        + " (keep these intact; focus your fixes on the rejected card(s) below)."
                        + deferred_clause
                    )
                elif partial_err:
                    partial_note = (
                        f"\n- Approved subset could not publish independently due to cross-card "
                        f"validation dependency: {partial_err[:400]}"
                    )

            if current_state.rework_rounds_used >= _MAX_BLIND_REWORK_ROUNDS:
                await asyncio.to_thread(self.clear_staging_workspace)
                await self._consume_feedback_and_bump_turn(feedback, turn_num)
                if published_cards:
                    published_diff = diff_knowledge_snapshots(initial_before, current_before)
                    logger.info(
                        "Published {} approved card(s) ({}) to {} and discarded unapproved remainder: {}",
                        len(published_cards),
                        ", ".join(published_cards),
                        target_dir,
                        verdict.reason,
                    )
                    return KnowledgeTurnOutcome(
                        submission=submission,
                        turn_diff=published_diff,
                        approved=True,
                        checker_reason=(
                            f"Published approved card(s) {', '.join(published_cards)}; "
                            f"discarded unapproved remainder ({verdict.reason})."
                        ),
                    )
                logger.warning(
                    "Discarded unapproved staged knowledge turn for {} (live tree untouched): {}",
                    target_dir,
                    verdict.reason,
                )
                return KnowledgeTurnOutcome(
                    submission=submission,
                    turn_diff=turn_diff,
                    approved=False,
                    checker_reason=verdict.reason,
                )

            # Unified 1-round rework inside private `staging_knowledge/` (identical for normal & resumed runs).
            current_state = current_state.model_copy(
                update={
                    "status": "drafting",
                    "published_cards": list(published_cards),
                    "rework_rounds_used": current_state.rework_rounds_used + 1,
                    "last_checker_feedback": verdict.reason[:1200],
                }
            )
            await asyncio.to_thread(self.write_staged_state, current_state)

            if active_agent is None:
                eff_ws_id = (
                    workspace_id
                    if workspace_id is not None
                    else getattr(self, "active_workspace_id", "")
                )
                active_agent = await self.ensure_lead_member(eff_ws_id)
            task_env, working_dir, resolved_probe_py = self.apply_probe_shell_environment(
                active_agent
            )
            rejected_clause = (
                f"\n- Rejected card(s) requiring fix or removal: {', '.join(f'`{c}`' for c in verdict.rejected_cards)}"
                if verdict.rejected_cards
                else ""
            )
            overlay_rework_clause = (
                f" (and any staged local companion files under `{staging_overlay_dir}/<category>/<slug>/`)"
                if staging_overlay_dir is not None
                else ""
            )
            rework_prompt = (
                f"Blind `Checker` rejected your staged knowledge turn in `{staging_dir}` "
                f"(live `{target_dir}` remains untouched).\n\n"
                f"- Independent reconstruction: {verdict.independent_reconstruction}\n"
                f"- Required fixes: {verdict.reason}"
                f"{partial_note}{rejected_clause}\n\n"
                "Repair or remove the flagged sections/cards directly inside staging "
                f"`{staging_dir}`{overlay_rework_clause} (verifying primary `artifacts/` or "
                '`cache/` sources, `<15s` real-import probes via `"$FORERSI_PROBE_PYTHON" -B`, '
                "natural mental-model-first prose with clickable `- [1] ...` Section-9 "
                "references matching inline `[1]` citations per `ui_and_copy.md`, and valid "
                "relative links), then call `submit_knowledge_turn` at the end of this turn."
            )
            active_agent.active_staging_knowledge_dir = staging_dir
            active_agent.active_staging_overlay_dir = staging_overlay_dir
            active_agent.active_target_knowledge_dir = target_dir
            active_agent.active_paired_overlay_dir = paired_overlay_dir
            active_agent.active_before_files = current_before
            active_agent.pending_turn_submission = None
            active_agent.last_precheck_error = ""
            active_agent.last_verified_precheck = None
            try:
                rework_ok = await active_agent.request_submission(
                    rework_prompt,
                    active_gate,
                    retry_prompt=(
                        "Call `submit_knowledge_turn` directly now after completing your fixes in staging."
                    ),
                )
                rework_submission = active_agent.pending_turn_submission
            finally:
                active_agent.active_staging_knowledge_dir = None
                active_agent.active_staging_overlay_dir = None
                active_agent.active_target_knowledge_dir = None
                active_agent.active_paired_overlay_dir = None
                active_agent.active_before_files = None
                active_agent.last_verified_precheck = None
                with suppress(OSError):
                    cleanup_knowledge_bytecode_artifacts(staging_dir)
                if staging_overlay_dir is not None and staging_overlay_dir.is_dir():
                    with suppress(OSError):
                        cleanup_knowledge_bytecode_artifacts(staging_overlay_dir)

            if not rework_ok or rework_submission is None:
                await asyncio.to_thread(self.clear_staging_workspace)
                await self._consume_feedback_and_bump_turn(feedback, turn_num)
                if published_cards:
                    return KnowledgeTurnOutcome(
                        submission=submission,
                        turn_diff=diff_knowledge_snapshots(initial_before, current_before),
                        approved=True,
                        checker_reason=(
                            f"Published approved card(s) {', '.join(published_cards)}; "
                            f"rework for remaining draft(s) did not complete ({verdict.reason})."
                        ),
                    )
                return KnowledgeTurnOutcome(
                    submission=submission,
                    turn_diff=turn_diff,
                    approved=False,
                    checker_reason=verdict.reason,
                )
            refreshed_state = await asyncio.to_thread(self.read_staged_state)
            current_state = (
                refreshed_state
                if refreshed_state is not None and refreshed_state.submission is not None
                else current_state.model_copy(
                    update={"status": "pending_review", "submission": rework_submission}
                )
            )

    async def _prune_shadowed_mounted_if_session_target(self, target_dir: Path) -> None:
        """Prune superseded mounted snapshots on disk whenever `target_dir` is `<session>/knowledge/`."""
        resolved_target = target_dir.expanduser().resolve()
        candidate_sessions: list[Path] = []
        if self.attached_parent is not None:
            candidate_sessions.append(self.attached_parent.session_directory.expanduser().resolve())
        candidate_sessions.append(self.resolve_target_session_dir().expanduser().resolve())
        candidate_sessions.append(self.session_directory.expanduser().resolve())
        seen: set[Path] = set()
        for sess_dir in candidate_sessions:
            if sess_dir in seen:
                continue
            seen.add(sess_dir)
            if (sess_dir / KNOWLEDGE_DIR_NAME).resolve() == resolved_target:
                await asyncio.to_thread(prune_shadowed_mounted_knowledge, sess_dir)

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
    expanded = Path(os.path.abspath(safe_expanduser(path) or path))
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
    expanded = safe_expanduser(env_root)
    if expanded is None:
        return None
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
            cand = safe_expanduser(raw_path)
            if cand is None or not cand.is_absolute() or not _is_usable_task_python(cand):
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
            venv_dir = safe_expanduser(raw_dir)
            if (
                venv_dir is not None
                and venv_dir.is_absolute()
                and (found := _venv_python_for_root(venv_dir)) is not None
            ):
                return found
    return fallback_system


def _merge_path_tokens(*raw_values: str) -> str:
    """Merge `os.pathsep`-separated path strings preserving order and deduplicating existing paths."""
    ordered: list[str] = []
    seen: set[str] = set()
    for raw in raw_values:
        cleaned_raw = raw.strip()
        if not cleaned_raw:
            continue
        for token in cleaned_raw.split(os.pathsep):
            cleaned = token.strip()
            if not cleaned or cleaned.startswith("$"):
                continue
            norm = os.path.normcase(cleaned)
            if norm not in seen:
                seen.add(norm)
                ordered.append(cleaned)
    return os.pathsep.join(ordered)


def _extract_env_var_assignments(var_name: str, texts: Sequence[str]) -> list[str]:
    """Extract explicit `VAR=...` path assignments from command lines and runbooks."""
    pattern = re.compile(
        rf"""(?<![A-Za-z0-9_]){re.escape(var_name)}=(?:"([^"\r\n]+)"|'([^'\r\n]+)'|([^\s'"`,;()<>|&]+))"""
    )
    found: list[str] = []
    for raw_text in texts:
        if not raw_text or var_name not in raw_text:
            continue
        for match in pattern.finditer(raw_text):
            val = (match.group(1) or match.group(2) or match.group(3) or "").strip()
            if not val:
                continue
            cleaned_parts: list[str] = []
            for raw_part in val.split(os.pathsep):
                part = raw_part.strip()
                if not part or part.startswith("$"):
                    continue
                expanded_part = safe_expanduser(part)
                if expanded_part is None:
                    continue
                with suppress(OSError):
                    if expanded_part.is_dir():
                        cleaned_parts.append(part)
            if cleaned_parts:
                found.append(os.pathsep.join(cleaned_parts))
    return found


def _inspect_target_session_pool_env_clues(
    target_session_dir: Path,
) -> tuple[list[str], list[Path]]:
    """Read `experiment_commands` and active `#0`/mature checkout roots read-only from `lineage.sqlite3`."""
    pool_cmds: list[str] = []
    workspace_roots: list[Path] = []
    seen_ws: set[Path] = set()
    db_path = target_session_dir / "explorations" / "lineage.sqlite3"
    if db_path.is_file():
        with suppress(OSError, sqlite3.Error, json.JSONDecodeError, ValueError):
            conn = sqlite3.connect(
                read_only_sqlite_uri(db_path, zero_touch=True),
                uri=True,
                timeout=1.0,
            )
            try:
                rows = conn.execute(
                    "SELECT exploration_id, status, code_workspace_path, experiment_commands "
                    "FROM explorations "
                    "ORDER BY CASE WHEN status = 'mature' AND exploration_id != '0' THEN 0 "
                    "WHEN exploration_id = '0' THEN 1 "
                    "WHEN status = 'mature' THEN 2 ELSE 3 END, "
                    "CAST(exploration_id AS INTEGER) DESC LIMIT 16"
                ).fetchall()
            finally:
                conn.close()
            for _, status, raw_ws, raw_cmds in rows:
                cmds = json.loads(raw_cmds) if isinstance(raw_cmds, str) else raw_cmds
                if isinstance(cmds, list):
                    pool_cmds.extend(str(c) for c in cmds if isinstance(c, str) and c.strip())
                if (
                    isinstance(raw_ws, str)
                    and raw_ws.strip()
                    and status
                    in (
                        "mature",
                        "experimenting",
                        "queued_for_experiment",
                    )
                ):
                    ws_cand = safe_expanduser(raw_ws.strip())
                    if ws_cand is not None and ws_cand.is_dir():
                        resolved_ws = ws_cand.resolve()
                        if resolved_ws not in seen_ws:
                            seen_ws.add(resolved_ws)
                            workspace_roots.append(resolved_ws)
    if not workspace_roots:
        ws_dir = target_session_dir / "workspaces"
        if ws_dir.is_dir():
            with suppress(OSError):
                for child in sorted(ws_dir.iterdir(), key=lambda p: p.name):
                    if child.is_dir() and not child.is_symlink() and child.name.startswith("0-"):
                        resolved_ws = child.resolve()
                        if resolved_ws not in seen_ws:
                            seen_ws.add(resolved_ws)
                            workspace_roots.append(resolved_ws)
                        break
    return pool_cmds, workspace_roots[:2]


def _read_target_runbook_snippet(target_session_dir: Path) -> str:
    runbook_path = target_session_dir / "shared" / "experiment_runbook.md"
    if not runbook_path.is_file():
        return ""
    with suppress(OSError, UnicodeError):
        return runbook_path.read_text(encoding="utf-8", errors="ignore")[:65_536]
    return ""


def _discover_target_session_python(
    target_session_dir: Path,
    *,
    env_vars: Mapping[str, str],
    task_texts: Sequence[str],
    pool_cmds: Sequence[str] = (),
    runbook_text: str = "",
) -> str | None:
    """Discover a task-scoped Python binary strictly from `target_session_dir` metadata and commands."""
    if not target_session_dir.is_dir():
        return None
    # Explicit env bindings win even when ForeRSI is editable-installed in the same venv.
    for env_key in ("FRSI_PYTHON", "PYTHON"):
        if raw_py := env_vars.get(env_key, "").strip():
            cand = safe_expanduser(raw_py)
            if cand is not None and cand.is_absolute() and _is_usable_task_python(cand):
                return str(_normalize_task_python(cand))
    for env_key in ("VIRTUAL_ENV", "CONDA_PREFIX"):
        if raw_dir := env_vars.get(env_key, "").strip():
            venv_dir = safe_expanduser(raw_dir)
            if (
                venv_dir is not None
                and venv_dir.is_absolute()
                and (found := _venv_python_for_root(venv_dir)) is not None
            ):
                return str(found)

    if py_from_task := _extract_python_from_texts(task_texts, prefer_isolated_only=True):
        return str(py_from_task)

    if pool_cmds and (py_from_pool := _extract_python_from_texts(pool_cmds)):
        return str(py_from_pool)

    if runbook_text and (
        py_from_runbook := _extract_python_from_texts(
            (runbook_text,),
            prefer_isolated_only=True,
        )
    ):
        return str(py_from_runbook)

    if py_from_task_any := _extract_python_from_texts(task_texts, prefer_isolated_only=False):
        return str(py_from_task_any)
    return None
