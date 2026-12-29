# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner private `staging_knowledge/` store, partial-batch atomic publication, and blind-review loop."""

from __future__ import annotations

import asyncio
import json
import os
import posixpath
import re
import shutil
import uuid
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from forersi.utils.paths import remove_directory_tree, safe_expanduser, write_private_text
from forersi.workflow_runtimes.handoffs.turn_errors import AgentStepSubmissionError
from forersi.workflow_runtimes.knowledge.probes import verify_knowledge_turn_precheck
from forersi.workflow_runtimes.knowledge.publication import (
    KnowledgeTurnDiff,
    compute_knowledge_tree_digest,
    copy_knowledge_tree,
    diff_knowledge_snapshots,
    initialize_empty_knowledge_tree,
    mirror_companion_overlay_tree,
    mirror_knowledge_tree,
    snapshot_knowledge_files,
)
from forersi.workflow_runtimes.knowledge.store import (
    INDEX_FILENAME,
    LOCAL_OVERLAY_SNAPSHOT_PREFIX,
    resolve_knowledge_tree_visibility,
)
from forersi.workflow_runtimes.types import RequiredText
from forersi.workflows.sidecar.checker.checker import KnowledgeReviewMode, KnowledgeReviewSpec

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_agent import ExpectedToolCalls

    from .agents import KnowledgeAgent
    from .workflow_base import KnowledgeWorkflowBase

__all__ = [
    "STAGING_KNOWLEDGE_DIR_NAME",
    "STAGING_OVERLAY_DIR_NAME",
    "STAGING_STATE_FILENAME",
    "ActiveStagingTurn",
    "KnowledgeStagingStore",
    "KnowledgeTurnOutcome",
    "KnowledgeTurnSubmission",
    "StagedKnowledgeState",
    "execute_staged_knowledge_turn",
    "read_staged_knowledge_state",
    "resume_staged_blind_review",
]

STAGING_KNOWLEDGE_DIR_NAME = "staging_knowledge"
STAGING_OVERLAY_DIR_NAME = "staging_overlay"
STAGING_STATE_FILENAME = "staging_state.json"
_MAX_BLIND_REWORK_ROUNDS = 1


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


class KnowledgeTurnOutcome(BaseModel):
    """Outcome of one `execute_knowledge_turn_with_review` or resumed blind-review cycle."""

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


@dataclass(frozen=True, slots=True)
class ActiveStagingTurn:
    """Immutable turn-scoped staging coordinates bound onto `KnowledgeAgent` during submission."""

    staging_dir: Path
    staging_overlay_dir: Path | None
    target_dir: Path
    before_files: Mapping[str, bytes]


def read_staged_knowledge_state(state_path: Path) -> StagedKnowledgeState | None:
    """Read and validate `<sidecar>/runtime/workflow/staging_state.json`, returning `None` if absent/invalid."""
    if not state_path.is_file():
        return None
    try:
        return StagedKnowledgeState.model_validate_json(state_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValidationError):
        return None


class KnowledgeStagingStore:
    """Single owner of `<sidecar>/runtime/workflow/{staging_knowledge,staging_overlay,staging_state.json}`."""

    def __init__(self, workflow_runtime_dir: Path) -> None:
        self.runtime_dir = workflow_runtime_dir

    @property
    def knowledge_dir(self) -> Path:
        """Private writable `staging_knowledge/` isolated from live readers."""
        return (self.runtime_dir / STAGING_KNOWLEDGE_DIR_NAME).resolve()

    @property
    def overlay_dir(self) -> Path:
        """Private writable `staging_overlay/` for staged `@local/` overlays."""
        return (self.runtime_dir / STAGING_OVERLAY_DIR_NAME).resolve()

    @property
    def state_path(self) -> Path:
        """Durable `staging_state.json` path."""
        return (self.runtime_dir / STAGING_STATE_FILENAME).resolve()

    def read_state(self) -> StagedKnowledgeState | None:
        """Return active `StagedKnowledgeState`, or `None` when absent/invalid."""
        return read_staged_knowledge_state(self.state_path)

    def write_state(self, state: StagedKnowledgeState) -> Path:
        """Atomically persist `StagedKnowledgeState` to `staging_state.json`."""
        dest = self.state_path
        dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_private_text(
            dest,
            json.dumps(state.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        )
        return dest

    def clear(self) -> None:
        """Remove private `staging_knowledge/`, `staging_overlay/`, `staging_state.json`, and legacy staging dirs."""
        for candidate in (
            self.knowledge_dir,
            self.overlay_dir,
            self.runtime_dir / "pending_draft",
            self.runtime_dir / "pending_review",
        ):
            if candidate.exists() or candidate.is_symlink():
                remove_directory_tree(candidate, ignore_errors=True)
        with suppress(OSError):
            self.state_path.unlink(missing_ok=True)

    def seed(
        self,
        *,
        target_dir: Path,
        staging_overlay_dir: Path | None,
        paired_overlay_dir: Path | None,
    ) -> None:
        """Seed private `staging_knowledge/` (and optional `staging_overlay/`) from published targets."""
        staging_dir = self.knowledge_dir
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

    def resolve_staged_targets(
        self,
        state: StagedKnowledgeState,
    ) -> tuple[Path, Path | None] | None:
        """Resolve `(target_dir, overlay_dir)` from `state`, returning `None` if any saved path is invalid."""
        expanded_target = safe_expanduser(state.target_knowledge_dir)
        expanded_overlay = (
            safe_expanduser(state.overlay_knowledge_dir) if state.overlay_knowledge_dir else None
        )
        if expanded_target is None or (state.overlay_knowledge_dir and expanded_overlay is None):
            return None
        return (
            expanded_target.resolve(),
            expanded_overlay.resolve() if expanded_overlay is not None else None,
        )

    def matches_live_target(
        self,
        state: StagedKnowledgeState,
        *,
        target_dir: Path,
        paired_overlay_dir: Path | None,
        before_digest: str,
    ) -> bool:
        """Return `True` when `state` targets the same live tree/overlay and unchanged digest."""
        resolved = self.resolve_staged_targets(state)
        if resolved is None:
            return False
        saved_target, saved_overlay = resolved
        return (
            saved_target == target_dir
            and saved_overlay == paired_overlay_dir
            and state.base_tree_digest == before_digest
        )


async def resume_staged_blind_review(
    workflow: KnowledgeWorkflowBase[Any, Any],
    *,
    workspace_id: str | None = None,
    author: KnowledgeAgent | None = None,
) -> tuple[StagedKnowledgeState, KnowledgeTurnOutcome] | None:
    """Resume any precheck-validated `pending_review` stage through the unified rework/publish loop.

    Called by `KnowledgeWorkflowBase.resume_pending_blind_review` before scheduling new turns across
    `live`, `distill`, and `survey`. Clears stale staging trees whose live destination or digest
    diverged on disk, and preserves `staging_state.json` on transient review faults so retries pick
    up at zero authoring tokens.
    """
    store = workflow.staging
    state = await asyncio.to_thread(store.read_state)
    if state is None or state.status != "pending_review" or state.submission is None:
        return None
    staging_dir = store.knowledge_dir
    if not staging_dir.is_dir():
        await asyncio.to_thread(store.clear)
        return None

    expected_target_dir = workflow.resolve_target_knowledge_dir()
    expected_overlay_dir = workflow.resolve_paired_overlay_dir(expected_target_dir)
    resolved_saved = store.resolve_staged_targets(state)
    if resolved_saved is None:
        logger.warning(
            "Clearing staged knowledge under {} because persisted target path is invalid.",
            staging_dir,
        )
        await asyncio.to_thread(store.clear)
        workflow.refresh_mounted_knowledge_stores()
        return None
    saved_target_dir, saved_overlay_dir = resolved_saved
    if saved_target_dir != expected_target_dir or saved_overlay_dir != expected_overlay_dir:
        logger.warning(
            "Clearing staged knowledge under {} because target changed ({} -> {}).",
            staging_dir,
            saved_target_dir,
            expected_target_dir,
        )
        await asyncio.to_thread(store.clear)
        workflow.refresh_mounted_knowledge_stores()
        return None

    before_files = await asyncio.to_thread(
        snapshot_knowledge_files,
        expected_target_dir,
        overlay_root=expected_overlay_dir,
    )
    if compute_knowledge_tree_digest(before_files) != state.base_tree_digest:
        logger.warning(
            "Clearing stale staged knowledge under {} because {} changed on disk.",
            staging_dir,
            expected_target_dir,
        )
        await asyncio.to_thread(store.clear)
        workflow.refresh_mounted_knowledge_stores()
        return None

    staging_overlay_dir = store.overlay_dir if expected_overlay_dir is not None else None
    outcome = await _run_staged_blind_review_and_publish(
        workflow,
        agent=author,
        workspace_id=workspace_id,
        state=state,
        before_files=before_files,
        target_dir=expected_target_dir,
        paired_overlay_dir=expected_overlay_dir,
        staging_dir=staging_dir,
        staging_overlay_dir=staging_overlay_dir,
        active_gate=(author.curation_tools if author is not None else None),
        feedback=None,
        turn_num=workflow.checkpoint.curation_turn_number + 1,
    )
    return state, outcome


async def execute_staged_knowledge_turn(
    workflow: KnowledgeWorkflowBase[Any, Any],
    agent: KnowledgeAgent,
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
    workspace_id: str | None = None,
) -> KnowledgeTurnOutcome:
    """Run one zero-dirty-read `knowledge-1` turn inside `staging_knowledge/` with unified blind review.

    Called by `KnowledgeWorkflowBase.execute_knowledge_turn_with_review`.

    Staging & atomic publication flow:
        snapshot live target_dir (+ paired_overlay_dir) --> check matching `staging_state.json`
            +-- [pending_review] --> jump directly to blind review at 0 authoring tokens
            +-- [drafting]       --> keep unfinished staged edits & surface prior precheck/Checker notes
            +-> [fresh/stale]    --> seed private `staging_knowledge/` from live target
        --> inject task probe shell env (`FORERSI_PROBE_PYTHON` / `PYTHONPATH` / `LD_LIBRARY_PATH`)
        --> `agent.run_staged_submission(...)` (`submit_knowledge_turn` latches `pending_review`)
        --> `_run_staged_blind_review_and_publish(...)` (whole-batch or per-card publish + <=1 rework)
    """
    store = workflow.staging
    target_dir = workflow.resolve_target_knowledge_dir()
    paired_overlay_dir = workflow.resolve_paired_overlay_dir(target_dir)
    staging_dir = store.knowledge_dir
    staging_overlay_dir = store.overlay_dir if paired_overlay_dir is not None else None

    before_files = await asyncio.to_thread(
        snapshot_knowledge_files,
        target_dir,
        overlay_root=paired_overlay_dir,
    )
    before_digest = compute_knowledge_tree_digest(before_files)
    published_cards_on_disk = _list_snapshot_card_paths(before_files)
    active_gate = expected_tools or agent.curation_tools
    turn_num = workflow.checkpoint.curation_turn_number + 1

    # Stage: reuse matching private staging tree on resume (`pending_review` jumps straight to
    # blind review at 0 authoring tokens; `drafting` repairs in place without losing edits).
    existing_state = await asyncio.to_thread(store.read_state)
    staging_matches = (
        existing_state is not None
        and staging_dir.is_dir()
        and store.matches_live_target(
            existing_state,
            target_dir=target_dir,
            paired_overlay_dir=paired_overlay_dir,
            before_digest=before_digest,
        )
    )
    if (
        staging_matches
        and existing_state is not None
        and existing_state.status == "pending_review"
        and existing_state.submission is not None
    ):
        return await _run_staged_blind_review_and_publish(
            workflow,
            agent=agent,
            workspace_id=workspace_id,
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

    clean_batch_ids = [str(n).strip() for n in batch_node_ids if str(n).strip()]
    clean_scout_sigs = [str(s).strip() for s in scout_trigger_signatures if str(s).strip()]
    clean_scout_focuses = [str(f).strip() for f in scout_explicit_focuses if str(f).strip()]
    clean_evidence = [str(p) for p in evidence_paths]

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
                "batch_node_ids": clean_batch_ids or existing_state.batch_node_ids,
                "scout_trigger_signatures": (
                    clean_scout_sigs or existing_state.scout_trigger_signatures
                ),
                "scout_explicit_focuses": (
                    clean_scout_focuses or existing_state.scout_explicit_focuses
                ),
                "dossier_path": (
                    str(dossier_path) if dossier_path is not None else existing_state.dossier_path
                ),
                "evidence_paths": clean_evidence or existing_state.evidence_paths,
            }
        )
        await asyncio.to_thread(store.write_state, staged_state)
    else:
        await asyncio.to_thread(
            store.seed,
            target_dir=target_dir,
            staging_overlay_dir=staging_overlay_dir,
            paired_overlay_dir=paired_overlay_dir,
        )
        staged_state = StagedKnowledgeState(
            status="drafting",
            mode=workflow.knowledge_review_mode,
            target_knowledge_dir=str(target_dir),
            overlay_knowledge_dir=(
                str(paired_overlay_dir) if paired_overlay_dir is not None else None
            ),
            base_tree_digest=before_digest,
            batch_node_ids=clean_batch_ids,
            scout_trigger_signatures=clean_scout_sigs,
            scout_explicit_focuses=clean_scout_focuses,
            dossier_path=str(dossier_path) if dossier_path is not None else None,
            evidence_paths=clean_evidence,
        )
        await asyncio.to_thread(store.write_state, staged_state)

    resolved_probe = workflow.apply_probe_shell_environment(agent)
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
        f"- Pre-injected task probe Python (`$FORERSI_PROBE_PYTHON` with task `PYTHONPATH`/`LD_LIBRARY_PATH`): `{resolved_probe.probe_python}`",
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

    outbound_prompt, feedback = await workflow.build_knowledge_step_prompt(
        agent,
        template_name=template_name,
        tool_name="submit_knowledge_turn",
        active_step=active_gate.step,
        target_dir=staging_dir,
        paired_overlay_dir=staging_overlay_dir,
        published_dir=target_dir,
        published_overlay_dir=paired_overlay_dir,
        probe_python_path=resolved_probe.probe_python,
        prompt_context={**prompt_context, "curation_turn_number": turn_num},
        section_title="Active Staged Knowledge Workspace & Turn Context",
        section_lines=dynamic_kb_lines,
        inline_sync_lines=(disk_truth_line, *draft_status_lines),
    )

    submission = await agent.run_staged_submission(
        staging_turn=ActiveStagingTurn(
            staging_dir=staging_dir,
            staging_overlay_dir=staging_overlay_dir,
            target_dir=target_dir,
            before_files=before_files,
        ),
        prompt=outbound_prompt,
        expected_tools=active_gate,
        retry_prompt=(
            "Your analysis and staged edits are already in context: ensure any validation "
            "message is resolved inside staging and call `submit_knowledge_turn` directly now."
        ),
    )
    if submission is None:
        raise AgentStepSubmissionError(
            f"{agent.get_full_name()} did not call `submit_knowledge_turn`.",
            agent=agent,
            step=active_gate.step,
        )

    latest_state = await asyncio.to_thread(store.read_state) or staged_state.model_copy(
        update={"submission": submission}
    )
    if latest_state.submission is None:
        latest_state = latest_state.model_copy(update={"submission": submission})
    return await _run_staged_blind_review_and_publish(
        workflow,
        agent=agent,
        workspace_id=workspace_id,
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
    workflow: KnowledgeWorkflowBase[Any, Any],
    *,
    agent: KnowledgeAgent | None,
    workspace_id: str | None,
    state: StagedKnowledgeState,
    before_files: Mapping[str, bytes],
    target_dir: Path,
    paired_overlay_dir: Path | None,
    staging_dir: Path,
    staging_overlay_dir: Path | None,
    active_gate: ExpectedToolCalls | None = None,
    feedback: str | None,
    turn_num: int,
) -> KnowledgeTurnOutcome:
    """Unified blind review, partial-batch/atomic publish, and 1-round rework loop for normal and resumed runs.

    Lifecycle:
        snapshot staging --> diff against current live target
            +-- [no delta] --> clear staging & settle (0 Checker tokens)
            +-> [has delta] --> `sidecar-checker.review_knowledge_turn`
                                +-- [approved] --> atomic `mirror_knowledge_tree` -> clear staging -> refresh
                                +-- [partial]  --> publish verified subset -> update `base_tree_digest`/`published_cards`
                                +-> [rejected & rework < 1] --> 1 rework round in staging -> loop back to review
                                +-> [rework exhausted/failed] --> clear staging -> preserve any partial publications
    """
    assert state.submission is not None
    store = workflow.staging
    current_state = state
    initial_before = dict(before_files)
    current_before = dict(before_files)
    target_visibility = resolve_knowledge_tree_visibility(target_dir)
    resolved_probe = workflow.resolve_probe_environment()
    published_cards: list[str] = list(
        dict.fromkeys(c.strip() for c in current_state.published_cards if c.strip())
    )
    checker_sidecar = workflow.active_checker_sidecar()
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
            await asyncio.to_thread(store.clear)
            await workflow.consume_feedback_and_bump_turn(feedback, turn_num)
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
            probe_python=resolved_probe.probe_python,
        )
        verified_digest = (
            current_state.verified_tree_digest
            if current_state.verified_tree_digest == live_digest
            else ""
        )
        verified_probes = tuple(current_state.verified_executed_probes) if verified_digest else ()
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
                task_env=resolved_probe.task_env,
                working_directory=resolved_probe.working_directory,
                target_session_dir=workflow.resolve_target_session_dir(),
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
            await workflow.prune_shadowed_mounted_if_session_target(target_dir)
            await asyncio.to_thread(store.clear)
            workflow.refresh_mounted_knowledge_stores()
            await workflow.consume_feedback_and_bump_turn(feedback, turn_num)
            return KnowledgeTurnOutcome(
                submission=submission,
                turn_diff=diff_knowledge_snapshots(initial_before, after_files),
                approved=True,
                checker_reason=verdict.reason,
            )

        # Stage: partial-batch approval publishes verified cards atomically right away while
        # keeping only rejected cards staged for the single rework round.
        partial_note = ""
        if verdict.approved_cards:
            ok_partial, partial_err, deferred_link_notes = await asyncio.to_thread(
                _publish_approved_card_subset_sync,
                before_files=current_before,
                after_files=after_files,
                approved_cards=verdict.approved_cards,
                staging_parent_dir=store.runtime_dir,
                target_dir=target_dir,
                paired_overlay_dir=paired_overlay_dir,
                target_visibility=target_visibility,
                probe_python=resolved_probe.probe_python,
                task_env=resolved_probe.task_env,
                working_directory=resolved_probe.working_directory,
            )
            if ok_partial:
                for card in verdict.approved_cards:
                    if card not in published_cards:
                        published_cards.append(card)
                await workflow.prune_shadowed_mounted_if_session_target(target_dir)
                workflow.refresh_mounted_knowledge_stores()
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
                await asyncio.to_thread(store.write_state, current_state)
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
            await asyncio.to_thread(store.clear)
            await workflow.consume_feedback_and_bump_turn(feedback, turn_num)
            if published_cards:
                logger.info(
                    "Published {} approved card(s) ({}) to {} and discarded unapproved remainder: {}",
                    len(published_cards),
                    ", ".join(published_cards),
                    target_dir,
                    verdict.reason,
                )
                return KnowledgeTurnOutcome(
                    submission=submission,
                    turn_diff=diff_knowledge_snapshots(initial_before, current_before),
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

        # Stage: unified 1-round rework inside private `staging_knowledge/` (normal & resumed).
        current_state = current_state.model_copy(
            update={
                "status": "drafting",
                "published_cards": list(published_cards),
                "rework_rounds_used": current_state.rework_rounds_used + 1,
                "last_checker_feedback": verdict.reason[:1200],
            }
        )
        await asyncio.to_thread(store.write_state, current_state)

        if active_agent is None:
            eff_ws_id = (
                workspace_id
                if workspace_id is not None
                else getattr(workflow, "active_workspace_id", "")
            )
            active_agent = await workflow.ensure_lead_member(eff_ws_id)
        resolved_probe = workflow.apply_probe_shell_environment(active_agent)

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
        rework_submission = await active_agent.run_staged_submission(
            staging_turn=ActiveStagingTurn(
                staging_dir=staging_dir,
                staging_overlay_dir=staging_overlay_dir,
                target_dir=target_dir,
                before_files=current_before,
            ),
            prompt=rework_prompt,
            expected_tools=(active_gate or active_agent.curation_tools),
            retry_prompt=(
                "Call `submit_knowledge_turn` directly now after completing your fixes in staging."
            ),
        )
        if rework_submission is None:
            await asyncio.to_thread(store.clear)
            await workflow.consume_feedback_and_bump_turn(feedback, turn_num)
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
        refreshed_state = await asyncio.to_thread(store.read_state)
        current_state = (
            refreshed_state
            if refreshed_state is not None and refreshed_state.submission is not None
            else current_state.model_copy(
                update={"status": "pending_review", "submission": rework_submission}
            )
        )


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
        # Seed prior `index.md` before precheck so SPDX headers, package titles, and category
        # headings survive partial-batch index rebuilds.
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
