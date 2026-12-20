# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Independent blind `CheckerAgent` signing off `--reference` adoption, `mature` promotions, and finishes."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from forersi.config import AgentConfig
from forersi.reporting import BASELINE_ID
from forersi.reporting.frontier_brief import FRONTIER_BRIEF_FILENAME
from forersi.utils.paths import remove_directory_tree
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.base_workflow import ReferenceSession
from forersi.workflow_runtimes.checker_challenge import (
    SOCRATIC_CHALLENGE_TEMPLATE,
    SocraticChallengeDecision,
    build_challenge_prompt_context,
    validate_socratic_challenge,
)
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    ExplorationItem,
    ExplorationPool,
)
from forersi.workflow_runtimes.task import TaskRevision
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflow_runtimes.workspace_patches import provision_workspace_from_parent
from forersi.workflow_runtimes.workspace_provisioning import (
    compute_workspace_fingerprint,
    frontier_leader_exploration_ids,
    is_populated_checkout_directory,
    remove_provisioned_workspace,
)
from forersi.workflows.principles import PrincipleTopic, resolve_principle_paths

from .tools import (
    ConclusionValidator,
    PublicationCandidateSpec,
    PublicationCheck,
    ReferenceCheckDecision,
    TaskStopConfirmation,
    commit_publication_check,
    normalize_item_id,
    validate_publication_check,
)

if TYPE_CHECKING:
    from ...workflow import SidecarCheckerWorkflow

__all__ = [
    "CheckerAgent",
    "describe_workspace_verification",
    "filter_relevant_conversation_records",
    "resolve_parent_workspaces",
    "select_relevant_pool_items",
]

MAX_RELEVANT_ACTIVE_SIBLINGS = 16
MAX_RELEVANT_FALLBACK_CONVERSATIONS = 8
MAX_TRANSCRIPTS_PER_MEMBER = 4


class CheckerAgent(BaseAgent):
    """Independent blind auditor resetting context before every adoption, promotion, or finish review.

    `Checker` never participates in working-team message channels and resets its conversation before
    every audit so confirmation bias cannot leak across reviews:

        `reset_conversation` (fresh blind context, zero team chatter)
            +-- `--reference` adoption --> `checker/check_reference_adoption.j2` --> `ReferenceCheckDecision`
            +-- `#0` / `#1+` batch     --> `checker/check_publication.j2` (with isolated
                                           `verification_workspace`, all `parent_workspaces`,
                                           `record.md`, & raw `artifacts/`)
                                       --> `PublicationCheck`
    """

    role_name = "Checker"
    step_models = (PublicationCheck, ReferenceCheckDecision, SocraticChallengeDecision)

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: SidecarCheckerWorkflow,
    ) -> None:
        """Pre-declare `PublicationCheck` and `ReferenceCheckDecision` tools and render prompt."""
        self.workflow = workflow
        self.active_node_ids: tuple[str, ...] = ()
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow)
        self.refresh_system_prompt()

    def refresh_system_prompt(self) -> None:
        """Render or refresh `Checker` system instructions against active prompt directories."""
        target_pool = self.workflow.effective_target_pool()
        target_dir = self.workflow.resolve_target_session_dir()
        if target_pool is not None:
            db_path = target_pool.database_path.resolve()
        elif target_dir != self.workflow.session_directory.resolve():
            db_path = (target_dir / "explorations" / "lineage.sqlite3").resolve()
        else:
            db_path = self.workflow.exploration_pool.database_path.resolve()
        self.update_system_prompt(
            merge_prompts(
                [
                    self.workflow.render_role_prompt("common/system.j2"),
                    self.workflow.render_role_prompt(
                        "checker/system.j2",
                        {
                            "role_name": self.role_name,
                            "workgroup_name": self.workgroup.workgroup_name,
                            "exploration_database": db_path,
                        },
                    ),
                ]
            )
        )

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Attribute blind audit token spend across the candidate `#ID`(s) in the active batch."""
        return self.active_node_ids

    async def challenge_member(
        self,
        *,
        target_session_dir: Path,
        revision: TaskRevision,
        target_member: str,
        trigger_reason: str,
        transcript_paths: Sequence[Path | str] = (),
        artifact_paths: Sequence[Path | str] = (),
        topics: Sequence[PrincipleTopic] = ("eval", "oversight"),
    ) -> SocraticChallengeDecision:
        """Run a fresh-context Socratic challenge passing strictly on-disk file paths."""
        self.sync_accessible_directories()
        await self.reset_conversation()
        intent_candidates = (
            (target_session_dir / "shared" / "operator_intent.md").resolve(),
            (self.workflow.session_directory / "shared" / "operator_intent.md").resolve(),
        )
        operator_intent_paths = list(dict.fromkeys(p for p in intent_candidates if p.is_file()))
        principle_paths = resolve_principle_paths(topics)
        context = build_challenge_prompt_context(
            target_member=target_member,
            trigger_reason=trigger_reason,
            task_file=revision.revision_file_path,
            operator_intent_path=operator_intent_paths[0] if operator_intent_paths else None,
            operator_intent_paths=operator_intent_paths,
            principle_paths=principle_paths,
            transcript_paths=transcript_paths,
            artifact_paths=artifact_paths,
        )
        provided_paths: list[Path | str] = [
            *transcript_paths,
            *artifact_paths,
            *((revision.revision_file_path,) if revision.revision_file_path.is_file() else ()),
            *operator_intent_paths,
        ]
        prompt = self.workflow.render_role_prompt(SOCRATIC_CHALLENGE_TEMPLATE, context)
        return await self.ask(
            prompt,
            SocraticChallengeDecision,
            step="socratic_challenge",
            validate=lambda item: validate_socratic_challenge(
                item,
                base_directory=target_session_dir,
                provided_paths=provided_paths,
            ),
            retry_prompt=(
                f"Read the listed primary files and submit 0 to 3 sharp questions via "
                f"`{SocraticChallengeDecision.tool_name}`."
            ),
        )

    async def review_reference_adoption(
        self,
        *,
        target_session_dir: Path,
        revision: TaskRevision,
        plan_summary: str,
        reference_sessions: Sequence[ReferenceSession],
    ) -> tuple[bool, str]:
        """Run a fresh-context blind audit on a proposed `--reference` frontier adoption plan."""
        self.sync_accessible_directories()
        await self.reset_conversation()
        self.active_node_ids = ("0",)
        pending_feedback = self.workflow.checkpoint.pending_feedback
        if pending_feedback is not None:
            self.workflow.checkpoint.pending_feedback = None
            self.workflow.save_checkpoint()
        try:
            intent_candidates = (
                (target_session_dir / "shared" / "operator_intent.md").resolve(),
                (self.workflow.session_directory / "shared" / "operator_intent.md").resolve(),
            )
            operator_intent_paths = list(dict.fromkeys(p for p in intent_candidates if p.is_file()))
            context = {
                "revision": revision.revision_number,
                "task_file": revision.revision_file_path.resolve(),
                "target_session_dir": target_session_dir.resolve(),
                "operator_intent_path": operator_intent_paths[0] if operator_intent_paths else None,
                "operator_intent_paths": operator_intent_paths,
                "operator_feedback": (
                    pending_feedback.strip()
                    if pending_feedback and pending_feedback.strip()
                    else None
                ),
                "plan_summary": plan_summary,
                "reference_sessions": tuple(reference_sessions),
                "tool": ReferenceCheckDecision.tool_name,
            }
            prompt = merge_prompts(
                [
                    self.workflow.render_role_prompt(
                        "common/user.j2",
                        {
                            "viewer_workgroup": self.workgroup.workgroup_name,
                            "viewer_member": self.get_full_name(),
                            "include_shared_messages": False,
                        },
                    ),
                    self.workflow.render_role_prompt(
                        "checker/check_reference_adoption.j2",
                        context,
                    ),
                ]
            )
            verdict = await self.ask(
                prompt,
                ReferenceCheckDecision,
                step="check_reference_adoption",
                retry_prompt=(
                    f"Complete your reference adoption audit and submit via `{ReferenceCheckDecision.tool_name}`."
                ),
            )
            return verdict.approved, verdict.reason
        except BaseException:
            if pending_feedback:
                existing = self.workflow.checkpoint.pending_feedback
                self.workflow.checkpoint.pending_feedback = (
                    f"{pending_feedback}\n\n{existing}" if existing else pending_feedback
                )
                self.workflow.save_checkpoint()
            raise
        finally:
            self.active_node_ids = ()

    async def audit_publication_batch(
        self,
        *,
        target_session_dir: Path,
        target_pool: ExplorationPool,
        revision: TaskRevision,
        specs: Sequence[PublicationCandidateSpec],
        verification_workspaces: Mapping[str, Path | None] | None = None,
        conversation_records: Mapping[str, tuple[str, Sequence[Path]]] | None = None,
        validate_conclusion_fn: ConclusionValidator | None = None,
        enforce_workspace_fingerprint: bool = True,
        operator_feedback: str | None = None,
    ) -> PublicationCheck:
        """Run one fresh-context blind audit over `specs` and return the validated `PublicationCheck`."""
        self.sync_accessible_directories()
        await self.reset_conversation()
        self.active_node_ids = tuple(spec.item_id for spec in specs)
        batch_parents_dir = (
            self.workflow.workspaces_directory / f".checker-parents-{uuid4().hex[:8]}"
        ).resolve()
        try:
            candidates_ctx: list[dict[str, object]] = []
            for spec in specs:
                item = target_pool.get(spec.item_id)
                item_dir = target_pool.item_directory(spec.item_id, item.name)
                record_path = (item_dir / item.exploration_record_path).resolve()
                artifacts_dir = (item_dir / "artifacts").resolve()
                verify_ws = (
                    verification_workspaces.get(spec.item_id)
                    if verification_workspaces is not None
                    else None
                )
                parent_workspaces = await asyncio.to_thread(
                    resolve_parent_workspaces,
                    target_pool,
                    item,
                    materialize_root=batch_parents_dir,
                    read_only_source=target_pool.read_only,
                )
                live_checkout_path = (
                    str(Path(item.code_workspace_path).resolve())
                    if is_populated_checkout_directory(item.code_workspace_path)
                    and item.code_workspace_path is not None
                    else None
                )
                candidates_ctx.append(
                    {
                        "spec": spec,
                        "item": item,
                        "live_checkout_path": live_checkout_path,
                        "record_path": record_path,
                        "artifacts_dir": artifacts_dir if artifacts_dir.is_dir() else None,
                        "verification_workspace": (
                            verify_ws.resolve() if verify_ws is not None else None
                        ),
                        "parent_workspaces": parent_workspaces,
                        "workspace_verification": await asyncio.to_thread(
                            describe_workspace_verification,
                            item,
                            fallback_workspace=verify_ws,
                        ),
                        "comparison_catalog": target_pool.comparison_catalog(),
                    }
                )
            target_shared = (target_session_dir / "shared").resolve()
            target_profile = target_shared / "target_profile.md"
            runbook_path = target_shared / "experiment_runbook.md"
            frontier_brief = (
                target_session_dir / "explorations" / FRONTIER_BRIEF_FILENAME
            ).resolve()
            intent_candidates = (
                (target_shared / "operator_intent.md").resolve(),
                (self.workflow.session_directory / "shared" / "operator_intent.md").resolve(),
            )
            operator_intent_paths = list(dict.fromkeys(p for p in intent_candidates if p.is_file()))
            principle_paths = [
                str(path) for path in resolve_principle_paths(("eval", "ui_copy", "code_style"))
            ]
            candidate_items = [
                entry["item"]
                for entry in candidates_ctx
                if isinstance(entry["item"], ExplorationItem)
            ]
            relevant_pool_items, total_pool_item_count = select_relevant_pool_items(
                target_pool, specs
            )
            relevant_conversations = filter_relevant_conversation_records(
                conversation_records,
                candidate_items,
            )
            context = {
                "revision": revision.revision_number,
                "task_file": revision.revision_file_path.resolve(),
                "target_session_dir": target_session_dir.resolve(),
                "exploration_database": target_pool.database_path.resolve(),
                "frontier_brief_path": frontier_brief if frontier_brief.is_file() else None,
                "candidates": candidates_ctx,
                "stop_conditions": tuple(revision.task_submission.constraints.stop_conditions),
                "has_finish_claim": any(spec.is_finish for spec in specs),
                "target_profile_path": target_profile if target_profile.is_file() else None,
                "runbook_path": runbook_path if runbook_path.is_file() else None,
                "operator_intent_path": operator_intent_paths[0] if operator_intent_paths else None,
                "operator_intent_paths": operator_intent_paths,
                "operator_feedback": (
                    operator_feedback.strip()
                    if operator_feedback and operator_feedback.strip()
                    else None
                ),
                "principle_paths": principle_paths,
                "conversation_records": relevant_conversations,
                "pool_items": relevant_pool_items,
                "total_pool_item_count": total_pool_item_count,
                "tool": PublicationCheck.tool_name,
            }
            prompt = merge_prompts(
                [
                    self.workflow.render_role_prompt(
                        "common/user.j2",
                        {
                            "viewer_workgroup": self.workgroup.workgroup_name,
                            "viewer_member": self.get_full_name(),
                            "include_shared_messages": False,
                        },
                    ),
                    self.workflow.render_role_prompt("checker/check_publication.j2", context),
                ]
            )
            spec_by_id = {spec.item_id: spec for spec in specs}

            async def validate_batch(submission: PublicationCheck) -> PublicationCheck:
                current_fingerprints: dict[str, str | None] = {}
                if enforce_workspace_fingerprint:
                    for verdict in submission.verdicts:
                        cid = normalize_item_id(verdict.exploration_item_id)
                        spec = spec_by_id.get(cid)
                        if (
                            spec is None
                            or not verdict.approved
                            or spec.is_baseline
                            or not (spec.publish or spec.is_finish)
                        ):
                            continue
                        item = target_pool.get(cid)
                        if (
                            item.code_workspace_path
                            and (
                                item.verified_workspace_fingerprint is not None
                                or item.submitted_workspace_fingerprint is not None
                            )
                            and Path(item.code_workspace_path).is_dir()
                        ):
                            current_fingerprints[cid] = await asyncio.to_thread(
                                compute_workspace_fingerprint,
                                Path(item.code_workspace_path),
                            )
                return validate_publication_check(
                    target_pool=target_pool,
                    target_revision=revision,
                    active_specs=specs,
                    submission=submission,
                    validate_conclusion_fn=validate_conclusion_fn,
                    enforce_workspace_fingerprint=enforce_workspace_fingerprint,
                    current_fingerprints=current_fingerprints,
                )

            return await self.ask(
                prompt,
                PublicationCheck,
                step="check_publication",
                validate=validate_batch,
                retry_prompt=(
                    f"Complete your independent audit and submit via `{PublicationCheck.tool_name}`."
                ),
            )
        finally:
            self.active_node_ids = ()
            if batch_parents_dir.is_dir():
                await asyncio.to_thread(cleanup_materialized_parent_workspaces, batch_parents_dir)

    async def review_publication_batch(
        self,
        *,
        target_session_dir: Path,
        target_pool: ExplorationPool,
        revision: TaskRevision,
        specs: Sequence[PublicationCandidateSpec],
        verification_workspaces: Mapping[str, Path | None] | None = None,
        conversation_records: Mapping[str, tuple[str, Sequence[Path]]] | None = None,
        validate_conclusion_fn: ConclusionValidator | None = None,
    ) -> tuple[dict[str, dict[str, Any]], TaskStopConfirmation | None]:
        """Run a fresh-context blind audit on `specs` (with isolated probe checkouts) and commit verdicts."""
        pending_feedback = self.workflow.checkpoint.pending_feedback
        if pending_feedback is not None:
            self.workflow.checkpoint.pending_feedback = None
            self.workflow.save_checkpoint()
        try:
            checked = await self.audit_publication_batch(
                target_session_dir=target_session_dir,
                target_pool=target_pool,
                revision=revision,
                specs=specs,
                verification_workspaces=verification_workspaces,
                conversation_records=conversation_records,
                validate_conclusion_fn=validate_conclusion_fn,
                enforce_workspace_fingerprint=True,
                operator_feedback=pending_feedback,
            )
        except BaseException:
            if pending_feedback:
                existing = self.workflow.checkpoint.pending_feedback
                self.workflow.checkpoint.pending_feedback = (
                    f"{pending_feedback}\n\n{existing}" if existing else pending_feedback
                )
                self.workflow.save_checkpoint()
            raise
        checker_model, _ = self.agent_runtime.model_selection()
        return commit_publication_check(
            target_pool=target_pool,
            active_specs=specs,
            checker_name=self.agent_name,
            checker_model=checker_model,
            submission=checked,
        )


def describe_workspace_verification(
    item: ExplorationItem,
    *,
    fallback_workspace: Path | None = None,
) -> dict[str, object] | None:
    """Compare `item`'s live or materialized checkout fingerprint against submitted and measured hashes."""
    submitted_fp = item.submitted_workspace_fingerprint
    verified_fp = item.verified_workspace_fingerprint
    if submitted_fp is None and verified_fp is None:
        return None
    live_checkout = (
        Path(item.code_workspace_path)
        if item.code_workspace_path and Path(item.code_workspace_path).is_dir()
        else None
    )
    target_checkout = (
        live_checkout
        if live_checkout is not None
        else (
            fallback_workspace
            if fallback_workspace is not None and fallback_workspace.is_dir()
            else None
        )
    )
    current_fp = (
        compute_workspace_fingerprint(target_checkout) if target_checkout is not None else None
    )
    return {
        "submitted": submitted_fp,
        "verified": verified_fp,
        "current": current_fp,
        "matches_verified": (
            current_fp == verified_fp
            if current_fp is not None and verified_fp is not None
            else None
        ),
        "matches_submitted": (
            current_fp == submitted_fp
            if current_fp is not None and submitted_fp is not None
            else None
        ),
        "drift_during_measurement": item.drifted_during_measurement(),
    }


def resolve_parent_workspaces(
    pool: ExplorationPool,
    item: ExplorationItem,
    *,
    materialize_root: Path | None = None,
    read_only_source: bool = False,
) -> list[tuple[str, str]]:
    """Return `(parent_id, checkout_or_patch_path)` for all declared parents and fallback bases.

    When `materialize_root` is provided and a parent checkout has been reclaimed, materializes the
    full parent tree from its Git snapshot ref or archived patch into `materialize_root/parent-<id>`
    so `Checker` can diff full parent files rather than falling back to 1-hop `workspace.patch`.
    """
    parent_ids = list(
        dict.fromkeys(
            [
                *item.parent_exploration_ids,
                *([item.provisioned_from_parent_id] if item.provisioned_from_parent_id else []),
            ]
        )
    )
    resolved: list[tuple[str, str]] = []
    for parent_id in parent_ids:
        try:
            parent_item = pool.get(parent_id)
        except FileNotFoundError:
            continue
        if is_populated_checkout_directory(parent_item.code_workspace_path):
            assert parent_item.code_workspace_path is not None
            resolved.append((parent_id, str(Path(parent_item.code_workspace_path).resolve())))
            continue
        if materialize_root is not None:
            materialized_dir = (materialize_root / f"parent-{parent_id}").resolve()
            if is_populated_checkout_directory(materialized_dir) or provision_workspace_from_parent(
                pool,
                parent_id,
                materialized_dir,
                overwrite_non_empty=True,
                read_only_source=read_only_source,
            ):
                resolved.append((parent_id, str(materialized_dir)))
                continue
        patch_path = pool.item_directory(parent_id, parent_item.name) / "workspace.patch"
        if patch_path.is_file():
            resolved.append((parent_id, str(patch_path.resolve())))
    return resolved


def cleanup_materialized_parent_workspaces(batch_parents_dir: Path) -> None:
    """Remove temporary parent checkouts materialized for one `CheckerAgent` batch."""
    if not batch_parents_dir.is_dir():
        return
    for child in sorted(batch_parents_dir.iterdir()):
        if child.is_dir() and not child.is_symlink():
            remove_provisioned_workspace(child)
    remove_directory_tree(batch_parents_dir, ignore_errors=True)


def select_relevant_pool_items(
    pool: ExplorationPool,
    specs: Sequence[PublicationCandidateSpec],
) -> tuple[list[ExplorationItem], int]:
    """Return bounded `O(1)` relevant pool nodes (`#0`, candidates, direct parents, frontier leaders, active siblings)."""
    all_items = pool.list()
    total_count = len(all_items)
    if not all_items:
        return [], 0
    items_by_id = {
        item.exploration_id: item for item in all_items if item.exploration_id is not None
    }
    relevant_ids: set[str] = set()
    if BASELINE_ID in items_by_id:
        relevant_ids.add(BASELINE_ID)
    for spec in specs:
        relevant_ids.add(spec.item_id)
        candidate = items_by_id.get(spec.item_id)
        if candidate is None:
            continue
        relevant_ids.update(candidate.parent_exploration_ids)
        if candidate.provisioned_from_parent_id:
            relevant_ids.add(candidate.provisioned_from_parent_id)
    relevant_ids.update(frontier_leader_exploration_ids(pool))

    active_siblings = [
        item.exploration_id
        for item in reversed(all_items)
        if item.exploration_id is not None
        and item.exploration_id not in relevant_ids
        and item.status in ACTIVE_EXPLORATION_STATUSES
    ][:MAX_RELEVANT_ACTIVE_SIBLINGS]
    relevant_ids.update(active_siblings)

    bounded = [item for item in all_items if item.exploration_id in relevant_ids]
    return bounded, total_count


def filter_relevant_conversation_records(
    conversation_records: Mapping[str, tuple[str, Sequence[Path]]] | None,
    candidate_items: Sequence[ExplorationItem],
) -> dict[str, tuple[str, tuple[Path, ...]]]:
    """Keep only active author and Experimenter transcript paths relevant to `candidate_items`."""
    if not conversation_records:
        return {}
    target_names: set[str] = set()
    for item in candidate_items:
        if item.explorer_name:
            target_names.add(item.explorer_name.strip())
        if item.experimenter_name:
            target_names.add(item.experimenter_name.strip())

    def trim_paths(raw_paths: Sequence[Path]) -> tuple[Path, ...]:
        existing = [path for path in raw_paths if isinstance(path, Path) and path.is_file()]
        selected = existing if existing else [path for path in raw_paths if isinstance(path, Path)]
        return tuple(selected[-MAX_TRANSCRIPTS_PER_MEMBER:])

    matched: dict[str, tuple[str, tuple[Path, ...]]] = {}
    if target_names:
        for member_key, (state, raw_paths) in conversation_records.items():
            short_name = member_key.rsplit("/", 1)[-1]
            if member_key in target_names or short_name in target_names:
                trimmed = trim_paths(raw_paths)
                if trimmed:
                    matched[member_key] = (state, trimmed)
        if matched:
            return matched

    fallback: dict[str, tuple[str, tuple[Path, ...]]] = {}
    for member_key, (state, raw_paths) in conversation_records.items():
        if state == "retired":
            continue
        trimmed = trim_paths(raw_paths)
        if trimmed:
            fallback[member_key] = (state, trimmed)
            if len(fallback) >= MAX_RELEVANT_FALLBACK_CONVERSATIONS:
                break
    return fallback
