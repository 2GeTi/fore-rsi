# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Independent blind `CheckerAgent` signing off `--reference` adoption, `mature` promotions, and finishes."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from forersi.config import AgentConfig
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.base_workflow import ReferenceSession
from forersi.workflow_runtimes.exploration_pool import ExplorationPool
from forersi.workflow_runtimes.task import TaskRevision
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflow_runtimes.workspace_provisioning import (
    compute_workspace_fingerprint,
)

from ..verifier.agent import describe_workspace_verification, resolve_parent_workspaces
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

__all__ = ["CheckerAgent"]


class CheckerAgent(BaseAgent):
    """Independent blind auditor resetting context before every adoption, promotion, or finish review.

    `Checker` never participates in working-team message channels and resets its conversation before
    every audit so confirmation bias cannot leak across reviews:

        `reset_conversation` (fresh blind context, zero team chatter)
            +-- `--reference` adoption --> `checker/check_reference_adoption.j2` --> `ReferenceCheckDecision`
            +-- `#0` / `#1+` batch     --> `checker/check_publication.j2` (with Step-1 `Verifier` probe
                                           findings, all `parent_workspaces`, `record.md`, & `artifacts/`)
                                       --> `PublicationCheck`
    """

    role_name = "Checker"
    step_models = (PublicationCheck, ReferenceCheckDecision)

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
        db_path = (
            target_pool.database_path.resolve()
            if target_pool is not None
            else self.workflow.exploration_pool.database_path.resolve()
        )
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
        await self.agent_runtime.reset_conversation()
        self.active_node_ids = ("0",)
        try:
            context = {
                "revision": revision.revision_number,
                "task_file": revision.revision_file_path.resolve(),
                "target_session_dir": target_session_dir.resolve(),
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
        finally:
            self.active_node_ids = ()

    async def review_publication_batch(
        self,
        *,
        target_session_dir: Path,
        target_pool: ExplorationPool,
        revision: TaskRevision,
        specs: Sequence[PublicationCandidateSpec],
        conversation_records: Mapping[str, tuple[str, Sequence[Path]]] | None = None,
        validate_conclusion_fn: ConclusionValidator | None = None,
    ) -> tuple[dict[str, dict[str, Any]], TaskStopConfirmation | None]:
        """Run a fresh-context blind audit on `specs` and commit verified verdicts to `target_pool`."""
        self.sync_accessible_directories()
        await self.agent_runtime.reset_conversation()
        self.active_node_ids = tuple(spec.item_id for spec in specs)
        try:
            candidates_ctx: list[dict[str, object]] = []
            for spec in specs:
                item = target_pool.get(spec.item_id)
                item_dir = target_pool.item_directory(spec.item_id, item.name)
                record_path = (item_dir / item.exploration_record_path).resolve()
                artifacts_dir = (item_dir / "artifacts").resolve()
                candidates_ctx.append(
                    {
                        "spec": spec,
                        "item": item,
                        "record_path": record_path,
                        "artifacts_dir": artifacts_dir if artifacts_dir.is_dir() else None,
                        "parent_workspaces": resolve_parent_workspaces(target_pool, item),
                        "workspace_verification": await asyncio.to_thread(
                            describe_workspace_verification, item
                        ),
                        "comparison_catalog": target_pool.comparison_catalog(),
                    }
                )
            target_shared = (target_session_dir / "shared").resolve()
            target_profile = target_shared / "target_profile.md"
            runbook_path = target_shared / "experiment_runbook.md"
            operator_intent = target_shared / "operator_intent.md"
            context = {
                "revision": revision.revision_number,
                "task_file": revision.revision_file_path.resolve(),
                "target_session_dir": target_session_dir.resolve(),
                "exploration_database": target_pool.database_path.resolve(),
                "candidates": candidates_ctx,
                "stop_conditions": tuple(revision.task_submission.constraints.stop_conditions),
                "has_finish_claim": any(spec.is_finish for spec in specs),
                "target_profile_path": target_profile if target_profile.is_file() else None,
                "runbook_path": runbook_path if runbook_path.is_file() else None,
                "operator_intent_path": operator_intent if operator_intent.is_file() else None,
                "conversation_records": dict(conversation_records or {}),
                "pool_items": target_pool.list(),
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
                    current_fingerprints=current_fingerprints,
                )

            checked = await self.ask(
                prompt,
                PublicationCheck,
                step="check_publication",
                validate=validate_batch,
                retry_prompt=(
                    f"Complete your independent audit for all batch items and submit via `{PublicationCheck.tool_name}`."
                ),
            )
            checker_model, _ = self.agent_runtime.model_selection()
            return commit_publication_check(
                target_pool=target_pool,
                active_specs=specs,
                checker_name=self.agent_name,
                checker_model=checker_model,
                submission=checked,
            )
        finally:
            self.active_node_ids = ()
