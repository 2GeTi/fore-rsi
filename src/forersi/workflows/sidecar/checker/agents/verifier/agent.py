# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Continuous warm `VerifierAgent` running isolated adversarial and parity probes on candidates."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.config import AgentConfig
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationPool
from forersi.workflow_runtimes.task import TaskRevision
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflow_runtimes.workspace_provisioning import (
    compute_workspace_fingerprint,
    is_populated_checkout_directory,
)

from .tools import VerificationProbeDecision, validate_verification_probe

if TYPE_CHECKING:
    from ...workflow import SidecarCheckerWorkflow

__all__ = [
    "VerifierAgent",
    "describe_workspace_verification",
    "resolve_parent_workspaces",
]


class VerifierAgent(BaseAgent):
    """Stateful adversarial verifier probing candidate checkouts in isolated verification directories.

    `Verifier` keeps one continuous auto-compacted conversation across candidate verifications so
    domain invariants, parity harnesses, and edge-case probe fixtures compound across rounds while
    every probe runs inside an isolated clone under `<sidecar>/workspaces/<n>-verify-node-<id>/`:

        receive candidate `#ID` (`publish=True` or `is_finish=True`)
            --> inspect complete diffs across all `parent_workspaces`, `record.md`, & raw `artifacts/`
            --> run fast adversarial / holdout / workload-parity probes in `verification_workspace`
            --> `ask(VerificationProbeDecision)`:
                  +-- `passed=False` --> bounce in 1 turn (`approved=False`) without waking `Checker`
                  +-- `passed=True`  --> forward `probe_summary` to blind cross-family `Checker`
    """

    role_name = "Verifier"
    step_models = (VerificationProbeDecision,)

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: SidecarCheckerWorkflow,
    ) -> None:
        """Register `VerificationProbeDecision` submission and render Verifier instructions."""
        self.workflow = workflow
        self.active_candidate_id: str | None = None
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow)
        self.refresh_system_prompt()

    def refresh_system_prompt(self) -> None:
        """Render or refresh `Verifier` system instructions against active prompt directories."""
        self.update_system_prompt(
            merge_prompts(
                [
                    self.workflow.render_role_prompt("common/system.j2"),
                    self.workflow.render_role_prompt(
                        "verifier/system.j2",
                        {"role_name": self.role_name},
                    ),
                ]
            )
        )

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Attribute verification probe token spend to the candidate currently under probe."""
        return (self.active_candidate_id,) if self.active_candidate_id else ()

    async def verify_candidate(
        self,
        *,
        target_session_dir: Path,
        target_pool: ExplorationPool,
        revision: TaskRevision,
        candidate: ExplorationItem,
        conclusion: str,
        publish: bool,
        is_finish: bool,
        verification_workspace: Path | None,
        conversation_records: Mapping[str, tuple[str, Sequence[Path]]] | None = None,
    ) -> VerificationProbeDecision:
        """Probe `candidate` inside `verification_workspace` and return `VerificationProbeDecision`."""
        assert candidate.exploration_id is not None
        item_id = candidate.exploration_id
        self.active_candidate_id = item_id
        self.sync_accessible_directories()
        try:
            item_dir = target_pool.item_directory(item_id, candidate.name)
            record_path = (item_dir / candidate.exploration_record_path).resolve()
            artifacts_dir = (item_dir / "artifacts").resolve()
            parent_workspaces = resolve_parent_workspaces(target_pool, candidate)
            workspace_verification = await asyncio.to_thread(
                describe_workspace_verification, candidate
            )
            target_shared = (target_session_dir / "shared").resolve()
            target_profile = target_shared / "target_profile.md"
            runbook_path = target_shared / "experiment_runbook.md"
            context = {
                "revision": revision.revision_number,
                "task_file": revision.revision_file_path.resolve(),
                "target_session_dir": target_session_dir.resolve(),
                "exploration_database": target_pool.database_path.resolve(),
                "candidate": candidate,
                "parent_workspaces": parent_workspaces,
                "workspace_verification": workspace_verification,
                "verification_workspace": (
                    verification_workspace.resolve() if verification_workspace is not None else None
                ),
                "record_path": record_path,
                "artifacts_dir": artifacts_dir if artifacts_dir.is_dir() else None,
                "conclusion": conclusion,
                "publish": publish,
                "is_finish": is_finish,
                "stop_conditions": tuple(revision.task_submission.constraints.stop_conditions),
                "comparison_catalog": target_pool.comparison_catalog(),
                "target_profile_path": target_profile if target_profile.is_file() else None,
                "runbook_path": runbook_path if runbook_path.is_file() else None,
                "conversation_records": dict(conversation_records or {}),
                "tool": VerificationProbeDecision.tool_name,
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
                    self.workflow.render_role_prompt("verifier/verify_candidate.j2", context),
                ]
            )
            return await self.ask(
                prompt,
                VerificationProbeDecision,
                step="verify_candidate",
                validate=validate_verification_probe,
                retry_prompt=(
                    f"Complete your verification probe and submit via `{VerificationProbeDecision.tool_name}`."
                ),
            )
        finally:
            self.active_candidate_id = None


def describe_workspace_verification(item: ExplorationItem) -> dict[str, object] | None:
    """Compare `item`'s live checkout fingerprint against its submitted and measured fingerprints."""
    submitted_fp = item.submitted_workspace_fingerprint
    verified_fp = item.verified_workspace_fingerprint
    if submitted_fp is None and verified_fp is None:
        return None
    current_fp = (
        compute_workspace_fingerprint(Path(item.code_workspace_path))
        if item.code_workspace_path
        else None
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
) -> list[tuple[str, str]]:
    """Return `(parent_id, workspace_or_patch_path)` pairs for all declared parents and any provisioned fallback base."""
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
        else:
            patch_path = pool.item_directory(parent_id, parent_item.name) / "workspace.patch"
            if patch_path.is_file():
                resolved.append((parent_id, str(patch_path.resolve())))
    return resolved
