# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `forersi-maintain` Layer-3 workflow for ForeRSI maintenance and tamper-checked blind review."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import ClassVar, Literal

from forersi.utils.paths import prune_covered_directories
from forersi.workflow_runtimes._run_settlement import drain_tasks_uncancelled, run_teardown_sequence
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.handoffs.briefing import KickDirective, Turn1Briefing
from forersi.workflow_runtimes.lead_checker_workflow import LeadCheckerPoolWorkflow
from forersi.workflows.sidecar.watchdog.attach import run_attached_watchdog_sidecar

from . import KNOWLEDGE_DIR, PROMPTS_DIR
from .checkpoint import (
    CHECKERS_WORKGROUP_NAME,
    CHECKPOINT_FILENAME,
    MAINTAINERS_WORKGROUP_NAME,
    ForersiMaintainCheckpoint,
)
from .maintenance_loop import run_maintenance_subflow
from .tools import CheckerAgent, CoordinatorAgent, MaintainerAgent
from .worktree import archive_and_retire_candidate

__all__ = [
    "CHECKERS_WORKGROUP_NAME",
    "CHECKPOINT_FILENAME",
    "MAINTAINERS_WORKGROUP_NAME",
    "ForersiMaintainCheckpoint",
    "ForersiMaintainWorkflow",
]


class ForersiMaintainWorkflow(
    LeadCheckerPoolWorkflow[ForersiMaintainCheckpoint, MaintainerAgent, CheckerAgent]
):
    """Orchestrate `MAINTAIN_STATE_GRAPH`, unified `Watchdog`, and tamper-checked blind `Checker`."""

    workflow_name = "forersi-maintain"
    prompts_dirs: ClassVar[tuple[Path, ...]] = (PROMPTS_DIR,)
    knowledge: ClassVar[tuple[str | Path, ...]] = ("workflows",)
    knowledge_dirs: ClassVar[tuple[Path, ...]] = (KNOWLEDGE_DIR,)
    agent_roles: ClassVar[Mapping[str, type[BaseAgent]]] = {
        CoordinatorAgent.role_name: CoordinatorAgent,
        MaintainerAgent.role_name: MaintainerAgent,
        CheckerAgent.role_name: CheckerAgent,
    }
    companion_role_names: ClassVar[frozenset[str]] = frozenset({"Watchdog"})
    watchdog_preemptable_role_names: ClassVar[frozenset[str]] = frozenset(
        {MaintainerAgent.role_name}
    )
    checkpoint_cls = ForersiMaintainCheckpoint
    coordinator_role_cls = CoordinatorAgent
    lead_role_cls = MaintainerAgent
    checker_role_cls = CheckerAgent
    lead_workgroup_name = MAINTAINERS_WORKGROUP_NAME
    checker_workgroup_name = CHECKERS_WORKGROUP_NAME
    lead_checkpoint_field = "maintainer_name"
    session_concluded_reason = "ForeRSI repository maintenance session concluded."
    uses_resident_coordinator: ClassVar[bool] = True
    binds_launch_repository_cwd: ClassVar[bool] = True

    async def run_lead_subflow(self, workspace_id: str) -> None:
        """Drive `MAINTAIN_STATE_GRAPH` concurrently with attached `Watchdog` oversight."""
        watchdog_task = asyncio.create_task(run_attached_watchdog_sidecar(self))
        try:
            await run_maintenance_subflow(self, workspace_id)
        finally:
            active_exc = sys.exc_info()[1]
            self._latch_lead_primary_exit(active_exc)
            if active_exc is not None and not self.is_concluding_as_completed():
                self.pausing_on_shutdown = True
            await run_teardown_sequence(
                lambda: drain_tasks_uncancelled((watchdog_task,), cancel=True)
            )

    async def close_workflow(self) -> None:
        self.watchdog_wake.set()
        await super().close_workflow()

    @classmethod
    def extra_paused_checkpoint_reset(cls) -> dict[str, object]:
        return {"active_candidate_id": None, "blind_check_candidate_id": None}

    def workflow_accessible_directories(self) -> tuple[Path, ...]:
        dirs = list(super().workflow_accessible_directories())
        if raw := (self.checkpoint.repository_root or "").strip():
            repo = Path(raw).expanduser().resolve()
            if repo.is_dir() and repo not in dirs:
                dirs.append(repo)
        return prune_covered_directories(dirs)

    def _sync_maintainer_active_candidate_ids(self) -> None:
        group = self.workgroups.workgroups_by_name.get(self.lead_workgroup_name)
        if group is None:
            return
        for member in tuple(group.agents.values()):
            if (
                isinstance(member, MaintainerAgent)
                and member.active_candidate_id != self.checkpoint.active_candidate_id
            ):
                member.active_candidate_id = self.checkpoint.active_candidate_id

    def extra_retire_cleanup(self) -> None:
        self.checkpoint.active_candidate_id = self.checkpoint.blind_check_candidate_id = None
        self._sync_maintainer_active_candidate_ids()

    async def execute_watchdog_kick(
        self,
        target_member: str,
        *,
        briefing: Turn1Briefing,
        reason: str,
        requires_restudy: bool,
        preserve_node: bool = False,
        sender: str,
    ) -> bool:
        """Reset `Maintainer` cleanly when `Watchdog` flags drift or bloat."""
        _ = requires_restudy
        group, member, saved_short = self._resolve_lead_watchdog_kick_target(target_member)
        if member is None and saved_short is None:
            return False
        kicked = True
        if member is None:
            assert saved_short is not None
            await self._retire_unspawned_lead_watchdog_kick(
                group, saved_short, briefing=briefing, reason=reason
            )
        else:
            kicked = await member.kick_and_respawn(
                KickDirective(reason=reason, sender=sender, briefing=briefing)
            )
        if kicked and not preserve_node:
            cid = (
                member.active_candidate_id if member else None
            ) or self.checkpoint.active_candidate_id
            in_blind_check = bool(
                cid
                and (
                    self.checkpoint.blind_check_candidate_id == cid
                    or (
                        member is not None
                        and member.awaiting_blind_check
                        and member.blind_check_candidate_id == cid
                    )
                )
            )
            if cid and not in_blind_check:
                await archive_and_retire_candidate(
                    self, cid, reason=f"Watchdog `{sender}` reset: {reason}", maintainer=member
                )
        if kicked and member is not None:
            self.save_checkpoint()
            self.operator_interrupt.set()
        return kicked

    async def execute_watchdog_pool_repair(
        self,
        *,
        invalidate_node_ids: Sequence[str],
        demote_mature_node_ids: Sequence[str],
        role_quotas: Mapping[str, int | Literal["unlimited"]],
        reason: str,
    ) -> dict[str, object]:
        result = await self._execute_lead_watchdog_pool_repair(
            invalidate_node_ids=invalidate_node_ids,
            demote_mature_node_ids=demote_mature_node_ids,
            role_quotas=role_quotas,
            reason=reason,
            active_id_attr="active_candidate_id",
        )
        self._sync_maintainer_active_candidate_ids()
        return result
