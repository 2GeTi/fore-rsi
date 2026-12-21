# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `forersi-maintain` workflow for Infrastructure-layer ForeRSI maintenance and blind review."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import ClassVar

from forersi.utils.paths import prune_covered_directories
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.lead_checker_workflow import LeadCheckerPoolWorkflow
from forersi.workflow_runtimes.turn1_briefing import KickDirective, Turn1Briefing
from forersi.workflows.sidecar.watchdog.attach import run_attached_watchdog_sidecar

from . import KNOWLEDGE_BASE_DIR, PROMPTS_DIR
from .checkpoint import (
    CHECKERS_WORKGROUP_NAME,
    CHECKPOINT_FILENAME,
    MAINTAINERS_WORKGROUP_NAME,
    ForersiMaintainCheckpoint,
)
from .maintenance_loop import run_maintenance_subflow
from .tools import CheckerAgent, CoordinatorAgent, MaintainerAgent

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
    """Orchestrate declarative `MAINTAIN_STATE_GRAPH` work, optional `Watchdog`, and blind `Checker`."""

    workflow_name = "forersi-maintain"
    prompts_dirs: ClassVar[tuple[Path, ...]] = (PROMPTS_DIR,)
    knowledge_base_dirs: ClassVar[tuple[Path, ...]] = (KNOWLEDGE_BASE_DIR,)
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
    session_concluded_reason = "ForeRSI repository maintenance and review session concluded."

    # ------------------------------------------------------------------
    # Primary lifecycle entry
    # ------------------------------------------------------------------

    async def run_lead_subflow(self, workspace_id: str) -> None:
        """Drive `MAINTAIN_STATE_GRAPH` concurrently with optional attached `sidecar-watchdog`."""
        watchdog_task = asyncio.create_task(run_attached_watchdog_sidecar(self))
        try:
            await run_maintenance_subflow(self, workspace_id)
        finally:
            if not watchdog_task.done():
                watchdog_task.cancel()
            with suppress(asyncio.CancelledError):
                await watchdog_task

    # ------------------------------------------------------------------
    # Read-only directory, compaction, and checkpoint-reset queries
    # ------------------------------------------------------------------

    @classmethod
    def extra_paused_checkpoint_reset(cls) -> dict[str, object]:
        """Clear `active_candidate_id` when a paused maintenance session is finalized offline."""
        return {"active_candidate_id": None}

    def workflow_accessible_directories(self) -> tuple[Path, ...]:
        """Include `checkpoint.repository_root` when maintaining an external checkout."""
        base_dirs = list(super().workflow_accessible_directories())
        raw_repo = (self.checkpoint.repository_root or "").strip()
        if raw_repo:
            repo_path = Path(raw_repo).expanduser().resolve()
            if repo_path.is_dir() and repo_path not in base_dirs:
                base_dirs.append(repo_path)
        return prune_covered_directories(base_dirs)

    def compaction_reanchor_paths(self, agent: BaseAgent) -> tuple[Path, ...]:
        """Include frozen `plan_cycle_<n>.json` alongside `cycle_state_card.md` for `Maintainer`."""
        if agent.role_name == "Checker":
            return ()
        priority = list(super().compaction_reanchor_paths(agent))
        plan_file = (
            self.workflow_runtime_directory / f"plan_cycle_{self.checkpoint.review_number}.json"
        )
        if plan_file.is_file() and plan_file not in priority:
            priority.insert(0, plan_file)
        return tuple(priority)

    # ------------------------------------------------------------------
    # State mutations, member provisioning, and Watchdog interventions
    # ------------------------------------------------------------------

    def extra_retire_cleanup(self) -> None:
        """Clear `active_candidate_id` when retiring unfinished maintenance worktree candidates."""
        self.checkpoint.active_candidate_id = None

    async def execute_watchdog_steers(
        self,
        steers: Mapping[str, str],
        *,
        sender: str,
    ) -> list[str]:
        """Deliver objective `Watchdog` preemption notices to live `Maintainer` members."""
        delivered: list[str] = []
        group = self.workgroups.workgroups_by_name.get(self.lead_workgroup_name)
        if group is None:
            return delivered
        for target, text in steers.items():
            member = next(
                (
                    m
                    for m in group.members_of_role(MaintainerAgent)
                    if m.role_name in self.watchdog_preemptable_role_names
                    and target in (m.get_full_name(), m.agent_name)
                ),
                None,
            )
            if member is not None:
                await member.preempt_and_steer(text, sender=sender)
                delivered.append(member.get_full_name())
        return delivered

    async def execute_watchdog_kick(
        self,
        target_member: str,
        *,
        briefing: Turn1Briefing,
        reason: str,
        requires_restudy: bool,
        sender: str,
    ) -> bool:
        """Execute `<1s` `kick_and_respawn` on `Maintainer` when `Watchdog` flags Priority-0 drift."""
        _ = requires_restudy
        target = target_member.strip()
        group = self.workgroups.workgroups_by_name.get(self.lead_workgroup_name)
        if group is None:
            return False
        member = next(
            (
                m
                for m in group.members_of_role(MaintainerAgent)
                if m.role_name in self.watchdog_preemptable_role_names
                and target in (m.get_full_name(), m.agent_name)
            ),
            None,
        )
        if member is None:
            return False
        return await member.kick_and_respawn(
            KickDirective(
                reason=reason,
                sender=sender,
                briefing=briefing,
            )
        )

    def notify_intent_ambiguity(self, note: str, *, source: str = "sidecar-watchdog") -> None:
        """Forward a non-blocking charter ambiguity note from `Watchdog` to `Coordinator`."""
        if self.coordinator is not None:
            self.coordinator.deliver_inbox_message(
                f"Heads-up from `{source}` about a possible ambiguity in the task charter: {note}",
                sender=source,
            )
