# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `sidecar-watchdog` workflow for continuous full-team and self-auditing oversight."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from forersi.config import WorkflowConfig
from forersi.utils.paths import prune_covered_directories
from forersi.workflow_runtimes import HandoffSection
from forersi.workflow_runtimes.agent_scheduler import AgentAllocation
from forersi.workflow_runtimes.base_agent import AgentState, BaseAgent
from forersi.workflow_runtimes.coordinator_agent import operator_intent_file_path
from forersi.workflow_runtimes.evaluation.metrics import EXPLORATION_MAP_FILENAME
from forersi.workflow_runtimes.exploration_pool import EXPLORATIONS_DIR_NAME
from forersi.workflow_runtimes.exploration_pool.task_state import (
    DEFAULT_WATCHDOG_REFLECTION_INTERVAL,
    read_latest_task_revision_with_number,
    resolve_exploration_cadence_policy,
)
from forersi.workflow_runtimes.handoffs.register import build_operator_intent_pointer_lines
from forersi.workflow_runtimes.knowledge.shared_docs import (
    OPERATOR_INTENT_FILENAME,
    TARGET_PROFILE_FILENAME,
    UPSTREAM_GRADUATION_FILENAME,
    resolve_session_brief_path,
)
from forersi.workflow_runtimes.lead_checker_workflow import LeadCheckerPoolWorkflow
from forersi.workflow_runtimes.monitoring.budget_pacing import is_owned_by_outer_session
from forersi.workflow_runtimes.monitoring.session_snapshot import (
    collect_target_accessible_directories,
    resolve_monitored_session_target,
)
from forersi.workflow_runtimes.monitoring.sidebar_panes import sync_workflow_sidebar_panes
from forersi.workflow_runtimes.subworkflows import (
    publish_attached_sidecar_submission,
    resolve_sidecar_target_session_dir,
)

from . import PROMPTS_DIR
from .checkpoint import (
    CHECKPOINT_FILENAME,
    WATCHDOGS_WORKGROUP_NAME,
    SidecarWatchdogCheckpoint,
)
from .tools import CoordinatorAgent, WatchdogAgent, resolve_target_task_declaration_path
from .watchdog_loop import run_watchdog_loop

if TYPE_CHECKING:
    from collections.abc import Sequence

    from forersi.agent_runtimes.tools.tool_mcp import AgentTool

__all__ = [
    "SidecarWatchdogWorkflow",
]


class SidecarWatchdogWorkflow(
    LeadCheckerPoolWorkflow[SidecarWatchdogCheckpoint, WatchdogAgent, WatchdogAgent]
):
    """Orchestrate continuous resident `Watchdog` (`WatchdogAgent`) oversight across all roles."""

    workflow_name = "sidecar-watchdog"
    prompts_dirs: ClassVar[tuple[Path, ...]] = (PROMPTS_DIR,)
    agent_roles: ClassVar[Mapping[str, type[BaseAgent]]] = {
        CoordinatorAgent.role_name: CoordinatorAgent,
        WatchdogAgent.role_name: WatchdogAgent,
    }
    checkpoint_cls = SidecarWatchdogCheckpoint
    coordinator_role_cls = CoordinatorAgent
    lead_role_cls = WatchdogAgent
    checker_role_cls = WatchdogAgent
    lead_workgroup_name = WATCHDOGS_WORKGROUP_NAME
    checker_workgroup_name = WATCHDOGS_WORKGROUP_NAME
    lead_checkpoint_field = "watchdog_name"
    session_concluded_reason = "Watchdog sidecar session concluded."
    owns_exploration_pool: ClassVar[bool] = False

    def __init__(
        self,
        config: WorkflowConfig,
        session_directory: Path,
        *,
        cache_directory: Path | None = None,
    ) -> None:
        super().__init__(config, session_directory, cache_directory=cache_directory)
        self.synced_parent_revision: int = -1
        self.synced_watchdog_allocations: tuple[AgentAllocation, ...] = ()
        self.synced_parent_prompts: tuple[Path, ...] = ()
        self._synced_exhaustion_signature: (
            tuple[frozenset[tuple[str, str | None]], tuple[tuple[str, str], ...]] | None
        ) = None
        self._synced_agent_state_signature: tuple[tuple[str, str], ...] | None = None
        self._initial_parent_sync_done: bool = False
        self.attached_close_event = asyncio.Event()

    async def run_lead_subflow(self, workspace_id: str) -> None:
        """Drive the continuous `Watchdog` patrol and periodic self-audit loop."""
        await run_watchdog_loop(self, workspace_id)

    async def wait_for_terminal_stop(self) -> None:
        """Wake immediately on `Task.wait_for_stop()`, `stop_requested`, or `attached_close_event`."""
        await self.wait_for_first_signal(
            self.task.wait_for_stop(),
            self.stop_requested.wait(),
            self.attached_close_event.wait(),
        )

    async def after_lead_subflow(self) -> None:
        """Retire `watchdog-*` seats cleanly if disabled on the parent session."""
        if self.attached_parent is not None and not self._has_active_role_quota(WatchdogAgent):
            await self.retire_over_quota_workgroup_seats(self.lead_workgroup_name, WatchdogAgent)
            self.publish_agent_states()
            await sync_workflow_sidebar_panes(self)

    # ------------------------------------------------------------------
    # Target-session binding, dual-layer inner resolution, and read access
    # ------------------------------------------------------------------

    def resolve_target_session_dir(self) -> Path | None:
        """Resolve attached parent, explicit/persisted `--reference`, or enclosing parent session."""
        return resolve_sidecar_target_session_dir(
            self,
            persist_checkpoint=True,
            fallback_own_session=False,
        )

    def resolve_managed_inner_session_dir(self, target_dir: Path | None = None) -> Path | None:
        """Resolve the managed inner task session when supervising a Layer-2 `rsi-default` session."""
        resolved_target = target_dir or self.resolve_target_session_dir()
        if resolved_target is None or not resolved_target.is_dir():
            return None
        resolved_target = resolved_target.resolve()

        raw_candidates: list[str] = []
        parent = self.attached_parent
        if parent is not None:
            inner_hook = getattr(parent, "resolve_active_inner_directory", None)
            if callable(inner_hook):
                hook_dir = inner_hook()
                if isinstance(hook_dir, Path) and hook_dir.is_dir():
                    resolved_inner = hook_dir.resolve()
                    if resolved_inner != resolved_target:
                        return resolved_inner
            parent_ckpt = getattr(parent, "checkpoint", None)
            active_inner = getattr(parent_ckpt, "active_inner_session", None)
            if isinstance(active_inner, str) and active_inner.strip():
                raw_candidates.append(active_inner.strip())

        ckpt_file = (
            resolved_target
            / WorkflowConfig.RUNTIME_DIR_NAME
            / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
            / CHECKPOINT_FILENAME
        )
        if ckpt_file.is_file():
            with suppress(OSError, UnicodeError, json.JSONDecodeError):
                payload = json.loads(ckpt_file.read_text(encoding="utf-8"))
                if isinstance(payload, Mapping):
                    active_raw = payload.get("active_inner_session")
                    if isinstance(active_raw, str) and active_raw.strip():
                        raw_candidates.append(active_raw.strip())
                    managed_raw = payload.get("managed_inner_sessions")
                    if isinstance(managed_raw, list):
                        for entry in managed_raw:
                            if isinstance(entry, str) and entry.strip():
                                raw_candidates.append(entry.strip())

        for raw_ref in raw_candidates:
            with suppress(OSError, ValueError):
                _, _, candidate_dir = resolve_monitored_session_target(
                    resolved_target.parent, raw_ref
                )
                resolved_inner = candidate_dir.resolve()
                if (
                    resolved_inner.is_dir()
                    and resolved_inner != resolved_target
                    and is_owned_by_outer_session(resolved_inner, resolved_target)
                ):
                    return resolved_inner
        return None

    def workflow_accessible_directories(self) -> tuple[Path, ...]:
        """Grant read access to `<session>`, `<target_session>`, parent scope, inner checkouts, and isolated `private_eval`."""
        target_dir = self.resolve_target_session_dir()
        dirs: list[Path] = [*super().workflow_accessible_directories()]
        if self.attached_parent is not None:
            dirs.extend(self.attached_parent.workflow_accessible_directories())
            parent_priv = getattr(self.attached_parent, "private_eval_directory", None)
            if isinstance(parent_priv, Path) and parent_priv.is_dir():
                dirs.append(parent_priv.resolve())
        dirs.extend(
            collect_target_accessible_directories(
                target_dir,
                pool=self.attached_parent.exploration_pool
                if self.attached_parent is not None
                else None,
                include_private_eval=True,
            )
        )
        inner_dir = self.resolve_managed_inner_session_dir(target_dir)
        if inner_dir is not None:
            dirs.extend(
                collect_target_accessible_directories(
                    inner_dir,
                    include_private_eval=True,
                )
            )
        return prune_covered_directories(dirs)

    def compaction_reanchor_paths(self, agent: BaseAgent) -> tuple[Path, ...]:
        """Prioritize monitored `<target_session>` task charter and exploration tree files."""
        base_paths = list(super().compaction_reanchor_paths(agent))
        priority: list[Path] = []
        target_dir = self.resolve_target_session_dir()
        if target_dir is not None:
            for candidate in (
                resolve_session_brief_path(target_dir, OPERATOR_INTENT_FILENAME),
                resolve_session_brief_path(target_dir, TARGET_PROFILE_FILENAME),
                (target_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_MAP_FILENAME).resolve(),
            ):
                if candidate.is_file() and candidate not in priority:
                    priority.append(candidate)
        for extra in base_paths:
            if extra not in priority:
                priority.append(extra)
        return tuple(priority)

    def handoff_sections(self, agent: BaseAgent) -> tuple[HandoffSection, ...]:
        """Include monitored `<target_session>` operator intent pointers."""
        sections = list(super().handoff_sections(agent))
        target_dir = self.resolve_target_session_dir()
        if target_dir is not None and target_dir != self.session_directory.resolve():
            target_lines = build_operator_intent_pointer_lines(target_dir)
            if target_lines:
                sections.insert(0, ("Monitored Target Session Directives", tuple(target_lines)))
        return tuple(sections)

    def effective_watchdog_reflection_interval(
        self,
        target_dir: Path | None = None,
        *,
        inner_dir: Path | None = None,
    ) -> int:
        """Resolve periodic strategic reflection cadence (`0` disables periodic reflection)."""
        resolved_target = (
            target_dir or self.resolve_target_session_dir() or self.session_directory
        ).resolve()
        latest_num, latest_payload = read_latest_task_revision_with_number(resolved_target)
        if latest_num > 0:
            return resolve_exploration_cadence_policy(
                resolved_target,
                revision_payload=latest_payload,
                revision_number=latest_num,
            ).watchdog_reflection_interval
        if inner_dir is not None:
            inner_num, inner_payload = read_latest_task_revision_with_number(inner_dir)
            if inner_num > 0:
                return resolve_exploration_cadence_policy(
                    inner_dir,
                    revision_payload=inner_payload,
                    revision_number=inner_num,
                ).watchdog_reflection_interval
        own_rev = self.task.current_task
        if own_rev is not None:
            return max(0, int(own_rev.task_submission.constraints.watchdog_reflection_interval))
        return DEFAULT_WATCHDOG_REFLECTION_INTERVAL

    def extra_prompt_context(self) -> dict[str, Any]:
        """Expose target-session paths and inherited parent overlay variables."""
        parent = self.attached_parent
        inherited: dict[str, Any] = {}
        if parent is not None:
            raw = parent.extra_prompt_context()
            if isinstance(raw, Mapping):
                inherited.update(raw)
        target_root = (self.resolve_target_session_dir() or self.session_directory).resolve()
        inner_dir = self.resolve_managed_inner_session_dir(target_root)
        intent_path = operator_intent_file_path(target_root)
        raw_decl_path = resolve_target_task_declaration_path(target_root) or (
            target_root / WorkflowConfig.RUNTIME_DIR_NAME / "task" / "revision_1.json"
        )
        return {
            **inherited,
            "session_directory": self.session_directory,
            "workspaces_directory": self.workspaces_directory,
            "target_session_directory": target_root,
            "managed_inner_session_directory": inner_dir,
            "standalone_readonly_mode": self.attached_parent is None,
            "operator_intent_path": intent_path,
            "operator_intent_exists": intent_path.is_file(),
            "raw_task_declaration_path": raw_decl_path,
            "target_profile_path": resolve_session_brief_path(target_root, TARGET_PROFILE_FILENAME),
            "exploration_map_path": (
                target_root / EXPLORATIONS_DIR_NAME / EXPLORATION_MAP_FILENAME
            ).resolve(),
            "upstream_graduation_path": resolve_session_brief_path(
                target_root, UPSTREAM_GRADUATION_FILENAME
            ),
            "watchdog_reflection_interval": self.effective_watchdog_reflection_interval(
                target_root,
                inner_dir=inner_dir,
            ),
        }

    def extra_role_tools(self, agent: BaseAgent) -> Sequence[AgentTool]:
        """Forward read-only inspection tools from `attached_parent.extra_role_tools`."""
        from .attach import resolve_attached_watchdog_extra_tools

        if self.attached_parent is not None and isinstance(agent, WatchdogAgent):
            return resolve_attached_watchdog_extra_tools(self.attached_parent, agent)
        return super().extra_role_tools(agent)

    async def sync_from_attached_parent(self) -> None:
        """Synchronize `TaskRevision`, `Watchdog` allocations, exhaustion, and prompt overlays."""
        from .attach import build_watchdog_sidecar_submission

        parent = self.attached_parent
        if parent is None or parent.shutting_down or self.shutting_down:
            return
        parent_revision = parent.task.current_task
        if parent_revision is None:
            return
        active_prompts_hook = getattr(parent, "active_prompts_dirs", None)
        prompts_dirs = (
            tuple(Path(p).resolve() for p in active_prompts_hook())
            if callable(active_prompts_hook)
            else tuple(Path(p).resolve() for p in parent.prompts_dirs)
        )
        prompts_changed = prompts_dirs != self.synced_parent_prompts
        if prompts_changed:
            self.parent_prompts_dirs = prompts_dirs
            self.synced_parent_prompts = prompts_dirs

        active_submission = build_watchdog_sidecar_submission(parent, parent_revision)
        disabled_on_parent = active_submission is None
        new_submission = active_submission or build_watchdog_sidecar_submission(
            parent,
            parent_revision,
            allow_zero_quota=True,
        )
        assert new_submission is not None
        next_watchdog_allocs = tuple(
            new_submission.agent_team.roles.get(WatchdogAgent.role_name, ())
        )
        submission_changed = (
            parent_revision.revision_number != self.synced_parent_revision
            or next_watchdog_allocs != self.synced_watchdog_allocations
        )
        if submission_changed:
            had_synced_revision = self.synced_parent_revision >= 0
            revision_bumped = parent_revision.revision_number != self.synced_parent_revision
            previous_parent_rev = (
                next(
                    (
                        cand
                        for cand in parent.task.task_revisions
                        if cand.revision_number == self.synced_parent_revision
                    ),
                    None,
                )
                if had_synced_revision
                else None
            )
            await publish_attached_sidecar_submission(
                parent,
                self,
                new_submission=new_submission,
                constraints=parent_revision.task_submission.constraints,
                zero_preserve_role=WatchdogAgent.role_name,
            )
            self.synced_parent_revision = parent_revision.revision_number
            self.synced_watchdog_allocations = next_watchdog_allocs
            requirements_changed = had_synced_revision and (
                previous_parent_rev is None
                or not parent.same_task_requirements(previous_parent_rev, parent_revision)
            )
            if (
                not disabled_on_parent
                and revision_bumped
                and requirements_changed
                and "task_revision_updated" not in self.checkpoint.pending_wake_reasons
            ):
                self.checkpoint.pending_wake_reasons.append("task_revision_updated")

        exhaustion_changed = await self.agent_scheduler.sync_exhaustion_from(parent.agent_scheduler)
        exhaustion_sig = (
            frozenset(self.agent_scheduler.exhausted_models),
            tuple(sorted(self.agent_scheduler.exhausted_harnesses.items())),
        )
        exhaustion_updated = exhaustion_changed or (
            exhaustion_sig != self._synced_exhaustion_signature
        )
        members_snapshot = (
            *tuple(self.agent_scheduler.active_agents),
            *tuple(self.agent_scheduler.dormant_agents),
        )
        member_sig = tuple(sorted((m.get_full_name(), m.state.value) for m in members_snapshot))
        members_changed = member_sig != self._synced_agent_state_signature

        if (
            prompts_changed
            or submission_changed
            or members_changed
            or not self._initial_parent_sync_done
        ):
            for member in members_snapshot:
                if isinstance(member, WatchdogAgent) and member.state != AgentState.RUNNING:
                    member.sync_extra_role_tools(self.extra_role_tools(member))
                    if prompts_changed:
                        member.refresh_system_prompt()

        retired = False
        if submission_changed or exhaustion_updated or not self._initial_parent_sync_done:
            retired = await self.retire_over_quota_workgroup_seats(
                self.lead_workgroup_name,
                WatchdogAgent,
            )

        if (
            prompts_changed
            or submission_changed
            or exhaustion_updated
            or members_changed
            or retired
            or disabled_on_parent
            or not self._initial_parent_sync_done
        ):
            self._synced_exhaustion_signature = exhaustion_sig
            if retired:
                member_sig = tuple(
                    sorted(
                        (m.get_full_name(), m.state.value)
                        for m in (
                            *tuple(self.agent_scheduler.active_agents),
                            *tuple(self.agent_scheduler.dormant_agents),
                        )
                    )
                )
            self._synced_agent_state_signature = member_sig
            self._initial_parent_sync_done = True
            self.publish_agent_states()
            await sync_workflow_sidebar_panes(self)

        if disabled_on_parent:
            self.request_operator_stop("Watchdog disabled on parent session")
            self.attached_close_event.set()

    def render_role_prompt(
        self,
        template: str,
        context: Mapping[str, Any] | None = None,
        *,
        exploration_id: str | None = None,
    ) -> str:
        """Render `template`, propagating parent/overlay `watchdog/` prompts with `<1ms` rollback."""
        return self.render_attached_sidecar_prompt(
            template,
            context,
            allowed_prefixes=("watchdog/",),
            exploration_id=exploration_id,
            use_node_overlay=False,
            shared_docs=self.target_shared_docs(),
            include_overview_report=False,
        )
