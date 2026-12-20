# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `sidecar-watchdog` workflow for zero-idle-token Priority-0 work-logic supervision."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, cast

from jinja2 import TemplateError
from loguru import logger

from forersi.config import WorkflowConfig
from forersi.reporting.frontier_brief import FRONTIER_BRIEF_FILENAME
from forersi.utils.paths import prune_covered_directories
from forersi.utils.prompt_renderer import render_prompt_from_dirs
from forersi.workflow_runtimes import HandoffSection
from forersi.workflow_runtimes.base_agent import AgentState, BaseAgent
from forersi.workflow_runtimes.exploration_pool import EXPLORATIONS_DIR_NAME
from forersi.workflow_runtimes.knowledge_base import KnowledgeBase
from forersi.workflow_runtimes.lead_checker_workflow import LeadCheckerPoolWorkflow
from forersi.workflow_runtimes.pool_handoff import (
    extract_recent_decision_ledger_lines,
    extract_recent_operator_intent_lines,
)
from forersi.workflow_runtimes.session_monitor import (
    SessionMonitor,
    collect_target_accessible_directories,
    resolve_monitored_session_target,
)
from forersi.workflow_runtimes.shared_docs import SharedDocs
from forersi.workflow_runtimes.subworkflows import (
    read_persisted_session_references,
    resolve_enclosing_parent_session_dir,
    resolve_session_sibling_root,
)
from forersi.workflow_runtimes.task_pool_workflow import (
    decision_ledger_file_path,
    operator_intent_file_path,
)

from . import PROMPTS_DIR
from .checkpoint import (
    AUDITORS_WORKGROUP_NAME,
    CHECKPOINT_FILENAME,
    SidecarWatchdogCheckpoint,
    load_watchdog_checkpoint,
    save_watchdog_checkpoint,
    watchdog_checkpoint_path,
)
from .watchdog_loop import AuditorAgent, CoordinatorAgent, run_watchdog_loop

if TYPE_CHECKING:
    from forersi.workflow_runtimes.task_pool_workflow import TaskPoolWorkflow

__all__ = [
    "AUDITORS_WORKGROUP_NAME",
    "CHECKPOINT_FILENAME",
    "SidecarWatchdogCheckpoint",
    "SidecarWatchdogWorkflow",
    "load_watchdog_checkpoint",
    "save_watchdog_checkpoint",
    "watchdog_checkpoint_path",
]


class SidecarWatchdogWorkflow(LeadCheckerPoolWorkflow[SidecarWatchdogCheckpoint]):
    """Orchestrate zero-idle-token anomaly-driven Priority-0 `Watchdog` (`AuditorAgent`) supervision."""

    workflow_name = "sidecar-watchdog"
    prompts_dirs: ClassVar[tuple[Path, ...]] = (PROMPTS_DIR,)
    agent_roles: ClassVar[Mapping[str, type[BaseAgent]]] = {
        CoordinatorAgent.role_name: CoordinatorAgent,
        AuditorAgent.role_name: AuditorAgent,
    }
    checkpoint_cls = SidecarWatchdogCheckpoint
    coordinator_role_cls = CoordinatorAgent
    lead_role_cls = AuditorAgent
    checker_role_cls = AuditorAgent
    lead_workgroup_name = AUDITORS_WORKGROUP_NAME
    checker_workgroup_name = AUDITORS_WORKGROUP_NAME
    lead_checkpoint_field = "auditor_name"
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
        self.attached_parent: TaskPoolWorkflow | None = None
        self.parent_prompts_dirs: tuple[Path, ...] = ()
        self.synced_parent_revision: int = -1
        self.synced_parent_prompts: tuple[Path, ...] = ()
        self.target_monitor = SessionMonitor(resolve_session_sibling_root(self.session_directory))

    async def run_lead_subflow(self, workspace_id: str) -> None:
        """Drive the anomaly-triggered `AuditorAgent` Priority-0 supervision loop."""
        await run_watchdog_loop(self, workspace_id)

    def resolve_target_session_dir(self) -> Path | None:
        """Resolve attached parent, explicit/persisted `--reference`, or enclosing parent session."""
        if self.attached_parent is not None:
            return self.attached_parent.session_directory.resolve()
        enclosing = resolve_enclosing_parent_session_dir(self.session_directory)
        sibling_root = enclosing.parent if enclosing is not None else self.session_directory.parent
        persisted_refs = read_persisted_session_references(self.session_directory)
        resolved: Path | None = None
        if self.reference_sessions:
            _, _, resolved = resolve_monitored_session_target(
                sibling_root, str(self.reference_sessions[0].directory)
            )
        elif enclosing is not None and not persisted_refs:
            resolved = enclosing
        else:
            raw = (self.checkpoint.target_session or "").strip()
            if raw:
                _, _, candidate = resolve_monitored_session_target(sibling_root, raw)
                if candidate.is_dir() or not persisted_refs:
                    resolved = candidate
            if resolved is None and persisted_refs:
                _, _, resolved = resolve_monitored_session_target(sibling_root, persisted_refs[0])
        if resolved is None:
            return None
        self.checkpoint.target_session = str(resolved)
        return resolved

    def workflow_accessible_directories(self) -> tuple[Path, ...]:
        """Grant read access to `<session>`, `<target_session>`, and candidate checkouts."""
        target_dirs = collect_target_accessible_directories(
            self.resolve_target_session_dir(),
            pool=self.attached_parent.exploration_pool
            if self.attached_parent is not None
            else None,
        )
        return prune_covered_directories((*super().workflow_accessible_directories(), *target_dirs))

    def compaction_reanchor_paths(self, agent: BaseAgent) -> tuple[Path, ...]:
        """Prioritize monitored `<target_session>` charter and frontier brief files."""
        base_paths = list(super().compaction_reanchor_paths(agent))
        priority: list[Path] = []
        target_dir = self.resolve_target_session_dir()
        if target_dir is not None:
            for candidate in (
                operator_intent_file_path(target_dir),
                decision_ledger_file_path(target_dir),
                (target_dir / EXPLORATIONS_DIR_NAME / FRONTIER_BRIEF_FILENAME).resolve(),
            ):
                if candidate.is_file() and candidate not in priority:
                    priority.append(candidate)
        for extra in base_paths:
            if extra not in priority:
                priority.append(extra)
        return tuple(priority)

    def handoff_sections(self, agent: BaseAgent) -> tuple[HandoffSection, ...]:
        """Include monitored `<target_session>` operator charter and decision ledger lines."""
        sections = list(super().handoff_sections(agent))
        target_dir = self.resolve_target_session_dir()
        if target_dir is not None and target_dir != self.session_directory.resolve():
            target_lines = [
                *extract_recent_operator_intent_lines(operator_intent_file_path(target_dir)),
                *extract_recent_decision_ledger_lines(decision_ledger_file_path(target_dir))[0],
            ]
            if target_lines:
                sections.insert(
                    0, ("Monitored Target Session Directives & Decisions", tuple(target_lines))
                )
        return tuple(sections)

    def target_shared_docs(self) -> SharedDocs:
        """Return `SharedDocs` bound to the monitored target session."""
        if self.attached_parent is not None:
            return self.attached_parent.shared_docs
        target_dir = self.resolve_target_session_dir()
        return (
            SharedDocs(target_dir)
            if target_dir and target_dir != self.session_directory.resolve()
            else self.shared_docs
        )

    def target_knowledge_base(self) -> KnowledgeBase:
        """Return `KnowledgeBase` bound to the monitored target session."""
        if self.attached_parent is not None:
            return self.attached_parent.knowledge_base
        target_dir = self.resolve_target_session_dir()
        return (
            KnowledgeBase(target_dir)
            if target_dir and target_dir != self.session_directory.resolve()
            else self.knowledge_base
        )

    def extra_prompt_context(self) -> dict[str, Any]:
        """Expose target-session paths and inherited parent overlay prompt variables."""
        parent = self.attached_parent
        inherited: dict[str, Any] = {}
        if parent is not None:
            hook = getattr(parent, "active_prompt_context", None)
            raw = hook() if callable(hook) else parent.extra_prompt_context()
            if isinstance(raw, Mapping):
                inherited.update(raw)
        target_root = (self.resolve_target_session_dir() or self.session_directory).resolve()
        return {
            **inherited,
            "session_directory": self.session_directory,
            "workspaces_directory": self.workspaces_directory,
            "target_session_directory": target_root,
            "shared_directory": (target_root / "shared").resolve(),
            "shared_docs": self.target_shared_docs(),
            "knowledge_base": self.target_knowledge_base(),
            "target_profile_path": (target_root / "shared" / "target_profile.md").resolve(),
            "runbook_path": (target_root / "shared" / "experiment_runbook.md").resolve(),
            "frontier_brief_path": (target_root / "explorations" / "frontier_brief.md").resolve(),
        }

    def render_role_prompt(
        self,
        template: str,
        context: Mapping[str, Any] | None = None,
        *,
        exploration_id: str | None = None,
    ) -> str:
        """Render `template`, propagating parent/overlay `auditor/` prompts with `<1ms` fault rollback."""
        if (self.attached_parent is not None or self.parent_prompts_dirs) and template.startswith(
            "auditor/"
        ):
            merged: dict[str, Any] = {
                "session_directory": self.session_directory,
                "workspaces_directory": self.workspaces_directory,
                "shared_directory": self.shared_directory,
                "shared_docs": self.target_shared_docs(),
                "shared_cache": self.shared_cache,
                "knowledge_base": self.target_knowledge_base(),
                "overview_report_path": self.overview_report_path,
                "frontier_brief_path": self.frontier_brief_path,
                "reference_sessions": self.reference_sessions,
                **self.extra_prompt_context(),
            }
            if context:
                merged.update(context)
            parent = self.attached_parent
            target_overlay = None
            effective_parent_dirs = self.parent_prompts_dirs
            if parent is not None:
                overlay_hook = getattr(parent, "overlay_for_node", None)
                if callable(overlay_hook):
                    target_overlay = overlay_hook(None)
                    if target_overlay is not None and getattr(target_overlay, "prompts_dirs", None):
                        effective_parent_dirs = tuple(
                            Path(p).resolve() for p in target_overlay.prompts_dirs
                        )
                    else:
                        effective_parent_dirs = tuple(
                            Path(p).resolve() for p in parent.prompts_dirs
                        )
            search_dirs = tuple(dict.fromkeys((*effective_parent_dirs, *self.prompts_dirs)))
            try:
                return render_prompt_from_dirs(template, search_dirs, merged)
            except (TemplateError, TypeError, ValueError) as error:
                if parent is not None and target_overlay is not None:
                    rollback_hook = getattr(parent, "rollback_overlay", None)
                    if callable(rollback_hook):
                        rollback_hook(
                            target_overlay,
                            f"sidecar_watchdog.render_role_prompt({template})",
                            error,
                        )
                logger.warning(
                    "Falling back to built-in sidecar-watchdog template {}: {}", template, error
                )
                return render_prompt_from_dirs(template, self.prompts_dirs, merged)
        return super().render_role_prompt(template, context, exploration_id=exploration_id)

    async def sync_from_attached_parent(self) -> None:
        """Synchronize `TaskRevision`, `Watchdog` allocations, exhaustion, and overlay prompts."""
        from .attach import build_watchdog_sidecar_submission

        parent = self.attached_parent
        if parent is None or parent.shutting_down or self.shutting_down:
            return
        parent_revision = parent.task.current_task
        if parent_revision is None:
            return
        active_prompts_hook = getattr(parent, "active_prompts_dirs", None)
        if callable(active_prompts_hook):
            prompts_dirs = tuple(Path(p).resolve() for p in active_prompts_hook())
        else:
            prompts_dirs = tuple(Path(p).resolve() for p in parent.prompts_dirs)
        if prompts_dirs != self.synced_parent_prompts:
            self.parent_prompts_dirs = prompts_dirs
            self.synced_parent_prompts = prompts_dirs
            for member in (
                *self.agent_scheduler.active_agents,
                *self.agent_scheduler.dormant_agents,
            ):
                if isinstance(member, AuditorAgent) and member.state != AgentState.RUNNING:
                    member.refresh_system_prompt()

        if parent_revision.revision_number != self.synced_parent_revision:
            new_submission = build_watchdog_sidecar_submission(parent, parent_revision)
            if new_submission is None:
                self.request_operator_stop("Watchdog disabled on parent session")
                return
            self.cached_standby_targets = parent.cached_standby_targets
            effective_roles = await self.with_standby_harness_allocations(
                self.effective_team_roles(new_submission.agent_team.roles),
                constraints=parent_revision.task_submission.constraints,
            )
            async with self.agent_scheduler.role_quota_update(
                effective_roles,
                context_window_tokens=new_submission.agent_team.effective_context_window_tokens,
                auto_compact_percent=new_submission.agent_team.effective_auto_compact_percent,
                elastic_slots=new_submission.agent_team.elastic_slots,
            ):
                self.task.publish_task(new_submission)
            self.synced_parent_revision = parent_revision.revision_number

        await self.agent_scheduler.sync_exhaustion_from(parent.agent_scheduler)

    async def ensure_auditor_member(self, workspace_id: str) -> AuditorAgent:
        """Ensure one live quota-eligible `AuditorAgent` in `watchdogs`."""
        return cast("AuditorAgent", await self.ensure_lead_member(workspace_id))
