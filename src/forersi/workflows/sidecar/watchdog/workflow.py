# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `sidecar-watchdog` workflow for zero-idle-token Priority-0 work-logic supervision."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from jinja2 import TemplateError
from loguru import logger
from pydantic import BaseModel

from forersi.config import WorkflowConfig
from forersi.utils.paths import prune_covered_directories
from forersi.utils.prompt_renderer import render_prompt_from_dirs
from forersi.workflow_runtimes import HandoffSection
from forersi.workflow_runtimes.agent_scheduler import AgentAllocation
from forersi.workflow_runtimes.base_agent import AgentState, BaseAgent
from forersi.workflow_runtimes.exploration_pool import EXPLORATIONS_DIR_NAME
from forersi.workflow_runtimes.knowledge import (
    SnapshottedKnowledge,
    load_snapshotted_session_knowledge,
    session_knowledge_snapshots_root,
)
from forersi.workflow_runtimes.knowledge_store import (
    KnowledgeStore,
    list_knowledge_companion_files,
)
from forersi.workflow_runtimes.lead_checker_workflow import LeadCheckerPoolWorkflow
from forersi.workflow_runtimes.metric_comparisons import FRONTIER_BRIEF_FILENAME
from forersi.workflow_runtimes.pool_handoff import (
    extract_recent_operator_intent_lines,
)
from forersi.workflow_runtimes.session_monitor import (
    SessionMonitor,
    collect_target_accessible_directories,
    resolve_monitored_session_target,
)
from forersi.workflow_runtimes.shared_docs import SharedDocs
from forersi.workflow_runtimes.sidebar_panes import sync_workflow_sidebar_panes
from forersi.workflow_runtimes.skills import (
    SnapshottedSkill,
    load_snapshotted_session_skills,
)
from forersi.workflow_runtimes.subworkflows import (
    read_persisted_session_references,
    resolve_enclosing_parent_session_dir,
    resolve_session_sibling_root,
)
from forersi.workflow_runtimes.task_pool_workflow import (
    operator_intent_file_path,
)
from forersi.workflow_runtimes.task_state import (
    DEFAULT_WATCHDOG_REFLECTION_INTERVAL,
    ExplorationCadencePolicy,
    is_cadence_override_superseded,
    parse_task_exploration_policy,
    read_latest_task_revision_with_number,
    read_task_cadence_revisions,
    read_task_revision_by_number,
    resolve_exploration_cadence_policy,
)

from . import PROMPTS_DIR
from .checkpoint import (
    AUDITORS_WORKGROUP_NAME,
    CHECKPOINT_FILENAME,
    SidecarWatchdogCheckpoint,
    format_active_wake_policy_summary,
)
from .tools import (
    AuditorAgent,
    CoordinatorAgent,
    resolve_target_task_declaration_path,
)
from .watchdog_loop import run_watchdog_loop

if TYPE_CHECKING:
    from collections.abc import Sequence

    from forersi.agent_runtimes.tool_mcp import AgentTool
    from forersi.workflow_runtimes.task_pool_workflow import TaskPoolWorkflow

__all__ = [
    "AUDITORS_WORKGROUP_NAME",
    "CHECKPOINT_FILENAME",
    "SidecarWatchdogCheckpoint",
    "SidecarWatchdogWorkflow",
]


class SidecarWatchdogWorkflow(
    LeadCheckerPoolWorkflow[SidecarWatchdogCheckpoint, AuditorAgent, AuditorAgent]
):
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
        self.synced_auditor_allocations: tuple[AgentAllocation, ...] = ()
        self.synced_parent_prompts: tuple[Path, ...] = ()
        self.attached_close_event = asyncio.Event()
        self.target_monitor = SessionMonitor(resolve_session_sibling_root(self.session_directory))
        self.alerted_zero_probe_keys: set[tuple[str, str]] = set()
        self.cached_target_reset_origins: tuple[Path, frozenset[str]] | None = None
        self._cached_target_shared_docs: tuple[Path, SharedDocs] | None = None

    def after_checkpoint_restored(self) -> None:
        """Restore Coordinator state and align cold-start + hardware-settled watermarks on resume."""
        super().after_checkpoint_restored()
        if not self.checkpoint.initial_checkin_done or self.checkpoint.review_number <= 0:
            return
        target_dir = self.resolve_target_session_dir()
        snap = (
            self.target_monitor.snapshot(str(target_dir))
            if target_dir is not None and target_dir.is_dir()
            else None
        )
        inner_dir = (
            self.resolve_managed_inner_session_dir(target_dir)
            if target_dir is not None and target_dir.is_dir()
            else None
        )
        if snap is not None:
            if snap.target_profile_ready:
                self.checkpoint.seen_target_profile_ready = True
            if snap.experiment_runbook_ready:
                self.checkpoint.seen_experiment_runbook_ready = True
            if snap.baseline_settled:
                self.checkpoint.seen_baseline_settled = True
        if snap is not None and inner_dir is None:
            raw_hw = self.checkpoint.last_checkin_metrics.get("hardware_settled_nodes")
            if isinstance(raw_hw, int | float) and not isinstance(raw_hw, bool):
                self.checkpoint.seen_settled_candidate_count = min(
                    snap.hardware_settled_items,
                    max(self.checkpoint.seen_settled_candidate_count, int(raw_hw)),
                )
            elif (
                self.checkpoint.seen_settled_candidate_count == 0
                or self.checkpoint.seen_settled_candidate_count > snap.hardware_settled_items
            ):
                self.checkpoint.seen_settled_candidate_count = snap.hardware_settled_items
            return
        raw_settled = self.checkpoint.last_checkin_metrics.get("settled_nodes")
        if isinstance(raw_settled, int | float) and not isinstance(raw_settled, bool):
            self.checkpoint.seen_settled_candidate_count = max(
                self.checkpoint.seen_settled_candidate_count,
                int(raw_settled),
            )

    async def run_lead_subflow(self, workspace_id: str) -> None:
        """Drive the anomaly-triggered `AuditorAgent` Priority-0 supervision loop."""
        await run_watchdog_loop(self, workspace_id)

    async def after_lead_subflow(self) -> None:
        """Retire `watchdog-*` seats cleanly if disabled on the parent session mid-turn."""
        if self.attached_parent is not None and not self._has_active_role_quota(AuditorAgent):
            if (
                group := self.workgroups.workgroups_by_name.get(self.lead_workgroup_name)
            ) is not None:
                for member in list(group.agents.values()):
                    await self.retire_member_if_over_quota(member)
            self.publish_agent_states()
            await sync_workflow_sidebar_panes(self)

    # ------------------------------------------------------------------
    # Read-only directory access, handoff, and prompt context queries
    # ------------------------------------------------------------------

    def resolve_managed_inner_session_dir(self, target_dir: Path | None = None) -> Path | None:
        """Resolve an active inner session directory when supervising a Layer-2 `rsi-default` session.

        Returns `None` for Layer-1 sessions (`task-default`, `task-inference`, `forersi-maintain`)
        so Layer-1 `Watchdog` remains strictly scoped to Layer-1 artifacts.
        """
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
                if resolved_inner.is_dir() and resolved_inner != resolved_target:
                    return resolved_inner
        return None

    def workflow_accessible_directories(self) -> tuple[Path, ...]:
        """Grant read access to `<session>`, `<target_session>`, parent scope, and managed inner checkouts."""
        target_dir = self.resolve_target_session_dir()
        dirs: list[Path] = [*super().workflow_accessible_directories()]
        if self.attached_parent is not None:
            dirs.extend(self.attached_parent.workflow_accessible_directories())
        dirs.extend(
            collect_target_accessible_directories(
                target_dir,
                pool=self.attached_parent.exploration_pool
                if self.attached_parent is not None
                else None,
            )
        )
        inner_dir = self.resolve_managed_inner_session_dir(target_dir)
        if inner_dir is not None:
            dirs.extend(collect_target_accessible_directories(inner_dir))
        return prune_covered_directories(dirs)

    def compaction_reanchor_paths(self, agent: BaseAgent) -> tuple[Path, ...]:
        """Prioritize monitored `<target_session>` (and managed inner) ledger and frontier files."""
        base_paths = list(super().compaction_reanchor_paths(agent))
        priority: list[Path] = []
        target_dir = self.resolve_target_session_dir()
        scan_roots: list[Path] = []
        if target_dir is not None:
            scan_roots.append(target_dir)
            inner_dir = self.resolve_managed_inner_session_dir(target_dir)
            if inner_dir is not None and inner_dir != target_dir:
                scan_roots.append(inner_dir)
        for root_dir in scan_roots:
            candidates: list[Path] = [
                operator_intent_file_path(root_dir),
                (root_dir / "shared" / "target_profile.md").resolve(),
                (root_dir / EXPLORATIONS_DIR_NAME / FRONTIER_BRIEF_FILENAME).resolve(),
            ]
            for candidate in candidates:
                if candidate.is_file() and candidate not in priority:
                    priority.append(candidate)
        for extra in base_paths:
            if extra not in priority:
                priority.append(extra)
        return tuple(priority)

    def handoff_sections(self, agent: BaseAgent) -> tuple[HandoffSection, ...]:
        """Include monitored `<target_session>` task requirements."""
        sections = list(super().handoff_sections(agent))
        target_dir = self.resolve_target_session_dir()
        if target_dir is not None and target_dir != self.session_directory.resolve():
            target_lines = list(
                extract_recent_operator_intent_lines(operator_intent_file_path(target_dir))
            )
            if target_lines:
                sections.insert(0, ("Monitored Target Session Directives", tuple(target_lines)))
        return tuple(sections)

    def target_shared_docs(self) -> SharedDocs:
        """Return `SharedDocs` bound to the monitored target session."""
        if self.attached_parent is not None:
            return self.attached_parent.shared_docs
        target_dir = self.resolve_target_session_dir()
        if not target_dir or target_dir.resolve() == self.session_directory.resolve():
            return self.shared_docs
        resolved_target = target_dir.resolve()
        if (
            self._cached_target_shared_docs is None
            or self._cached_target_shared_docs[0] != resolved_target
        ):
            self._cached_target_shared_docs = (resolved_target, SharedDocs(resolved_target))
        return self._cached_target_shared_docs[1]

    def target_knowledge_store(self) -> KnowledgeStore:
        """Return `KnowledgeStore` bound to the monitored target session."""
        if self.attached_parent is not None:
            return self.attached_parent.knowledge_store
        target_dir = self.resolve_target_session_dir()
        return (
            KnowledgeStore(target_dir)
            if target_dir and target_dir != self.session_directory.resolve()
            else self.knowledge_store
        )

    def target_session_skills(
        self,
        target_dir: Path | None = None,
        *,
        inner_dir: Path | None = None,
    ) -> tuple[Path | None, tuple[SnapshottedSkill, ...]]:
        """Return `(skills_directory, snapshotted_skills)` mounted on the monitored target session."""
        resolved_target = (
            target_dir or self.resolve_target_session_dir() or self.session_directory
        ).resolve()
        parent = self.attached_parent
        if (
            parent is not None
            and parent.session_directory.resolve() == resolved_target
            and parent.session_skills
        ):
            return (parent.session_skills_root / "skills").resolve(), parent.session_skills
        for candidate_root in (resolved_target, inner_dir):
            if candidate_root is None or not candidate_root.is_dir():
                continue
            if loaded := load_snapshotted_session_skills(candidate_root):
                return (
                    (
                        candidate_root / WorkflowConfig.RUNTIME_DIR_NAME / "skills" / "skills"
                    ).resolve(),
                    loaded,
                )
        return None, ()

    def target_session_knowledge(
        self,
        target_dir: Path | None = None,
        *,
        inner_dir: Path | None = None,
    ) -> tuple[Path | None, tuple[SnapshottedKnowledge, ...]]:
        """Return `(knowledge_snapshots_directory, snapshotted_knowledge)` mounted on the target session."""
        resolved_target = (
            target_dir or self.resolve_target_session_dir() or self.session_directory
        ).resolve()
        parent = self.attached_parent
        if (
            parent is not None
            and parent.session_directory.resolve() == resolved_target
            and parent.session_knowledge
        ):
            return (
                session_knowledge_snapshots_root(parent.session_directory).resolve(),
                parent.session_knowledge,
            )
        for candidate_root in (resolved_target, inner_dir):
            if candidate_root is None or not candidate_root.is_dir():
                continue
            if loaded := load_snapshotted_session_knowledge(candidate_root):
                return session_knowledge_snapshots_root(candidate_root).resolve(), loaded
        return None, ()

    def extra_prompt_context(self) -> dict[str, Any]:
        """Expose target-session paths, mounted skills/knowledge, and inherited parent overlay variables."""
        parent = self.attached_parent
        inherited: dict[str, Any] = {}
        if parent is not None:
            hook = getattr(parent, "active_prompt_context", None)
            raw = hook() if callable(hook) else parent.extra_prompt_context()
            if isinstance(raw, Mapping):
                inherited.update(raw)
        target_root = (self.resolve_target_session_dir() or self.session_directory).resolve()
        inner_dir = self.resolve_managed_inner_session_dir(target_root)
        skills_dir, target_skills = self.target_session_skills(target_root, inner_dir=inner_dir)
        kbs_dir, target_kbs = self.target_session_knowledge(target_root, inner_dir=inner_dir)
        target_kb_entries: list[dict[str, Any]] = []
        for kb in target_kbs:
            comp_files = list_knowledge_companion_files(kb.directory)
            kb_root_resolved = kb.directory.resolve()
            rel_comp_files = tuple(
                (
                    comp_file.resolve().relative_to(kb_root_resolved).as_posix()
                    if comp_file.resolve().is_relative_to(kb_root_resolved)
                    else comp_file.resolve().as_posix()
                )
                for comp_file in comp_files[:12]
            )
            target_kb_entries.append(
                {
                    "slug": kb.slug,
                    "directory": kb.directory,
                    "index_path": kb.index_path,
                    "description": kb.description,
                    "companion_files": rel_comp_files,
                    "companion_total": len(comp_files),
                }
            )
        intent_path = operator_intent_file_path(target_root)
        local_intent = operator_intent_file_path(self.session_directory)
        local_intent_path = (
            local_intent
            if (self.session_directory.resolve() != target_root and local_intent.is_file())
            else None
        )
        raw_decl_path = resolve_target_task_declaration_path(target_root) or (
            target_root / WorkflowConfig.RUNTIME_DIR_NAME / "task" / "revision_1.json"
        )
        parent_ckpt = getattr(parent, "checkpoint", None) if parent is not None else None
        parent_ckpt_json = (
            parent_ckpt.model_dump(mode="json")
            if isinstance(parent_ckpt, BaseModel)
            and hasattr(parent_ckpt, "watchdog_reflection_interval_override")
            else None
        )
        target_policy = resolve_exploration_cadence_policy(
            target_root,
            checkpoint_data=parent_ckpt_json,
        )
        reflection_interval = self.effective_watchdog_reflection_interval(
            target_root,
            inner_dir=inner_dir,
        )
        if (
            inner_dir is not None
            and inner_dir != target_root
            and read_latest_task_revision_with_number(inner_dir)[0] > 0
        ):
            inner_policy = resolve_exploration_cadence_policy(inner_dir)
            policy = ExplorationCadencePolicy(
                max_inflight_syntheses=inner_policy.max_inflight_syntheses,
                min_non_merge_nodes_between_syntheses=inner_policy.min_non_merge_nodes_between_syntheses,
                impasse_restudy_streak=inner_policy.impasse_restudy_streak,
                knowledge_curation_interval=target_policy.knowledge_curation_interval,
                watchdog_reflection_interval=reflection_interval,
                has_overrides=target_policy.has_overrides or inner_policy.has_overrides,
            )
        else:
            policy = ExplorationCadencePolicy(
                max_inflight_syntheses=target_policy.max_inflight_syntheses,
                min_non_merge_nodes_between_syntheses=target_policy.min_non_merge_nodes_between_syntheses,
                impasse_restudy_streak=target_policy.impasse_restudy_streak,
                knowledge_curation_interval=target_policy.knowledge_curation_interval,
                watchdog_reflection_interval=reflection_interval,
                has_overrides=(
                    target_policy.has_overrides
                    or reflection_interval != target_policy.watchdog_reflection_interval
                ),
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
            "local_operator_intent_path": local_intent_path,
            "raw_task_declaration_path": raw_decl_path,
            "shared_directory": (target_root / "shared").resolve(),
            "shared_docs": self.target_shared_docs(),
            "knowledge_store": self.target_knowledge_store(),
            "target_profile_path": (target_root / "shared" / "target_profile.md").resolve(),
            "runbook_path": (target_root / "shared" / "experiment_runbook.md").resolve(),
            "upstream_graduation_path": (
                target_root / "shared" / "upstream_graduation.md"
            ).resolve(),
            "frontier_brief_path": (target_root / "explorations" / "frontier_brief.md").resolve(),
            "target_session_skills": target_skills,
            "target_session_skills_directory": skills_dir,
            "target_session_knowledge": target_kbs,
            "target_session_knowledge_entries": tuple(target_kb_entries),
            "target_session_knowledge_directory": kbs_dir,
            "exploration_policy": policy,
            "max_inflight_syntheses": policy.max_inflight_syntheses,
            "min_non_merge_nodes_between_syntheses": policy.min_non_merge_nodes_between_syntheses,
            "impasse_restudy_streak": policy.impasse_restudy_streak,
            "knowledge_curation_interval": policy.knowledge_curation_interval,
            "watchdog_reflection_interval": reflection_interval,
            "active_wake_policy_summary": format_active_wake_policy_summary(
                self.checkpoint.wake_policy,
                snoozed_member_steps=self.checkpoint.snoozed_member_steps,
            ),
        }

    def _resolve_reflection_policy_root(
        self,
        target_dir: Path | None = None,
        *,
        inner_dir: Path | None = None,
    ) -> Path:
        """Return the authoritative session root owning `watchdog_reflection_interval`."""
        resolved_target = (
            target_dir or self.resolve_target_session_dir() or self.session_directory
        ).resolve()
        if read_latest_task_revision_with_number(resolved_target)[0] > 0:
            return resolved_target
        resolved_inner = inner_dir or self.resolve_managed_inner_session_dir(resolved_target)
        if (
            resolved_inner is not None
            and read_latest_task_revision_with_number(resolved_inner)[0] > 0
        ):
            return resolved_inner
        return resolved_target

    def effective_watchdog_reflection_interval(
        self,
        target_dir: Path | None = None,
        *,
        inner_dir: Path | None = None,
    ) -> int:
        """Resolve active `watchdog_reflection_interval` (`0` disables periodic owner reflection)."""
        policy_root = self._resolve_reflection_policy_root(target_dir, inner_dir=inner_dir)
        parent = self.attached_parent
        parent_ckpt = getattr(parent, "checkpoint", None) if parent is not None else None
        if isinstance(parent_ckpt, BaseModel) and hasattr(
            parent_ckpt, "watchdog_reflection_interval_override"
        ):
            if self.checkpoint.watchdog_reflection_interval_override is not None:
                self.checkpoint.watchdog_reflection_interval_override = None
                self.checkpoint.reflection_policy_revision = 0
            return resolve_exploration_cadence_policy(
                policy_root,
                checkpoint_data=parent_ckpt.model_dump(mode="json"),
            ).watchdog_reflection_interval

        latest_num, latest_payload = read_latest_task_revision_with_number(policy_root)
        local_override = self.checkpoint.watchdog_reflection_interval_override
        if local_override is not None:
            rec_rev = self.checkpoint.reflection_policy_revision
            if rec_rev > 0 and latest_num > rec_rev and latest_payload is not None:
                prior_payload = read_task_revision_by_number(policy_root, rec_rev)
                if is_cadence_override_superseded(
                    "watchdog_reflection_interval",
                    policy_revision=rec_rev,
                    latest_revision=latest_num,
                    current_value=parse_task_exploration_policy(
                        latest_payload
                    ).watchdog_reflection_interval,
                    recorded_value=(
                        parse_task_exploration_policy(prior_payload).watchdog_reflection_interval
                        if prior_payload is not None
                        else None
                    ),
                    explicit_cadence_revisions=read_task_cadence_revisions(policy_root),
                ):
                    self.checkpoint.watchdog_reflection_interval_override = None
                    self.checkpoint.reflection_policy_revision = 0
                    local_override = None
        if local_override is not None:
            return max(0, int(local_override))
        if latest_num > 0:
            return resolve_exploration_cadence_policy(
                policy_root,
                revision_payload=latest_payload,
                revision_number=latest_num,
            ).watchdog_reflection_interval
        own_rev = self.task.current_task
        if own_rev is not None:
            return max(0, int(own_rev.task_submission.constraints.watchdog_reflection_interval))
        return DEFAULT_WATCHDOG_REFLECTION_INTERVAL

    def apply_local_reflection_interval_override(
        self,
        interval: int,
        *,
        target_dir: Path | None = None,
        inner_dir: Path | None = None,
    ) -> int:
        """Persist a live `watchdog_reflection_interval` override on `SidecarWatchdogCheckpoint`."""
        clean_val = max(0, int(interval))
        policy_root = self._resolve_reflection_policy_root(target_dir, inner_dir=inner_dir)
        latest_num, _ = read_latest_task_revision_with_number(policy_root)
        self.checkpoint.watchdog_reflection_interval_override = clean_val
        self.checkpoint.reflection_policy_revision = latest_num if latest_num > 0 else 1
        return clean_val

    # ------------------------------------------------------------------
    # Target-session binding, parent sync, member provisioning, and prompt rendering
    # ------------------------------------------------------------------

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

    def extra_role_tools(self, agent: BaseAgent) -> Sequence[AgentTool]:
        """Forward read-only inspection tools from `attached_parent.extra_role_tools` onto `Watchdog`."""
        from .attach import resolve_attached_watchdog_extra_tools

        if self.attached_parent is not None and isinstance(agent, AuditorAgent):
            return resolve_attached_watchdog_extra_tools(self.attached_parent, agent)
        return super().extra_role_tools(agent)

    async def sync_from_attached_parent(self) -> None:
        """Synchronize `TaskRevision`, `Watchdog` allocations, exhaustion, extra tools, and overlay prompts."""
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
        prompts_changed = prompts_dirs != self.synced_parent_prompts
        if prompts_changed:
            self.parent_prompts_dirs = prompts_dirs
            self.synced_parent_prompts = prompts_dirs
        for member in (
            *tuple(self.agent_scheduler.active_agents),
            *tuple(self.agent_scheduler.dormant_agents),
        ):
            if isinstance(member, AuditorAgent) and member.state != AgentState.RUNNING:
                member.sync_extra_role_tools(self.extra_role_tools(member))
                if prompts_changed:
                    member.refresh_system_prompt()

        active_submission = build_watchdog_sidecar_submission(parent, parent_revision)
        disabled_on_parent = active_submission is None
        new_submission = active_submission or build_watchdog_sidecar_submission(
            parent,
            parent_revision,
            allow_zero_quota=True,
        )
        assert new_submission is not None
        next_auditor_allocs = tuple(new_submission.agent_team.roles.get(AuditorAgent.role_name, ()))
        if (
            parent_revision.revision_number != self.synced_parent_revision
            or next_auditor_allocs != self.synced_auditor_allocations
        ):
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
            self.cached_standby_targets = parent.cached_standby_targets
            effective_roles = await self.with_standby_harness_allocations(
                self.effective_team_roles(new_submission.agent_team.roles),
                constraints=parent_revision.task_submission.constraints,
            )
            if not any(a.quota != 0 for a in next_auditor_allocs):
                zeroed_auditors = [
                    a.model_copy(update={"quota": 0})
                    for a in (
                        next_auditor_allocs or effective_roles.get(AuditorAgent.role_name, ())
                    )
                ]
                effective_roles[AuditorAgent.role_name] = zeroed_auditors or [
                    AgentAllocation(
                        model=parent.config.entry_model or "gpt-5.4",
                        effort=parent.config.entry_effort or "medium",
                        quota=0,
                    )
                ]
            async with self.agent_scheduler.role_quota_update(
                effective_roles,
                auto_compact_tokens=new_submission.agent_team.effective_auto_compact_tokens,
                elastic_slots=new_submission.agent_team.elastic_slots,
            ):
                self.task.publish_task(new_submission)
            self.synced_parent_revision = parent_revision.revision_number
            self.synced_auditor_allocations = next_auditor_allocs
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

        await self.agent_scheduler.sync_exhaustion_from(parent.agent_scheduler)
        if (group := self.workgroups.workgroups_by_name.get(self.lead_workgroup_name)) is not None:
            for member in list(group.agents.values()):
                await self.retire_member_if_over_quota(member)
        self.publish_agent_states()
        await sync_workflow_sidebar_panes(self)
        if disabled_on_parent:
            self.attached_close_event.set()
            self.request_operator_stop("Watchdog disabled on parent session")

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
                "knowledge_store": self.target_knowledge_store(),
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
