# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Layer-2 `meta_*` workflows (`meta_default`, `meta_inference`, and `build_meta_workflow_class`).

`MetaWorkflowMixin` wraps any `DefaultWorkflow` subclass so `--workflow meta_<base> --task task.md`
evolves an isolated Layer-1 workflow package inside `<session>/meta_workflow/<slug>/` (`<= 3`
revisions) and hot-mounts its `.j2` prompts, `knowledge_base/`, and `evolved_prompt_context()`
live onto the running Layer-1 team without restarting the session or mutating ForeRSI's `base`.
"""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine, Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any, ClassVar

from jinja2 import TemplateError
from loguru import logger

import forersi
from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.rsi_workflows.default.agents.checker import CheckerAgent
from forersi.rsi_workflows.default.agents.coordinator import CoordinatorAgent
from forersi.rsi_workflows.default.agents.experimenter import ExperimenterAgent
from forersi.rsi_workflows.default.agents.explorer import ExplorerAgent
from forersi.rsi_workflows.default.agents.watchdog.agent import WatchdogAgent
from forersi.rsi_workflows.default.checkpoint import EvaluationMode
from forersi.rsi_workflows.default.workflow import DefaultWorkflow
from forersi.rsi_workflows.inference.workflow import InferenceWorkflow
from forersi.utils.prompt_renderer import merge_prompts, render_prompt_from_dirs
from forersi.workflow_runtimes.agent_scheduler import AgentAllocation
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.experiment_report import ExperimentReport
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationSubmission,
)
from forersi.workflow_runtimes.knowledge_base import KNOWLEDGE_BASE_DIR_NAME
from forersi.workflow_runtimes.meta_workflow_store import (
    MAX_META_REVISIONS,
    MetaWorkflowManifest,
    MetaWorkflowStore,
    SourceStatMap,
    snapshot_source_tree_stats,
)
from forersi.workflow_runtimes.task import TaskRevision
from forersi.workflow_runtimes.trajectory_digest import read_existing_explorations

from . import PROMPTS_DIR as META_PROMPTS_DIR
from .agents import (
    MetaArchitectAgent,
    MetaCheckerAgent,
    WorkflowEvolutionSubmission,
)
from .subflow import MetaEvolutionSubflow

__all__ = [
    "META_WORKFLOW_CACHE",
    "MetaDefaultWorkflow",
    "MetaInferenceWorkflow",
    "MetaWorkflowMixin",
    "build_meta_workflow_class",
]

EVOLVED_HOOK_RUNTIME_ERRORS = (
    ArithmeticError,
    AttributeError,
    LookupError,
    OSError,
    RuntimeError,
    TypeError,
)
FORERSI_SOURCE_ROOT = Path(forersi.__file__).resolve().parent
META_WORKFLOW_CACHE: dict[type[DefaultWorkflow], type[DefaultWorkflow]] = {}


class MetaWorkflowMixin(DefaultWorkflow):
    """Overlay mixin adding bounded online workflow evolution (`meta_*`) to a `DefaultWorkflow` base."""

    base_workflow_cls: ClassVar[type[DefaultWorkflow]] = DefaultWorkflow
    probe_window_seconds: float = 900.0

    def __init__(
        self,
        config: WorkflowConfig,
        session_directory: Path,
        *,
        cache_directory: Path | None = None,
    ) -> None:
        """Initialize `DefaultWorkflow` plus `MetaWorkflowStore`, source guard, and live overlay state."""
        super().__init__(config, session_directory, cache_directory=cache_directory)
        base_cls = self.base_workflow_cls
        self.meta_store = MetaWorkflowStore(
            self.session_directory,
            base_workflow_name=base_cls.workflow_name,
            base_import_module=base_cls.__module__,
            base_class_name=base_cls.__name__,
        )
        self.forersi_source_root = FORERSI_SOURCE_ROOT
        self.baseline_source_stats: SourceStatMap = {}
        self.evolved_prompts_dir: Path | None = None
        self.evolved_workflow_cls: type[DefaultWorkflow] | None = None
        self.evolved_hook_delegate: DefaultWorkflow | None = None
        self.meta_wake = asyncio.Event()
        self.meta_subflow: MetaEvolutionSubflow | None = None

    @classmethod
    def validate_saved_session(cls, session_directory: Path) -> None:
        """Verify base session stores, `checkpoint.json`, and `meta_workflow/manifest.json`."""
        super().validate_saved_session(session_directory)
        try:
            MetaWorkflowStore(session_directory).read_manifest()
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise ValueError(
                f"Session {session_directory.name!r} uses an incompatible or corrupted saved format "
                f"and cannot be opened ({error}); delete it with "
                f"'forersi delete --session {session_directory.name}' or choose a new session name."
            ) from error

    def paused_checkpoint_members(self) -> set[tuple[str, str]]:
        """Exclude `meta` members from standby `PAUSED` badges once evolution has converged."""
        paused = super().paused_checkpoint_members()
        with suppress(OSError, ValueError, KeyError, TypeError):
            manifest = self.meta_store.read_manifest()
            if manifest is not None and (
                manifest.converged or manifest.resolved_active_stage() == "converged"
            ):
                paused = {entry for entry in paused if entry[0] != "meta"}
        return paused

    def effective_team_roles(
        self,
        roles: Mapping[str, Sequence[AgentAllocation]],
    ) -> dict[str, list[AgentAllocation]]:
        """Derive 1-slot `MetaArchitect` and `MetaChecker` allocations from `Explorer` / `Checker` when omitted."""
        effective = super().effective_team_roles(roles)
        explorer_allocs = effective.get(ExplorerAgent.role_name, ())
        checker_allocs = effective.get(CheckerAgent.role_name, ()) or explorer_allocs
        if MetaArchitectAgent.role_name not in effective and (
            derived := derive_meta_allocations(explorer_allocs)
        ):
            effective[MetaArchitectAgent.role_name] = derived
        if MetaCheckerAgent.role_name not in effective and (
            derived := derive_meta_allocations(checker_allocs)
        ):
            effective[MetaCheckerAgent.role_name] = derived
        return effective

    def refresh_source_guard(self) -> None:
        """Snapshot `(mtime_ns, size, bytes)` on installed ForeRSI source files before a meta-evolution turn."""
        self.baseline_source_stats = snapshot_source_tree_stats(self.forersi_source_root)

    def validate_candidate_package(self) -> type[DefaultWorkflow]:
        """Validate `<session>/meta_workflow/<slug>/` and verify ForeRSI's `base` files are untouched."""
        manifest = self.meta_store.ensure_scaffold()
        return self.meta_store.validate_package(
            manifest,
            fallback_prompts_dirs=super().active_prompts_dirs(),
            required_base_cls=self.base_workflow_cls,
            forersi_source_root=self.forersi_source_root,
            baseline_source_stats=self.baseline_source_stats,
        )

    def extra_subflow_workers(
        self,
        workspace_id: str,
        start_revision: TaskRevision,
    ) -> Sequence[Coroutine[Any, Any, object]]:
        """Prime probe caps or saved `v1..v3` overlays, then supervise `MetaEvolutionSubflow.run`."""
        self.meta_subflow = MetaEvolutionSubflow(self, workspace_id)
        self.meta_subflow.prepare_for_launch()
        return (self.meta_subflow.run(start_revision),)

    def set_explorer_quota_cap(self, cap: int | None) -> None:
        """Update `self.explorer_quota_cap` and wake `ExplorationSubflow` capacity observers."""
        if self.explorer_quota_cap == cap:
            return
        self.explorer_quota_cap = cap
        self.agent_scheduler.quota_changed.set()
        self.agent_scheduler.quota_changed = asyncio.Event()
        if hasattr(self, "exploration"):
            self.exploration.publish_explorer_slots()
            self.exploration.wake_dispatcher()

    def has_settled_reference_trajectories(self) -> bool:
        """Return True when any `--reference` session already carries settled non-baseline outcomes."""
        for ref in self.reference_sessions:
            for item in read_existing_explorations(ref.directory):
                if (
                    item.exploration_id is not None
                    and item.exploration_id != BASELINE_ID
                    and item.status in ("mature", "retired", "rejected")
                ):
                    return True
        return False

    def evolved_explorer_quota_cap(self) -> int | None:
        """Return steady-state `explorer_quota_cap` declared on the mounted evolved workflow class."""
        cap = getattr(self.evolved_workflow_cls, "explorer_quota_cap", None)
        if isinstance(cap, int) and not isinstance(cap, bool) and cap >= 1:
            return cap
        return None

    def invoke_evolved_hook(
        self,
        hook_name: str,
        default_fn: Any,
        *args: object,
        **kwargs: object,
    ) -> Any:
        """Delegate `hook_name` live to `self.evolved_workflow_cls` when overridden on the evolved class.

        Intentional `ValueError` rejections propagate directly to the calling MCP tool boundary;
        unexpected runtime bugs in evolved Python code log a structured warning in `workflow.log`
        (surfaced in `summarize_log_friction` for the next meta round) and fall back to `default_fn`.
        """
        evolved_cls = self.evolved_workflow_cls
        delegate = self.evolved_hook_delegate
        if evolved_cls is not None and delegate is not None:
            candidate_fn = getattr(evolved_cls, hook_name, None)
            base_fn = getattr(self.base_workflow_cls, hook_name, None)
            if callable(candidate_fn) and candidate_fn is not base_fn:
                try:
                    return getattr(delegate, hook_name)(*args, **kwargs)
                except ValueError:
                    raise
                except EVOLVED_HOOK_RUNTIME_ERRORS as error:
                    logger.warning("Evolved workflow hook {} failed: {}", hook_name, error)
        return default_fn(*args, **kwargs)

    def validate_direction_submission(
        self,
        submission: ExplorationSubmission,
        record_markdown: str,
    ) -> None:
        """Delegate direction validation live to `self.evolved_workflow_cls` when overridden."""
        self.invoke_evolved_hook(
            "validate_direction_submission",
            super().validate_direction_submission,
            submission,
            record_markdown,
        )

    def validate_exploration_submission(
        self,
        item: ExplorationItem,
        *,
        record_markdown: str,
        experiment_spec: str | None,
        evaluation_mode: EvaluationMode | None,
    ) -> None:
        """Delegate exploration/spec validation live to `self.evolved_workflow_cls` when overridden."""
        self.invoke_evolved_hook(
            "validate_exploration_submission",
            super().validate_exploration_submission,
            item,
            record_markdown=record_markdown,
            experiment_spec=experiment_spec,
            evaluation_mode=evaluation_mode,
        )

    def validate_experiment_report(
        self,
        item: ExplorationItem,
        report: ExperimentReport,
    ) -> None:
        """Delegate experiment-report validation live to `self.evolved_workflow_cls` when overridden."""
        self.invoke_evolved_hook(
            "validate_experiment_report",
            super().validate_experiment_report,
            item,
            report,
        )

    def can_fast_track_screen(
        self,
        item: ExplorationItem,
        *,
        evaluation_mode: EvaluationMode | None = None,
        had_checker_feedback: bool = False,
    ) -> bool:
        """Delegate Stage-0 `"screen"` fast-track policy live to `self.evolved_workflow_cls` when overridden."""
        result = self.invoke_evolved_hook(
            "can_fast_track_screen",
            super().can_fast_track_screen,
            item,
            evaluation_mode=evaluation_mode,
            had_checker_feedback=had_checker_feedback,
        )
        return bool(result)

    def mount_evolved_package(self, manifest: MetaWorkflowManifest) -> None:
        """Hot-mount the committed `revisions/vK/` snapshot (isolated from in-progress `<slug>/` edits)."""
        pkg_dir = self.meta_store.active_package_directory(manifest)
        loaded_cls = self.meta_store.validate_package(
            manifest,
            fallback_prompts_dirs=super().active_prompts_dirs(),
            required_base_cls=self.base_workflow_cls,
            package_dir=pkg_dir,
        )
        prompts_dir = (pkg_dir / "prompts").resolve()
        kb_dir = (pkg_dir / KNOWLEDGE_BASE_DIR_NAME).resolve()
        self.evolved_prompts_dir = prompts_dir if prompts_dir.is_dir() else None
        self.evolved_workflow_cls = loaded_cls
        delegate = object.__new__(loaded_cls)
        delegate.__dict__ = self.__dict__
        self.evolved_hook_delegate = delegate

        base_kb_roots = tuple(Path(p).resolve() for p in self.knowledge_base_dirs)
        if kb_dir.is_dir():
            self.knowledge_base.builtin_roots = tuple(
                dict.fromkeys((kb_dir, *base_kb_roots))
            )
        self.refresh_live_layer1_system_prompts()
        self.request_report_refresh()
        logger.info(
            "Mounted evolved workflow {} v{} ({})",
            manifest.workflow_slug,
            manifest.revision,
            self.meta_store.workflow_file_spec(manifest),
        )

    async def apply_evolved_revision(
        self,
        manifest: MetaWorkflowManifest,
        submission: WorkflowEvolutionSubmission,
    ) -> None:
        """Hot-mount `manifest` and deliver online `nudges` and `suggested_directions` to Layer 1."""
        self.mount_evolved_package(manifest)
        if submission.suggested_directions and hasattr(self, "exploration"):
            for direction in submission.suggested_directions:
                clean_dir = direction.strip()
                if clean_dir and clean_dir not in self.exploration.requested_directions:
                    self.exploration.request_direction(clean_dir)

        if submission.nudges:
            active_by_name = {
                member.get_full_name(): member
                for member in tuple(self.agent_scheduler.active_agents)
            }
            header = f"[MetaWorkflow v{manifest.revision} update]"
            for raw_target, raw_text in submission.nudges.items():
                target = raw_target.strip()
                text = raw_text.strip()
                if not target or not text:
                    continue
                member = active_by_name.get(target)
                if (
                    member is None
                    or member is self.coordinator
                    or isinstance(member, (MetaArchitectAgent, MetaCheckerAgent))
                ):
                    continue
                await self.deliver_agent_notice(member, f"{header}\n{text}", steer=False)

    def refresh_live_layer1_system_prompts(self) -> None:
        """Re-render and sync `system_prompt` on all active and dormant Layer-1 agents."""
        common_prompt = self.render_role_prompt("common/system.j2")
        db_path = self.exploration_pool.database_path.resolve()
        for member in (*self.agent_scheduler.active_agents, *self.agent_scheduler.dormant_agents):
            role_prompt: str | None = None
            if isinstance(member, CoordinatorAgent):
                role_prompt = self.render_role_prompt(
                    "coordinator/system.j2", {"role_name": member.role_name}
                )
            elif isinstance(member, ExplorerAgent):
                role_prompt = self.render_role_prompt(
                    "explorer/system.j2",
                    {"exploration_database": db_path, "shared_cache": self.shared_cache},
                )
            elif isinstance(member, CheckerAgent):
                role_prompt = self.render_role_prompt(
                    "checker/system.j2",
                    {
                        "workgroup_name": member.workgroup.workgroup_name,
                        "exploration_database": db_path,
                    },
                )
            elif isinstance(member, ExperimenterAgent):
                role_prompt = self.render_role_prompt("experimenter/system.j2")
            elif isinstance(member, WatchdogAgent):
                role_prompt = self.render_role_prompt("watchdog/system.j2")
            if role_prompt is not None:
                member.update_system_prompt(merge_prompts([common_prompt, role_prompt]))

    def active_prompts_dirs(self) -> tuple[Path, ...]:
        """Prepend `<session>/meta_workflow/<slug>/prompts` ahead of base workflow `prompts_dirs`."""
        base_dirs = super().active_prompts_dirs()
        if self.evolved_prompts_dir is not None and self.evolved_prompts_dir.is_dir():
            return (self.evolved_prompts_dir, *base_dirs)
        return base_dirs

    def render_role_prompt(
        self,
        template: str,
        context: Mapping[str, object] | None = None,
    ) -> str:
        """Render `template` across evolved overlays, falling back to base templates on `TemplateError`."""
        merged_context = {**self.extra_prompt_context(), **(context or {})}
        dirs = self.active_prompts_dirs()
        base_dirs = super().active_prompts_dirs()
        if dirs != base_dirs:
            try:
                return render_prompt_from_dirs(template, dirs, merged_context)
            except TemplateError as error:
                logger.warning(
                    "Evolved workflow hook render_role_prompt failed: {}: {}",
                    template,
                    error,
                )
        return render_prompt_from_dirs(template, base_dirs, merged_context)

    def extra_prompt_context(self) -> dict[str, object]:
        """Merge evolved workflow variables onto inherited prompt context with fault isolation."""
        base_context = super().extra_prompt_context()
        delegate = self.evolved_hook_delegate
        evolved_cls = self.evolved_workflow_cls
        if evolved_cls is None or delegate is None:
            return base_context
        try:
            extra = delegate.extra_prompt_context()
        except (ValueError, *EVOLVED_HOOK_RUNTIME_ERRORS) as error:
            logger.warning("Evolved workflow hook extra_prompt_context failed: {}", error)
            return base_context
        if isinstance(extra, Mapping):
            return {**base_context, **extra, "pace_telemetry": base_context["pace_telemetry"]}
        return base_context

    def render_meta_prompt(
        self,
        template: str,
        context: Mapping[str, object] | None = None,
    ) -> str:
        """Render a Layer-2 `MetaArchitect` or `MetaChecker` prompt from `rsi_workflows/meta/prompts/`."""
        manifest = self.meta_store.manifest_or_default()
        meta_context: dict[str, object] = {
            **self.extra_prompt_context(),
            "workflow_name": self.workflow_name,
            "session_directory": self.session_directory,
            "meta_package_dir": self.meta_store.package_directory(manifest),
            "meta_class_name": manifest.class_name,
            "base_workflow_name": manifest.base_workflow_name,
            "base_import_module": manifest.base_import_module,
            "base_class_name": manifest.base_class_name,
            "base_patches_dir": self.meta_store.base_patches_dir,
            "forersi_source_root": self.forersi_source_root,
            "max_meta_revisions": MAX_META_REVISIONS,
            "probe_explorer_cap": self.explorer_quota_cap,
            **(context or {}),
        }
        return render_prompt_from_dirs(template, (META_PROMPTS_DIR,), meta_context)

    def request_report_refresh(self) -> None:
        """Wake both `report.md` publication and `MetaEvolutionSubflow` trajectory observers."""
        super().request_report_refresh()
        if hasattr(self, "meta_wake"):
            self.meta_wake.set()


class MetaDefaultWorkflow(MetaWorkflowMixin, DefaultWorkflow):
    """Built-in Layer-2 meta-workflow evolving a task-adapted `DefaultWorkflow` (`meta_default`)."""

    workflow_name = "meta_default"
    base_workflow_cls = DefaultWorkflow
    agent_roles: ClassVar[dict[str, type[BaseAgent]]] = {
        **DefaultWorkflow.agent_roles,
        MetaArchitectAgent.role_name: MetaArchitectAgent,
        MetaCheckerAgent.role_name: MetaCheckerAgent,
    }


class MetaInferenceWorkflow(MetaWorkflowMixin, InferenceWorkflow):
    """Built-in Layer-2 meta-workflow evolving a task-adapted `InferenceWorkflow` (`meta_inference`)."""

    workflow_name = "meta_inference"
    base_workflow_cls = InferenceWorkflow
    agent_roles: ClassVar[dict[str, type[BaseAgent]]] = {
        **InferenceWorkflow.agent_roles,
        MetaArchitectAgent.role_name: MetaArchitectAgent,
        MetaCheckerAgent.role_name: MetaCheckerAgent,
    }


def build_meta_workflow_class(base_cls: type[DefaultWorkflow]) -> type[DefaultWorkflow]:
    """Build or return a cached `MetaWorkflowMixin` subclass wrapping any `DefaultWorkflow` `base_cls`."""
    if base_cls is DefaultWorkflow:
        return MetaDefaultWorkflow
    if base_cls is InferenceWorkflow:
        return MetaInferenceWorkflow
    if issubclass(base_cls, MetaWorkflowMixin):
        return base_cls
    cached = META_WORKFLOW_CACHE.get(base_cls)
    if cached is not None:
        return cached
    meta_cls = type(
        f"Meta{base_cls.__name__}",
        (MetaWorkflowMixin, base_cls),
        {
            "__module__": __name__,
            "workflow_name": f"meta_{base_cls.workflow_name}",
            "base_workflow_cls": base_cls,
            "agent_roles": {
                **base_cls.agent_roles,
                MetaArchitectAgent.role_name: MetaArchitectAgent,
                MetaCheckerAgent.role_name: MetaCheckerAgent,
            },
        },
    )
    META_WORKFLOW_CACHE[base_cls] = meta_cls
    return meta_cls


def derive_meta_allocations(
    allocations: Sequence[AgentAllocation],
) -> list[AgentAllocation]:
    """Derive a 1-slot primary allocation plus `quota=0` standby fallbacks for an omitted meta-role."""
    derived: list[AgentAllocation] = []
    primary_assigned = False
    for alloc in allocations:
        if alloc.quota != 0 and not primary_assigned:
            derived.append(alloc.model_copy(update={"quota": 1}))
            primary_assigned = True
        elif alloc.quota != 0:
            derived.append(alloc.model_copy(update={"quota": 0}))
        else:
            derived.append(alloc.model_copy())
    return derived if primary_assigned else []
