# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Layer-2 `meta_*` workflows (`meta_default`, `meta_inference`, and `build_meta_workflow_class`).

`MetaWorkflowMixin` wraps any `DefaultWorkflow` subclass so `--workflow meta_<base>` (or
`meta:<target>`) evolves an isolated Layer-1 workflow package inside `<session>/meta_workflow/`
(`<= 3` revisions) and hot-mounts its working architecture (`effective_team_roles`,
`explorer_quota_cap`), mechanisms (`validate_*`, `can_fast_track_screen`, `extra_role_tools`,
`effective_watchdog_interval_seconds`, `.j2` prompts, `knowledge_base/`), and harness policies
(`role_conversation_reset_tokens`, per-slot backend/model/effort/`max_subagents`) live onto the
running Layer-1 team without restarting the session or mutating ForeRSI's `base`.
"""

from __future__ import annotations

import asyncio
import math
import sys
from collections.abc import Coroutine, Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any, ClassVar

from jinja2 import TemplateError
from loguru import logger

import forersi
from forersi.agent_runtimes.tool_mcp import AgentTool
from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.rsi_workflows.default.agents.checker import CheckerAgent
from forersi.rsi_workflows.default.agents.coordinator import CoordinatorAgent
from forersi.rsi_workflows.default.agents.coordinator.tools import (
    check_team_backends_ready,
    find_unpriced_budget_models,
)
from forersi.rsi_workflows.default.agents.experimenter import ExperimenterAgent
from forersi.rsi_workflows.default.agents.explorer import ExplorerAgent
from forersi.rsi_workflows.default.agents.explorer.tools import NextAction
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
        self.baseline_source_stats: SourceStatMap | None = None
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

    def prepare_resumed_identities(self) -> None:
        """Restore saved checkpoints and remount any committed `meta_workflow` snapshot before quota sync."""
        super().prepare_resumed_identities()
        with suppress(OSError, TypeError, ValueError):
            manifest = self.meta_store.read_manifest()
            if manifest is not None and (
                manifest.revision >= 1 or manifest.seeded_from is not None
            ):
                self.mount_evolved_package(manifest)

    def ensure_meta_scaffold(self) -> MetaWorkflowManifest:
        """Return existing `manifest.json`, seed `revisions/v0/` from `--reference` if compatible, or scaffold `v0`."""
        existing = self.meta_store.read_manifest()
        if existing is not None:
            self.meta_store.ensure_package_files(existing)
            return existing
        for ref in reversed(self.reference_sessions):
            ref_store = MetaWorkflowStore(ref.directory)
            try:
                ref_manifest = ref_store.read_manifest()
            except (OSError, TypeError, ValueError):
                continue
            if (
                ref_manifest is None
                or ref_manifest.base_workflow_name != self.base_workflow_cls.workflow_name
                or (ref_manifest.revision < 1 and ref_manifest.seeded_from is None)
            ):
                continue
            ref_pkg = ref_store.active_package_directory(ref_manifest)
            try:
                ref_store.validate_package(
                    ref_manifest,
                    fallback_prompts_dirs=super().active_prompts_dirs(),
                    required_base_cls=self.base_workflow_cls,
                    package_dir=ref_pkg,
                )
            except (OSError, TypeError, ValueError) as error:
                logger.warning(
                    "Skipping incompatible reference meta_workflow from {}: {}",
                    ref.name,
                    error,
                )
                continue
            rev_tag = f"v{ref_manifest.revision}" if ref_manifest.revision >= 1 else "v0"
            return self.meta_store.seed_from_package(
                ref_pkg, seeded_from=f"{ref.name} ({rev_tag})"
            )
        return self.meta_store.ensure_scaffold()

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
        """Delegate Layer-1 role topology to `evolved_workflow_cls` while preserving `Meta*` slots."""
        base_roles = super().effective_team_roles(roles)
        layer1_input = {
            name: list(allocs)
            for name, allocs in base_roles.items()
            if name not in (MetaArchitectAgent.role_name, MetaCheckerAgent.role_name)
        }
        evolved_raw = self.invoke_evolved_hook(
            "effective_team_roles",
            lambda r: r,
            layer1_input,
            propagate_value_error=False,
        )
        try:
            effective = normalize_evolved_team_roles(
                evolved_raw,
                allowed_roles=self.base_workflow_cls.agent_roles,
                exploration_roles=self.exploration_roles,
            )
        except (TypeError, ValueError) as error:
            logger.warning("Evolved workflow hook effective_team_roles failed: {}", error)
            effective = dict(layer1_input)

        for meta_role_name in (MetaArchitectAgent.role_name, MetaCheckerAgent.role_name):
            if meta_role_name in base_roles:
                effective[meta_role_name] = list(base_roles[meta_role_name])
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
        """Validate `<session>/meta_workflow/<slug>/` without perturbing live mounted `sys.modules`."""
        manifest = self.ensure_meta_scaffold()
        slug = manifest.workflow_slug
        saved_modules = {
            key: mod
            for key, mod in sys.modules.items()
            if key == slug or key.startswith(f"{slug}.")
        }
        try:
            return self.meta_store.validate_package(
                manifest,
                fallback_prompts_dirs=super().active_prompts_dirs(),
                required_base_cls=self.base_workflow_cls,
                forersi_source_root=self.forersi_source_root,
                baseline_source_stats=self.baseline_source_stats,
            )
        finally:
            if self.evolved_workflow_cls is not None:
                for key in [
                    k
                    for k in sys.modules
                    if k == slug or k.startswith(f"{slug}.")
                ]:
                    sys.modules.pop(key, None)
                sys.modules.update(saved_modules)

    async def validate_candidate_runtime_policies(
        self,
        candidate_cls: type[DefaultWorkflow],
    ) -> None:
        """Pre-flight evolved architecture, harness, cadence, and tool hooks before `MetaChecker`."""
        candidate_delegate = object.__new__(candidate_cls)
        candidate_delegate.__dict__ = self.__dict__
        base_cls = self.base_workflow_cls

        if (
            candidate_cls.effective_team_roles is not base_cls.effective_team_roles
            and (current_rev := self.task.current_task) is not None
        ):
            task_sub = current_rev.task_submission
            base_roles = {
                name: list(allocs)
                for name, allocs in super().effective_team_roles(task_sub.agent_team.roles).items()
                if name not in (MetaArchitectAgent.role_name, MetaCheckerAgent.role_name)
            }
            raw_roles = candidate_delegate.effective_team_roles(base_roles)
            normalized = normalize_evolved_team_roles(
                raw_roles,
                allowed_roles=base_cls.agent_roles,
                exploration_roles=self.exploration_roles,
            )
            if (
                hasattr(self, "experiments")
                and not normalized.get(ExperimenterAgent.role_name)
                and any(e.mode == "team" for e in self.experiments.entries.values())
            ):
                raise ValueError(
                    "effective_team_roles cannot remove Experimenter while team measurements are active."
                )
            if task_sub.constraints.cost_budget is not None and (
                unpriced := find_unpriced_budget_models(self, normalized, self.collect_usage())
            ):
                models_text = ", ".join(repr(m) for m in unpriced)
                raise ValueError(
                    f"effective_team_roles selected unpriced model(s) under cost_budget: {models_text}."
                )
            if problem := await check_team_backends_ready(self, normalized):
                raise ValueError(f"effective_team_roles backend check failed: {problem}")

        if (
            candidate_cls.effective_watchdog_interval_seconds
            is not base_cls.effective_watchdog_interval_seconds
        ):
            interval = candidate_delegate.effective_watchdog_interval_seconds(
                3600, time_budget=None
            )
            if (
                isinstance(interval, bool)
                or not isinstance(interval, (int, float))
                or not math.isfinite(interval)
                or interval < 60.0
            ):
                raise ValueError(
                    f"effective_watchdog_interval_seconds must return a finite float >= 60.0, got {interval!r}."
                )

        if (
            candidate_cls.role_conversation_reset_tokens
            is not base_cls.role_conversation_reset_tokens
        ):
            for role_name in base_cls.agent_roles:
                for cont in (False, True):
                    limit = candidate_delegate.role_conversation_reset_tokens(
                        role_name, continuous=cont
                    )
                    if limit is not None and (
                        isinstance(limit, bool) or not isinstance(limit, int) or limit < 1
                    ):
                        raise ValueError(
                            f"role_conversation_reset_tokens({role_name!r}, continuous={cont}) "
                            f"must return None or a positive int, got {limit!r}."
                        )

        if candidate_cls.extra_role_tools is not base_cls.extra_role_tools:
            for member in (
                *self.agent_scheduler.active_agents,
                *self.agent_scheduler.dormant_agents,
            ):
                if isinstance(member, (MetaArchitectAgent, MetaCheckerAgent)):
                    continue
                tools = candidate_delegate.extra_role_tools(member)
                if isinstance(tools, (str, bytes)) or not isinstance(tools, Sequence):
                    raise TypeError(
                        f"extra_role_tools must return a Sequence[AgentTool], got {type(tools).__name__}."
                    )
                core_names = {t.__name__ for t in member.core_tools}
                for tool in tools:
                    if not callable(tool) or not getattr(tool, "__name__", ""):
                        raise TypeError(f"Invalid callable in extra_role_tools: {tool!r}.")
                    if tool.__name__ in core_names:
                        raise ValueError(
                            f"extra_role_tools cannot shadow core role tool {tool.__name__!r}."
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
        propagate_value_error: bool = True,
        **kwargs: object,
    ) -> Any:
        """Delegate `hook_name` live to `self.evolved_workflow_cls` when overridden on the evolved class.

        Intentional `ValueError` rejections on submission gates propagate directly to the calling
        MCP tool boundary (`propagate_value_error=True`); unexpected runtime errors log a
        structured warning in `workflow.log` (surfaced in `evolved_hook_errors`) and fall back to
        `default_fn`.
        """
        evolved_cls = self.evolved_workflow_cls
        delegate = self.evolved_hook_delegate
        if evolved_cls is not None and delegate is not None:
            candidate_fn = getattr(evolved_cls, hook_name, None)
            base_fn = getattr(self.base_workflow_cls, hook_name, None)
            if callable(candidate_fn) and candidate_fn is not base_fn:
                try:
                    return getattr(delegate, hook_name)(*args, **kwargs)
                except ValueError as error:
                    if propagate_value_error:
                        raise
                    logger.warning("Evolved workflow hook {} failed: {}", hook_name, error)
                except EVOLVED_HOOK_RUNTIME_ERRORS as error:
                    logger.warning("Evolved workflow hook {} failed: {}", hook_name, error)
        return default_fn(*args, **kwargs)

    def extra_role_tools(self, agent: BaseAgent) -> Sequence[AgentTool]:
        """Delegate Layer-1 `extra_role_tools` live to `self.evolved_workflow_cls` with fault isolation."""
        if isinstance(agent, (MetaArchitectAgent, MetaCheckerAgent)):
            return ()
        raw = self.invoke_evolved_hook(
            "extra_role_tools",
            super().extra_role_tools,
            agent,
            propagate_value_error=False,
        )
        if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
            logger.warning(
                "Evolved workflow hook extra_role_tools failed: expected Sequence, got {}",
                type(raw).__name__,
            )
            return super().extra_role_tools(agent)
        return tuple(tool for tool in raw if callable(tool))

    def role_conversation_reset_tokens(
        self,
        role_name: str,
        *,
        continuous: bool = False,
    ) -> int | None:
        """Delegate Layer-1 conversation rotation thresholds live to `self.evolved_workflow_cls`."""
        if role_name in (MetaArchitectAgent.role_name, MetaCheckerAgent.role_name):
            return super().role_conversation_reset_tokens(role_name, continuous=continuous)
        result = self.invoke_evolved_hook(
            "role_conversation_reset_tokens",
            super().role_conversation_reset_tokens,
            role_name,
            propagate_value_error=False,
            continuous=continuous,
        )
        if result is None:
            return None
        if isinstance(result, int) and not isinstance(result, bool) and result >= 1:
            return result
        logger.warning(
            "Evolved workflow hook role_conversation_reset_tokens failed: invalid limit {!r}",
            result,
        )
        return super().role_conversation_reset_tokens(role_name, continuous=continuous)

    def effective_watchdog_interval_seconds(
        self,
        interval_seconds: int | None,
        *,
        time_budget: float | None = None,
    ) -> float:
        """Delegate Watchdog audit cadence live to `self.evolved_workflow_cls` with >=60s floor."""
        result = self.invoke_evolved_hook(
            "effective_watchdog_interval_seconds",
            super().effective_watchdog_interval_seconds,
            interval_seconds,
            propagate_value_error=False,
            time_budget=time_budget,
        )
        if (
            not isinstance(result, bool)
            and isinstance(result, (int, float))
            and math.isfinite(result)
            and result >= 60.0
        ):
            return float(result)
        logger.warning(
            "Evolved workflow hook effective_watchdog_interval_seconds failed: invalid interval {!r}",
            result,
        )
        return super().effective_watchdog_interval_seconds(
            interval_seconds, time_budget=time_budget
        )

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

    def validate_conclusion_submission(
        self,
        item: ExplorationItem,
        *,
        action: NextAction,
        analysis_summary: str,
        adopted_conditions: Sequence[str],
        publish: bool,
        conclusion_markdown: str | None = None,
    ) -> None:
        """Delegate conclusion/retry/adoption validation live to `self.evolved_workflow_cls`."""
        self.invoke_evolved_hook(
            "validate_conclusion_submission",
            super().validate_conclusion_submission,
            item,
            action=action,
            analysis_summary=analysis_summary,
            adopted_conditions=adopted_conditions,
            publish=publish,
            conclusion_markdown=conclusion_markdown,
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
            propagate_value_error=False,
            evaluation_mode=evaluation_mode,
            had_checker_feedback=had_checker_feedback,
        )
        return bool(result)

    def mount_evolved_package(self, manifest: MetaWorkflowManifest) -> None:
        """Hot-mount the committed `revisions/vK/` (or seeded `v0/`) snapshot onto Layer 1."""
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
        self.refresh_live_layer1_role_tools()
        self.request_report_refresh()
        logger.info(
            "Mounted evolved workflow {} v{} ({})",
            manifest.workflow_slug,
            manifest.revision,
            self.meta_store.workflow_file_spec(manifest),
        )

    async def sync_live_team_roles(self) -> None:
        """Hot-apply evolved `effective_team_roles` onto `AgentScheduler` and wake Layer-1 pools."""
        current_rev = self.task.current_task
        if current_rev is None:
            return
        prior_quota_event = self.agent_scheduler.quota_changed
        effective_roles = self.effective_team_roles(
            current_rev.task_submission.agent_team.roles
        )
        async with self.agent_scheduler.role_quota_update(effective_roles):
            pass
        if self.agent_scheduler.quota_changed is prior_quota_event:
            # Wake schedule-sensitive loops (`run_watchdog_subflow`) even when quotas stay constant
            # so hot-mounted `effective_watchdog_interval_seconds` overrides apply without delay.
            prior_quota_event.set()
            self.agent_scheduler.quota_changed = asyncio.Event()
        if hasattr(self, "experiments"):
            self.experiments.request_team_update(None, current_rev)
        if self.checker_pool is not None:
            await self.checker_pool.reconcile_idle_members()
        if hasattr(self, "exploration"):
            self.exploration.publish_explorer_slots()
            self.exploration.wake_dispatcher()

    async def apply_evolved_revision(
        self,
        manifest: MetaWorkflowManifest,
        submission: WorkflowEvolutionSubmission,
    ) -> None:
        """Hot-mount `manifest` and synchronize evolved team architecture, tools, and prompts live."""
        _ = submission
        self.mount_evolved_package(manifest)
        await self.sync_live_team_roles()

    def refresh_live_layer1_role_tools(self) -> None:
        """Hot-sync evolved `extra_role_tools` onto all active and dormant Layer-1 members."""
        for member in (*self.agent_scheduler.active_agents, *self.agent_scheduler.dormant_agents):
            if isinstance(member, (MetaArchitectAgent, MetaCheckerAgent)):
                continue
            member.sync_extra_role_tools(self.extra_role_tools(member))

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


def normalize_evolved_team_roles(
    raw_roles: object,
    *,
    allowed_roles: Mapping[str, type[BaseAgent]],
    exploration_roles: Sequence[type[BaseAgent]],
) -> dict[str, list[AgentAllocation]]:
    """Validate and normalize a Layer-1 `effective_team_roles` mapping returned by evolved Python."""
    if not isinstance(raw_roles, Mapping):
        raise TypeError(
            f"effective_team_roles must return a Mapping[str, Sequence[AgentAllocation]], got {type(raw_roles).__name__}."
        )
    normalized: dict[str, list[AgentAllocation]] = {}
    for role_name, raw_allocs in raw_roles.items():
        if not isinstance(role_name, str) or role_name == CoordinatorAgent.role_name:
            continue
        if role_name in (MetaArchitectAgent.role_name, MetaCheckerAgent.role_name):
            continue
        if role_name not in allowed_roles:
            valid = ", ".join(
                sorted(k for k in allowed_roles if k != CoordinatorAgent.role_name)
            )
            raise ValueError(
                f"Unknown Layer-1 role {role_name!r} in effective_team_roles (valid: {valid})."
            )
        if isinstance(raw_allocs, (str, bytes)) or not isinstance(raw_allocs, Sequence):
            raise TypeError(
                f"effective_team_roles[{role_name!r}] must be a Sequence[AgentAllocation]."
            )
        parsed_list: list[AgentAllocation] = []
        for item in raw_allocs:
            if isinstance(item, AgentAllocation):
                parsed_list.append(item)
            elif isinstance(item, Mapping):
                parsed_list.append(AgentAllocation.model_validate(dict(item)))
            else:
                raise TypeError(
                    f"Invalid allocation {item!r} in effective_team_roles[{role_name!r}]."
                )
        normalized[role_name] = parsed_list

    for req_role in exploration_roles:
        allocs = normalized.get(req_role.role_name, ())
        if not any(a.quota == "unlimited" or a.quota > 0 for a in allocs):
            raise ValueError(
                f"effective_team_roles must retain nonzero quota for {req_role.role_name!r}."
            )
    return normalized
