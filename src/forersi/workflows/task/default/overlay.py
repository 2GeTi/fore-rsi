# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner `.workflow-switch` overlay compiler, lifecycle controller, and `<1ms` fault rollback.

Owns both compile-time validation of candidate workflow package directories and all live runtime
overlay state (`active_overlay`, `node_overlays`, fallback stack, rollback registry, team resync)
for `TaskDefaultWorkflow`:

    candidate_dir/workflow.py
        --> compile_workflow_overlay() + lineage, hot-switch override & Jinja2 AST checks
        --> bind shared-state delegate (`delegate.__dict__ = host_workflow.__dict__`)
        --> pin in-flight exploration nodes to prior overlay & push onto fallback stack (max 3)
        --> mount active_overlay, refresh knowledge/skills/tools, write active_workflow.json
        --> sync_live_team() across AgentScheduler & attached sidecars
        --> [on subsequent hook/template fault]: rollback() in <1ms & evict faulty dynamic package
"""

from __future__ import annotations

import asyncio
import json
import traceback
import weakref
from collections import deque
from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from jinja2 import TemplateError
from jinja2 import meta as jinja_meta
from jinja2 import nodes as jinja_nodes
from loguru import logger
from mcp.server.mcpserver.exceptions import ToolError

from forersi.config import WorkflowConfig
from forersi.sessions.location import (
    PORTABLE_ACTIVE_WORKFLOW_DIR_NAME,
    PORTABLE_WORKFLOW_DIR_NAME,
    rebase_session_internal_path,
    resolve_archived_workflow_source,
    resolve_local_workflow_spec_dir,
)
from forersi.sessions.snapshots import snapshot_active_workflow_overlay
from forersi.utils.paths import remove_directory_tree, write_private_text
from forersi.utils.prompt_renderer import (
    build_prompt_environment,
    invalidate_prompt_template_snapshots,
    render_prompt_from_dirs,
)
from forersi.workflow_runtimes.base_workflow import BaseWorkflow
from forersi.workflow_runtimes.exploration_pool import ACTIVE_EXPLORATION_STATUSES
from forersi.workflow_runtimes.knowledge.resolver import (
    ResolvedKnowledge,
    resolve_knowledge_specs,
    snapshot_session_knowledge,
)
from forersi.workflow_runtimes.knowledge.skills import (
    ResolvedSkill,
    resolve_skill_specs,
    snapshot_session_skills,
)
from forersi.workflow_runtimes.knowledge.store import (
    KNOWLEDGE_DIR_NAME,
    validate_knowledge_tree,
)
from forersi.workflow_runtimes.runtime.agent_scheduler import AgentAllocation
from forersi.workflow_runtimes.runtime.loader import (
    BUILTIN_WORKFLOWS_ROOT,
    append_workflow_transition_history,
    archive_prior_session_workflow,
    evict_dynamic_workflow_package,
    load_workflow_class_from_directory,
)
from forersi.workflow_runtimes.runtime.run_settlement import drain_tasks_uncancelled
from forersi.workflow_runtimes.runtime.workflow_runner import WorkflowRunner
from forersi.workflow_runtimes.types import WorkflowValidationError
from forersi.workflows.sidecar.checker import PROMPTS_DIR as SIDECAR_CHECKER_PROMPTS_DIR
from forersi.workflows.sidecar.knowledge.live import (
    COMMON_PROMPTS_DIR as SIDECAR_KNOWLEDGE_COMMON_PROMPTS_DIR,
)
from forersi.workflows.sidecar.knowledge.live import (
    PROMPTS_DIR as SIDECAR_KNOWLEDGE_LIVE_PROMPTS_DIR,
)
from forersi.workflows.sidecar.watchdog import PROMPTS_DIR as SIDECAR_WATCHDOG_PROMPTS_DIR

from . import PROMPTS_DIR

if TYPE_CHECKING:
    from .workflow import TaskDefaultWorkflow

__all__ = [
    "ACTIVE_WORKFLOW_STATE_NAME",
    "HOT_SWITCH_INCOMPATIBLE_OVERRIDES",
    "OVERLAY_HOOK_RUNTIME_ERRORS",
    "WORKFLOW_SWITCH_REQUEST_NAME",
    "WorkflowOverlay",
    "WorkflowOverlayController",
    "WorkflowValidationError",
    "compile_workflow_overlay",
    "find_hot_switch_incompatible_overrides",
    "normalize_team_role_allocations",
    "write_active_workflow_state",
]

WORKFLOW_SWITCH_REQUEST_NAME = ".workflow-switch"
ACTIVE_WORKFLOW_STATE_NAME = "active_workflow.json"
_MAX_OVERLAY_FALLBACK_STACK = 3
HOT_SWITCH_INCOMPATIBLE_OVERRIDES: tuple[str, ...] = (
    "__init__",
    "agent_roles",
    "extra_subflow_workers",
)
OVERLAY_HOOK_RUNTIME_ERRORS = (
    ArithmeticError,
    AttributeError,
    LookupError,
    OSError,
    RuntimeError,
    TypeError,
    ValueError,
)
_OVERLAY_COMPILE_ERRORS = (
    ImportError,
    OSError,
    RuntimeError,
    SyntaxError,
    TemplateError,
    TypeError,
    ValueError,
)


@dataclass(frozen=True, slots=True)
class WorkflowOverlay:
    """Isolated candidate workflow directory hot-mounted onto a live `TaskDefaultWorkflow` session."""

    package_dir: Path
    workflow_cls: type[TaskDefaultWorkflow]
    delegate: TaskDefaultWorkflow
    prompts_dirs: tuple[Path, ...]
    knowledge_dirs: tuple[Path, ...]
    resolved_extra_knowledge: tuple[ResolvedKnowledge, ...] = ()
    resolved_extra_skills: tuple[ResolvedSkill, ...] = ()


class WorkflowOverlayController:
    """Single owner of live `.workflow-switch` state, node pins, dynamic package eviction, and `<1ms` rollback.

    Because `compile_workflow_overlay` binds `delegate.__dict__ = host_workflow.__dict__`, methods
    that resolve or dispatch overlays accept `caller` and compare `caller is self._workflow` so
    `super()` calls executed on a delegate never recurse back into the overlay.
    """

    def __init__(self, workflow: TaskDefaultWorkflow) -> None:
        self._workflow = workflow
        self._base_cls: type[TaskDefaultWorkflow] = _resolve_task_default_base_cls(type(workflow))
        self.base_prompts_dirs: tuple[Path, ...] = tuple(
            dict.fromkeys(
                Path(p).resolve()
                for cls in type(workflow).__mro__
                if issubclass(cls, self._base_cls)
                for p in getattr(cls, "prompts_dirs", ())
            )
        ) or (PROMPTS_DIR.resolve(),)
        self.base_knowledge_roots: tuple[Path, ...] = tuple(
            Path(p).resolve() for p in getattr(workflow, "knowledge_dirs", ())
        )
        self.active_overlay: WorkflowOverlay | None = None
        self.node_overlays: dict[str, WorkflowOverlay | None] = {}
        self._fallback_stack: list[WorkflowOverlay] = []
        self._rolled_back: weakref.WeakSet[type[TaskDefaultWorkflow]] = weakref.WeakSet()
        self._syncing_team: bool = False
        self._resync_task: asyncio.Task[None] | None = None

    # ------------------------------------------------------------------
    # Read-only path, dispatch, and pin queries
    # ------------------------------------------------------------------

    @staticmethod
    def switch_request_path(session_directory: Path) -> Path:
        """Return `<session>/runtime/.workflow-switch`."""
        return WorkflowRunner.runtime_directory(session_directory) / WORKFLOW_SWITCH_REQUEST_NAME

    def active_state_path(self) -> Path:
        """Return `<session>/runtime/active_workflow.json`."""
        return (
            WorkflowRunner.runtime_directory(self._workflow.session_directory)
            / ACTIVE_WORKFLOW_STATE_NAME
        )

    def dispatch(
        self,
        caller: TaskDefaultWorkflow,
        overlay: WorkflowOverlay | None,
    ) -> WorkflowOverlay | None:
        """Return `overlay` on the host workflow, or `None` inside `super()` delegate calls."""
        if (
            overlay is None
            or caller is not self._workflow
            or overlay.workflow_cls in self._rolled_back
        ):
            return None
        return overlay

    def for_node(
        self,
        caller: TaskDefaultWorkflow,
        exploration_id: str | None,
    ) -> WorkflowOverlay | None:
        """Return pinned `WorkflowOverlay` for `exploration_id`, or `self.active_overlay`."""
        if caller is not self._workflow:
            return None
        if exploration_id and exploration_id in self.node_overlays:
            pinned = self.node_overlays[exploration_id]
            if pinned is None:
                return None
            if pinned.workflow_cls not in self._rolled_back:
                return pinned
        return self.dispatch(caller, self.active_overlay)

    def launch_workflow_package_dir(self) -> Path | None:
        """Return the resolved launch workflow directory when started from a directory workflow."""
        wf = self._workflow
        if wf.workflow_package_dir is not None:
            resolved = Path(wf.workflow_package_dir).expanduser().resolve()
            if resolved.is_dir():
                return resolved
        raw_cfg_spec = str(wf.config.workflow_name).strip()
        if (
            raw_cfg_spec
            and raw_cfg_spec != wf.workflow_name
            and (local_dir := resolve_local_workflow_spec_dir(raw_cfg_spec)) is not None
        ):
            return local_dir.resolve()
        record_file = wf.runtime_directory / WorkflowConfig.SESSION_RECORD_NAME
        if record_file.is_file():
            with suppress(OSError, UnicodeError, json.JSONDecodeError):
                rec = json.loads(record_file.read_text(encoding="utf-8"))
                if isinstance(rec, Mapping):
                    raw_spec = str(rec.get("workflow_spec") or "").strip()
                    if raw_spec and raw_spec != wf.workflow_name:
                        rebased = rebase_session_internal_path(raw_spec, wf.session_directory)
                        if (saved_dir := resolve_local_workflow_spec_dir(rebased)) is not None:
                            return saved_dir.resolve()
        return None

    def host_workflow_spec_value(self) -> str:
        """Return the canonical root workflow spec (`<dir>` for directory launches, else `workflow_name`)."""
        launch_dir = self.launch_workflow_package_dir()
        if launch_dir is not None and launch_dir.name != PORTABLE_WORKFLOW_DIR_NAME:
            return str(launch_dir)
        return str(self._workflow.config.workflow_name)

    def active_source(self, caller: TaskDefaultWorkflow) -> str:
        """Return active workflow spec or mounted overlay path governing newly created nodes."""
        overlay = self.dispatch(caller, self.active_overlay)
        return str(overlay.package_dir) if overlay is not None else self.host_workflow_spec_value()

    def active_prompts_dirs(self, caller: TaskDefaultWorkflow) -> tuple[Path, ...]:
        """Return active prompt directories (overlay-first when mounted)."""
        overlay = self.dispatch(caller, self.active_overlay)
        return (
            overlay.prompts_dirs
            if overlay is not None
            else tuple(Path(p).resolve() for p in self._workflow.prompts_dirs)
        )

    # ------------------------------------------------------------------
    # Live activation, resume restoration, pin pruning, and `<1ms` rollback
    # ------------------------------------------------------------------

    def refresh_base_knowledge_roots(self) -> None:
        """Sync `base_knowledge_roots` from the host workflow's effective session knowledge."""
        self.base_knowledge_roots = self._workflow.effective_knowledge_roots() or tuple(
            Path(p).resolve() for p in self._workflow.knowledge_dirs
        )

    def restore_active_overlay(self) -> None:
        """Restore `active_overlay` (and prior fallback entry) from `<session>/runtime/active_workflow.json`."""
        state_path = self.active_state_path()
        if not state_path.is_file():
            return
        try:
            payload = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            return
        if not isinstance(payload, Mapping):
            return

        status = str(payload.get("status") or "").strip()
        if status == "active":
            raw_target = str(payload.get("workflow_dir") or "").strip()
        elif status in ("rolled_back", "rejected"):
            raw_target = str(payload.get("fallback_dir") or "").strip()
        else:
            return
        if not raw_target:
            return

        wf = self._workflow
        saved_host_spec = str(payload.get("host_workflow_spec") or "").strip()
        current_host_spec = self.host_workflow_spec_value().strip()
        launch_dir = self.launch_workflow_package_dir() or resolve_local_workflow_spec_dir(
            current_host_spec
        )
        saved_host_dir = (
            resolve_local_workflow_spec_dir(
                rebase_session_internal_path(saved_host_spec, wf.session_directory)
            )
            if saved_host_spec
            else None
        )
        is_portable_launch = (
            launch_dir is not None and launch_dir.name == PORTABLE_WORKFLOW_DIR_NAME
        )
        saved_record_spec = ""
        record_file = wf.runtime_directory / WorkflowConfig.SESSION_RECORD_NAME
        if record_file.is_file():
            with suppress(OSError, UnicodeError, json.JSONDecodeError):
                rec = json.loads(record_file.read_text(encoding="utf-8"))
                if isinstance(rec, Mapping):
                    saved_record_spec = str(rec.get("workflow_spec") or "").strip()
        is_default_builtin_config = (
            current_host_spec == wf.workflow_name and saved_record_spec == saved_host_spec
        )
        if (
            saved_host_spec
            and current_host_spec != saved_host_spec
            and not is_portable_launch
            and not is_default_builtin_config
            and (
                launch_dir is None
                or saved_host_dir is None
                or launch_dir.resolve() != saved_host_dir.resolve()
            )
        ):
            return

        target_dir = _resolve_saved_overlay_directory(
            wf.session_directory,
            raw_target,
            allow_portable_active=(status == "active"),
        )
        if target_dir is None or (
            launch_dir is not None and target_dir.resolve() == launch_dir.resolve()
        ):
            return

        try:
            overlay = compile_workflow_overlay(wf, target_dir.resolve())
        except _OVERLAY_COMPILE_ERRORS as error:
            logger.warning(
                "Skipping unresolvable saved active workflow overlay {}: {}",
                target_dir,
                error,
            )
            return

        if status == "active":
            raw_prev = str(payload.get("previous_workflow_dir") or "").strip()
            if raw_prev:
                prev_dir = _resolve_saved_overlay_directory(
                    wf.session_directory,
                    raw_prev,
                    allow_portable_active=False,
                )
                if (
                    prev_dir is not None
                    and prev_dir.resolve() != overlay.package_dir
                    and (launch_dir is None or prev_dir.resolve() != launch_dir.resolve())
                ):
                    with suppress(*_OVERLAY_COMPILE_ERRORS):
                        self._fallback_stack.append(
                            compile_workflow_overlay(wf, prev_dir.resolve())
                        )

        self._snapshot_overlay_packages(overlay)
        self.active_overlay = overlay
        self.apply_active_assets()

    def restore_pinned_node_overlays(self) -> None:
        """Reconstruct `node_overlays` from `ExplorationItem.workflow_source` on resume."""
        wf = self._workflow
        current_source = self.active_source(wf)
        launch_dir = self.launch_workflow_package_dir()
        root_source = self.host_workflow_spec_value()
        root_sources = {root_source, str(wf.config.workflow_name)}
        if launch_dir is not None:
            root_sources.add(str(launch_dir))
            root_sources.add(str(launch_dir / "workflow.py"))
        cached_by_dir: dict[Path, WorkflowOverlay] = {}
        for item in wf.exploration_pool.list():
            eid = item.exploration_id
            src = item.workflow_source
            if not eid or item.status not in ACTIVE_EXPLORATION_STATUSES:
                continue
            if not src or src == current_source:
                continue
            if src in root_sources:
                self.node_overlays[eid] = None
                continue
            src_path = Path(rebase_session_internal_path(src, wf.session_directory)).expanduser()
            if src_path.is_file() and src_path.name == "workflow.py":
                src_path = src_path.parent
            if not src_path.is_dir():
                archived = resolve_archived_workflow_source(wf.session_directory, src)
                if archived is None:
                    continue
                src_path = archived
            resolved = src_path.resolve()
            if launch_dir is not None and resolved == launch_dir:
                self.node_overlays[eid] = None
                continue
            if resolved not in cached_by_dir:
                try:
                    cached_by_dir[resolved] = compile_workflow_overlay(wf, resolved)
                except _OVERLAY_COMPILE_ERRORS as error:
                    logger.warning(
                        "Skipping unresolvable pinned node overlay {} for #{}: {}",
                        resolved,
                        eid,
                        error,
                    )
            if resolved in cached_by_dir:
                self.node_overlays[eid] = cached_by_dir[resolved]

    def pin_node(self, exploration_id: str) -> None:
        """Pin the active workflow overlay onto `exploration_id` so in-flight rules stay consistent."""
        self.prune_settled_pins()
        if exploration_id:
            self.node_overlays.setdefault(exploration_id, self.active_overlay)

    def prune_settled_pins(self) -> None:
        """Drop settled node pins and evict unused dynamic overlays."""
        if not self.node_overlays:
            return
        pool = self._workflow.exploration_pool
        dropped_list: list[WorkflowOverlay] = []
        for eid in tuple(self.node_overlays):
            try:
                settled = pool.get(eid).status not in ACTIVE_EXPLORATION_STATUSES
            except FileNotFoundError:
                settled = True
            if settled and (dropped := self.node_overlays.pop(eid, None)) is not None:
                dropped_list.append(dropped)
        for dropped in dropped_list:
            self.evict_if_unused(dropped)

    def evict_if_unused(self, overlay: WorkflowOverlay | None) -> None:
        """Evict `overlay`'s dynamic `sys.modules` entry once unreferenced."""
        if overlay is None:
            return
        referenced: set[type[TaskDefaultWorkflow]] = set()
        if self.active_overlay is not None:
            referenced.add(self.active_overlay.workflow_cls)
        for stacked in self._fallback_stack:
            referenced.add(stacked.workflow_cls)
        for pinned in self.node_overlays.values():
            if pinned is not None:
                referenced.add(pinned.workflow_cls)
        if overlay.workflow_cls not in referenced:
            evict_dynamic_workflow_package(
                overlay.workflow_cls,
                force=False,
                ignore_referrers=(overlay, overlay.delegate),
            )

    async def activate_directory(self, candidate_dir: Path) -> WorkflowOverlay:
        """Hot-switch this live session to `candidate_dir` while pinning in-flight nodes.

        Called by `TaskDefaultWorkflow.activate_workflow_directory` and `watch_switches`.

        Hot-switch & rollback flow:
            compile_workflow_overlay(candidate_dir)
                --> archive prior workflow snapshot + pin in-flight nodes to prior overlay
                --> push prior active_overlay onto fallback stack (max 3) & mount new overlay
                --> apply_active_assets() + write active_workflow.json + sync_live_team()
                --> [on subsequent hook/template fault]: rollback() in <1ms to fallback stack
        """
        wf = self._workflow
        overlay = await asyncio.to_thread(compile_workflow_overlay, wf, candidate_dir)
        if overlay.resolved_extra_knowledge or overlay.resolved_extra_skills:
            await asyncio.to_thread(self._snapshot_overlay_packages, overlay)
        switched_at = round(wf.task.elapsed_seconds, 3)
        with suppress(OSError):
            await asyncio.to_thread(
                archive_prior_session_workflow,
                wf.session_directory,
                overlay.package_dir,
                action="hot_switch",
                switched_at_elapsed_seconds=switched_at,
            )
        for item in wf.exploration_pool.list():
            if item.exploration_id and item.status in ACTIVE_EXPLORATION_STATUSES:
                self.pin_node(item.exploration_id)

        launch_dir = self.launch_workflow_package_dir()
        host_spec = self.host_workflow_spec_value()
        if self.active_overlay is not None:
            previous_dir = (
                self.active_overlay.package_dir
                if self.active_overlay.package_dir != overlay.package_dir
                else None
            )
        elif launch_dir is not None and launch_dir != overlay.package_dir:
            previous_dir = launch_dir
        else:
            previous_dir = None
        if (
            self.active_overlay is not None
            and self.active_overlay.package_dir != overlay.package_dir
        ):
            self._fallback_stack.append(self.active_overlay)
            while len(self._fallback_stack) > _MAX_OVERLAY_FALLBACK_STACK:
                dropped = self._fallback_stack.pop(0)
                self.evict_if_unused(dropped)
        self.active_overlay = overlay
        self.apply_active_assets()
        if not wf.storage_abandoned:
            await asyncio.to_thread(
                write_active_workflow_state,
                wf.session_directory,
                host_workflow_spec=host_spec,
                status="active",
                workflow_dir=overlay.package_dir,
                class_name=overlay.workflow_cls.__name__,
                previous_dir=previous_dir,
                switched_at_elapsed_seconds=switched_at,
            )
        await self.sync_live_team()
        return overlay

    async def watch_switches(self) -> None:
        """Watch `<session>/runtime/.workflow-switch` for live workflow directory hot-switches."""
        wf = self._workflow
        request_file = self.switch_request_path(wf.session_directory)
        while not wf.shutting_down:
            if request_file.is_file():
                raw_target = ""
                try:
                    raw_target = request_file.read_text(encoding="utf-8", errors="replace").strip()
                except OSError:
                    raw_target = ""
                finally:
                    request_file.unlink(missing_ok=True)
                if raw_target:
                    try:
                        await self.activate_directory(Path(raw_target))
                    except _OVERLAY_COMPILE_ERRORS as error:
                        logger.warning("Rejected live workflow switch to {}: {}", raw_target, error)
                        if not wf.storage_abandoned:
                            err_tb = traceback.format_exc()
                            await asyncio.to_thread(
                                write_active_workflow_state,
                                wf.session_directory,
                                host_workflow_spec=self.host_workflow_spec_value(),
                                status="rejected",
                                workflow_dir=Path(raw_target).expanduser(),
                                fallback_dir=(
                                    self.active_overlay.package_dir
                                    if self.active_overlay is not None
                                    else self.launch_workflow_package_dir()
                                ),
                                error=err_tb,
                                switched_at_elapsed_seconds=wf.task.elapsed_seconds,
                            )
            await asyncio.sleep(WorkflowConfig.STOP_POLL_INTERVAL_SECONDS)

    def apply_active_assets(self) -> None:
        """Sync `knowledge_store.package_roots`, `explorer_quota_cap`, extra tools, and system prompts."""
        wf = self._workflow
        overlay = self.active_overlay
        if overlay is None:
            wf.knowledge_store.package_roots = self.base_knowledge_roots
            cap = type(wf).explorer_quota_cap
        else:
            wf.knowledge_store.package_roots = tuple(
                dict.fromkeys((*overlay.knowledge_dirs, *self.base_knowledge_roots))
            )
            raw_cap = getattr(overlay.workflow_cls, "explorer_quota_cap", None)
            cap = (
                raw_cap
                if isinstance(raw_cap, int) and not isinstance(raw_cap, bool) and raw_cap >= 1
                else None
            )
        wf.explorer_quota_cap = cap
        for member in (
            *tuple(wf.agent_scheduler.active_agents),
            *tuple(wf.agent_scheduler.dormant_agents),
        ):
            member.agent_runtime.skill_directories = member.mounted_skill_directories()
            member.sync_extra_role_tools(wf.extra_role_tools(member))
            bound_slot = getattr(member, "bound_slot", None)
            if member.role_name == "Experimenter" or (
                member.role_name == "Explorer"
                and (bound_slot is None or bound_slot.active_item_id is None)
            ):
                member.refresh_system_prompt()
        wf.explorers.wake_all()

    async def sync_live_team(self) -> None:
        """Re-apply `effective_team_roles` onto `AgentScheduler` and sidecars after hot-switch."""
        wf = self._workflow
        current_rev = wf.task.current_task
        if current_rev is None or self._syncing_team:
            return
        self._syncing_team = True
        try:
            team = current_rev.task_submission.agent_team
            effective_roles = await wf.with_standby_harness_allocations(
                wf.effective_team_roles(team.roles),
                constraints=current_rev.task_submission.constraints,
            )
            async with wf.agent_scheduler.role_quota_update(
                effective_roles,
                auto_compact_tokens=team.effective_auto_compact_tokens,
                elastic_slots=team.elastic_slots,
            ):
                pass
            await wf.checker_sidecar.ensure_ready_if_enabled(current_rev)
            wf.notify_knowledge_curation_progress()
            wf.ensure_worker_pool_capacity()
            wf.explorers.wake_all()
            wf.experiments.notify_queue()
        finally:
            self._syncing_team = False

    def rollback(
        self,
        failed_overlay: WorkflowOverlay,
        hook_name: str,
        error: BaseException,
    ) -> None:
        """Roll back a faulting `WorkflowOverlay` in `<1ms` to the previous healthy version."""
        _ = hook_name
        wf = self._workflow
        tb = "".join(traceback.format_exception(type(error), error, error.__traceback__))
        was_active = self.active_overlay is failed_overlay
        self._rolled_back.add(failed_overlay.workflow_cls)
        self._fallback_stack = [
            c for c in self._fallback_stack if c.workflow_cls is not failed_overlay.workflow_cls
        ]
        for nid in [
            eid
            for eid, pinned in self.node_overlays.items()
            if pinned is not None and pinned.workflow_cls is failed_overlay.workflow_cls
        ]:
            self.node_overlays.pop(nid, None)
        if was_active:
            next_overlay: WorkflowOverlay | None = None
            while self._fallback_stack:
                cand = self._fallback_stack.pop()
                if cand.workflow_cls not in self._rolled_back:
                    next_overlay = cand
                    break
            self.active_overlay = next_overlay
            self.apply_active_assets()
            if not self._syncing_team and not wf.shutting_down and wf.task.current_task:
                with suppress(RuntimeError):
                    loop = asyncio.get_running_loop()
                    if self._resync_task is None or self._resync_task.done():
                        self._resync_task = loop.create_task(self.sync_live_team())
            fallback_target = (
                self.active_overlay.package_dir
                if self.active_overlay is not None
                else self.launch_workflow_package_dir()
            )
            host_spec = self.host_workflow_spec_value()
            switched_at = round(wf.task.elapsed_seconds, 3)
            with suppress(OSError):
                append_workflow_transition_history(
                    wf.session_directory,
                    action="rollback",
                    previous_workflow_spec=str(failed_overlay.package_dir),
                    next_workflow_spec=(str(fallback_target) if fallback_target else host_spec),
                    switched_at_elapsed_seconds=switched_at,
                )
            if not wf.storage_abandoned:
                write_active_workflow_state(
                    wf.session_directory,
                    host_workflow_spec=host_spec,
                    status="rolled_back",
                    workflow_dir=failed_overlay.package_dir,
                    class_name=failed_overlay.workflow_cls.__name__,
                    fallback_dir=fallback_target,
                    error=tb,
                    switched_at_elapsed_seconds=switched_at,
                    snapshot_portable=(self.active_overlay is not None),
                )
                if self.active_overlay is None:
                    portable_active_dir = wf.runtime_directory / PORTABLE_ACTIVE_WORKFLOW_DIR_NAME
                    if portable_active_dir.exists():
                        remove_directory_tree(portable_active_dir, ignore_errors=True)
        evict_dynamic_workflow_package(failed_overlay.workflow_cls, force=True)

    def invoke_hook(
        self,
        caller: TaskDefaultWorkflow,
        hook_name: str,
        default_fn: Callable[..., Any],
        *args: object,
        overlay: WorkflowOverlay | None = None,
        allow_validation_rejection: bool = False,
        **kwargs: object,
    ) -> Any:
        """Invoke `hook_name` on `overlay`, rolling back in `<1ms` on unhandled runtime errors.

        Intentional validation rejections raised as `WorkflowValidationError` (or `ToolError`) from
        `validate_*` hooks (`allow_validation_rejection=True`) propagate to the calling MCP tool;
        accidental `ValueError` exceptions (`json.JSONDecodeError`, `pydantic.ValidationError`, parse
        faults) and `OVERLAY_HOOK_RUNTIME_ERRORS` trigger `<1ms` `rollback`.
        """
        target = self.dispatch(caller, self.active_overlay if overlay is None else overlay)
        if target is None:
            return default_fn(*args, **kwargs)
        candidate_fn = getattr(target.workflow_cls, hook_name, None)
        root_fn = getattr(type(caller), hook_name, None)
        base_fn = getattr(self._base_cls, hook_name, None)
        if not callable(candidate_fn) or candidate_fn is root_fn or candidate_fn is base_fn:
            return default_fn(*args, **kwargs)
        try:
            return candidate_fn(target.delegate, *args, **kwargs)
        except (WorkflowValidationError, ToolError) as error:
            if allow_validation_rejection:
                raise
            self.rollback(target, hook_name, error)
        except OVERLAY_HOOK_RUNTIME_ERRORS as error:
            if allow_validation_rejection and _is_workflow_validation_error(error):
                raise
            self.rollback(target, hook_name, error)
        return default_fn(*args, **kwargs)

    async def close(self) -> None:
        """Cancel and drain any in-flight overlay team resync task during workflow teardown."""
        if self._resync_task is not None and not self._resync_task.done():
            await drain_tasks_uncancelled((self._resync_task,), cancel=True)
        self._resync_task = None

    def _snapshot_overlay_packages(self, overlay: WorkflowOverlay) -> None:
        """Materialize pre-resolved overlay `knowledge` and `skills` into session snapshots."""
        wf = self._workflow
        if overlay.resolved_extra_knowledge:
            wf.session_knowledge = snapshot_session_knowledge(
                wf.session_directory,
                overlay.resolved_extra_knowledge,
                additive=True,
            )
            wf.sync_scheduler_available_knowledge()
            self.base_knowledge_roots = wf.effective_knowledge_roots() or self.base_knowledge_roots
        if overlay.resolved_extra_skills:
            wf.session_skills = snapshot_session_skills(
                wf.session_directory,
                overlay.resolved_extra_skills,
                additive=True,
            )
            wf.sync_scheduler_available_skills()


def compile_workflow_overlay(
    host_workflow: TaskDefaultWorkflow,
    candidate_dir: Path,
) -> WorkflowOverlay:
    """Load, validate, and smoke-render `<candidate_dir>/workflow.py` into a `WorkflowOverlay`.

    Called by `WorkflowOverlayController.activate_directory`, `restore_active_overlay`, and
    `restore_pinned_node_overlays`. Returns an immutable `WorkflowOverlay` sharing
    `host_workflow.__dict__` without mutating live session state; raises `TypeError`, `ValueError`,
    `ImportError`, `SyntaxError`, `OSError`, or `TemplateError` before mount if any class contract
    or Jinja2 template link is invalid.
    """
    resolved_candidate = candidate_dir.expanduser().resolve()
    if not resolved_candidate.is_relative_to(BUILTIN_WORKFLOWS_ROOT):
        invalidate_prompt_template_snapshots((resolved_candidate,))
    loaded_cls = load_workflow_class_from_directory(resolved_candidate)
    base_cls = _resolve_task_default_base_cls(type(host_workflow))
    is_default_family = issubclass(loaded_cls, base_cls) or any(
        base.__name__ == "TaskDefaultWorkflow" and hasattr(base, "activate_workflow_directory")
        for base in loaded_cls.__mro__
    )
    if not is_default_family:
        raise TypeError(
            f"Candidate workflow {candidate_dir} ({loaded_cls.__name__}) must subclass TaskDefaultWorkflow."
        )
    if incompatible := find_hot_switch_incompatible_overrides(loaded_cls):
        raise TypeError(
            f"Candidate workflow {candidate_dir} overrides {incompatible} incompatible with live hot-switch."
        )

    workflow_type = cast("type[TaskDefaultWorkflow]", loaded_cls)
    delegate = object.__new__(workflow_type)
    delegate.__dict__ = host_workflow.__dict__
    resolved_dir = candidate_dir.expanduser().resolve()
    declared_skills = getattr(workflow_type, "skills", ())
    resolved_declared_skills = (
        resolve_skill_specs(declared_skills, working_directory=resolved_dir)
        if declared_skills
        else ()
    )
    declared_kbs = getattr(workflow_type, "knowledge", ())
    base_kbs = set(getattr(type(host_workflow), "knowledge", ()))
    extra_declared_kbs = tuple(kb for kb in declared_kbs if kb not in base_kbs)
    resolved_declared_kbs = (
        resolve_knowledge_specs(declared_kbs, working_directory=resolved_dir)
        if declared_kbs
        else ()
    )
    resolved_extra_kbs = (
        resolve_knowledge_specs(extra_declared_kbs, working_directory=resolved_dir)
        if extra_declared_kbs
        else ()
    )
    candidate_kb_root = resolved_dir / KNOWLEDGE_DIR_NAME
    if candidate_kb_root.is_dir():
        validate_knowledge_tree(candidate_kb_root)

    base_prompts_dirs = host_workflow.overlays.base_prompts_dirs
    base_knowledge_roots = host_workflow.overlays.base_knowledge_roots
    extra_prompts = tuple(
        Path(p).resolve()
        for p in getattr(workflow_type, "prompts_dirs", ())
        if Path(p).resolve() not in base_prompts_dirs
    )
    dynamic_extra_prompts = tuple(
        p for p in extra_prompts if not p.is_relative_to(BUILTIN_WORKFLOWS_ROOT)
    )
    if dynamic_extra_prompts:
        invalidate_prompt_template_snapshots(dynamic_extra_prompts)
    merged_prompts = tuple(dict.fromkeys((*extra_prompts, *base_prompts_dirs)))
    snap_sources = {
        Path(kb.source_directory).resolve()
        for kb in host_workflow.session_knowledge
        if kb.source_directory
    }
    extra_declared_sources = {kb.source_directory.resolve() for kb in resolved_extra_kbs}
    candidate_kb_candidates: list[Path] = []
    if candidate_kb_root.is_dir():
        candidate_kb_candidates.append(candidate_kb_root.resolve())
    candidate_kb_candidates.extend(
        Path(p).resolve()
        for p in getattr(workflow_type, "knowledge_dirs", ())
        if Path(p).resolve() not in extra_declared_sources
    )
    candidate_kb_candidates.extend(
        kb.source_directory.resolve()
        for kb in resolved_declared_kbs
        if kb.source_directory.resolve() not in extra_declared_sources
    )
    extra_kb = tuple(
        dict.fromkeys(
            p
            for p in candidate_kb_candidates
            if p not in base_knowledge_roots and p not in snap_sources
        )
    )
    merged_kb = tuple(dict.fromkeys((*extra_kb, *base_knowledge_roots)))
    overlay = WorkflowOverlay(
        package_dir=resolved_dir,
        workflow_cls=workflow_type,
        delegate=delegate,
        prompts_dirs=merged_prompts,
        knowledge_dirs=merged_kb,
        resolved_extra_knowledge=resolved_extra_kbs,
        resolved_extra_skills=resolved_declared_skills,
    )

    overlay_ctx = dict(host_workflow.extra_prompt_context())
    extra_fn = getattr(loaded_cls, "extra_prompt_context", None)
    base_extra_fn = getattr(base_cls, "extra_prompt_context", None)
    if callable(extra_fn) and extra_fn is not base_extra_fn:
        extra_map = extra_fn(delegate)
        if isinstance(extra_map, Mapping):
            overlay_ctx.update(extra_map)
    test_ctx = {
        **overlay_ctx,
        "role_name": "Coordinator",
        "workgroup_name": "checkers",
        "exploration_database": host_workflow.exploration_pool.database_path.resolve(),
        "shared_cache": host_workflow.shared_cache,
    }
    for tpl in ("common/system.j2", "explorer/system.j2", "experimenter/system.j2"):
        render_prompt_from_dirs(tpl, overlay.prompts_dirs, test_ctx)
    if (resolved_dir / "prompts" / "checker" / "system.j2").is_file():
        render_prompt_from_dirs(
            "checker/system.j2",
            (*overlay.prompts_dirs, SIDECAR_CHECKER_PROMPTS_DIR),
            test_ctx,
        )
    if (resolved_dir / "prompts" / "auditor" / "system.j2").is_file():
        render_prompt_from_dirs(
            "auditor/system.j2",
            (*overlay.prompts_dirs, SIDECAR_WATCHDOG_PROMPTS_DIR),
            test_ctx,
        )
    if (resolved_dir / "prompts" / "knowledge" / "system.j2").is_file():
        render_prompt_from_dirs(
            "knowledge/system.j2",
            (
                *overlay.prompts_dirs,
                SIDECAR_KNOWLEDGE_LIVE_PROMPTS_DIR,
                SIDECAR_KNOWLEDGE_COMMON_PROMPTS_DIR,
            ),
            test_ctx,
        )

    candidate_prompts_root = resolved_dir / "prompts"
    if candidate_prompts_root.is_dir():
        compile_env = build_prompt_environment(
            (
                *overlay.prompts_dirs,
                SIDECAR_CHECKER_PROMPTS_DIR,
                SIDECAR_WATCHDOG_PROMPTS_DIR,
                SIDECAR_KNOWLEDGE_LIVE_PROMPTS_DIR,
                SIDECAR_KNOWLEDGE_COMMON_PROMPTS_DIR,
            )
        )
        checked_refs: set[str] = set()
        pending_refs: deque[str] = deque()
        for tpl_path in sorted(candidate_prompts_root.rglob("*.j2")):
            if not tpl_path.is_file():
                continue
            rel_name = tpl_path.relative_to(candidate_prompts_root).as_posix()
            parsed_ast = compile_env.parse(tpl_path.read_text(encoding="utf-8"))
            _validate_overlay_template_filters_and_tests(
                parsed_ast,
                compile_env,
                template_name=rel_name,
            )
            compile_env.get_template(rel_name)
            checked_refs.add(rel_name)
            optional_inc = _collect_optional_include_templates(parsed_ast)
            for ref in jinja_meta.find_referenced_templates(parsed_ast):
                if (
                    isinstance(ref, str)
                    and ref
                    and ref not in optional_inc
                    and ref not in checked_refs
                ):
                    pending_refs.append(ref)
        while pending_refs:
            ref_name = pending_refs.popleft()
            if ref_name in checked_refs:
                continue
            checked_refs.add(ref_name)
            compile_env.get_template(ref_name)
    return overlay


def write_active_workflow_state(
    session_directory: Path,
    *,
    host_workflow_spec: str,
    status: Literal["active", "rolled_back", "rejected"],
    workflow_dir: Path,
    class_name: str = "",
    fallback_dir: Path | None = None,
    previous_dir: Path | None = None,
    error: str | None = None,
    switched_at_elapsed_seconds: float = 0.0,
    snapshot_portable: bool = True,
) -> None:
    """Atomically write `<session>/runtime/active_workflow.json` and snapshot active overlay files."""
    state_path = WorkflowRunner.runtime_directory(session_directory) / ACTIVE_WORKFLOW_STATE_NAME
    payload = {
        "status": status,
        "workflow_dir": str(workflow_dir),
        "class_name": class_name,
        "host_workflow_spec": host_workflow_spec,
        "fallback_dir": str(fallback_dir) if fallback_dir is not None else None,
        "previous_workflow_dir": str(previous_dir) if previous_dir is not None else None,
        "switched_at_elapsed_seconds": round(float(switched_at_elapsed_seconds), 3),
        "error": error,
    }
    try:
        write_private_text(state_path, json.dumps(payload, indent=2) + "\n")
        if snapshot_portable:
            snapshot_active_workflow_overlay(session_directory)
    except OSError as exc:
        logger.warning("Failed to persist active workflow state at {}: {}", state_path, exc)


def find_hot_switch_incompatible_overrides(workflow_class: type[BaseWorkflow]) -> list[str]:
    """Return structural class attributes overridden by candidate code that break `hot_switch` parity."""
    found: list[str] = []
    for cls in workflow_class.__mro__:
        if (
            cls is BaseWorkflow
            or cls is object
            or cls.__module__.startswith(("forersi.workflows.", "forersi.workflow_runtimes."))
        ):
            break
        for attr_name in HOT_SWITCH_INCOMPATIBLE_OVERRIDES:
            if attr_name in cls.__dict__ and attr_name not in found:
                found.append(attr_name)
    return found


def normalize_team_role_allocations(
    raw_roles: object,
    *,
    allowed_roles: Collection[str],
    required_role_names: Sequence[str],
    entry_role_name: str = "Coordinator",
) -> dict[str, list[AgentAllocation]]:
    """Validate and normalize a `Mapping[str, Sequence[AgentAllocation]]` from `effective_team_roles`."""
    if not isinstance(raw_roles, Mapping):
        raise TypeError(
            f"effective_team_roles must return a Mapping, got {type(raw_roles).__name__}."
        )
    normalized: dict[str, list[AgentAllocation]] = {}
    for role_name, raw_allocs in raw_roles.items():
        if not isinstance(role_name, str) or role_name == entry_role_name:
            continue
        if role_name not in allowed_roles:
            raise ValueError(f"Unknown role {role_name!r} in effective_team_roles.")
        if isinstance(raw_allocs, (str, bytes)) or not isinstance(raw_allocs, Sequence):
            raise TypeError(f"effective_team_roles[{role_name!r}] must be a Sequence.")
        normalized[role_name] = [
            item
            if isinstance(item, AgentAllocation)
            else AgentAllocation.model_validate(dict(item))
            for item in raw_allocs
        ]
    for req_role_name in required_role_names:
        allocs = normalized.get(req_role_name, ())
        if not any(a.quota == "unlimited" or a.quota > 0 for a in allocs):
            raise ValueError(
                f"effective_team_roles must retain nonzero quota for {req_role_name!r}."
            )
    return normalized


def _validate_overlay_template_filters_and_tests(
    parsed_ast: jinja_nodes.Template,
    compile_env: object,
    *,
    template_name: str,
) -> None:
    """Reject candidate `.j2` templates referencing unregistered Jinja2 filters or tests before mount."""
    env_filters = getattr(compile_env, "filters", {})
    env_tests = getattr(compile_env, "tests", {})
    for filter_node in parsed_ast.find_all(jinja_nodes.Filter):
        if filter_node.name not in env_filters:
            raise ValueError(
                f"Candidate template `{template_name}:{filter_node.lineno}` references unknown "
                f"Jinja2 filter `{filter_node.name}`."
            )
    for test_node in parsed_ast.find_all(jinja_nodes.Test):
        if test_node.name not in env_tests:
            raise ValueError(
                f"Candidate template `{template_name}:{test_node.lineno}` references unknown "
                f"Jinja2 test `{test_node.name}`."
            )


def _collect_optional_include_templates(parsed_ast: jinja_nodes.Template) -> set[str]:
    """Collect static template names marked `ignore missing` across `{% include %}` AST nodes."""
    optional_names: set[str] = set()
    for node in parsed_ast.find_all(jinja_nodes.Include):
        if not getattr(node, "ignore_missing", False):
            continue
        target = node.template
        if isinstance(target, jinja_nodes.Const) and isinstance(target.value, str):
            optional_names.add(target.value)
        elif isinstance(target, (jinja_nodes.List, jinja_nodes.Tuple)):
            for item in target.items:
                if isinstance(item, jinja_nodes.Const) and isinstance(item.value, str):
                    optional_names.add(item.value)
    return optional_names


def _is_workflow_validation_error(error: BaseException) -> bool:
    """Match canonical `WorkflowValidationError` plus legacy dynamic-package `WorkflowValidationError` subclasses."""
    return isinstance(error, WorkflowValidationError) or (
        isinstance(error, ValueError)
        and any(cls.__name__ == "WorkflowValidationError" for cls in type(error).__mro__)
    )


def _resolve_task_default_base_cls(
    workflow_cls: type[TaskDefaultWorkflow],
) -> type[TaskDefaultWorkflow]:
    """Find the `TaskDefaultWorkflow` class in `workflow_cls.__mro__` (safe across dynamic imports)."""
    return cast(
        "type[TaskDefaultWorkflow]",
        next(
            (
                cls
                for cls in workflow_cls.__mro__
                if cls.__name__ == "TaskDefaultWorkflow"
                and hasattr(cls, "activate_workflow_directory")
            ),
            workflow_cls,
        ),
    )


def _resolve_saved_overlay_directory(
    session_directory: Path,
    raw_target: str,
    *,
    allow_portable_active: bool,
) -> Path | None:
    """Resolve a saved `active_workflow.json` directory across local, portable, or archived snapshots."""
    rebased = rebase_session_internal_path(raw_target, session_directory)
    resolved_dir = resolve_local_workflow_spec_dir(rebased)
    if resolved_dir is not None:
        return resolved_dir
    if allow_portable_active:
        portable_active = (
            WorkflowRunner.runtime_directory(session_directory) / PORTABLE_ACTIVE_WORKFLOW_DIR_NAME
        )
        if (portable_active / "workflow.py").is_file():
            return portable_active.resolve()
    return resolve_archived_workflow_source(session_directory, raw_target)
