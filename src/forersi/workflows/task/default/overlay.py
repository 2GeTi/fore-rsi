# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner `.workflow-switch` overlay compiler, immutable snapshots, and `<1ms` fault rollback.

Owns compile-time validation, inner-owned immutable snapshotting, and all live runtime overlay
state (`active_overlay`, `node_overlays`, fallback stack, rollback registry, team resync) for
`TaskDefaultWorkflow`:

    candidate_dir/workflow.py
        --> materialize_immutable_overlay_snapshot() into `<session>/runtime/overlay_versions/<seq>-<slug>-<sha12>/`
        --> compile_workflow_overlay() + lineage, hot-switch override & Jinja2 AST checks
        --> bind isolated stateless policy delegate (`delegate.__dict__ = {"_overlay_host": host}`)
        --> materialize overlay-only knowledge & skills inside `<snapshot_dir>/.overlay_mounts/`
        --> pin in-flight exploration nodes to prior overlay & push onto fallback stack (max 3)
        --> mount active_overlay, refresh declarative mounts/tools/prompts, write active_workflow.json
        --> sync_live_team() across AgentScheduler & attached sidecars (generation-checked)
        --> [on subsequent hook/template fault or explicit rollback]: rollback in <1ms & evict
"""

from __future__ import annotations

import ast
import asyncio
import hashlib
import inspect
import json
import re
import sys
import tempfile
import textwrap
import traceback
import weakref
from collections import deque
from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import suppress
from contextvars import ContextVar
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
from forersi.utils.paths import (
    remove_directory_tree,
    replace_path,
    safe_expanduser,
    write_private_text,
)
from forersi.utils.prompt_renderer import (
    build_prompt_environment,
    invalidate_prompt_template_snapshots,
    render_prompt_from_dirs,
)
from forersi.workflow_runtimes.base_workflow import BaseWorkflow
from forersi.workflow_runtimes.exploration_pool import ACTIVE_EXPLORATION_STATUSES
from forersi.workflow_runtimes.knowledge.publication import validate_knowledge_tree
from forersi.workflow_runtimes.knowledge.resolver import (
    ResolvedKnowledge,
    SnapshottedKnowledge,
    load_snapshotted_session_knowledge,
    resolve_knowledge_specs,
    snapshot_session_knowledge,
)
from forersi.workflow_runtimes.knowledge.skills import (
    ResolvedSkill,
    SnapshottedSkill,
    load_snapshotted_session_skills,
    resolve_skill_specs,
    snapshot_session_skills,
)
from forersi.workflow_runtimes.knowledge.store import KNOWLEDGE_DIR_NAME
from forersi.workflow_runtimes.runtime.agent_scheduler import AgentAllocation
from forersi.workflow_runtimes.runtime.loader import (
    BUILTIN_WORKFLOWS_ROOT,
    append_workflow_transition_history,
    archive_prior_session_workflow,
    collect_workflow_files,
    copy_workflow_tree,
    evict_dynamic_workflow_package,
    load_workflow_class_from_directory,
)
from forersi.workflow_runtimes.runtime.run_settlement import drain_tasks_uncancelled
from forersi.workflow_runtimes.runtime.session_records import runtime_directory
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
    "BASE_VALIDATED_HOOK",
    "HOT_SWITCH_DELEGATED_CLASS_ATTRS",
    "HOT_SWITCH_DELEGATED_HOOKS",
    "HOT_SWITCH_INCOMPATIBLE_OVERRIDES",
    "MAX_RETAINED_OVERLAY_VERSIONS",
    "OVERLAY_HOOK_RUNTIME_ERRORS",
    "OVERLAY_MOUNTS_DIR_NAME",
    "OVERLAY_VERSIONS_DIR_NAME",
    "WORKFLOW_SWITCH_REQUEST_NAME",
    "WorkflowOverlay",
    "WorkflowOverlayController",
    "WorkflowSwitchRequest",
    "WorkflowValidationError",
    "compile_workflow_overlay",
    "effective_active_workflow_dir",
    "find_hot_switch_incompatible_overrides",
    "find_non_compositional_overlay_hooks",
    "materialize_immutable_overlay_snapshot",
    "merge_overlay_knowledge_mounts",
    "merge_overlay_skill_mounts",
    "normalize_team_role_allocations",
    "overlay_versions_root",
    "parse_workflow_switch_request",
    "write_active_workflow_state",
    "write_workflow_switch_request",
]

WORKFLOW_SWITCH_REQUEST_NAME = ".workflow-switch"
ACTIVE_WORKFLOW_STATE_NAME = "active_workflow.json"
OVERLAY_VERSIONS_DIR_NAME = "overlay_versions"
OVERLAY_MOUNTS_DIR_NAME = ".overlay_mounts"
_MAX_OVERLAY_FALLBACK_STACK = 3
MAX_RETAINED_OVERLAY_VERSIONS = 8
_OVERLAY_VERSION_SEQ_RE = re.compile(r"^(\d+)-")
BASE_VALIDATED_HOOK: ContextVar[str | None] = ContextVar(
    "_forersi_base_validated_hook",
    default=None,
)
HOT_SWITCH_DELEGATED_CLASS_ATTRS: tuple[str, ...] = (
    "workflow_name",
    "prompts_dirs",
    "skills",
    "knowledge",
    "knowledge_dirs",
    "explorer_quota_cap",
)
HOT_SWITCH_DELEGATED_HOOKS: tuple[str, ...] = (
    "compaction_reanchor_paths",
    "handoff_sections",
    "effective_team_roles",
    "extra_role_tools",
    "extra_prompt_context",
    "validate_direction_submission",
    "validate_exploration_submission",
    "validate_experiment_report",
    "validate_conclusion_submission",
)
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
class WorkflowSwitchRequest:
    """Explicit deploy vs rollback request persisted in `<session>/runtime/.workflow-switch`."""

    action: Literal["deploy", "rollback"]
    workflow_dir: Path
    revoked_workflow_dir: Path | None = None
    reason: str = ""


@dataclass(frozen=True, slots=True)
class WorkflowOverlay:
    """Isolated immutable workflow snapshot hot-mounted onto a live `TaskDefaultWorkflow` session."""

    package_dir: Path
    source_dir: Path
    workflow_cls: type[TaskDefaultWorkflow]
    delegate: TaskDefaultWorkflow
    prompts_dirs: tuple[Path, ...]
    knowledge_dirs: tuple[Path, ...]
    resolved_extra_knowledge: tuple[ResolvedKnowledge, ...] = ()
    resolved_extra_skills: tuple[ResolvedSkill, ...] = ()
    snapshotted_extra_knowledge: tuple[SnapshottedKnowledge, ...] = ()
    snapshotted_extra_skills: tuple[SnapshottedSkill, ...] = ()


class WorkflowOverlayController:
    """Single owner of live `.workflow-switch` state, node pins, dynamic package eviction, and `<1ms` rollback.

    Because `compile_workflow_overlay` creates an isolated stateless policy delegate
    (`delegate.__dict__ = {"_overlay_host": host_workflow, "_overlay_binding": overlay}`), methods
    that resolve or dispatch overlays accept `caller` and verify `caller is self._workflow` and
    `"_overlay_host" not in caller.__dict__` so `super()` calls executed on a delegate never
    recurse back into the overlay.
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
        self._generation: int = 0
        self._running_loop: asyncio.AbstractEventLoop | None = None
        self._syncing_team: bool = False
        self._resync_task: asyncio.Task[None] | None = None
        self._portable_sync_task: asyncio.Task[None] | None = None
        self._portable_sync_lock: asyncio.Lock = asyncio.Lock()
        self._applied_knowledge_sig: tuple[object, ...] | None = None
        self._applied_skills_sig: tuple[object, ...] | None = None

    def bind_running_loop(self) -> None:
        """Cache the active workflow event loop so worker-thread rollbacks marshal safely."""
        with suppress(RuntimeError):
            self._running_loop = asyncio.get_running_loop()

    # ------------------------------------------------------------------
    # Read-only path, dispatch, and pin queries
    # ------------------------------------------------------------------

    @staticmethod
    def switch_request_path(session_directory: Path) -> Path:
        """Return `<session>/runtime/.workflow-switch`."""
        return runtime_directory(session_directory) / WORKFLOW_SWITCH_REQUEST_NAME

    def active_state_path(self) -> Path:
        """Return `<session>/runtime/active_workflow.json`."""
        return runtime_directory(self._workflow.session_directory) / ACTIVE_WORKFLOW_STATE_NAME

    def dispatch(
        self,
        caller: TaskDefaultWorkflow,
        overlay: WorkflowOverlay | None,
    ) -> WorkflowOverlay | None:
        """Return `overlay` on the host workflow, or `None` inside `super()` delegate calls."""
        if (
            overlay is None
            or caller is not self._workflow
            or "_overlay_host" in caller.__dict__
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
        if caller is not self._workflow or "_overlay_host" in caller.__dict__:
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
        """Return active workflow spec or mounted overlay source path governing newly created nodes."""
        overlay = self.dispatch(caller, self.active_overlay)
        return str(overlay.source_dir) if overlay is not None else self.host_workflow_spec_value()

    def active_prompts_dirs(self, caller: TaskDefaultWorkflow) -> tuple[Path, ...]:
        """Return active prompt directories (overlay-first when mounted)."""
        overlay = self.dispatch(caller, self.active_overlay)
        return (
            overlay.prompts_dirs
            if overlay is not None
            else tuple(Path(p).resolve() for p in self._workflow.prompts_dirs)
        )

    def _protected_snapshot_dirs(self) -> set[Path]:
        """Return immutable overlay snapshot directories referenced by active, fallback, or pinned nodes."""
        protected: set[Path] = set()
        if self.active_overlay is not None:
            protected.add(self.active_overlay.package_dir)
        for stacked in self._fallback_stack:
            protected.add(stacked.package_dir)
        for pinned in self.node_overlays.values():
            if pinned is not None:
                protected.add(pinned.package_dir)
        return protected

    def _matches_launch_host_workflow(self, candidate_dir: Path) -> bool:
        """Return `True` when `candidate_dir` matches the host session's launch workflow package."""
        wf = self._workflow
        resolved = candidate_dir.expanduser().resolve()
        launch_dir = self.launch_workflow_package_dir()
        if launch_dir is not None and resolved == launch_dir.resolve():
            return True
        host_spec = self.host_workflow_spec_value().strip()
        host_dir = resolve_local_workflow_spec_dir(host_spec)
        if host_dir is not None and resolved == host_dir.resolve():
            return True
        module = sys.modules.get(type(wf).__module__)
        module_file = getattr(module, "__file__", None)
        if isinstance(module_file, str) and module_file:
            with suppress(OSError):
                if resolved == Path(module_file).resolve().parent:
                    return True
        return False

    # ------------------------------------------------------------------
    # Live activation, resume restoration, pin pruning, and `<1ms` rollback
    # ------------------------------------------------------------------

    def refresh_base_knowledge_roots(self) -> None:
        """Sync `base_knowledge_roots` from base session knowledge (excluding transient overlay mounts)."""
        wf = self._workflow
        self.base_knowledge_roots = tuple(
            dict.fromkeys(
                (
                    *(kb.directory for kb in wf.base_session_knowledge),
                    *wf._unsnapshotted_custom_kb_dirs,
                )
            )
        ) or tuple(Path(p).resolve() for p in wf.knowledge_dirs)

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
            raw_snapshot = str(payload.get("snapshot_dir") or "").strip()
        elif status in ("rolled_back", "rejected"):
            raw_target = str(payload.get("fallback_dir") or "").strip()
            raw_snapshot = str(payload.get("fallback_snapshot_dir") or "").strip()
        else:
            return
        if not raw_target and not raw_snapshot:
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

        expanded_target = (
            safe_expanduser(rebase_session_internal_path(raw_target, wf.session_directory))
            if raw_target
            else None
        )
        target_source_dir = expanded_target.resolve() if expanded_target is not None else None
        if target_source_dir is not None and self._matches_launch_host_workflow(target_source_dir):
            return

        snapshot_dir = (
            _resolve_saved_overlay_directory(
                wf.session_directory,
                raw_snapshot,
                allow_portable_active=False,
            )
            if raw_snapshot
            else None
        )
        if snapshot_dir is None and raw_target:
            resolved_dir = _resolve_saved_overlay_directory(
                wf.session_directory,
                raw_target,
                allow_portable_active=(status == "active"),
            )
            if resolved_dir is not None:
                if launch_dir is not None and resolved_dir.resolve() == launch_dir.resolve():
                    return
                with suppress(OSError):
                    snapshot_dir = materialize_immutable_overlay_snapshot(
                        wf.session_directory,
                        resolved_dir,
                        protected_snapshot_dirs=self._protected_snapshot_dirs(),
                    )
        if snapshot_dir is None:
            return

        try:
            overlay = compile_workflow_overlay(
                wf,
                snapshot_dir.resolve(),
                source_dir=target_source_dir or snapshot_dir.resolve(),
            )
        except _OVERLAY_COMPILE_ERRORS as error:
            logger.warning(
                "Skipping unresolvable saved active workflow overlay {}: {}",
                snapshot_dir,
                error,
            )
            return

        if status == "active":
            raw_prev = str(payload.get("previous_workflow_dir") or "").strip()
            raw_prev_snap = str(payload.get("previous_snapshot_dir") or "").strip()
            prev_snap_dir = (
                _resolve_saved_overlay_directory(
                    wf.session_directory,
                    raw_prev_snap,
                    allow_portable_active=False,
                )
                if raw_prev_snap
                else None
            )
            prev_dir = prev_snap_dir or (
                _resolve_saved_overlay_directory(
                    wf.session_directory,
                    raw_prev,
                    allow_portable_active=False,
                )
                if raw_prev
                else None
            )
            if (
                prev_dir is not None
                and prev_dir.resolve() != overlay.package_dir
                and (launch_dir is None or prev_dir.resolve() != launch_dir.resolve())
            ):
                expanded_prev = (
                    safe_expanduser(rebase_session_internal_path(raw_prev, wf.session_directory))
                    if raw_prev
                    else None
                )
                prev_source = (
                    expanded_prev.resolve() if expanded_prev is not None else prev_dir.resolve()
                )
                with suppress(*_OVERLAY_COMPILE_ERRORS):
                    prev_immutable = materialize_immutable_overlay_snapshot(
                        wf.session_directory,
                        prev_dir.resolve(),
                        protected_snapshot_dirs=self._protected_snapshot_dirs(),
                    )
                    self._fallback_stack.append(
                        compile_workflow_overlay(wf, prev_immutable, source_dir=prev_source)
                    )

        self.active_overlay = overlay
        self._generation += 1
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
            archived = resolve_archived_workflow_source(wf.session_directory, src)
            src_path = safe_expanduser(rebase_session_internal_path(src, wf.session_directory))
            if src_path is not None and src_path.is_file() and src_path.name == "workflow.py":
                src_path = src_path.parent
            if src_path is not None:
                logical_source = src_path.resolve() if src_path.exists() else (archived or src_path)
            else:
                logical_source = archived
            if archived is not None and (archived / "workflow.py").is_file():
                load_dir = archived.resolve()
            elif (
                src_path is not None and src_path.is_dir() and (src_path / "workflow.py").is_file()
            ):
                load_dir = src_path.resolve()
            else:
                continue
            if launch_dir is not None and (load_dir == launch_dir or logical_source == launch_dir):
                self.node_overlays[eid] = None
                continue
            if load_dir not in cached_by_dir:
                try:
                    immutable_dir = materialize_immutable_overlay_snapshot(
                        wf.session_directory,
                        load_dir,
                        protected_snapshot_dirs=self._protected_snapshot_dirs(),
                    )
                    cached_by_dir[load_dir] = compile_workflow_overlay(
                        wf,
                        immutable_dir,
                        source_dir=logical_source,
                    )
                except _OVERLAY_COMPILE_ERRORS as error:
                    logger.warning(
                        "Skipping unresolvable pinned node overlay {} for #{}: {}",
                        load_dir,
                        eid,
                        error,
                    )
            if load_dir in cached_by_dir:
                self.node_overlays[eid] = cached_by_dir[load_dir]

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
            overlay.delegate.__dict__.clear()
            evict_dynamic_workflow_package(
                overlay.workflow_cls,
                force=False,
                ignore_referrers=(overlay, overlay.delegate, overlay.delegate.__dict__),
            )

    async def activate_directory(
        self,
        candidate_dir: Path,
        *,
        push_to_fallback: bool = True,
    ) -> WorkflowOverlay:
        """Hot-switch this live session to an immutable inner snapshot of `candidate_dir`.

        Called by `TaskDefaultWorkflow.activate_workflow_directory` and `watch_switches`.

        Hot-switch & rollback flow:
            materialize_immutable_overlay_snapshot(candidate_dir) -> compile_workflow_overlay(snapshot_dir)
                --> archive prior workflow snapshot + pin in-flight nodes to prior immutable overlay
                --> push prior active_overlay onto fallback stack (max 3) & mount new overlay
                --> apply_active_assets() + write active_workflow.json + sync_live_team()
                --> [on subsequent hook/template fault]: rollback() in <1ms to fallback stack
        """
        self.bind_running_loop()
        wf = self._workflow
        resolved_candidate = candidate_dir.expanduser().resolve()
        protected_snaps = self._protected_snapshot_dirs()
        snapshot_dir = await asyncio.to_thread(
            materialize_immutable_overlay_snapshot,
            wf.session_directory,
            resolved_candidate,
            protected_snapshot_dirs=protected_snaps,
        )
        overlay = await asyncio.to_thread(
            compile_workflow_overlay,
            wf,
            snapshot_dir,
            source_dir=resolved_candidate,
        )
        switched_at = round(wf.task.elapsed_seconds, 3)
        prior_overlay = self.active_overlay
        with suppress(OSError):
            await asyncio.to_thread(
                archive_prior_session_workflow,
                wf.session_directory,
                overlay.source_dir,
                action="hot_switch",
                switched_at_elapsed_seconds=switched_at,
                previous_snapshot_dir=(
                    prior_overlay.package_dir if prior_overlay is not None else None
                ),
            )
        for item in wf.exploration_pool.list():
            if item.exploration_id and item.status in ACTIVE_EXPLORATION_STATUSES:
                self.pin_node(item.exploration_id)

        launch_dir = self.launch_workflow_package_dir()
        host_spec = self.host_workflow_spec_value()
        previous_snapshot_dir: Path | None = None
        if prior_overlay is not None:
            previous_dir = (
                prior_overlay.source_dir
                if prior_overlay.package_dir != overlay.package_dir
                else None
            )
            previous_snapshot_dir = (
                prior_overlay.package_dir
                if prior_overlay.package_dir != overlay.package_dir
                else None
            )
        elif launch_dir is not None and launch_dir != overlay.source_dir:
            previous_dir = launch_dir
        else:
            previous_dir = None
        if (
            push_to_fallback
            and prior_overlay is not None
            and prior_overlay.package_dir != overlay.package_dir
            and prior_overlay.workflow_cls not in self._rolled_back
        ):
            self._fallback_stack.append(prior_overlay)
            while len(self._fallback_stack) > _MAX_OVERLAY_FALLBACK_STACK:
                dropped = self._fallback_stack.pop(0)
                self.evict_if_unused(dropped)
        self.active_overlay = overlay
        self._generation += 1
        self.apply_active_assets()
        if not wf.storage_abandoned:
            await asyncio.to_thread(
                write_active_workflow_state,
                wf.session_directory,
                host_workflow_spec=host_spec,
                status="active",
                workflow_dir=overlay.source_dir,
                snapshot_dir=overlay.package_dir,
                class_name=overlay.workflow_cls.__name__,
                previous_dir=previous_dir,
                previous_snapshot_dir=previous_snapshot_dir,
                switched_at_elapsed_seconds=switched_at,
                snapshot_portable=False,
            )
            await self._flush_portable_overlay_sync()
        await self.sync_live_team()
        return overlay

    async def rollback_directory(
        self,
        fallback_dir: Path,
        *,
        revoked_dir: Path | None = None,
        reason: str = "",
    ) -> WorkflowOverlay | None:
        """Explicitly revoke a rejected overlay and roll back to `fallback_dir` without pushing onto fallback stack.

        Resolves and compiles `next_overlay` BEFORE mutating live overlay state (falling back
        cleanly to host launch workflow if `fallback_dir` is missing or broken), avoids recompiling
        when `prior_overlay` already matches `fallback_dir`, strips revoked entries from
        `_fallback_stack` and `node_overlays`, refreshes affected in-flight `Explorer` prompts,
        records history/state, re-syncs team quotas, and evicts unused revoked or replaced classes.
        """
        self.bind_running_loop()
        wf = self._workflow
        resolved_fallback = fallback_dir.expanduser().resolve()
        resolved_revoked = revoked_dir.expanduser().resolve() if revoked_dir is not None else None
        prior_overlay = self.active_overlay

        def _matches_revoked(cand: WorkflowOverlay | None) -> bool:
            if cand is None:
                return False
            if resolved_revoked is None:
                return cand is prior_overlay
            return cand.source_dir == resolved_revoked or cand.package_dir == resolved_revoked

        def _matches_fallback(cand: WorkflowOverlay | None) -> bool:
            if cand is None:
                return False
            return cand.source_dir == resolved_fallback or cand.package_dir == resolved_fallback

        # Stage 1: Resolve/compile `next_overlay` BEFORE mutating live stacks, pins, or blacklists.
        next_overlay: WorkflowOverlay | None = None
        reused_stacked: WorkflowOverlay | None = None
        fallback_compile_error: str | None = None
        if not self._matches_launch_host_workflow(resolved_fallback):
            if (
                prior_overlay is not None
                and not _matches_revoked(prior_overlay)
                and _matches_fallback(prior_overlay)
            ):
                next_overlay = prior_overlay
            else:
                reused_stacked = next(
                    (
                        stacked
                        for stacked in reversed(self._fallback_stack)
                        if not _matches_revoked(stacked) and _matches_fallback(stacked)
                    ),
                    None,
                )
                if reused_stacked is not None:
                    next_overlay = reused_stacked
                else:
                    try:
                        snap_fallback = await asyncio.to_thread(
                            materialize_immutable_overlay_snapshot,
                            wf.session_directory,
                            resolved_fallback,
                            protected_snapshot_dirs=self._protected_snapshot_dirs(),
                        )
                        next_overlay = await asyncio.to_thread(
                            compile_workflow_overlay,
                            wf,
                            snap_fallback,
                            source_dir=resolved_fallback,
                        )
                    except _OVERLAY_COMPILE_ERRORS as error:
                        fallback_compile_error = (
                            f"Fallback target `{resolved_fallback}` failed to compile ({error}); "
                            "reverted to host launch workflow."
                        )
                        logger.warning(
                            "Explicit rollback fallback {} failed to compile ({}); "
                            "falling back cleanly to host launch workflow.",
                            resolved_fallback,
                            error,
                        )
                        next_overlay = None

        # Stage 2: Re-read live `self.active_overlay` after `await`, then atomically commit updates.
        current_active = self.active_overlay

        def _matches_revoked_live(cand: WorkflowOverlay | None) -> bool:
            if cand is None:
                return False
            if resolved_revoked is None:
                return cand is current_active or cand is prior_overlay
            return cand.source_dir == resolved_revoked or cand.package_dir == resolved_revoked

        revoked_overlays: list[WorkflowOverlay] = []
        if _matches_revoked_live(current_active) and current_active is not None:
            revoked_overlays.append(current_active)
        kept_fallback: list[WorkflowOverlay] = []
        for stacked in self._fallback_stack:
            if _matches_revoked_live(stacked):
                revoked_overlays.append(stacked)
            elif stacked is reused_stacked:
                continue
            else:
                kept_fallback.append(stacked)
        self._fallback_stack = kept_fallback

        unpinned_node_ids: list[str] = []
        for nid, pinned in list(self.node_overlays.items()):
            if _matches_revoked_live(pinned):
                if pinned is not None:
                    revoked_overlays.append(pinned)
                self.node_overlays.pop(nid, None)
                unpinned_node_ids.append(nid)

        for bad in revoked_overlays:
            self._rolled_back.add(bad.workflow_cls)

        replaced_overlays: list[WorkflowOverlay] = []
        if (
            current_active is not None
            and current_active is not next_overlay
            and current_active not in revoked_overlays
        ):
            replaced_overlays.append(current_active)

        self.active_overlay = next_overlay
        self._generation += 1
        self.apply_active_assets(refresh_explorer_item_ids=unpinned_node_ids)

        revoked_source = resolved_revoked or (
            current_active.source_dir if current_active is not None else resolved_fallback
        )
        revoked_snapshot = (
            current_active.package_dir
            if current_active is not None and _matches_revoked_live(current_active)
            else (revoked_overlays[0].package_dir if revoked_overlays else None)
        )
        host_spec = self.host_workflow_spec_value()
        switched_at = round(wf.task.elapsed_seconds, 3)
        fallback_target = (
            next_overlay.source_dir
            if next_overlay is not None
            else (
                self.launch_workflow_package_dir()
                if fallback_compile_error is not None
                else (self.launch_workflow_package_dir() or resolved_fallback)
            )
        )
        fallback_snapshot = next_overlay.package_dir if next_overlay is not None else None
        rollback_reason = reason.strip() or "Explicit outer rollback of revoked workflow candidate."
        if fallback_compile_error:
            rollback_reason = f"{rollback_reason} ({fallback_compile_error})"

        with suppress(OSError):
            await asyncio.to_thread(
                append_workflow_transition_history,
                wf.session_directory,
                action="rollback",
                previous_workflow_spec=str(revoked_source),
                next_workflow_spec=str(fallback_target or host_spec),
                switched_at_elapsed_seconds=switched_at,
                archived_workflow_dir=revoked_snapshot,
            )
        if not wf.storage_abandoned:
            await asyncio.to_thread(
                write_active_workflow_state,
                wf.session_directory,
                host_workflow_spec=host_spec,
                status="rolled_back",
                workflow_dir=revoked_source,
                snapshot_dir=revoked_snapshot,
                class_name=(current_active.workflow_cls.__name__ if current_active else ""),
                fallback_dir=fallback_target,
                fallback_snapshot_dir=fallback_snapshot,
                error=rollback_reason,
                switched_at_elapsed_seconds=switched_at,
                snapshot_portable=False,
            )
            await self._flush_portable_overlay_sync()

        await self.sync_live_team()
        for stale in (*revoked_overlays, *replaced_overlays):
            self.evict_if_unused(stale)
        return next_overlay

    async def watch_switches(self) -> None:
        """Watch `<session>/runtime/.workflow-switch` for live deploy or rollback requests."""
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
                request = parse_workflow_switch_request(raw_target)
                if request is not None:
                    try:
                        if request.action == "rollback":
                            await self.rollback_directory(
                                request.workflow_dir,
                                revoked_dir=request.revoked_workflow_dir,
                                reason=request.reason,
                            )
                        else:
                            await self.activate_directory(request.workflow_dir)
                    except _OVERLAY_COMPILE_ERRORS as error:
                        logger.warning(
                            "Rejected live workflow {} to {}: {}",
                            request.action,
                            request.workflow_dir,
                            error,
                        )
                        if not wf.storage_abandoned:
                            err_tb = traceback.format_exc()
                            await asyncio.to_thread(
                                write_active_workflow_state,
                                wf.session_directory,
                                host_workflow_spec=self.host_workflow_spec_value(),
                                status="rejected",
                                workflow_dir=request.workflow_dir,
                                fallback_dir=(
                                    self.active_overlay.source_dir
                                    if self.active_overlay is not None
                                    else self.launch_workflow_package_dir()
                                ),
                                fallback_snapshot_dir=(
                                    self.active_overlay.package_dir
                                    if self.active_overlay is not None
                                    else None
                                ),
                                error=err_tb,
                                switched_at_elapsed_seconds=wf.task.elapsed_seconds,
                            )
            await asyncio.sleep(WorkflowConfig.STOP_POLL_INTERVAL_SECONDS)

    def apply_active_assets(
        self,
        *,
        refresh_explorer_item_ids: Collection[str] | None = None,
    ) -> None:
        """Sync declarative knowledge/skill views, `explorer_quota_cap`, extra tools, and system prompts."""
        wf = self._workflow
        overlay = self.active_overlay
        if overlay is None:
            new_roots = self.base_knowledge_roots
            cap = type(wf)._class_explorer_quota_cap()
            new_kb_sig: tuple[object, ...] = (new_roots, wf.base_session_knowledge, (), ())
            new_skills_sig: tuple[object, ...] = (wf.base_session_skills, (), ())
        else:
            new_roots = tuple(dict.fromkeys((*overlay.knowledge_dirs, *self.base_knowledge_roots)))
            cap = overlay.workflow_cls._class_explorer_quota_cap()
            new_kb_sig = (
                new_roots,
                wf.base_session_knowledge,
                overlay.snapshotted_extra_knowledge,
                overlay.resolved_extra_knowledge,
            )
            new_skills_sig = (
                wf.base_session_skills,
                overlay.snapshotted_extra_skills,
                overlay.resolved_extra_skills,
            )
        wf.knowledge_store.package_roots = new_roots
        if self._applied_knowledge_sig != new_kb_sig:
            wf.sync_scheduler_available_knowledge()
            self._applied_knowledge_sig = new_kb_sig
        if self._applied_skills_sig != new_skills_sig:
            wf.sync_scheduler_available_skills()
            self._applied_skills_sig = new_skills_sig
        wf.explorer_quota_cap = cap
        refresh_ids = set(refresh_explorer_item_ids) if refresh_explorer_item_ids else set()
        for member in tuple(wf.agent_scheduler.active_agents):
            member.agent_runtime.skill_directories = member.mounted_skill_directories()
            member.sync_extra_role_tools(wf.extra_role_tools(member))
            if member.role_name == "Experimenter":
                member.refresh_system_prompt()
            elif member.role_name == "Explorer":
                bound_slot = getattr(member, "bound_slot", None)
                active_eid = bound_slot.active_item_id if bound_slot is not None else None
                if active_eid is None or active_eid in refresh_ids:
                    member.refresh_system_prompt(exploration_id=active_eid)
        wf.explorers.wake_all()

    async def sync_live_team(self) -> None:
        """Re-apply `effective_team_roles` onto `AgentScheduler`, looping if another switch/rollback fires mid-sync."""
        self.bind_running_loop()
        wf = self._workflow
        if self._syncing_team:
            return
        self._syncing_team = True
        try:
            while not wf.shutting_down:
                current_rev = wf.task.current_task
                if current_rev is None:
                    return
                synced_generation = self._generation
                team = current_rev.task_submission.agent_team
                effective_roles = await wf.team_quotas.with_standby_harness_allocations(
                    wf.effective_team_roles(team.roles),
                    constraints=current_rev.task_submission.constraints,
                )
                if self._generation != synced_generation:
                    continue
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
                if self._generation == synced_generation:
                    break
        finally:
            self._syncing_team = False

    def _apply_portable_overlay_sync_on_disk(self, *, has_active: bool) -> None:
        """Mirror or remove `<session>/runtime/portable_active_workflow` on disk safely."""
        wf = self._workflow
        if wf.storage_abandoned:
            return
        with suppress(OSError):
            if has_active:
                snapshot_active_workflow_overlay(wf.session_directory)
            else:
                portable_active_dir = wf.runtime_directory / PORTABLE_ACTIVE_WORKFLOW_DIR_NAME
                if portable_active_dir.exists():
                    remove_directory_tree(portable_active_dir, ignore_errors=True)

    async def _flush_portable_overlay_sync(self) -> None:
        """Serialize portable overlay snapshots under one lock, catching up to latest `_generation`."""
        wf = self._workflow
        async with self._portable_sync_lock:
            while not wf.storage_abandoned:
                target_gen = self._generation
                has_active = self.active_overlay is not None
                await asyncio.to_thread(
                    self._apply_portable_overlay_sync_on_disk,
                    has_active=has_active,
                )
                if self._generation == target_gen:
                    break

    def _schedule_portable_overlay_sync(
        self,
        active_loop: asyncio.AbstractEventLoop | None,
    ) -> None:
        """Keep at most one strong-referenced singleflight task syncing `portable_active_workflow`."""
        if active_loop is not None and not active_loop.is_closed():
            if self._portable_sync_task is None or self._portable_sync_task.done():
                self._portable_sync_task = active_loop.create_task(
                    self._flush_portable_overlay_sync()
                )
        else:
            self._apply_portable_overlay_sync_on_disk(has_active=(self.active_overlay is not None))

    def rollback(
        self,
        failed_overlay: WorkflowOverlay,
        hook_name: str,
        error: BaseException,
    ) -> None:
        """Roll back a faulting `WorkflowOverlay` in `<1ms` to the previous healthy version.

        Safe to invoke from worker threads (`asyncio.to_thread`): immediately blacklists
        `failed_overlay.workflow_cls` and marshals host mutations, `wake_all()`, and
        `sync_live_team()` scheduling onto the cached event-loop thread.
        """
        tb_lines: list[str] = []
        if error.__traceback__ is not None:
            tb_lines.append("Traceback (most recent call last):")
            for frame, lineno in traceback.walk_tb(error.__traceback__):
                code = frame.f_code
                tb_lines.append(f'  File "{code.co_filename}", line {lineno}, in {code.co_name}')
        tb_lines.extend(
            line.rstrip("\n") for line in traceback.format_exception_only(type(error), error)
        )
        tb = "\n".join(tb_lines) + "\n"
        self._rolled_back.add(failed_overlay.workflow_cls)
        current_loop: asyncio.AbstractEventLoop | None = None
        with suppress(RuntimeError):
            current_loop = asyncio.get_running_loop()
        target_loop = self._running_loop
        if current_loop is None and target_loop is not None and not target_loop.is_closed():
            target_loop.call_soon_threadsafe(
                self._apply_rollback_on_loop,
                failed_overlay,
                hook_name,
                tb,
            )
            return
        self._apply_rollback_on_loop(failed_overlay, hook_name, tb)

    def _apply_rollback_on_loop(
        self,
        failed_overlay: WorkflowOverlay,
        hook_name: str,
        tb: str,
    ) -> None:
        """Apply `<1ms` fault rollback mutations strictly on the workflow event-loop thread."""
        _ = hook_name
        wf = self._workflow
        was_active = self.active_overlay is failed_overlay
        self._rolled_back.add(failed_overlay.workflow_cls)
        self._fallback_stack = [
            c for c in self._fallback_stack if c.workflow_cls is not failed_overlay.workflow_cls
        ]
        unpinned_node_ids = [
            eid
            for eid, pinned in self.node_overlays.items()
            if pinned is not None and pinned.workflow_cls is failed_overlay.workflow_cls
        ]
        for nid in unpinned_node_ids:
            self.node_overlays.pop(nid, None)
        if was_active:
            next_overlay: WorkflowOverlay | None = None
            while self._fallback_stack:
                cand = self._fallback_stack.pop()
                if cand.workflow_cls not in self._rolled_back:
                    next_overlay = cand
                    break
            self.active_overlay = next_overlay
            self._generation += 1
            self.apply_active_assets(refresh_explorer_item_ids=unpinned_node_ids)
            active_loop: asyncio.AbstractEventLoop | None = None
            with suppress(RuntimeError):
                active_loop = asyncio.get_running_loop()
            if active_loop is None:
                active_loop = self._running_loop
            has_live_loop = active_loop is not None and not active_loop.is_closed()
            if (
                not self._syncing_team
                and not wf.shutting_down
                and wf.task.current_task
                and has_live_loop
                and (self._resync_task is None or self._resync_task.done())
            ):
                assert active_loop is not None
                self._resync_task = active_loop.create_task(self.sync_live_team())
            fallback_target = (
                self.active_overlay.source_dir
                if self.active_overlay is not None
                else self.launch_workflow_package_dir()
            )
            fallback_snapshot = (
                self.active_overlay.package_dir if self.active_overlay is not None else None
            )
            host_spec = self.host_workflow_spec_value()
            switched_at = round(wf.task.elapsed_seconds, 3)
            with suppress(OSError):
                append_workflow_transition_history(
                    wf.session_directory,
                    action="rollback",
                    previous_workflow_spec=str(failed_overlay.source_dir),
                    next_workflow_spec=(str(fallback_target) if fallback_target else host_spec),
                    switched_at_elapsed_seconds=switched_at,
                    archived_workflow_dir=failed_overlay.package_dir,
                )
            if not wf.storage_abandoned:
                write_active_workflow_state(
                    wf.session_directory,
                    host_workflow_spec=host_spec,
                    status="rolled_back",
                    workflow_dir=failed_overlay.source_dir,
                    snapshot_dir=failed_overlay.package_dir,
                    class_name=failed_overlay.workflow_cls.__name__,
                    fallback_dir=fallback_target,
                    fallback_snapshot_dir=fallback_snapshot,
                    error=tb,
                    switched_at_elapsed_seconds=switched_at,
                    snapshot_portable=False,
                )
                self._schedule_portable_overlay_sync(active_loop if has_live_loop else None)
        elif unpinned_node_ids:
            self.apply_active_assets(refresh_explorer_item_ids=unpinned_node_ids)
        failed_overlay.delegate.__dict__.clear()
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
        token = BASE_VALIDATED_HOOK.set(hook_name) if allow_validation_rejection else None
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
        finally:
            if token is not None:
                BASE_VALIDATED_HOOK.reset(token)
        return default_fn(*args, **kwargs)

    async def close(self) -> None:
        """Drain any in-flight overlay team resync and portable snapshot tasks during teardown."""
        if self._resync_task is not None and not self._resync_task.done():
            await drain_tasks_uncancelled((self._resync_task,), cancel=True)
        self._resync_task = None
        if self._portable_sync_task is not None and not self._portable_sync_task.done():
            await drain_tasks_uncancelled((self._portable_sync_task,), cancel=False)
        self._portable_sync_task = None


def overlay_versions_root(session_directory: Path) -> Path:
    """Return `<session>/runtime/overlay_versions` holding inner-owned immutable overlay snapshots."""
    return runtime_directory(session_directory.expanduser().resolve()) / OVERLAY_VERSIONS_DIR_NAME


def _compute_workflow_tree_digest(source_dir: Path) -> str:
    """Compute a deterministic 12-hex-char SHA-256 content digest across `source_dir`'s workflow files."""
    files = collect_workflow_files(source_dir)
    hasher = hashlib.sha256()
    for rel_posix, content in sorted(files.items()):
        hasher.update(rel_posix.encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(content)
        hasher.update(b"\x00")
    return hasher.hexdigest()[:12]


def _sanitize_version_slug(raw_name: str) -> str:
    """Normalize a candidate directory name into a compact filesystem-safe version slug."""
    chars = [ch if ch.isalnum() or ch in ("-", "_") else "-" for ch in raw_name.strip()]
    collapsed = re.sub(r"-{2,}", "-", "".join(chars)).strip("-")
    return collapsed[:36] or "overlay"


def _parse_version_sequence(dir_name: str) -> int:
    """Extract leading monotonic version number from `<seq>-<slug>-<sha12>`, or `0`."""
    matched = _OVERLAY_VERSION_SEQ_RE.match(dir_name)
    return int(matched.group(1)) if matched else 0


def materialize_immutable_overlay_snapshot(
    session_directory: Path,
    source_dir: Path,
    *,
    protected_snapshot_dirs: Collection[Path] = (),
) -> Path:
    """Atomically snapshot `source_dir` into `<session>/runtime/overlay_versions/<seq>-<slug>-<sha12>/`.

    Deduplicates identical content trees by SHA-256 digest and returns `source_dir` directly if it
    already resides inside `<session>/runtime/overlay_versions/`. Prunes unreferenced older
    versions while strictly preserving `protected_snapshot_dirs`, the initial version, and the
    latest `MAX_RETAINED_OVERLAY_VERSIONS` entries.
    """
    resolved_source = source_dir.expanduser().resolve()
    if not resolved_source.is_dir():
        raise FileNotFoundError(f"Candidate workflow directory does not exist: {resolved_source}")
    versions_root = overlay_versions_root(session_directory)
    if resolved_source.is_relative_to(versions_root):
        return resolved_source

    versions_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    digest = _compute_workflow_tree_digest(resolved_source)
    existing_dirs = sorted(
        (
            entry.resolve()
            for entry in versions_root.iterdir()
            if entry.is_dir() and not entry.is_symlink() and not entry.name.startswith(".")
        ),
        key=lambda entry: (_parse_version_sequence(entry.name), entry.name),
    )
    for existing in reversed(existing_dirs):
        if (
            existing.name.endswith(f"-{digest}")
            and (existing / "workflow.py").is_file()
            and _compute_workflow_tree_digest(existing) == digest
        ):
            return existing

    next_seq = max((_parse_version_sequence(entry.name) for entry in existing_dirs), default=0) + 1
    slug = _sanitize_version_slug(resolved_source.name)
    target_dir = (versions_root / f"{next_seq:03d}-{slug}-{digest}").resolve()

    staging_parent = Path(
        tempfile.mkdtemp(prefix=f".stage-{next_seq:03d}-", dir=str(versions_root))
    )
    try:
        staged_dir = staging_parent / target_dir.name
        copy_workflow_tree(resolved_source, staged_dir)
        replace_path(staged_dir, target_dir)
    finally:
        remove_directory_tree(staging_parent, ignore_errors=True)

    ordered = [*existing_dirs, target_dir]
    if len(ordered) > MAX_RETAINED_OVERLAY_VERSIONS + 1:
        keep: set[Path] = {
            ordered[0],
            *ordered[-MAX_RETAINED_OVERLAY_VERSIONS:],
            *(p.expanduser().resolve() for p in protected_snapshot_dirs),
        }
        for candidate in ordered:
            if candidate not in keep:
                remove_directory_tree(candidate, ignore_errors=True)
    return target_dir


def effective_active_workflow_dir(active_payload: Mapping[str, Any] | None) -> Path | None:
    """Resolve the live effective workflow directory from an `active_workflow.json` payload.

    Returns `workflow_dir` when `status == 'active'`, or `fallback_dir` when `status` is
    `'rolled_back'` or `'rejected'`, matching the inner overlay recovery contract.
    """
    if not isinstance(active_payload, Mapping):
        return None
    status = str(active_payload.get("status") or "").strip().lower()
    if status == "active":
        raw_dir = str(active_payload.get("workflow_dir") or "").strip()
    elif status in ("rolled_back", "rejected"):
        raw_dir = str(active_payload.get("fallback_dir") or "").strip()
    else:
        return None
    if not raw_dir:
        return None
    if (expanded := safe_expanduser(raw_dir)) is not None:
        with suppress(OSError):
            return expanded.resolve()
    return None


def parse_workflow_switch_request(raw_text: str) -> WorkflowSwitchRequest | None:
    """Parse `.workflow-switch` JSON (`deploy` / `rollback`) or legacy bare-path text."""
    cleaned = raw_text.strip()
    if not cleaned:
        return None
    if cleaned.startswith("{"):
        try:
            payload = json.loads(cleaned)
        except json.JSONDecodeError as error:
            logger.warning(
                "Ignoring malformed JSON `.workflow-switch` payload ({}): {}",
                error,
                cleaned[:160],
            )
            return None
        if not isinstance(payload, Mapping):
            logger.warning(
                "Ignoring non-object JSON `.workflow-switch` payload: {}",
                cleaned[:160],
            )
            return None
        raw_action = str(payload.get("action") or "deploy").strip().lower()
        action: Literal["deploy", "rollback"] = "rollback" if raw_action == "rollback" else "deploy"
        raw_dir = str(payload.get("workflow_dir") or payload.get("target") or "").strip()
        if not raw_dir:
            return None
        expanded_dir = safe_expanduser(raw_dir)
        if expanded_dir is None:
            logger.warning(
                "Ignoring JSON `.workflow-switch` payload with invalid `workflow_dir`: {}",
                raw_dir[:160],
            )
            return None
        raw_revoked = str(payload.get("revoked_workflow_dir") or "").strip()
        expanded_revoked: Path | None = None
        if raw_revoked:
            expanded_revoked = safe_expanduser(raw_revoked)
            if expanded_revoked is None:
                logger.warning(
                    "Ignoring JSON `.workflow-switch` payload with invalid `revoked_workflow_dir`: {}",
                    raw_revoked[:160],
                )
                return None
        reason = str(payload.get("reason") or "").strip()
        return WorkflowSwitchRequest(
            action=action,
            workflow_dir=expanded_dir,
            revoked_workflow_dir=expanded_revoked,
            reason=reason,
        )
    expanded_clean = safe_expanduser(cleaned)
    if expanded_clean is None:
        logger.warning("Ignoring `.workflow-switch` payload with invalid path: {}", cleaned[:160])
        return None
    return WorkflowSwitchRequest(action="deploy", workflow_dir=expanded_clean)


def write_workflow_switch_request(
    session_directory: Path,
    *,
    action: Literal["deploy", "rollback"],
    workflow_dir: Path,
    revoked_workflow_dir: Path | None = None,
    reason: str = "",
) -> Path:
    """Atomically persist a structured `deploy` or `rollback` request to `<session>/runtime/.workflow-switch`."""
    switch_path = (
        runtime_directory(session_directory.expanduser().resolve()) / WORKFLOW_SWITCH_REQUEST_NAME
    )
    switch_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    payload: dict[str, object] = {
        "action": action,
        "workflow_dir": str(workflow_dir.expanduser().resolve()),
    }
    if revoked_workflow_dir is not None:
        payload["revoked_workflow_dir"] = str(revoked_workflow_dir.expanduser().resolve())
    if reason.strip():
        payload["reason"] = " ".join(reason.split())[:240]
    write_private_text(switch_path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return switch_path


def merge_overlay_knowledge_mounts(
    base_knowledge: Sequence[SnapshottedKnowledge],
    overlay_knowledge: Sequence[SnapshottedKnowledge],
) -> tuple[SnapshottedKnowledge, ...]:
    """Return declarative merged `(base + overlay)` knowledge mounts without mutating base state."""
    if not overlay_knowledge:
        return tuple(base_knowledge)
    merged: list[SnapshottedKnowledge] = list(base_knowledge)
    seen_slugs = {kb.slug for kb in merged}
    for kb in overlay_knowledge:
        if kb.slug not in seen_slugs:
            seen_slugs.add(kb.slug)
            merged.append(kb)
    return tuple(merged)


def merge_overlay_skill_mounts(
    base_skills: Sequence[SnapshottedSkill],
    overlay_skills: Sequence[SnapshottedSkill],
) -> tuple[SnapshottedSkill, ...]:
    """Return declarative merged `(base + overlay)` skill mounts without mutating base state."""
    if not overlay_skills:
        return tuple(base_skills)
    merged: list[SnapshottedSkill] = list(base_skills)
    seen_slugs = {skill.slug for skill in merged}
    for skill in overlay_skills:
        if skill.slug not in seen_slugs:
            seen_slugs.add(skill.slug)
            merged.append(skill)
    return tuple(merged)


def _materialize_overlay_extra_mounts(
    host_workflow: TaskDefaultWorkflow,
    snapshot_dir: Path,
    *,
    resolved_extra_kbs: tuple[ResolvedKnowledge, ...],
    resolved_extra_skills: tuple[ResolvedSkill, ...],
) -> tuple[tuple[SnapshottedKnowledge, ...], tuple[SnapshottedSkill, ...]]:
    """Snapshot overlay-only knowledge and skills inside `<snapshot_dir>/.overlay_mounts/` atomically.

    Reuses already-materialized slugs on content-deduplicated snapshots with zero disk writes,
    stages fresh `.overlay_mounts/` into a sibling temporary directory before atomic swap, and
    appends any missing slugs additively so concurrent readers never observe deleted mounts.
    """
    if not resolved_extra_kbs and not resolved_extra_skills:
        return (), ()
    versions_root = overlay_versions_root(host_workflow.session_directory)
    if snapshot_dir.is_relative_to(versions_root):
        mount_root = snapshot_dir / OVERLAY_MOUNTS_DIR_NAME
    else:
        digest = _compute_workflow_tree_digest(snapshot_dir)
        mount_root = versions_root / f".mounts-{digest}"

    target_kb_slugs = {kb.slug for kb in resolved_extra_kbs}
    target_skill_slugs = {sk.slug for sk in resolved_extra_skills}

    def _load_matching(
        root: Path,
    ) -> tuple[tuple[SnapshottedKnowledge, ...], tuple[SnapshottedSkill, ...], bool]:
        existing_kbs = load_snapshotted_session_knowledge(root) if target_kb_slugs else ()
        existing_skills = load_snapshotted_session_skills(root) if target_skill_slugs else ()
        matched_kbs = tuple(
            kb for kb in existing_kbs if kb.slug in target_kb_slugs and kb.directory.is_dir()
        )
        matched_skills = tuple(
            sk for sk in existing_skills if sk.slug in target_skill_slugs and sk.directory.is_dir()
        )
        covered = {kb.slug for kb in matched_kbs} >= target_kb_slugs and {
            sk.slug for sk in matched_skills
        } >= target_skill_slugs
        return matched_kbs, matched_skills, covered

    if mount_root.is_dir():
        matched_kbs, matched_skills, covered = _load_matching(mount_root)
        if covered:
            return matched_kbs, matched_skills
        missing_kbs = tuple(
            kb for kb in resolved_extra_kbs if kb.slug not in {item.slug for item in matched_kbs}
        )
        missing_skills = tuple(
            sk
            for sk in resolved_extra_skills
            if sk.slug not in {item.slug for item in matched_skills}
        )
        if missing_kbs:
            snapshot_session_knowledge(mount_root, missing_kbs, additive=True)
        if missing_skills:
            snapshot_session_skills(mount_root, missing_skills, additive=True)
        final_kbs, final_skills, _ = _load_matching(mount_root)
        return final_kbs, final_skills

    mount_root.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    staging_parent = Path(tempfile.mkdtemp(prefix=".mounts-stage-", dir=str(mount_root.parent)))
    try:
        staged_root = staging_parent / mount_root.name
        staged_root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if resolved_extra_kbs:
            snapshot_session_knowledge(staged_root, resolved_extra_kbs, additive=False)
        if resolved_extra_skills:
            snapshot_session_skills(staged_root, resolved_extra_skills, additive=False)
        try:
            replace_path(staged_root, mount_root)
        except OSError:
            if not mount_root.is_dir():
                raise
            # A sibling compile populated `mount_root` concurrently; fill any remaining slugs additively.
            _, _, already_covered = _load_matching(mount_root)
            if not already_covered:
                if resolved_extra_kbs:
                    snapshot_session_knowledge(mount_root, resolved_extra_kbs, additive=True)
                if resolved_extra_skills:
                    snapshot_session_skills(mount_root, resolved_extra_skills, additive=True)
    finally:
        remove_directory_tree(staging_parent, ignore_errors=True)
    final_kbs, final_skills, _ = _load_matching(mount_root)
    return final_kbs, final_skills


def compile_workflow_overlay(
    host_workflow: TaskDefaultWorkflow,
    candidate_dir: Path,
    *,
    source_dir: Path | None = None,
) -> WorkflowOverlay:
    """Load, validate, and smoke-render `<candidate_dir>/workflow.py` into an isolated `WorkflowOverlay`.

    Called by `WorkflowOverlayController.activate_directory`, `rollback_directory`,
    `restore_active_overlay`, and `restore_pinned_node_overlays`. Returns an immutable
    `WorkflowOverlay` with an isolated stateless policy delegate (never aliasing
    `host_workflow.__dict__`) and overlay-scoped skill and knowledge snapshots; raises `TypeError`,
    `ValueError`, `ImportError`, `SyntaxError`, `OSError`, or `TemplateError` before mount if any
    class contract or Jinja2 template link fails.
    """
    resolved_package = candidate_dir.expanduser().resolve()
    resolved_source = (source_dir or resolved_package).expanduser().resolve()
    if not resolved_package.is_relative_to(BUILTIN_WORKFLOWS_ROOT):
        invalidate_prompt_template_snapshots((resolved_package,))
    loaded_cls = load_workflow_class_from_directory(resolved_package)
    base_cls = _resolve_task_default_base_cls(type(host_workflow))
    is_default_family = issubclass(loaded_cls, base_cls) or any(
        base.__name__ == "TaskDefaultWorkflow" and hasattr(base, "activate_workflow_directory")
        for base in loaded_cls.__mro__
    )
    if not is_default_family:
        raise TypeError(
            f"Candidate workflow {resolved_source} ({loaded_cls.__name__}) must subclass TaskDefaultWorkflow."
        )
    if incompatible := find_hot_switch_incompatible_overrides(loaded_cls):
        raise TypeError(
            f"Candidate workflow {resolved_source} overrides {incompatible} incompatible with live hot-switch."
        )

    workflow_type = cast("type[TaskDefaultWorkflow]", loaded_cls)
    # Isolated stateless policy delegate: never alias `host_workflow.__dict__`; read-only host
    # attributes flow through `TaskDefaultWorkflow.__getattr__`, while any accidental writes stay
    # quarantined inside `delegate.__dict__` and vanish on rollback/eviction.
    delegate = object.__new__(workflow_type)
    delegate.__dict__["_overlay_host"] = host_workflow

    declared_skills = getattr(workflow_type, "skills", ())
    resolved_declared_skills = (
        resolve_skill_specs(declared_skills, working_directory=resolved_package)
        if declared_skills
        else ()
    )
    base_skill_slugs = {skill.slug for skill in host_workflow.base_session_skills}
    resolved_extra_skills = tuple(
        skill for skill in resolved_declared_skills if skill.slug not in base_skill_slugs
    )
    declared_kbs = getattr(workflow_type, "knowledge", ())
    base_kbs = set(getattr(type(host_workflow), "knowledge", ()))
    base_kb_slugs = {kb.slug for kb in host_workflow.base_session_knowledge}
    extra_declared_kbs = tuple(kb for kb in declared_kbs if kb not in base_kbs)
    resolved_declared_kbs = (
        resolve_knowledge_specs(declared_kbs, working_directory=resolved_package)
        if declared_kbs
        else ()
    )
    resolved_extra_kbs = tuple(
        kb
        for kb in (
            resolve_knowledge_specs(extra_declared_kbs, working_directory=resolved_package)
            if extra_declared_kbs
            else ()
        )
        if kb.slug not in base_kb_slugs
    )
    candidate_kb_root = resolved_package / KNOWLEDGE_DIR_NAME
    if candidate_kb_root.is_dir():
        validate_knowledge_tree(candidate_kb_root)

    snap_extra_kbs, snap_extra_skills = _materialize_overlay_extra_mounts(
        host_workflow,
        resolved_package,
        resolved_extra_kbs=resolved_extra_kbs,
        resolved_extra_skills=resolved_extra_skills,
    )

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
        for kb in host_workflow.base_session_knowledge
        if kb.source_directory
    }
    extra_declared_sources = {kb.source_directory.resolve() for kb in resolved_extra_kbs}
    candidate_kb_candidates: list[Path] = []
    if candidate_kb_root.is_dir():
        candidate_kb_candidates.append(candidate_kb_root.resolve())
    candidate_kb_candidates.extend(kb.directory.resolve() for kb in snap_extra_kbs)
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
        package_dir=resolved_package,
        source_dir=resolved_source,
        workflow_cls=workflow_type,
        delegate=delegate,
        prompts_dirs=merged_prompts,
        knowledge_dirs=merged_kb,
        resolved_extra_knowledge=resolved_extra_kbs,
        resolved_extra_skills=resolved_extra_skills,
        snapshotted_extra_knowledge=snap_extra_kbs,
        snapshotted_extra_skills=snap_extra_skills,
    )
    delegate.__dict__["_overlay_binding"] = overlay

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
    if (resolved_package / "prompts" / "checker" / "system.j2").is_file():
        render_prompt_from_dirs(
            "checker/system.j2",
            (*overlay.prompts_dirs, SIDECAR_CHECKER_PROMPTS_DIR),
            test_ctx,
        )
    if (resolved_package / "prompts" / "auditor" / "system.j2").is_file():
        render_prompt_from_dirs(
            "auditor/system.j2",
            (*overlay.prompts_dirs, SIDECAR_WATCHDOG_PROMPTS_DIR),
            test_ctx,
        )
    if (resolved_package / "prompts" / "knowledge" / "system.j2").is_file():
        render_prompt_from_dirs(
            "knowledge/system.j2",
            (
                *overlay.prompts_dirs,
                SIDECAR_KNOWLEDGE_LIVE_PROMPTS_DIR,
                SIDECAR_KNOWLEDGE_COMMON_PROMPTS_DIR,
            ),
            test_ctx,
        )

    candidate_prompts_root = resolved_package / "prompts"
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
    snapshot_dir: Path | None = None,
    fallback_dir: Path | None = None,
    fallback_snapshot_dir: Path | None = None,
    previous_dir: Path | None = None,
    previous_snapshot_dir: Path | None = None,
    error: str | None = None,
    switched_at_elapsed_seconds: float = 0.0,
    snapshot_portable: bool = True,
) -> None:
    """Atomically write `<session>/runtime/active_workflow.json` and update portable snapshots if needed."""
    state_path = runtime_directory(session_directory) / ACTIVE_WORKFLOW_STATE_NAME
    payload: dict[str, object] = {
        "status": status,
        "workflow_dir": str(workflow_dir),
        "class_name": class_name,
        "host_workflow_spec": host_workflow_spec,
        "fallback_dir": str(fallback_dir) if fallback_dir is not None else None,
        "previous_workflow_dir": str(previous_dir) if previous_dir is not None else None,
        "switched_at_elapsed_seconds": round(float(switched_at_elapsed_seconds), 3),
        "error": error,
    }
    if snapshot_dir is not None:
        payload["snapshot_dir"] = str(snapshot_dir)
    if fallback_snapshot_dir is not None:
        payload["fallback_snapshot_dir"] = str(fallback_snapshot_dir)
    if previous_snapshot_dir is not None:
        payload["previous_snapshot_dir"] = str(previous_snapshot_dir)
    try:
        write_private_text(state_path, json.dumps(payload, indent=2) + "\n")
        if snapshot_portable:
            snapshot_active_workflow_overlay(session_directory)
    except OSError as exc:
        logger.warning("Failed to persist active workflow state at {}: {}", state_path, exc)


def find_hot_switch_incompatible_overrides(workflow_class: type[BaseWorkflow]) -> list[str]:
    """Return structural or non-delegated base overrides that break live `.workflow-switch` parity.

    Checks both explicit `HOT_SWITCH_INCOMPATIBLE_OVERRIDES` (`__init__`, `agent_roles`,
    `extra_subflow_workers`) and any override of an existing non-delegated attribute or method on
    `TaskDefaultWorkflow` / `BaseWorkflow` (such as `run_workflow` or `on_mature_promoted`) that
    `WorkflowOverlayController` does not delegate during live hot-switch. New candidate-defined
    helper methods and attributes not present on the base class remain allowed.
    """
    allowed_delegated = frozenset(
        (*HOT_SWITCH_DELEGATED_CLASS_ATTRS, *HOT_SWITCH_DELEGATED_HOOKS, "workflow_package_dir")
    )
    base_cls = next(
        (
            cls
            for cls in workflow_class.__mro__
            if cls is BaseWorkflow
            or cls.__module__.startswith(("forersi.workflows.", "forersi.workflow_runtimes."))
        ),
        BaseWorkflow,
    )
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
        for attr_name in cls.__dict__:
            if attr_name in found or attr_name in allowed_delegated:
                continue
            if (attr_name.startswith("__") and attr_name.endswith("__")) or attr_name.startswith(
                "_abc_"
            ):
                continue
            if hasattr(base_cls, attr_name):
                found.append(attr_name)
    return found


def _method_invokes_parent_hook(
    fn: object,
    hook_name: str,
    *,
    parent_class_names: frozenset[str],
) -> bool:
    """Return `True` when `fn`'s AST calls `super().<hook_name>(...)` or `<Parent>.<hook_name>(...)`."""
    if not callable(fn):
        return True
    raw_fn = inspect.unwrap(fn)
    try:
        source = textwrap.dedent(inspect.getsource(raw_fn))
        tree = ast.parse(source)
    except (OSError, TypeError, SyntaxError):
        return True
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        callee = node.func
        if not isinstance(callee, ast.Attribute) or callee.attr != hook_name:
            continue
        target = callee.value
        if (
            isinstance(target, ast.Call)
            and isinstance(target.func, ast.Name)
            and target.func.id == "super"
        ):
            return True
        if isinstance(target, ast.Name) and target.id in parent_class_names:
            return True
    return False


def find_non_compositional_overlay_hooks(workflow_class: type[BaseWorkflow]) -> list[str]:
    """Return violations for delegated `TaskDefaultWorkflow` hooks overridden without calling `super()`.

    Under `WorkflowOverlayController`, `super()` on a live overlay delegate is recursion-guarded
    (`_overlay_host` + `BASE_VALIDATED_HOOK`) while standalone `--workflow <dir>` launches and
    multi-generation overlay chains (`#0 -> #1 -> #2`) execute `super()` directly to preserve
    base Jinja context keys, submission physical safeguards, and parent overlay additions.
    """
    is_task_default_subclass = any(
        base.__name__ == "TaskDefaultWorkflow" and hasattr(base, "activate_workflow_directory")
        for base in workflow_class.__mro__
    )
    if not is_task_default_subclass:
        return []
    violations: list[str] = []
    for cls in workflow_class.__mro__:
        if (
            cls is BaseWorkflow
            or cls is object
            or cls.__module__.startswith(("forersi.workflows.", "forersi.workflow_runtimes."))
        ):
            break
        parent_names = frozenset(base.__name__ for base in cls.__mro__[1:])
        for hook_name in HOT_SWITCH_DELEGATED_HOOKS:
            if hook_name not in cls.__dict__:
                continue
            raw_attr = cls.__dict__[hook_name]
            if not _method_invokes_parent_hook(
                raw_attr,
                hook_name,
                parent_class_names=parent_names,
            ):
                violations.append(
                    f"`{cls.__name__}.{hook_name}` overrides a delegated `TaskDefaultWorkflow` hook "
                    f"without calling `super().{hook_name}(...)`. Under `WorkflowOverlayController`, "
                    "`super()` is a safe recursion-guarded pass-through on live `.workflow-switch` "
                    "and preserves base context/safeguards on standalone `--workflow <dir>` launches."
                )
    return violations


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
        portable_active = runtime_directory(session_directory) / PORTABLE_ACTIVE_WORKFLOW_DIR_NAME
        if (portable_active / "workflow.py").is_file():
            return portable_active.resolve()
    return resolve_archived_workflow_source(session_directory, raw_target)
