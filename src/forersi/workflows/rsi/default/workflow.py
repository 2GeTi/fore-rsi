# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Workflow-layer `RsiDefaultWorkflow` orchestrating inner task supervision and live `.workflow-switch` evolution.

Owns the `RsiDefaultWorkflow` lifecycle, checkpoint bindings, combined budget enforcement, and
Watchdog/Coordinator/Knowledge hooks. Inner-session bootstrap/cascades live in `inner_sessions.py`,
telemetry/wake-filtering/rollback recovery live in `inner_telemetry.py`, and candidate overlay
validation/graduation handoff live in `candidate_overlay.py`.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import hashlib
import json
import sqlite3
import sys
from asyncio import CancelledError
from collections.abc import Mapping, Sequence
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import Any, ClassVar, Literal, cast

from loguru import logger

from forersi.agent_runtimes.usage.summary import (
    SessionUsageSummary,
    TokenUsage,
    normalize_harness_usage_map,
)
from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.sessions.location import resolve_local_workflow_spec_dir
from forersi.utils.paths import prune_covered_directories, remove_directory_tree, safe_expanduser
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
    ExplorationItem,
    ExplorationPool,
)
from forersi.workflow_runtimes.exploration_pool.cycle_checkpoint import load_pool_checkpoint
from forersi.workflow_runtimes.exploration_pool.lead_checker_workflow import (
    LeadCheckerPoolWorkflow,
)
from forersi.workflow_runtimes.exploration_pool.operator_intent import operator_intent_file_path
from forersi.workflow_runtimes.exploration_pool.task import Task, TaskRevision
from forersi.workflow_runtimes.exploration_pool.task_state import (
    ExplorationCadencePolicy,
    enqueue_knowledge_curation_request,
    is_cadence_override_superseded,
    read_declared_knowledge_curation_interval,
    read_latest_task_revision_with_number,
    read_task_cadence_revisions,
    read_task_revision_by_number,
    resolve_exploration_cadence_policy,
)
from forersi.workflow_runtimes.exploration_pool.team_quotas import (
    apply_watchdog_cadence_overrides,
    sync_checkpoint_cadence_overrides,
)
from forersi.workflow_runtimes.handoffs.briefing import KickDirective, Turn1Briefing
from forersi.workflow_runtimes.handoffs.quota_recovery import (
    effective_quota_auto_resume_enabled,
    quota_auto_resume_due_signature,
    spawn_detached_session_resume,
)
from forersi.workflow_runtimes.handoffs.turn_errors import first_recoverable_fault
from forersi.workflow_runtimes.monitoring.budget_pacing import (
    EffectiveSessionBudgetSnapshot,
    collect_richer_session_usage,
    select_richer_session_usage,
    write_parent_outer_session_pointer,
)
from forersi.workflow_runtimes.monitoring.session_monitor import (
    SessionMonitor,
    collect_target_accessible_directories,
    resolve_monitored_session_target,
)
from forersi.workflow_runtimes.runtime.run_settlement import (
    drain_tasks_uncancelled,
    run_teardown_sequence,
)
from forersi.workflow_runtimes.runtime.session_records import read_workflow_session
from forersi.workflow_runtimes.types import WorkflowState
from forersi.workflows.sidecar.knowledge.dossier import collect_settled_empirical_node_ids
from forersi.workflows.sidecar.knowledge.live.attach import (
    ATTACHED_KNOWLEDGE_LIVE_SIDECAR_NAME,
    AttachedKnowledgeLiveSidecar,
)
from forersi.workflows.sidecar.knowledge.staging import (
    STAGING_STATE_FILENAME,
    read_staged_knowledge_state,
)
from forersi.workflows.sidecar.watchdog.attach import run_attached_watchdog_sidecar
from forersi.workflows.task.default.overlay import (
    ACTIVE_WORKFLOW_STATE_NAME,
    WORKFLOW_SWITCH_REQUEST_NAME,
    effective_active_workflow_dir,
    parse_workflow_switch_request,
)

from . import KNOWLEDGE_DIR, PROMPTS_DIR
from .candidate_overlay import write_upstream_graduation_handoff
from .checkpoint import (
    CHECKERS_WORKGROUP_NAME,
    CHECKPOINT_FILENAME,
    SUPERVISORS_WORKGROUP_NAME,
    RsiCheckpoint,
)
from .inner_sessions import (
    cleanup_managed_inner_sessions,
    default_outer_wave_events,
    extract_reference_session_directories,
    finalize_paused_managed_inner_sessions,
    resolve_coupled_inner_workflow_spec,
    resolve_existing_inner_directories,
    resume_paused_managed_inner_sessions,
    stop_managed_inner_sessions,
    sync_outer_cadence_to_managed_inner,
    sync_outer_inner_roles_to_managed_inners,
    sync_outer_operator_intent_to_inner,
)
from .inner_telemetry import (
    collect_managed_inner_usages,
    collect_managed_inner_usages_from_refs,
    combined_spend_telemetry,
)
from .supervision_loop import run_supervision_subflow
from .tools import CheckerAgent, CoordinatorAgent, SupervisorAgent

__all__ = [
    "CHECKERS_WORKGROUP_NAME",
    "CHECKPOINT_FILENAME",
    "SUPERVISORS_WORKGROUP_NAME",
    "RsiCheckpoint",
    "RsiDefaultWorkflow",
]


class RsiDefaultWorkflow(LeadCheckerPoolWorkflow[RsiCheckpoint, SupervisorAgent, CheckerAgent]):
    """Orchestrate reactive `Supervisor` workflow evolution and 2-pass blind `Checker` verification."""

    workflow_name = "rsi-default"
    prompts_dirs: ClassVar[tuple[Path, ...]] = (PROMPTS_DIR,)
    knowledge: ClassVar[tuple[str | Path, ...]] = ("workflows",)
    knowledge_dirs: ClassVar[tuple[Path, ...]] = (KNOWLEDGE_DIR,)
    uses_resident_coordinator: ClassVar[bool] = True
    agent_roles: ClassVar[Mapping[str, type[BaseAgent]]] = {
        CoordinatorAgent.role_name: CoordinatorAgent,
        SupervisorAgent.role_name: SupervisorAgent,
        CheckerAgent.role_name: CheckerAgent,
    }
    companion_role_names: ClassVar[frozenset[str]] = frozenset({"Watchdog", "Knowledge"})
    watchdog_preemptable_role_names: ClassVar[frozenset[str]] = frozenset(
        {SupervisorAgent.role_name}
    )
    checkpoint_cls = RsiCheckpoint
    coordinator_role_cls = CoordinatorAgent
    lead_role_cls = SupervisorAgent
    checker_role_cls = CheckerAgent
    lead_workgroup_name = SUPERVISORS_WORKGROUP_NAME
    checker_workgroup_name = CHECKERS_WORKGROUP_NAME
    lead_checkpoint_field = "supervisor_name"
    session_concluded_reason = "RSI workflow session concluded."
    supports_progress_charts: ClassVar[bool] = True

    def __init__(
        self,
        config: WorkflowConfig,
        session_directory: Path,
        *,
        cache_directory: Path | None = None,
    ) -> None:
        super().__init__(config, session_directory, cache_directory=cache_directory)
        self.inner_monitor = SessionMonitor(self.session_directory.parent.resolve())
        self.inner_bootstrap_in_progress = False
        self.lead_subflow_concluded = False
        self.last_combined_budget_refresh_at = 0.0
        self._budget_refresh_in_progress = False
        self._cached_inner_usage: tuple[TokenUsage, dict[str, TokenUsage]] | None = None
        self.auto_resumed_inner_quota_signatures: set[tuple[str, tuple[int, int]]] = set()
        self._cadence_synced_inners: set[Path] = set()
        self._pending_inner_roles_sync: dict[str, list[Any]] | None = None
        self.knowledge_live_sidecar = AttachedKnowledgeLiveSidecar(self)
        self._knowledge_sidecar_task: asyncio.Task[None] | None = None
        self._lead_subflow_active: bool = False
        self._running_loop: asyncio.AbstractEventLoop | None = None

    def _outer_knowledge_sidecar_workflow_runtime_dir(self) -> Path:
        """Return `<outer>/subworkflows/sidecar-knowledge-live/runtime/workflow`."""
        return (
            self.session_directory
            / WorkflowConfig.SUBWORKFLOWS_DIR_NAME
            / ATTACHED_KNOWLEDGE_LIVE_SIDECAR_NAME
            / WorkflowConfig.RUNTIME_DIR_NAME
            / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        )

    def _cleanup_legacy_outer_knowledge_staging_dirs(self) -> None:
        """Remove legacy pre-#460 `pending_draft/` and `pending_review/` directory residue."""
        wf_rt = self._outer_knowledge_sidecar_workflow_runtime_dir()
        if not wf_rt.is_dir():
            return
        for legacy_name in ("pending_draft", "pending_review"):
            legacy_dir = wf_rt / legacy_name
            if legacy_dir.exists() or legacy_dir.is_symlink():
                remove_directory_tree(legacy_dir, ignore_errors=True)

    def _has_persisted_outer_knowledge_sidecar_state(self) -> bool:
        """Return `True` when `<outer>/subworkflows/sidecar-knowledge-live/` holds prior work or staged state."""
        wf_rt = self._outer_knowledge_sidecar_workflow_runtime_dir()
        if not wf_rt.is_dir():
            return False
        staged_state = read_staged_knowledge_state(wf_rt / STAGING_STATE_FILENAME)
        if staged_state is not None and staged_state.status in ("drafting", "pending_review"):
            return True
        ckpt_file = wf_rt / "checkpoint.json"
        if ckpt_file.is_file():
            with suppress(OSError, ValueError, TypeError):
                raw = json.loads(ckpt_file.read_text(encoding="utf-8"))
                if isinstance(raw, Mapping) and (
                    int(raw.get("curation_turn_number") or 0) > 0
                    or bool(raw.get("pending_scout_focuses"))
                    or bool((raw.get("pending_feedback") or "").strip())
                ):
                    return True
        return False

    def _should_start_outer_knowledge_sidecar(self) -> bool:
        """Return `True` only when outer `rsi-default` has genuine outer knowledge work to curate."""
        return (
            self._has_unprocessed_outer_empirical_nodes()
            or self._has_persisted_outer_knowledge_sidecar_state()
        )

    def _ensure_outer_knowledge_sidecar_running(self) -> None:
        """Lazily spawn `self.knowledge_live_sidecar.run()` only when outer knowledge work exists."""
        if (
            self.shutting_down
            or not self._lead_subflow_active
            or self.stop_requested.is_set()
            or self.task.should_stop
        ):
            return
        if self._knowledge_sidecar_task is not None and not self._knowledge_sidecar_task.done():
            return
        with suppress(RuntimeError):
            loop = asyncio.get_running_loop()
            self._knowledge_sidecar_task = loop.create_task(self.knowledge_live_sidecar.run())

    def notify_knowledge_curation_progress(self) -> None:
        """Lazily start outer `knowledge_live_sidecar` once outer empirical candidates settle."""
        if self._has_unprocessed_outer_empirical_nodes():
            self._ensure_outer_knowledge_sidecar_running()
        super().notify_knowledge_curation_progress()

    # ------------------------------------------------------------------
    # Primary lifecycle entry and teardown
    # ------------------------------------------------------------------

    async def run_lead_subflow(self, workspace_id: str) -> None:
        """Drive `RSI_STATE_GRAPH` concurrently with attached `Watchdog` and lazy `Knowledge` sidecar.

        Lifecycle flow:
            [resume] --> resume_paused_managed_inner_sessions
            --> spawn Watchdog sidecar (+ lazy Knowledge sidecar only when outer empirical work exists)
            --> `run_supervision_subflow`
            --> [finally]: latch primary exit + drain spawned sidecars uncancelled
        """
        self._running_loop = asyncio.get_running_loop()
        self.lead_subflow_concluded = False
        if self.checkpoint.managed_inner_sessions:
            await self.refresh_combined_budget_usage_async(force=True)
        else:
            self.poll_pause_at_cost_limit()
        if self.shutting_down or self.stop_requested.is_set() or self.task.should_stop:
            return
        resumed_inners: list[str] = []
        if self.resume and not self.standby:
            resumed_inners = await resume_paused_managed_inner_sessions(self)
        self._lead_subflow_active = True
        watchdog_task = asyncio.create_task(run_attached_watchdog_sidecar(self))
        await asyncio.to_thread(self._cleanup_legacy_outer_knowledge_staging_dirs)
        if self._should_start_outer_knowledge_sidecar():
            self._ensure_outer_knowledge_sidecar_running()
        try:
            self.lead_subflow_concluded = await run_supervision_subflow(
                self,
                workspace_id,
                resumed_inner_sessions=resumed_inners,
            )
        finally:
            self._lead_subflow_active = False
            active_exc = sys.exc_info()[1]
            self._latch_lead_primary_exit(active_exc)
            concluding_completed = self.lead_subflow_concluded or self.is_concluding_as_completed()
            if active_exc is not None and not concluding_completed:
                self.pausing_on_shutdown = True
            sidecar_tasks: list[asyncio.Task[Any]] = [watchdog_task]
            if self._knowledge_sidecar_task is not None:
                sidecar_tasks.append(self._knowledge_sidecar_task)
            knowledge_started = (
                self._knowledge_sidecar_task is not None
                or self.knowledge_live_sidecar.subworkflow is not None
            )
            await run_teardown_sequence(
                lambda: drain_tasks_uncancelled(tuple(sidecar_tasks), cancel=True),
                *(
                    (lambda: self.knowledge_live_sidecar.close(completed=concluding_completed),)
                    if knowledge_started
                    else ()
                ),
            )
            self._knowledge_sidecar_task = None

    async def close_workflow(self) -> None:
        """Wake and close attached `Watchdog` and any started `Knowledge` sidecar before releasing resources."""
        self.watchdog_wake.set()
        concluding_completed = self.lead_subflow_concluded or self.is_concluding_as_completed()
        knowledge_started = (
            self._knowledge_sidecar_task is not None
            or self.knowledge_live_sidecar.subworkflow is not None
        )
        await run_teardown_sequence(
            *(
                (lambda: self.knowledge_live_sidecar.close(completed=concluding_completed),)
                if knowledge_started
                else ()
            ),
            super().close_workflow,
        )

    async def after_lead_subflow(self) -> None:
        """Pause or stop managed detached inner sessions on exit and write graduation handoff."""
        active_exc = sys.exc_info()[1]
        settled_kind = self.run_settlement.kind
        is_recoverable_fault = (
            active_exc is not None and first_recoverable_fault(active_exc) is not None
        )
        cancelled_hard_stop = (
            isinstance(active_exc, CancelledError) and not self.standby and settled_kind != "paused"
        )
        recorded_stop = self.task.recorded_stop
        is_resumable_pause = (
            not self.lead_subflow_concluded
            and settled_kind != "completed"
            and not cancelled_hard_stop
            and (
                settled_kind == "paused"
                or is_recoverable_fault
                or self.operator_pause_reason is not None
                or (recorded_stop is not None and recorded_stop.is_budget_limit)
            )
            and (recorded_stop is None or recorded_stop.is_budget_limit)
        )
        if self.lead_subflow_concluded or self.task.should_stop or self.stop_requested.is_set():
            await stop_managed_inner_sessions(self, pause_only=is_resumable_pause)
        if not self.storage_abandoned and not self.exploration_pool.is_empty():
            await asyncio.to_thread(write_upstream_graduation_handoff, self)

    @classmethod
    async def cleanup_stopped_session_resources(
        cls,
        session_directory: Path,
        *,
        reason: str,
        retire: bool = False,
    ) -> None:
        """Cascade explicit stop/delete resource teardown across managed non-reference inner sessions."""
        await super().cleanup_stopped_session_resources(
            session_directory,
            reason=reason,
            retire=retire,
        )
        await cleanup_managed_inner_sessions(
            cls,
            session_directory,
            reason=reason,
            retire=retire,
        )

    @classmethod
    async def finalize_paused_session_stop(cls, session_directory: Path, reason: str) -> None:
        """Finalize a paused `rsi-default` session offline and cascade terminal stop to managed inner sessions."""
        saved_checkpoint: RsiCheckpoint | None = None
        with suppress(OSError, ValueError, KeyError, TypeError):
            saved_checkpoint = cast(
                "RsiCheckpoint",
                load_pool_checkpoint(session_directory, cls.checkpoint_cls),
            )
        await super().finalize_paused_session_stop(session_directory, reason)
        await finalize_paused_managed_inner_sessions(
            cls,
            session_directory,
            reason,
            saved_checkpoint=saved_checkpoint,
        )

    # ------------------------------------------------------------------
    # Read-only session, inner-target, directory, and spend queries
    # ------------------------------------------------------------------

    @classmethod
    def resolve_coupled_inner_workflow_spec(
        cls,
        *,
        task_text: str = "",
        reference_workflow_specs: Sequence[str] = (),
    ) -> str | None:
        """Resolve the coupled inner Task-layer workflow spec for pre-flight `forersi check` verification."""
        return resolve_coupled_inner_workflow_spec(
            outer_workflow_name=cls.workflow_name,
            outer_workflow_cls=cls,
            task_text=task_text,
            reference_workflow_specs=reference_workflow_specs,
        )

    def default_outer_wave_events(
        self,
        inner_dir: Path | None = None,
        *,
        node_duration_p50_seconds: float | None = None,
    ) -> int:
        """Compute default macro wave wakeup size scaled from inner slots and node duration p50."""
        return default_outer_wave_events(
            self,
            inner_dir,
            node_duration_p50_seconds=node_duration_p50_seconds,
        )

    @classmethod
    def extra_paused_checkpoint_reset(cls) -> dict[str, object]:
        """Clear `observing_candidate_id`, `current_stage`, and `blind_check_candidate_id` when finalized offline."""
        return {
            "observing_candidate_id": None,
            "current_stage": None,
            "blind_check_candidate_id": None,
        }

    def recover_interrupted_confirmation_status(self, item: ExplorationItem) -> str:
        """Restore `observing_candidate_id` back to `'experimenting'`, else `'exploring'`."""
        return (
            "experimenting"
            if self.checkpoint.observing_candidate_id == item.exploration_id
            else "exploring"
        )

    def active_workflow_source(self) -> str:
        """Return canonical workflow spec governing this RSI session."""
        return str(self.config.workflow_name)

    def baseline_workspace_path(self) -> Path | None:
        """Return `#0`'s resolved workflow snapshot directory when registered."""
        try:
            baseline = self.exploration_pool.get(BASELINE_ID)
        except FileNotFoundError:
            return None
        if baseline.code_workspace_path and Path(baseline.code_workspace_path).is_dir():
            return Path(baseline.code_workspace_path).resolve()
        return None

    def resolve_active_inner_directory(self) -> Path | None:
        """Return the active or first managed inner session directory on disk without mutating state."""
        candidates = self.list_existing_managed_inner_directories(exclude_references=False)
        return candidates[0] if candidates else None

    def lead_saved_idle_state(self) -> str:
        """Surface `'waiting'` while a managed inner session is actively running, else `'sleeping'`."""
        return "waiting" if self.has_live_running_inner_session() else "sleeping"

    def has_live_running_inner_session(self) -> bool:
        """Return `True` when the active or any managed inner session is currently `RUNNING`."""
        for resolved in self.list_existing_managed_inner_directories(exclude_references=False):
            session = read_workflow_session(resolved)
            if (
                session is not None
                and str(session.get("state") or "").strip().lower() == WorkflowState.RUNNING.value
            ):
                return True
        return False

    def workflow_accessible_directories(self) -> tuple[Path, ...]:
        """Grant read access to managed and active inner session directories."""
        base_dirs = list(super().workflow_accessible_directories())
        for inner_dir in self.list_existing_managed_inner_directories(exclude_references=False):
            for extra in collect_target_accessible_directories(inner_dir):
                if extra not in base_dirs:
                    base_dirs.append(extra)
        return prune_covered_directories(base_dirs)

    def canonical_inner_session_key(self, session_ref: str | None) -> str | None:
        """Normalize `session_ref` to `<session_name>` under `output_root` or a resolved path."""
        cleaned = (session_ref or "").strip()
        if not cleaned:
            return None
        output_root = self.session_directory.parent.resolve()
        with suppress(OSError, ValueError):
            name, _, target_dir = resolve_monitored_session_target(output_root, cleaned)
            resolved = target_dir.resolve()
            if resolved == self.session_directory.resolve():
                return None
            return str(resolved) if resolved.parent != output_root else name
        return cleaned

    def collect_managed_inner_usages(
        self,
    ) -> tuple[TokenUsage, dict[str, TokenUsage], dict[Path, SessionUsageSummary]]:
        """Collect `TokenUsage` totals across detached managed inner sessions."""
        return collect_managed_inner_usages(self)

    def combined_spend_telemetry(self) -> dict[str, object]:
        """Return outer, managed-inner, combined, and workers-vs-oversight/knowledge spend telemetry."""
        return combined_spend_telemetry(self)

    def reference_session_directories(self) -> frozenset[Path]:
        """Return resolved read-only `--reference` source directories attached to this session."""
        return extract_reference_session_directories(
            self.session_directory,
            extra_refs=tuple(ref.directory for ref in self.reference_sessions),
        )

    def list_existing_managed_inner_directories(
        self,
        *,
        exclude_references: bool = True,
        include_active: bool = True,
    ) -> tuple[Path, ...]:
        """Return deduplicated on-disk directories for active and managed inner sessions."""
        raw_refs = (
            (self.checkpoint.active_inner_session or "", *self.checkpoint.managed_inner_sessions)
            if include_active
            else tuple(self.checkpoint.managed_inner_sessions)
        )
        return resolve_existing_inner_directories(
            self.session_directory,
            raw_refs,
            readonly_refs=self.reference_session_directories()
            if exclude_references
            else frozenset(),
        )

    # ------------------------------------------------------------------
    # State mutations, inner bindings, cadence sync, and budget polling
    # ------------------------------------------------------------------

    def after_checkpoint_restored(self) -> None:
        """Restore resident Coordinator state and refresh combined outer + inner budget accounting."""
        super().after_checkpoint_restored()
        self.refresh_combined_budget_usage(force=True)

    def live_protected_workspace_ids(self) -> set[str]:
        """Protect active/observed outer candidates AND any outer workspaces still referenced by managed inner sessions."""
        protected = super().live_protected_workspace_ids()
        if self.checkpoint.blind_check_candidate_id:
            protected.add(self.checkpoint.blind_check_candidate_id.strip())
        referenced_dirs: set[Path] = set()
        if (
            self.checkpoint.first_lap_hypothesis is not None
            and self.checkpoint.first_lap_hypothesis.switched_workflow_dir.strip()
            and (
                expanded_switched := safe_expanduser(
                    self.checkpoint.first_lap_hypothesis.switched_workflow_dir
                )
            )
            is not None
        ):
            with suppress(OSError):
                referenced_dirs.add(expanded_switched.resolve())
        for inner_dir in self.list_existing_managed_inner_directories(exclude_references=True):
            runtime_dir = inner_dir / WorkflowConfig.RUNTIME_DIR_NAME
            rec_path = runtime_dir / WorkflowConfig.SESSION_RECORD_NAME
            if rec_path.is_file():
                with suppress(OSError, UnicodeError, json.JSONDecodeError):
                    rec_payload = json.loads(rec_path.read_text(encoding="utf-8"))
                    if isinstance(rec_payload, Mapping):
                        spec_dir = resolve_local_workflow_spec_dir(
                            str(rec_payload.get("workflow_spec") or "")
                        )
                        if spec_dir is not None:
                            referenced_dirs.add(spec_dir.resolve())
            active_wf_path = runtime_dir / ACTIVE_WORKFLOW_STATE_NAME
            if active_wf_path.is_file():
                with suppress(OSError, UnicodeError, json.JSONDecodeError):
                    payload = json.loads(active_wf_path.read_text(encoding="utf-8"))
                    if isinstance(payload, Mapping):
                        eff_dir = effective_active_workflow_dir(payload)
                        if eff_dir is not None:
                            referenced_dirs.add(eff_dir)
                        prev_raw = str(payload.get("previous_workflow_dir") or "").strip()
                        if (
                            str(payload.get("status") or "").strip().lower() == "active"
                            and prev_raw
                            and (expanded_prev := safe_expanduser(prev_raw)) is not None
                        ):
                            referenced_dirs.add(expanded_prev.resolve())
            switch_path = runtime_dir / WORKFLOW_SWITCH_REQUEST_NAME
            if switch_path.is_file():
                with suppress(OSError):
                    req = parse_workflow_switch_request(
                        switch_path.read_text(encoding="utf-8", errors="replace")
                    )
                    if req is not None:
                        referenced_dirs.add(req.workflow_dir.resolve())
            db_file = inner_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME
            if db_file.is_file():
                with suppress(OSError, sqlite3.Error, ValueError):
                    for inner_item in ExplorationPool(inner_dir, read_only=True).list():
                        if inner_item.status not in ACTIVE_EXPLORATION_STATUSES:
                            continue
                        raw_src = (inner_item.workflow_source or "").strip()
                        if raw_src and (src_path := safe_expanduser(raw_src)) is not None:
                            if src_path.name == "workflow.py":
                                src_path = src_path.parent
                            if src_path.exists():
                                referenced_dirs.add(src_path.resolve())
        if referenced_dirs:
            for item in self.exploration_pool.list():
                if item.exploration_id and item.code_workspace_path:
                    with suppress(OSError):
                        ws_resolved = Path(item.code_workspace_path).resolve()
                        if ws_resolved in referenced_dirs:
                            protected.add(item.exploration_id)
        return protected

    def extra_retire_cleanup(self) -> None:
        """Clear `observing_candidate_id` when retiring active candidates."""
        self.checkpoint.observing_candidate_id = None

    def explicit_outer_knowledge_curation_interval(
        self,
        *,
        revision_number: int | None = None,
        revision_payload: Mapping[str, object] | None = None,
    ) -> int | None:
        """Return outer's explicit `knowledge_curation_interval` (override or declared), or `None` when omitted."""
        if revision_payload is None:
            latest_num, latest_payload = read_latest_task_revision_with_number(
                self.session_directory
            )
        else:
            latest_payload = revision_payload
            latest_num = (
                revision_number
                if revision_number is not None
                else read_latest_task_revision_with_number(self.session_directory)[0]
            )
        declared_kb = read_declared_knowledge_curation_interval(latest_payload)
        ovr_kb = self.checkpoint.knowledge_curation_interval_override
        if ovr_kb is not None:
            policy_rev = int(self.checkpoint.exploration_policy_revision or 0)
            if policy_rev <= 0 or latest_num <= policy_rev:
                return ovr_kb
            explicit_revs = read_task_cadence_revisions(self.session_directory)
            recorded_payload = read_task_revision_by_number(self.session_directory, policy_rev)
            if not is_cadence_override_superseded(
                "knowledge_curation_interval",
                policy_revision=policy_rev,
                latest_revision=latest_num,
                current_value=declared_kb,
                recorded_value=read_declared_knowledge_curation_interval(recorded_payload),
                explicit_cadence_revisions=explicit_revs,
                has_recorded_revision=recorded_payload is not None,
            ):
                return ovr_kb
        return declared_kb

    def effective_exploration_policy(
        self,
        inner_dir: Path | None = None,
    ) -> ExplorationCadencePolicy:
        """Resolve the single authoritative `ExplorationCadencePolicy` across outer and managed inner sessions."""
        outer_policy = resolve_exploration_cadence_policy(
            self.session_directory,
            checkpoint_data=self.checkpoint.model_dump(mode="json"),
        )
        candidate_inner = inner_dir or self.resolve_active_inner_directory()
        if (
            candidate_inner is not None
            and candidate_inner != self.session_directory.resolve()
            and read_latest_task_revision_with_number(candidate_inner)[0] > 0
        ):
            inner_policy = resolve_exploration_cadence_policy(candidate_inner)
            explicit_outer_kb = self.explicit_outer_knowledge_curation_interval()
            return ExplorationCadencePolicy(
                max_inflight_syntheses=inner_policy.max_inflight_syntheses,
                min_non_merge_nodes_between_syntheses=inner_policy.min_non_merge_nodes_between_syntheses,
                impasse_restudy_streak=inner_policy.impasse_restudy_streak,
                knowledge_curation_interval=(
                    explicit_outer_kb
                    if explicit_outer_kb is not None
                    else inner_policy.knowledge_curation_interval
                ),
                watchdog_reflection_interval=outer_policy.watchdog_reflection_interval,
                has_overrides=inner_policy.has_overrides or outer_policy.has_overrides,
            )
        return outer_policy

    def sync_exploration_policy_from_revision(
        self,
        *,
        previous: TaskRevision | None = None,
        current: TaskRevision | None = None,
    ) -> None:
        """Yield outer Watchdog cadence overrides to explicit outer `TaskRevision` edits and sync managed inner tasks."""
        rev = sync_checkpoint_cadence_overrides(
            self,
            ("knowledge_curation_interval", "watchdog_reflection_interval"),
            previous=previous,
            current=current,
        )
        if rev is None:
            return
        curr_c = rev.task_submission.constraints
        explicit_revs = read_task_cadence_revisions(self.session_directory)
        pending_roles = self._pending_inner_roles_sync
        if (
            previous is not None
            or pending_roles is not None
            or any(v == rev.revision_number for v in explicit_revs.values())
        ):
            prev_c = previous.task_submission.constraints if previous is not None else None
            updates = {
                key: getattr(curr_c, key)
                for key in (
                    "max_inflight_syntheses",
                    "min_non_merge_nodes_between_syntheses",
                    "impasse_restudy_streak",
                    "knowledge_curation_interval",
                    "watchdog_reflection_interval",
                )
                if explicit_revs.get(key, 0) == rev.revision_number
                or (prev_c is not None and getattr(curr_c, key) != getattr(prev_c, key))
            }
            if "knowledge_curation_interval" in updates:
                self.notify_knowledge_curation_progress()
            clear_kb = (
                "knowledge_curation_interval" in updates
                and updates["knowledge_curation_interval"] is None
            )
            if clear_kb:
                updates.pop("knowledge_curation_interval", None)
            if updates or clear_kb or pending_roles:
                self._pending_inner_roles_sync = None
                for target_inner in self.list_existing_managed_inner_directories():
                    try:
                        inner_task = Task(target_inner, auto_start_clock=False)
                        if inner_task.current_task is not None:
                            inner_task.update_runtime_preferences(
                                **updates,
                                clear_knowledge_curation_interval=clear_kb,
                                team_roles=pending_roles,
                            )
                    except (OSError, ValueError, RuntimeError) as error:
                        logger.warning(
                            "Could not propagate outer cadence/role preferences to {}: {}",
                            target_inner,
                            error,
                        )

    def sync_outer_inner_roles_to_managed_inners(
        self,
        inner_roles: Mapping[str, Sequence[Any]],
        *,
        inner_dir: Path | None = None,
    ) -> list[Path]:
        """Propagate validated outer `inner_roles` updates onto already-running managed inner sessions."""
        return sync_outer_inner_roles_to_managed_inners(self, inner_roles, inner_dir=inner_dir)

    def flush_pending_inner_knowledge_requests(self, inner_dir: Path) -> None:
        """Deliver any queued `pending_inner_*` knowledge curation/scouting requests to `inner_dir`."""
        if (
            not self.checkpoint.pending_inner_knowledge_flush
            and not self.checkpoint.pending_inner_scout_focuses
        ):
            return
        resolved_inner = inner_dir.resolve()
        if (
            not resolved_inner.is_dir()
            or resolved_inner == self.session_directory.resolve()
            or resolved_inner in self.reference_session_directories()
        ):
            return
        try:
            enqueue_knowledge_curation_request(
                resolved_inner,
                flush_unsettled_batch=self.checkpoint.pending_inner_knowledge_flush,
                scout_focus=tuple(self.checkpoint.pending_inner_scout_focuses),
                reason="deferred_outer_rsi_knowledge_request",
            )
            self.checkpoint.pending_inner_knowledge_flush = False
            self.checkpoint.pending_inner_scout_focuses.clear()
            self.save_checkpoint()
        except (OSError, ValueError, RuntimeError) as error:
            logger.warning(
                "Could not flush deferred inner knowledge requests to {}: {}",
                resolved_inner,
                error,
            )

    def sync_outer_cadence_to_managed_inner(self, inner_dir: Path) -> None:
        """Propagate authoritative outer cadence settings onto a newly attached managed inner session."""
        sync_outer_cadence_to_managed_inner(self, inner_dir)

    def sync_outer_operator_intent_to_inner(self, inner_dir: Path | None = None) -> None:
        """Mirror non-conflicting outer `operator_intent.md` notes into managed inner sessions."""
        sync_outer_operator_intent_to_inner(self, inner_dir)

    def extra_prompt_context(self) -> dict[str, object]:
        """Expose outer intent paths and active exploration cadence policy across `rsi-default` prompts."""
        intent_file = operator_intent_file_path(self.session_directory)
        policy = self.effective_exploration_policy()
        return {
            "operator_intent_path": intent_file,
            "operator_intent_exists": intent_file.is_file(),
            "exploration_policy": policy,
            "max_inflight_syntheses": policy.max_inflight_syntheses,
            "min_non_merge_nodes_between_syntheses": policy.min_non_merge_nodes_between_syntheses,
            "impasse_restudy_streak": policy.impasse_restudy_streak,
            "knowledge_curation_interval": policy.knowledge_curation_interval,
            "watchdog_reflection_interval": policy.watchdog_reflection_interval,
        }

    async def deliver_lead_steering(
        self,
        note: str,
        *,
        interpreted_intent: str | None = None,
        expanded_checks: Sequence[str] | None = None,
        urgent: bool = False,
    ) -> None:
        """Persist steering to outer `shared/operator_intent.md`, mirror + notify inner `Coordinator`, and wake `Supervisor`."""
        await super().deliver_lead_steering(
            note,
            interpreted_intent=interpreted_intent,
            expanded_checks=list(expanded_checks) if expanded_checks is not None else None,
            urgent=urgent,
        )
        sync_outer_operator_intent_to_inner(self)

    async def notify_task_revision_updated(
        self,
        revision: TaskRevision,
        *,
        previous: TaskRevision | None = None,
    ) -> None:
        """Sync outer cadence overrides + task requirements to managed inner sessions and wake `Supervisor` on requirement deltas."""
        self.sync_exploration_policy_from_revision(previous=previous, current=revision)
        if previous is None or not self.same_task_requirements(previous, revision):
            sync_outer_operator_intent_to_inner(self)
        await super().notify_task_revision_updated(revision, previous=previous)

    def _resolve_writable_inner_target(
        self,
        session_ref: str,
        *,
        action_label: str,
    ) -> tuple[str, Path | None] | None:
        """Resolve `(canonical_key, inner_dir_or_none)` after rejecting read-only `--reference` targets."""
        if (canonical := self.canonical_inner_session_key(session_ref)) is None:
            return None
        readonly_refs = self.reference_session_directories()
        resolved_dir: Path | None = None
        with suppress(OSError, ValueError):
            _, _, candidate_dir = resolve_monitored_session_target(
                self.session_directory.parent.resolve(),
                canonical,
            )
            resolved_dir = candidate_dir.resolve()
        if resolved_dir is not None and resolved_dir in readonly_refs:
            raise ValueError(
                f"Refusing to {action_label} read-only `--reference` session `{session_ref}`."
            )
        return canonical, (
            resolved_dir if resolved_dir is not None and resolved_dir.is_dir() else None
        )

    def bind_active_inner_session(self, session_ref: str) -> None:
        """Set `checkpoint.active_inner_session` and sync outer `operator_intent.md` if the inner session exists."""
        resolved = self._resolve_writable_inner_target(
            session_ref, action_label="bind as `active_inner_session`"
        )
        if resolved is None:
            return
        canonical, inner_dir = resolved
        self.checkpoint.active_inner_session = canonical
        self.budget_guard.mark_coupled_dirty()
        if inner_dir is not None:
            write_parent_outer_session_pointer(inner_dir, self.session_directory)
            sync_outer_operator_intent_to_inner(self, inner_dir)
            self.flush_pending_inner_knowledge_requests(inner_dir)

    def register_managed_inner_session(self, session_ref: str, *, make_active: bool = True) -> None:
        """Register `session_ref` in `managed_inner_sessions`, write `parent_outer_session.json`, and sync intent."""
        resolved = self._resolve_writable_inner_target(
            session_ref, action_label="register as a managed inner session"
        )
        if resolved is None:
            return
        canonical, inner_dir = resolved
        if canonical not in self.checkpoint.managed_inner_sessions:
            self.checkpoint.managed_inner_sessions.append(canonical)
        if make_active:
            self.checkpoint.active_inner_session = canonical
        self.budget_guard.mark_coupled_dirty()
        if inner_dir is not None:
            from forersi.agent_runtimes.account_profiles import seed_child_session_oauth_profiles

            write_parent_outer_session_pointer(inner_dir, self.session_directory)
            seed_child_session_oauth_profiles(
                self.session_directory,
                inner_dir,
                fallback_specs=self.config.account_profiles,
                default_harness=self.config.harness_or_default,
            )
            sync_outer_operator_intent_to_inner(self, inner_dir)
            sync_outer_cadence_to_managed_inner(self, inner_dir)

    def record_candidate_inner_session(
        self,
        candidate_id: str | None,
        session_ref: str | None,
        *,
        register_managed: bool = False,
    ) -> None:
        """Associate `session_ref` with `candidate_id` in `checkpoint.candidate_inner_sessions`."""
        cid = (candidate_id or "").strip()
        canonical = self.canonical_inner_session_key(session_ref)
        if not cid or canonical is None:
            return
        if register_managed:
            self.register_managed_inner_session(canonical, make_active=False)
        existing = self.checkpoint.candidate_inner_sessions.setdefault(cid, [])
        if canonical not in existing:
            existing.append(canonical)

    def record_upstream_host_gaps(
        self,
        gaps: Sequence[Mapping[str, str]],
        *,
        candidate_id: str | None = None,
        flush_handoff: bool = True,
    ) -> None:
        """Persist verified host read-only layer `file:line` gaps and recompute `upstream_graduation.md`."""
        clean_cid = (candidate_id or "").strip().lstrip("#") or None
        existing_by_loc = {
            str(e.get("host_file_line") or "").strip(): idx
            for idx, e in enumerate(self.checkpoint.upstream_host_gaps)
            if str(e.get("host_file_line") or "").strip()
        }
        for raw_gap in gaps:
            loc = str(raw_gap.get("host_file_line") or "").strip()
            summary = str(raw_gap.get("summary") or "").strip()
            if not loc or not summary:
                continue
            entry: dict[str, str] = {
                "host_file_line": loc,
                "evidence_path": str(raw_gap.get("evidence_path") or "").strip(),
                "summary": summary,
                "status": "open",
            }
            if clean_cid:
                entry["candidate_id"] = clean_cid
            if loc in existing_by_loc:
                self.checkpoint.upstream_host_gaps[existing_by_loc[loc]] = entry
            else:
                existing_by_loc[loc] = len(self.checkpoint.upstream_host_gaps)
                self.checkpoint.upstream_host_gaps.append(entry)
        self.save_checkpoint()
        if flush_handoff:
            write_upstream_graduation_handoff(self)

    def reconcile_upstream_host_gaps(
        self,
        *,
        resolved_or_falsified_locs: Sequence[str] = (),
        invalidated_candidate_id: str | None = None,
        flush_handoff: bool = True,
    ) -> int:
        """Remove falsified/resolved host gaps from `checkpoint.upstream_host_gaps` and recompute graduation."""
        drop_locs = {loc.strip() for loc in resolved_or_falsified_locs if loc and loc.strip()}
        drop_cid = (invalidated_candidate_id or "").strip().lstrip("#") or None
        if not drop_locs and not drop_cid:
            return 0
        kept: list[dict[str, str]] = []
        removed = 0
        for entry in self.checkpoint.upstream_host_gaps:
            loc = str(entry.get("host_file_line") or "").strip()
            entry_cid = str(entry.get("candidate_id") or "").strip().lstrip("#")
            if (loc and loc in drop_locs) or (drop_cid and entry_cid == drop_cid):
                removed += 1
                continue
            kept.append(entry)
        if removed:
            self.checkpoint.upstream_host_gaps = kept
            self.save_checkpoint()
        if flush_handoff and (removed or drop_cid):
            write_upstream_graduation_handoff(self)
        return removed

    def _stage_upstream_graduation_note_on_loop(
        self,
        note: str,
        *,
        source: str,
        review_number: int | None,
        inspected_paths: Sequence[str],
    ) -> tuple[Path, str]:
        """Persist a deduplicated outer Watchdog graduation note on the event-loop thread."""
        cleaned = note.strip()
        handoff_path = (self.shared_directory / "upstream_graduation.md").resolve()
        if not cleaned:
            return handoff_path, ""
        norm_note = " ".join(cleaned.split())
        existing_notes = {
            " ".join(str(entry.get("note") or "").split())
            for entry in self.checkpoint.watchdog_graduation_notes
            if isinstance(entry, Mapping)
        }
        if norm_note not in existing_notes:
            entry: dict[str, object] = {
                "timestamp": datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%SZ"),
                "source": source,
                "note": cleaned,
                "inspected_paths": [
                    str(p).strip() for p in list(inspected_paths)[:6] if str(p).strip()
                ],
            }
            if review_number is not None:
                entry["review_number"] = int(review_number)
            self.checkpoint.watchdog_graduation_notes.append(entry)
            self.save_checkpoint()
        return handoff_path, cleaned

    def _notify_upstream_graduation_note_on_loop(
        self,
        handoff_path: Path,
        cleaned: str,
        source: str,
    ) -> None:
        """Emit the Coordinator graduation intent notice strictly on the event-loop thread."""
        if not cleaned or self.shutting_down:
            return
        norm_note = " ".join(cleaned.split())
        digest = hashlib.sha256(norm_note.encode("utf-8")).hexdigest()[:12]
        self.emit_coordinator_event(
            kind="intent_notice",
            source=source,
            summary=f"Recorded upstream graduation note in `{handoff_path}`: {cleaned}",
            coalesce_key=f"upstream_graduation:{digest}",
            relay_to_team=False,
        )

    async def record_upstream_graduation_note_async(
        self,
        note: str,
        *,
        source: str = "sidecar-watchdog",
        review_number: int | None = None,
        inspected_paths: Sequence[str] = (),
    ) -> Path:
        """Persist Watchdog graduation note on the event loop and project `upstream_graduation.md` off-loop."""
        handoff_path, cleaned = self._stage_upstream_graduation_note_on_loop(
            note,
            source=source,
            review_number=review_number,
            inspected_paths=inspected_paths,
        )
        if not cleaned:
            return handoff_path
        handoff_path = await asyncio.to_thread(write_upstream_graduation_handoff, self)
        self._notify_upstream_graduation_note_on_loop(handoff_path, cleaned, source=source)
        return handoff_path

    def record_upstream_graduation_note(
        self,
        note: str,
        *,
        source: str = "sidecar-watchdog",
        review_number: int | None = None,
        inspected_paths: Sequence[str] = (),
    ) -> Path:
        """Persist outer Watchdog graduation notes in `RsiCheckpoint` and project `upstream_graduation.md`.

        Marshals checkpoint writes and Coordinator wakeups onto the workflow event loop if invoked
        from a worker thread (`asyncio.to_thread`).
        """
        current_loop: asyncio.AbstractEventLoop | None = None
        with suppress(RuntimeError):
            current_loop = asyncio.get_running_loop()
        target_loop = self._running_loop
        if current_loop is None and target_loop is not None and not target_loop.is_closed():
            stage_fut: concurrent.futures.Future[tuple[Path, str]] = concurrent.futures.Future()

            def _run_stage() -> None:
                if stage_fut.cancelled():
                    return
                try:
                    stage_fut.set_result(
                        self._stage_upstream_graduation_note_on_loop(
                            note,
                            source=source,
                            review_number=review_number,
                            inspected_paths=inspected_paths,
                        )
                    )
                except BaseException as exc:
                    stage_fut.set_exception(exc)

            target_loop.call_soon_threadsafe(_run_stage)
            handoff_path, cleaned = stage_fut.result(timeout=15.0)
            if not cleaned:
                return handoff_path
            handoff_path = write_upstream_graduation_handoff(self)
            if not target_loop.is_closed():
                target_loop.call_soon_threadsafe(
                    self._notify_upstream_graduation_note_on_loop,
                    handoff_path,
                    cleaned,
                    source,
                )
            return handoff_path

        handoff_path, cleaned = self._stage_upstream_graduation_note_on_loop(
            note,
            source=source,
            review_number=review_number,
            inspected_paths=inspected_paths,
        )
        if not cleaned:
            return handoff_path
        handoff_path = write_upstream_graduation_handoff(self)
        self._notify_upstream_graduation_note_on_loop(handoff_path, cleaned, source=source)
        return handoff_path

    def write_upstream_graduation_handoff(self) -> Path:
        """Publish `<session>/shared/upstream_graduation.md` for Infrastructure-layer graduation."""
        return write_upstream_graduation_handoff(self)

    def on_coupled_budget_snapshot(
        self,
        eff: EffectiveSessionBudgetSnapshot | None,
    ) -> EffectiveSessionBudgetSnapshot | None:
        """Apply off-loop outer+inner spend snapshots across all stages, including active supervision."""
        raw_inner_total: TokenUsage | None = None
        raw_inner_by_harness: dict[str, TokenUsage] = {}
        if eff is not None and eff.is_coupled:
            # Extract inner spend from the unprojected snapshot before `super()` projects live outer
            # deltas into `combined_usage.total.input_tokens` (leaving `cache_read` and `by_harness` unshifted).
            raw_inner_total = eff.combined_usage.total.subtract(eff.own_usage.total)
            raw_own_by_harness = normalize_harness_usage_map(eff.own_usage.by_harness)
            raw_combined_by_harness = normalize_harness_usage_map(eff.combined_usage.by_harness)
            raw_inner_by_harness = {
                hk: delta
                for hk, hu in raw_combined_by_harness.items()
                if (delta := hu.subtract(raw_own_by_harness.get(hk, TokenUsage()))).total_tokens > 0
                or delta.cost_usd > 0.0
            }
        applied = super().on_coupled_budget_snapshot(eff)
        if (
            applied is not None
            and applied.is_coupled
            and raw_inner_total is not None
            and not self.shutting_down
        ):
            self._cached_inner_usage = (raw_inner_total, raw_inner_by_harness)
            merged_total = applied.own_usage.total.add(raw_inner_total)
            merged_by_harness = normalize_harness_usage_map(applied.own_usage.by_harness)
            for hk, hu in raw_inner_by_harness.items():
                merged_by_harness[hk] = merged_by_harness.get(hk, TokenUsage()).add(hu)
            self.task.record_usage(
                total_tokens=max(
                    merged_total.total_tokens, applied.combined_usage.total.total_tokens
                ),
                cost_usd=max(merged_total.cost_usd, applied.combined_usage.total.cost_usd),
                by_harness=merged_by_harness,
                priced_tokens=max(
                    merged_total.priced_tokens, applied.combined_usage.total.priced_tokens
                ),
                unpriced_tokens=max(
                    merged_total.unpriced_tokens, applied.combined_usage.total.unpriced_tokens
                ),
            )
            if self.task.should_stop:
                self.operator_interrupt.set()
            else:
                for hk, reason in self.task.exhausted_harness_budgets().items():
                    if hk not in self.agent_scheduler.exhausted_harnesses:
                        self.subflow_tasks.create_task(
                            self.handle_harness_budget_exhausted(hk, reason)
                        )
        return applied

    def on_usage_updated(
        self,
        summary: SessionUsageSummary,
        *,
        precomputed_inner: tuple[TokenUsage, dict[str, TokenUsage]] | None = None,
    ) -> None:
        """Enforce outer `token_budget` / `cost_budget` against outer plus managed inner spend."""
        if self.shutting_down:
            return
        if precomputed_inner is not None:
            self._cached_inner_usage = precomputed_inner
            inner_total, inner_by_harness = precomputed_inner
        elif not self.checkpoint.managed_inner_sessions:
            inner_total, inner_by_harness = TokenUsage(), {}
        elif self.budget_guard.coupled_watcher_active and self.active_event.is_set():
            self.budget_guard.mark_coupled_dirty()
            inner_total, inner_by_harness = (
                self._cached_inner_usage
                if self._cached_inner_usage is not None
                else (TokenUsage(), {})
            )
        else:
            inner_total, inner_by_harness = collect_managed_inner_usages(self)[:2]
            self._cached_inner_usage = (inner_total, inner_by_harness)
        merged_by_harness = normalize_harness_usage_map(summary.by_harness)
        for hk, hu in inner_by_harness.items():
            merged_by_harness[hk] = merged_by_harness.get(hk, TokenUsage()).add(hu)
        combined_tokens = summary.total.total_tokens + inner_total.total_tokens
        combined_cost = summary.total.cost_usd + inner_total.cost_usd
        combined_priced = summary.total.priced_tokens + inner_total.priced_tokens
        combined_unpriced = summary.total.unpriced_tokens + inner_total.unpriced_tokens
        coupled_eff: EffectiveSessionBudgetSnapshot | None = None
        latest_coupled = self.budget_guard.latest_coupled_snapshot
        if (
            self.checkpoint.managed_inner_sessions
            and latest_coupled is not None
            and latest_coupled.is_coupled
        ):
            coupled_eff = self.budget_guard.merge_coupled_snapshot_monotonically(
                latest_coupled,
                own_override=summary,
            )
            combined_tokens = max(combined_tokens, coupled_eff.combined_usage.total.total_tokens)
            combined_cost = max(combined_cost, coupled_eff.combined_usage.total.cost_usd)
            combined_priced = max(combined_priced, coupled_eff.combined_usage.total.priced_tokens)
            combined_unpriced = max(
                combined_unpriced, coupled_eff.combined_usage.total.unpriced_tokens
            )
            for hk, hu in normalize_harness_usage_map(
                coupled_eff.combined_usage.by_harness
            ).items():
                prev_h = merged_by_harness.get(hk)
                merged_by_harness[hk] = hu if prev_h is None else prev_h.merge_max(hu)
        self.task.record_usage(
            total_tokens=combined_tokens,
            cost_usd=combined_cost,
            by_harness=merged_by_harness,
            priced_tokens=combined_priced,
            unpriced_tokens=combined_unpriced,
        )
        if self.task.should_stop or self.budget_guard.check_pause_at_cost_limit(
            max(self.task.used_cost_usd, combined_cost),
            coupled_snapshot=coupled_eff,
        ):
            return
        for hk, reason in self.task.exhausted_harness_budgets().items():
            if hk not in self.agent_scheduler.exhausted_harnesses:
                self.subflow_tasks.create_task(self.handle_harness_budget_exhausted(hk, reason))

    def poll_pause_at_cost_limit(
        self,
        *,
        coupled_snapshot: EffectiveSessionBudgetSnapshot | None = None,
    ) -> None:
        """Poll merged outer+inner spend against `pause_at_cost_usd` during active supervision."""
        if self.pause_at_cost_usd is None or self.shutting_down:
            return
        own_cost = (
            self.cached_usage_summary.total.cost_usd
            if self.cached_usage_summary is not None
            else 0.0
        )
        inner_cost = (
            self._cached_inner_usage[0].cost_usd if self._cached_inner_usage is not None else 0.0
        )
        fallback_cost = max(self.task.used_cost_usd, own_cost + inner_cost)
        if coupled_snapshot is not None and coupled_snapshot.is_coupled:
            projected = self.budget_guard.merge_coupled_snapshot_monotonically(
                coupled_snapshot,
                own_override=self.cached_usage_summary,
            )
            effective_cost = max(fallback_cost, projected.combined_usage.total.cost_usd)
            if self.budget_guard.check_pause_at_cost_limit(
                effective_cost,
                coupled_snapshot=projected,
            ):
                self.operator_interrupt.set()
            return
        if self.checkpoint.managed_inner_sessions:
            if self.budget_guard.coupled_watcher_active and self.active_event.is_set():
                cached_eff = self.budget_guard.latest_coupled_snapshot
                if cached_eff is not None and cached_eff.is_coupled:
                    projected = self.budget_guard.merge_coupled_snapshot_monotonically(
                        cached_eff,
                        own_override=self.cached_usage_summary,
                    )
                    effective_cost = max(fallback_cost, projected.combined_usage.total.cost_usd)
                    if self.budget_guard.check_pause_at_cost_limit(
                        effective_cost,
                        coupled_snapshot=projected,
                    ):
                        self.operator_interrupt.set()
                    return
                self.budget_guard.mark_coupled_dirty()
                if self.budget_guard.check_pause_at_cost_limit(fallback_cost):
                    self.operator_interrupt.set()
                return
            self.refresh_combined_budget_usage()
        else:
            super().poll_pause_at_cost_limit(coupled_snapshot=coupled_snapshot)

    @staticmethod
    def _collect_combined_budget_poll_snapshot_readonly(
        session_directory: Path,
        *,
        active_inner_ref: str,
        managed_inner_refs: tuple[str, ...],
        extra_reference_dirs: tuple[Path, ...],
        cadence_synced_inners: frozenset[Path],
        cached_outer_usage: SessionUsageSummary | None,
    ) -> tuple[SessionUsageSummary, TokenUsage, dict[str, TokenUsage], tuple[Path, ...]]:
        """Perform pure read-only outer+inner usage collection and unsynced-inner discovery off-loop."""
        readonly_refs = extract_reference_session_directories(
            session_directory,
            extra_refs=extra_reference_dirs,
        )
        writable_inners = resolve_existing_inner_directories(
            session_directory,
            (active_inner_ref, *managed_inner_refs),
            readonly_refs=readonly_refs,
        )
        unsynced_inners = tuple(
            inner_dir for inner_dir in writable_inners if inner_dir not in cadence_synced_inners
        )
        inner_total, inner_by_harness, _ = collect_managed_inner_usages_from_refs(
            session_directory,
            managed_inner_refs,
        )
        disk_outer = collect_richer_session_usage(session_directory)
        summary = select_richer_session_usage(disk_outer, cached_outer_usage)
        return summary, inner_total, inner_by_harness, unsynced_inners

    @staticmethod
    def _find_due_inner_quota_resume_readonly(
        session_directory: Path,
        *,
        inner_monitor: SessionMonitor,
        config_auto_resume: bool,
        managed_inner_refs: tuple[str, ...],
        active_inner_ref: str | None,
        auto_resumed_signatures: frozenset[tuple[str, tuple[int, int]]],
    ) -> tuple[str, tuple[int, int], Path] | None:
        """Inspect managed inner sessions read-only and return a due quota-resume target, if any."""
        outer_auto_resume = bool(
            config_auto_resume or effective_quota_auto_resume_enabled(session_directory)
        )
        for ref in managed_inner_refs:
            with suppress(OSError, ValueError, RuntimeError):
                snap = inner_monitor.snapshot(ref)
                if snap is not None and snap.exists and snap.state == WorkflowState.RUNNING.value:
                    return None
        if not active_inner_ref:
            return None
        with suppress(OSError, ValueError, RuntimeError):
            snap = inner_monitor.snapshot(active_inner_ref)
            if snap is None or not snap.exists or snap.state != WorkflowState.STOPPED.value:
                return None
            inner_dir = Path(snap.session_directory).resolve()
            due_sig = quota_auto_resume_due_signature(inner_dir, fallback_enabled=outer_auto_resume)
            if due_sig is not None and (snap.session_name, due_sig) not in auto_resumed_signatures:
                return snap.session_name, due_sig, inner_dir.parent
        return None

    def _apply_combined_budget_poll_on_loop(
        self,
        summary: SessionUsageSummary,
        inner_total: TokenUsage,
        inner_by_harness: dict[str, TokenUsage],
        unsynced_inners: Sequence[Path],
    ) -> bool:
        """Apply cadence syncs and merged usage on the event loop; return `True` if polling may continue."""
        if self.shutting_down:
            return False
        for inner_dir in unsynced_inners:
            if inner_dir not in self._cadence_synced_inners:
                sync_outer_cadence_to_managed_inner(self, inner_dir)
        richest_outer = select_richer_session_usage(summary, self.cached_usage_summary)
        self.on_usage_updated(richest_outer, precomputed_inner=(inner_total, inner_by_harness))
        if self.task.should_stop or self.shutting_down or self.stop_requested.is_set():
            self.operator_interrupt.set()
            return False
        return True

    def refresh_combined_budget_usage(self, *, force: bool = False) -> None:
        """Poll managed inner `usage.json` synchronously for non-async callers."""
        if self.shutting_down or not self.checkpoint.managed_inner_sessions:
            return
        now = monotonic()
        if not force and (now - self.last_combined_budget_refresh_at) < 2.5:
            return
        self.last_combined_budget_refresh_at = now
        summary, inner_total, inner_by_harness, unsynced_inners = (
            self._collect_combined_budget_poll_snapshot_readonly(
                self.session_directory,
                active_inner_ref=self.checkpoint.active_inner_session or "",
                managed_inner_refs=tuple(self.checkpoint.managed_inner_sessions),
                extra_reference_dirs=tuple(ref.directory for ref in self.reference_sessions),
                cadence_synced_inners=frozenset(self._cadence_synced_inners),
                cached_outer_usage=self.cached_usage_summary,
            )
        )
        if not self._apply_combined_budget_poll_on_loop(
            summary, inner_total, inner_by_harness, unsynced_inners
        ):
            return
        due_resume = self._find_due_inner_quota_resume_readonly(
            self.session_directory,
            inner_monitor=self.inner_monitor,
            config_auto_resume=bool(self.config.auto_resume_on_quota_reset),
            managed_inner_refs=tuple(self.checkpoint.managed_inner_sessions),
            active_inner_ref=self.checkpoint.active_inner_session,
            auto_resumed_signatures=frozenset(self.auto_resumed_inner_quota_signatures),
        )
        if due_resume is None:
            return
        session_name, due_sig, output_parent = due_resume
        resume_key = (session_name, due_sig)
        if resume_key not in self.auto_resumed_inner_quota_signatures:
            self.auto_resumed_inner_quota_signatures.add(resume_key)
            try:
                spawn_detached_session_resume(
                    session_name,
                    output_parent,
                    preserve_pause_at_cost=True,
                )
            except (OSError, ValueError, RuntimeError):
                self.auto_resumed_inner_quota_signatures.discard(resume_key)

    async def refresh_combined_budget_usage_async(self, *, force: bool = False) -> None:
        """Poll managed inner `usage.json` and quota auto-resume off-loop with event-loop-only mutations."""
        if (
            self.shutting_down
            or not self.checkpoint.managed_inner_sessions
            or (not force and self._budget_refresh_in_progress)
        ):
            return
        now = monotonic()
        if not force and (now - self.last_combined_budget_refresh_at) < 2.5:
            return
        self.last_combined_budget_refresh_at = now
        self._budget_refresh_in_progress = True
        try:
            active_ref = self.checkpoint.active_inner_session or ""
            managed_refs = tuple(self.checkpoint.managed_inner_sessions)
            extra_ref_dirs = tuple(ref.directory for ref in self.reference_sessions)
            synced_inners = frozenset(self._cadence_synced_inners)
            cached_outer = self.cached_usage_summary

            summary, inner_total, inner_by_harness, unsynced_inners = await asyncio.to_thread(
                self._collect_combined_budget_poll_snapshot_readonly,
                self.session_directory,
                active_inner_ref=active_ref,
                managed_inner_refs=managed_refs,
                extra_reference_dirs=extra_ref_dirs,
                cadence_synced_inners=synced_inners,
                cached_outer_usage=cached_outer,
            )
            if not self._apply_combined_budget_poll_on_loop(
                summary, inner_total, inner_by_harness, unsynced_inners
            ):
                return

            due_resume = await asyncio.to_thread(
                self._find_due_inner_quota_resume_readonly,
                self.session_directory,
                inner_monitor=self.inner_monitor,
                config_auto_resume=bool(self.config.auto_resume_on_quota_reset),
                managed_inner_refs=tuple(self.checkpoint.managed_inner_sessions),
                active_inner_ref=self.checkpoint.active_inner_session,
                auto_resumed_signatures=frozenset(self.auto_resumed_inner_quota_signatures),
            )
            if (
                due_resume is None
                or self.shutting_down
                or self.task.should_stop
                or self.stop_requested.is_set()
            ):
                return
            session_name, due_sig, output_parent = due_resume
            resume_key = (session_name, due_sig)
            if resume_key not in self.auto_resumed_inner_quota_signatures:
                self.auto_resumed_inner_quota_signatures.add(resume_key)
                try:
                    await asyncio.to_thread(
                        spawn_detached_session_resume,
                        session_name,
                        output_parent,
                        preserve_pause_at_cost=True,
                    )
                except (OSError, ValueError, RuntimeError):
                    self.auto_resumed_inner_quota_signatures.discard(resume_key)
        finally:
            self._budget_refresh_in_progress = False

    async def resume_paused_managed_inner_sessions(self) -> list[str]:
        """Symmetrically resume paused managed inner sessions when `forersi resume --session <outer>` runs."""
        return await resume_paused_managed_inner_sessions(self)

    async def stop_managed_inner_sessions(self, *, pause_only: bool = False) -> None:
        """Pause (`pause_only=True`) or terminally stop detached managed inner sessions."""
        await stop_managed_inner_sessions(self, pause_only=pause_only)

    # ------------------------------------------------------------------
    # Optional Layer-2 `sidecar-watchdog` and `Knowledge` coordination hooks
    # ------------------------------------------------------------------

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
        """Execute `<1s` `kick_and_respawn` on `Supervisor` and reset the outer loop to `DIAGNOSE_INNER`."""
        _ = requires_restudy, preserve_node
        if self.is_member_in_blind_check(target_member):
            return False
        group, member, saved_short = self._resolve_lead_watchdog_kick_target(target_member)
        if member is None:
            if saved_short is None:
                return False
            self.checkpoint.pending_feedback = (
                f"Outer Watchdog (`{sender}`) triggered an anti-corruption reset: {reason}"
            )
            if "watchdog_kick_respawn" not in self.checkpoint.pending_wake_reasons:
                self.checkpoint.pending_wake_reasons.append("watchdog_kick_respawn")
            await self._retire_unspawned_lead_watchdog_kick(
                group,
                saved_short,
                briefing=briefing,
                reason=reason,
            )
            return True
        kicked = await member.kick_and_respawn(
            KickDirective(reason=reason, sender=sender, briefing=briefing)
        )
        if kicked:
            self.checkpoint.pending_feedback = (
                f"Outer Watchdog (`{sender}`) triggered an anti-corruption reset: {reason}"
            )
            if "watchdog_kick_respawn" not in self.checkpoint.pending_wake_reasons:
                self.checkpoint.pending_wake_reasons.append("watchdog_kick_respawn")
            self.mark_prenode_cycle_settled()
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
        """Invalidate flawed outer workflow measurements, demote bad `mature` candidates, or update quotas."""
        result = await self._execute_lead_watchdog_pool_repair(
            invalidate_node_ids=invalidate_node_ids,
            demote_mature_node_ids=demote_mature_node_ids,
            role_quotas=role_quotas,
            reason=reason,
            active_id_attr="observing_candidate_id",
        )
        if result.get("demoted") or result.get("invalidated"):
            await asyncio.to_thread(write_upstream_graduation_handoff, self)
        return result

    def apply_watchdog_exploration_policy(
        self,
        *,
        max_inflight_syntheses: int | None = None,
        min_non_merge_nodes_between_syntheses: int | None = None,
        impasse_restudy_streak: int | None = None,
        knowledge_curation_interval: int | None = None,
        watchdog_reflection_interval: int | None = None,
    ) -> dict[str, int]:
        """Apply Watchdog cadence overrides locally and forward inner-task cadence updates."""
        applied = apply_watchdog_cadence_overrides(
            self,
            max_inflight_syntheses=max_inflight_syntheses,
            min_non_merge_nodes_between_syntheses=min_non_merge_nodes_between_syntheses,
            impasse_restudy_streak=impasse_restudy_streak,
            knowledge_curation_interval=knowledge_curation_interval,
            watchdog_reflection_interval=watchdog_reflection_interval,
        )
        if not applied:
            return {}
        updated_any_inner = False
        for resolved_inner in self.list_existing_managed_inner_directories():
            try:
                inner_task = Task(resolved_inner, auto_start_clock=False)
                if inner_task.current_task is not None:
                    inner_task.update_runtime_preferences(
                        max_inflight_syntheses=applied.get("max_inflight_syntheses"),
                        min_non_merge_nodes_between_syntheses=applied.get(
                            "min_non_merge_nodes_between_syntheses"
                        ),
                        impasse_restudy_streak=applied.get("impasse_restudy_streak"),
                        knowledge_curation_interval=applied.get("knowledge_curation_interval"),
                        watchdog_reflection_interval=applied.get("watchdog_reflection_interval"),
                    )
                    updated_any_inner = True
            except (OSError, ValueError, RuntimeError) as error:
                logger.warning(
                    "Could not apply watchdog cadence overrides to {}: {}",
                    resolved_inner,
                    error,
                )
        return (
            applied
            if updated_any_inner
            else {
                k: applied[k]
                for k in ("knowledge_curation_interval", "watchdog_reflection_interval")
                if k in applied
            }
        )

    def _resolve_target_managed_inner_directories(self) -> tuple[Path, ...]:
        """Resolve the active (or live/latest) managed inner session directory for runtime forwarding."""
        managed = self.list_existing_managed_inner_directories()
        if not managed:
            return ()
        active_ref = (self.checkpoint.active_inner_session or "").strip()
        if active_ref:
            with suppress(OSError, ValueError):
                _, _, active_dir = resolve_monitored_session_target(
                    self.session_directory.parent.resolve(),
                    active_ref,
                )
                resolved_active = active_dir.resolve()
                if resolved_active in managed:
                    return (resolved_active,)
        live_dirs = [
            cand
            for cand in managed
            if isinstance(rec := read_workflow_session(cand), Mapping)
            and rec.get("state") == WorkflowState.RUNNING.value
        ]
        return tuple(live_dirs) if live_dirs else (managed[-1],)

    def _has_unprocessed_outer_empirical_nodes(self) -> bool:
        """Return `True` when outer `RsiDefaultWorkflow` has settled non-baseline workflow candidates awaiting curation."""
        settled_ids = collect_settled_empirical_node_ids(self.exploration_pool.list())
        if not settled_ids:
            return False
        sub_wf = self.knowledge_live_sidecar.subworkflow
        if sub_wf is not None:
            done_ids = set(sub_wf.checkpoint.processed_node_ids)
            return any(nid not in done_ids for nid in settled_ids)
        ckpt_file = (
            self.session_directory
            / WorkflowConfig.SUBWORKFLOWS_DIR_NAME
            / "sidecar-knowledge-live"
            / WorkflowConfig.RUNTIME_DIR_NAME
            / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
            / "checkpoint.json"
        )
        if ckpt_file.is_file():
            with suppress(OSError, ValueError, TypeError):
                raw = json.loads(ckpt_file.read_text(encoding="utf-8"))
                if isinstance(raw, Mapping) and isinstance(
                    proc := raw.get("processed_node_ids"), list
                ):
                    done_ids = {str(x).strip() for x in proc if str(x).strip()}
                    return any(nid not in done_ids for nid in settled_ids)
        return True

    def request_knowledge_curation_flush(
        self,
        *,
        reason: str = "",
        scout_focus: str | None = None,
        flush_unsettled_batch: bool = True,
        target_layer: Literal["auto", "inner", "outer"] = "auto",
    ) -> None:
        """Persistently route knowledge flushes and `scout_focus` to managed inner task sessions."""
        if self.shutting_down:
            return
        clean_focus = " ".join((scout_focus or "").split()) or None
        if not flush_unsettled_batch and clean_focus is None:
            return

        if target_layer == "outer":
            self._ensure_outer_knowledge_sidecar_running()
            if flush_unsettled_batch:
                self.knowledge_live_sidecar.request_flush(scout_focus=clean_focus)
            elif clean_focus is not None:
                self.knowledge_live_sidecar.request_scout(clean_focus)
            return

        inner_targets = self._resolve_target_managed_inner_directories()
        if inner_targets:
            for inner_dir in inner_targets:
                enqueue_knowledge_curation_request(
                    inner_dir,
                    flush_unsettled_batch=flush_unsettled_batch,
                    scout_focus=clean_focus,
                    reason=reason or "outer_rsi_knowledge_request",
                )
            if (
                target_layer == "auto"
                and flush_unsettled_batch
                and clean_focus is None
                and self._has_unprocessed_outer_empirical_nodes()
            ):
                self._ensure_outer_knowledge_sidecar_running()
                self.knowledge_live_sidecar.request_flush()
            return

        changed = False
        if flush_unsettled_batch:
            if (
                target_layer == "auto"
                and clean_focus is None
                and self._has_unprocessed_outer_empirical_nodes()
            ):
                self._ensure_outer_knowledge_sidecar_running()
                self.knowledge_live_sidecar.request_flush()
            if not self.checkpoint.pending_inner_knowledge_flush:
                self.checkpoint.pending_inner_knowledge_flush = True
                changed = True
        if (
            clean_focus is not None
            and clean_focus not in self.checkpoint.pending_inner_scout_focuses
        ):
            self.checkpoint.pending_inner_scout_focuses.append(clean_focus)
            changed = True
        if changed:
            self.save_checkpoint()
