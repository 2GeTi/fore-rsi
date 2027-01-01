# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Workflow-layer `RsiDefaultWorkflow` supervising and evolving immutable inner workflow versions."""

from __future__ import annotations

import asyncio
import re
import sys
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from time import monotonic
from typing import ClassVar, Literal, cast

from forersi.agent_runtimes.usage.summary import SessionUsageSummary, TokenUsage
from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.sessions.host import HOST_STARTUP_TIMEOUT_SECONDS
from forersi.sessions.location import read_session_workflow_record
from forersi.sessions.manager import stop_session
from forersi.utils.paths import (
    AGENT_ACCESSIBLE_DIR_MODE,
    prune_covered_directories,
    write_private_text,
)
from forersi.workflow_runtimes._run_settlement import drain_tasks_uncancelled, run_teardown_sequence
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.base_workflow import BaseWorkflow
from forersi.workflow_runtimes.coordinator_agent import (
    bump_operator_intent_revision,
    operator_intent_file_path,
)
from forersi.workflow_runtimes.coordinator_loop import enqueue_coordinator_event
from forersi.workflow_runtimes.exploration_pool.task import Task
from forersi.workflow_runtimes.exploration_pool.task_state import read_task_stop
from forersi.workflow_runtimes.handoffs.briefing import KickDirective, Turn1Briefing
from forersi.workflow_runtimes.handoffs.quota_recovery import (
    spawn_detached_session_resume,
    stop_detached_recovery_helpers,
)
from forersi.workflow_runtimes.knowledge.shared_docs import (
    UPSTREAM_ISSUES_FILENAME,
    resolve_session_brief_path,
)
from forersi.workflow_runtimes.lead_checker_workflow import (
    LeadCheckerPoolWorkflow,
    load_pool_checkpoint,
)
from forersi.workflow_runtimes.loader import (
    canonicalize_workflow_spec,
    discover_builtin_workflows,
    load_workflow_class,
)
from forersi.workflow_runtimes.monitoring.budget_pacing import (
    EffectiveSessionBudgetSnapshot,
    arm_operator_pause_after_cost,
    ensure_inner_session_attachable,
    is_owned_by_outer_session,
    read_operator_pause_state,
    resolve_effective_session_budget_and_usage,
    write_parent_outer_session_pointer,
)
from forersi.workflow_runtimes.monitoring.session_snapshot import (
    SessionMonitor,
    collect_target_accessible_directories,
    resolve_monitored_session_target,
)
from forersi.workflow_runtimes.types import WorkflowState
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner
from forersi.workflows.sidecar.watchdog.attach import run_attached_watchdog_sidecar

from . import KNOWLEDGE_DIR, PROMPTS_DIR
from .checkpoint import (
    CHECKERS_WORKGROUP_NAME,
    CHECKPOINT_FILENAME,
    DEFAULT_OUTER_WAKE_EVENTS,
    MIN_OUTER_WAKE_EVENTS,
    SUPERVISORS_WORKGROUP_NAME,
    RsiCheckpoint,
)
from .supervision_loop import run_supervision_subflow
from .tools import (
    CheckerAgent,
    CoordinatorAgent,
    SupervisorAgent,
    is_disallowed_inner_workflow_class,
    is_disallowed_inner_workflow_name,
    pause_inner_session,
)

__all__ = [
    "CHECKERS_WORKGROUP_NAME",
    "CHECKPOINT_FILENAME",
    "SUPERVISORS_WORKGROUP_NAME",
    "UPSTREAM_ISSUES_FILENAME",
    "RsiCheckpoint",
    "RsiDefaultWorkflow",
]


class RsiDefaultWorkflow(LeadCheckerPoolWorkflow[RsiCheckpoint, SupervisorAgent, CheckerAgent]):
    """Orchestrate `Supervisor` workflow evolution, zero-history blind `Checker`, and unified `Watchdog`."""

    workflow_name = "rsi-default"
    prompts_dirs: ClassVar[tuple[Path, ...]] = (PROMPTS_DIR,)
    knowledge: ClassVar[tuple[str | Path, ...]] = ("workflows",)
    knowledge_dirs: ClassVar[tuple[Path, ...]] = (KNOWLEDGE_DIR,)
    uses_resident_coordinator: ClassVar[bool] = True
    supports_progress_charts: ClassVar[bool] = True
    agent_roles: ClassVar[Mapping[str, type[BaseAgent]]] = {
        CoordinatorAgent.role_name: CoordinatorAgent,
        SupervisorAgent.role_name: SupervisorAgent,
        CheckerAgent.role_name: CheckerAgent,
    }
    companion_role_names: ClassVar[frozenset[str]] = frozenset({"Watchdog"})
    default_high_reasoning_roles: ClassVar[tuple[str, ...]] = (
        "Supervisor",
        "Checker",
        "Watchdog",
    )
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
        self._last_budget_refresh_at = 0.0
        self._pause_cost_triggered = False
        self._inner_resume_grace_until = 0.0

    def is_in_inner_resume_grace_window(self) -> bool:
        """Return `True` while a recently resumed managed inner session is still starting up."""
        return monotonic() < self._inner_resume_grace_until

    def clear_inner_resume_grace_window(self) -> None:
        self._inner_resume_grace_until = 0.0

    async def run_lead_subflow(self, workspace_id: str) -> None:
        """Drive `RSI_STATE_GRAPH` concurrently with unified attached `Watchdog` oversight."""
        self.lead_subflow_concluded = False
        if self.resume and not (
            self.standby
            or self.shutting_down
            or self.stop_requested.is_set()
            or self.task.should_stop
        ):
            self._pause_cost_triggered = False
            self.save_checkpoint()
            await self.resume_paused_managed_inner_sessions()
        watchdog_task = asyncio.create_task(run_attached_watchdog_sidecar(self))
        try:
            self.lead_subflow_concluded = await run_supervision_subflow(self, workspace_id)
        finally:
            active_exc = sys.exc_info()[1]
            self._latch_lead_primary_exit(active_exc)
            if active_exc is not None and not (
                self.lead_subflow_concluded or self.is_concluding_as_completed()
            ):
                self.pausing_on_shutdown = True
            await run_teardown_sequence(
                lambda: drain_tasks_uncancelled((watchdog_task,), cancel=True)
            )

    async def close_workflow(self) -> None:
        self.watchdog_wake.set()
        await super().close_workflow()

    async def after_lead_subflow(self) -> None:
        """Cooperatively pause (preserving background experiments) or stop managed inner sessions."""
        settled, stop_rec = self._run_settlement.kind, self.task.recorded_stop
        hard_cancel = (
            (self.host_cancelled or self.is_operator_host_stopping())
            and not self.standby
            and settled != "paused"
        )
        is_pause = (
            not self.lead_subflow_concluded
            and settled != "completed"
            and not hard_cancel
            and (stop_rec is None or stop_rec.is_budget_limit)
            and (
                settled in ("paused", "failed")
                or self._silent_operator_pause
                or self.operator_pause_reason is not None
                or self._pause_cost_triggered
                or (stop_rec is not None and stop_rec.is_budget_limit)
            )
        )
        if (
            is_pause
            or self.lead_subflow_concluded
            or self.task.should_stop
            or self.stop_requested.is_set()
            or hard_cancel
        ):
            await self.stop_managed_inner_sessions(pause_only=is_pause)

    @classmethod
    def _reference_dirs(
        cls, session_directory: Path, extra_refs: Sequence[Path] = ()
    ) -> frozenset[Path]:
        resolved = session_directory.resolve()
        refs: set[Path] = {p.resolve() for p in extra_refs}
        outer_rec = read_session_workflow_record(resolved)
        raw_refs = outer_rec.get("references") if isinstance(outer_rec, Mapping) else None
        for entry in raw_refs if isinstance(raw_refs, list) else ():
            raw = entry.get("directory") if isinstance(entry, Mapping) else entry
            if isinstance(raw, str) and raw.strip():
                with suppress(OSError, ValueError):
                    refs.add(resolve_monitored_session_target(resolved.parent, raw)[2].resolve())
        return frozenset(refs)

    @classmethod
    def _managed_inner_dirs(
        cls,
        session_directory: Path,
        raw_refs: Sequence[str] | None = None,
        *,
        exclude_references: bool = True,
        extra_refs: Sequence[Path] = (),
    ) -> tuple[Path, ...]:
        outer = session_directory.resolve()
        if raw_refs is None:
            with suppress(OSError, ValueError, KeyError, TypeError):
                raw_refs = cast(
                    "RsiCheckpoint", load_pool_checkpoint(outer, cls.checkpoint_cls)
                ).managed_inner_sessions
        readonly = cls._reference_dirs(outer, extra_refs) if exclude_references else frozenset()
        found: list[Path] = []
        for raw in raw_refs or ():
            if raw.strip():
                with suppress(OSError, ValueError, RuntimeError):
                    target = resolve_monitored_session_target(outer.parent, raw.strip())[
                        2
                    ].resolve()
                    if (
                        target.is_dir()
                        and target != outer
                        and target not in readonly
                        and target not in found
                        and is_owned_by_outer_session(target, outer)
                    ):
                        found.append(target)
        return tuple(found)

    @classmethod
    def _cleanup_cls(
        cls, inner_dir: Path, rec: Mapping[str, object] | None = None
    ) -> type[BaseWorkflow]:
        inner_cls = WorkflowRunner.resolve_saved_workflow_class(inner_dir, rec)
        return BaseWorkflow if issubclass(inner_cls, RsiDefaultWorkflow) else inner_cls

    @classmethod
    async def cleanup_stopped_session_resources(
        cls, session_directory: Path, *, reason: str, retire: bool = False
    ) -> None:
        """Cascade explicit stop/delete resource teardown across managed inner sessions."""
        await super().cleanup_stopped_session_resources(
            session_directory, reason=reason, retire=retire
        )
        for inner_dir in cls._managed_inner_dirs(session_directory):
            stop_detached_recovery_helpers(inner_dir)
            rec = WorkflowRunner.read_workflow_session(inner_dir)
            state = str(rec.get("state") or "").strip().lower() if rec else ""
            if not rec or state == WorkflowState.COMPLETED.value:
                continue
            if state == WorkflowState.RUNNING.value or bool(rec.get("standby_live")):
                with suppress(OSError, ValueError, RuntimeError):
                    await stop_session(inner_dir.name, inner_dir.parent, honor_binding=False)
            await cls._cleanup_cls(inner_dir, rec).cleanup_stopped_session_resources(
                inner_dir, reason=reason, retire=False
            )

    @classmethod
    async def finalize_paused_session_stop(cls, session_directory: Path, reason: str) -> None:
        """Finalize paused `rsi-default` offline and cascade terminal stop to managed inner sessions."""
        await super().finalize_paused_session_stop(session_directory, reason)
        for inner_dir in cls._managed_inner_dirs(session_directory):
            with suppress(OSError, ValueError, RuntimeError):
                stop_detached_recovery_helpers(inner_dir)
                rec = WorkflowRunner.read_workflow_session(inner_dir)
                state = str(rec.get("state") or "").strip().lower() if rec else ""
                if not rec or state == WorkflowState.COMPLETED.value:
                    continue
                if state == WorkflowState.RUNNING.value or bool(rec.get("standby_live")):
                    write_private_text(WorkflowRunner.stop_request_path(inner_dir), "finish\n")
                    continue
                existing_stop = read_task_stop(inner_dir)
                if existing_stop is None or existing_stop.is_budget_limit:
                    await cls._cleanup_cls(inner_dir, rec).finalize_paused_session_stop(
                        inner_dir, reason
                    )
                WorkflowRunner.stop_request_path(inner_dir).unlink(missing_ok=True)

    @classmethod
    def resolve_coupled_inner_workflow_spec(
        cls, *, task_text: str = "", reference_workflow_specs: Sequence[str] = ()
    ) -> str | None:
        """Resolve the coupled inner Task-layer workflow spec for pre-flight `forersi check`."""
        builtins = discover_builtin_workflows()
        candidates = (
            *reference_workflow_specs,
            *(
                m.group(1)
                for m in re.finditer(
                    r"(?:--workflow|source_workflow)\s*(?:=|:|\s)\s*[\"'`]?([^\s\"'`,;)]+)",
                    task_text,
                )
            ),
        )
        for raw in candidates:
            cleaned = raw.strip().strip("\"'`").rstrip(".,;:)")
            if not cleaned or is_disallowed_inner_workflow_name(cleaned):
                continue
            if cleaned in builtins:
                return cleaned
            with suppress(Exception):
                canonical = canonicalize_workflow_spec(cleaned)
                loaded = load_workflow_class(canonical)
                if not is_disallowed_inner_workflow_class(loaded):
                    return canonical
        return (
            "task-inference"
            if re.search(r"\btask-inference\b", task_text)
            else WorkflowConfig.LEGACY_SAVED_WORKFLOW_FALLBACK
        )

    @classmethod
    def extra_paused_checkpoint_reset(cls) -> dict[str, object]:
        return {
            "observing_candidate_id": None,
            "current_stage": None,
            "blind_check_candidate_id": None,
            "sleep_started_elapsed_seconds": None,
        }

    def upstream_issues_path(self, *, for_write: bool = False) -> Path:
        return resolve_session_brief_path(
            self.session_directory, UPSTREAM_ISSUES_FILENAME, for_write=for_write
        )

    def baseline_workspace_path(self) -> Path | None:
        with suppress(FileNotFoundError):
            base = self.exploration_pool.get(BASELINE_ID)
            if base.code_workspace_path and Path(base.code_workspace_path).is_dir():
                return Path(base.code_workspace_path).resolve()
        return None

    def reference_session_directories(self) -> frozenset[Path]:
        return self._reference_dirs(
            self.session_directory, extra_refs=tuple(r.directory for r in self.reference_sessions)
        )

    def list_existing_managed_inner_directories(
        self, *, exclude_references: bool = True, include_active: bool = True
    ) -> tuple[Path, ...]:
        refs = (
            (self.checkpoint.active_inner_session or "", *self.checkpoint.managed_inner_sessions)
            if include_active
            else tuple(self.checkpoint.managed_inner_sessions)
        )
        return self._managed_inner_dirs(
            self.session_directory,
            refs,
            exclude_references=exclude_references,
            extra_refs=tuple(r.directory for r in self.reference_sessions),
        )

    def default_outer_wave_events(self) -> int:
        return max(DEFAULT_OUTER_WAKE_EVENTS, MIN_OUTER_WAKE_EVENTS)

    def lead_saved_idle_state(self) -> str:
        return "waiting" if self.has_live_running_inner_session() else "sleeping"

    def has_live_running_inner_session(self) -> bool:
        return any(
            (rec := WorkflowRunner.read_workflow_session(d)) is not None
            and str(rec.get("state") or "").strip().lower() == WorkflowState.RUNNING.value
            for d in self.list_existing_managed_inner_directories(exclude_references=False)
        )

    def workflow_accessible_directories(self) -> tuple[Path, ...]:
        dirs = list(super().workflow_accessible_directories())
        for inner_dir in self.list_existing_managed_inner_directories(exclude_references=False):
            for extra in collect_target_accessible_directories(inner_dir):
                if extra not in dirs:
                    dirs.append(extra)
        return prune_covered_directories(dirs)

    def _effective_usage(
        self, own_usage: SessionUsageSummary | None = None
    ) -> EffectiveSessionBudgetSnapshot:
        return resolve_effective_session_budget_and_usage(
            self.session_directory,
            own_usage=own_usage or self.cached_usage_summary or self.collect_usage(),
            active_seconds=self.task.elapsed_seconds,
        )

    def combined_spend_telemetry(self) -> dict[str, object]:
        """Return merged outer + inner spend telemetry without exposing private pause thresholds."""
        eff = self._effective_usage()
        return {
            "outer_active_seconds": round(self.task.elapsed_seconds, 1),
            "outer_tokens": eff.own_usage.total.total_tokens,
            "outer_cost_usd": round(eff.own_usage.total.cost_usd, 4),
            "combined_tokens": eff.combined_usage.total.total_tokens,
            "combined_cost_usd": round(eff.combined_usage.total.cost_usd, 4),
            "cost_budget_usd": eff.budgets.cost_budget,
            "time_budget_seconds": eff.budgets.time_budget,
        }

    def after_checkpoint_restored(self) -> None:
        super().after_checkpoint_restored()
        self.refresh_combined_budget_usage()

    def extra_retire_cleanup(self) -> None:
        self.checkpoint.observing_candidate_id = None

    def _apply_combined_usage(
        self,
        own_usage: SessionUsageSummary,
        combined: SessionUsageSummary,
    ) -> None:
        if self.shutting_down:
            return
        self.task.record_usage(
            total_tokens=combined.total.total_tokens,
            cost_usd=combined.total.cost_usd,
            by_harness=dict(combined.by_harness)
            if combined.by_harness
            else dict[str, TokenUsage](),
            priced_tokens=combined.total.priced_tokens,
            unpriced_tokens=combined.total.unpriced_tokens,
        )
        if self._check_operator_pause_after_cost(
            own_usage=own_usage,
            combined_cost_usd=combined.total.cost_usd,
        ):
            self._pause_cost_triggered = True
            return
        for hk, reason in self.task.exhausted_harness_budgets().items():
            if hk not in self.agent_scheduler.exhausted_harnesses:
                self.subflow_tasks.create_task(self.handle_harness_budget_exhausted(hk, reason))

    def on_usage_updated(self, summary: SessionUsageSummary) -> None:
        """Enforce single combined outer + inner budgets and private `--pause-after-cost`."""
        if self.shutting_down:
            return
        combined = self._effective_usage(summary).combined_usage
        self._apply_combined_usage(summary, combined)

    def refresh_combined_budget_usage(self) -> None:
        if (
            self.shutting_down
            or not self.checkpoint.managed_inner_sessions
            or (monotonic() - self._last_budget_refresh_at) < 3.0
        ):
            return
        self._last_budget_refresh_at = monotonic()
        self.on_usage_updated(self.cached_usage_summary or self.collect_usage())
        if self.task.should_stop or self.stop_requested.is_set() or self._silent_operator_pause:
            self.operator_interrupt.set()

    async def refresh_combined_budget_usage_async(self) -> None:
        """Offload periodic combined outer + inner usage scanning off the event loop."""
        if (
            self.shutting_down
            or not self.checkpoint.managed_inner_sessions
            or (monotonic() - self._last_budget_refresh_at) < 3.0
        ):
            return
        self._last_budget_refresh_at = monotonic()
        own_usage = self.cached_usage_summary
        if own_usage is None:
            own_usage = await asyncio.to_thread(self.collect_usage)
        eff = await asyncio.to_thread(self._effective_usage, own_usage)
        self._apply_combined_usage(own_usage, eff.combined_usage)
        if self.task.should_stop or self.stop_requested.is_set() or self._silent_operator_pause:
            self.operator_interrupt.set()

    def clear_coupled_inner_local_budgets(self, inner_dir: Path) -> bool:
        """Clear stale inner-only budget caps once coupled to an outer budget owner."""
        outer_rev = self.task.current_task
        if outer_rev is None:
            return False
        outer_c = outer_rev.task_submission.constraints
        if not (
            outer_c.cost_budget is not None
            or outer_c.token_budget is not None
            or outer_c.time_budget is not None
            or bool(outer_c.harness_budgets)
        ):
            return False
        inner_task = Task(inner_dir, auto_start_clock=False)
        inner_rev = inner_task.current_task
        if inner_rev is None:
            return False
        inner_stop = inner_task.recorded_stop
        if inner_stop is not None and not inner_stop.is_budget_limit:
            return False
        inner_c = inner_rev.task_submission.constraints
        has_local_budget = (
            inner_c.cost_budget is not None
            or inner_c.token_budget is not None
            or inner_c.time_budget is not None
            or bool(inner_c.harness_budgets)
        )
        if not has_local_budget:
            if inner_stop is not None and inner_stop.is_budget_limit:
                inner_task.clear_stop()
                return True
            return False
        cleared_submission = inner_rev.task_submission.model_copy(
            update={
                "constraints": inner_c.model_copy(
                    update={
                        "cost_budget": None,
                        "token_budget": None,
                        "time_budget": None,
                        "harness_budgets": {},
                    }
                )
            }
        )
        inner_task.publish_task(cleared_submission, allow_clear_stop=True)
        return True

    def _session_key(self, session_ref: str) -> tuple[str, Path]:
        root = self.session_directory.parent.resolve()
        name, _, target = resolve_monitored_session_target(root, session_ref.strip())
        resolved = target.resolve()
        return (str(resolved) if resolved.parent != root else name), resolved

    def register_managed_inner_session(self, session_ref: str, *, make_active: bool = True) -> None:
        """Register writable `session_ref`, link `parent_outer_session.json`, and sync OAuth/intent."""
        if not session_ref.strip():
            return
        key, resolved = self._session_key(session_ref)
        if resolved == self.session_directory.resolve():
            return
        if resolved in self.reference_session_directories():
            raise ValueError(f"Refusing to manage read-only `--reference` session `{session_ref}`.")
        if resolved.is_dir():
            ensure_inner_session_attachable(resolved, self.session_directory)
        if key not in self.checkpoint.managed_inner_sessions:
            self.checkpoint.managed_inner_sessions.append(key)
        if make_active:
            self.checkpoint.active_inner_session = key
        if resolved.is_dir():
            from forersi.agent_runtimes.account_profiles import seed_child_session_oauth_profiles

            write_parent_outer_session_pointer(resolved, self.session_directory)
            with suppress(OSError, ValueError):
                self.clear_coupled_inner_local_budgets(resolved)
            seed_child_session_oauth_profiles(
                self.session_directory,
                resolved,
                fallback_specs=self.config.account_profiles,
                default_harness=self.config.harness_or_default,
            )
            self.sync_outer_operator_intent_to_inner(resolved)

    def reanchor_operator_pause_for_attached_inner(self) -> None:
        """Align operator pause baseline after adopting an existing mid-run inner session."""
        self.save_checkpoint()
        combined_cost = round(self._effective_usage().combined_usage.total.cost_usd, 6)
        op_state = read_operator_pause_state(self.session_directory)
        if (
            op_state is not None
            and not op_state.triggered
            and op_state.baseline_cost_usd <= 0.0
            and combined_cost > 0.0
        ):
            arm_operator_pause_after_cost(
                self.session_directory,
                op_state.pause_after_cost_usd,
                current_cost_usd=combined_cost,
            )

    def record_candidate_inner_session(
        self, candidate_id: str | None, session_ref: str | None, *, register_managed: bool = False
    ) -> None:
        cid, cleaned = (candidate_id or "").strip(), (session_ref or "").strip()
        if not cid or not cleaned:
            return
        key, _ = self._session_key(cleaned)
        if register_managed:
            self.register_managed_inner_session(key, make_active=False)
        existing = self.checkpoint.candidate_inner_sessions.setdefault(cid, [])
        if key not in existing:
            existing.append(key)

    def sync_outer_operator_intent_to_inner(self, inner_dir: Path | None = None) -> None:
        outer_intent = operator_intent_file_path(self.session_directory)
        if not outer_intent.is_file():
            return
        with suppress(OSError):
            if not (outer_text := outer_intent.read_text(encoding="utf-8").strip()):
                return
            for target in (
                (inner_dir.resolve(),)
                if inner_dir
                else self.list_existing_managed_inner_directories()
            ):
                inner_intent = operator_intent_file_path(target)
                if not target.is_dir() or inner_intent.is_file():
                    continue
                inner_intent.parent.mkdir(
                    mode=AGENT_ACCESSIBLE_DIR_MODE, parents=True, exist_ok=True
                )
                write_private_text(inner_intent, outer_text + "\n")
                bump_operator_intent_revision(target)
                if (
                    WorkflowRunner.runtime_directory(target) / WorkflowConfig.SESSION_RECORD_NAME
                ).is_file():
                    enqueue_coordinator_event(
                        target,
                        kind="intent_notice",
                        source="outer-rsi/coordinator",
                        summary=f"Outer task requirements synced to `{inner_intent}`.",
                        coalesce_key="outer_operator_intent_sync",
                        relay_to_team=False,
                    )

    def record_upstream_issue(
        self, location: str, summary: str, *, evidence_path: str = ""
    ) -> Path:
        """Append a deduplicated platform/runtime bug entry into root `upstream_issues.md`."""
        existing_path = self.upstream_issues_path(for_write=False)
        issues_path = self.upstream_issues_path(for_write=True)
        issues_path.parent.mkdir(mode=AGENT_ACCESSIBLE_DIR_MODE, parents=True, exist_ok=True)
        existing = (
            existing_path.read_text(encoding="utf-8")
            if existing_path.is_file()
            else "# Upstream Platform Issues\n\n"
        )
        loc, desc = location.strip(), " ".join(summary.split())
        if loc not in existing or desc not in existing:
            ev = f" (evidence: `{evidence_path.strip()}`)" if evidence_path.strip() else ""
            write_private_text(issues_path, existing.rstrip() + f"\n- `{loc}`: {desc}{ev}\n")
        return issues_path

    async def resume_paused_managed_inner_sessions(self) -> list[str]:
        """Symmetrically resume paused managed inner sessions when outer `rsi-default` resumes."""
        resumed: list[str] = []
        for inner_dir in self.list_existing_managed_inner_directories():
            with suppress(OSError, ValueError, RuntimeError):
                rec = WorkflowRunner.read_workflow_session(inner_dir)
                state = str(rec.get("state") or "").strip().lower() if rec else ""
                inferred = WorkflowRunner.infer_saved_workflow_name(inner_dir, rec) if rec else ""
                if (
                    not rec
                    or is_disallowed_inner_workflow_name(inferred)
                    or state not in (WorkflowState.STOPPED.value, WorkflowState.INTERRUPTED.value)
                ):
                    continue
                stop_rec = read_task_stop(inner_dir)
                if stop_rec is not None and not stop_rec.is_budget_limit:
                    continue
                write_parent_outer_session_pointer(inner_dir, self.session_directory)
                with suppress(OSError, ValueError):
                    self.clear_coupled_inner_local_budgets(inner_dir)
                if stop_rec is not None and stop_rec.is_budget_limit:
                    Task(inner_dir, auto_start_clock=False).clear_stop()
                if bool(rec.get("standby_live")) or bool(rec.get("remote_ssh_target")):
                    write_private_text(WorkflowRunner.resume_request_path(inner_dir), "resume\n")
                    resumed.append(inner_dir.name)
                elif await asyncio.to_thread(
                    spawn_detached_session_resume, inner_dir.name, inner_dir.parent
                ):
                    resumed.append(inner_dir.name)
        if resumed:
            self._inner_resume_grace_until = max(
                self._inner_resume_grace_until,
                monotonic() + float(HOST_STARTUP_TIMEOUT_SECONDS),
            )
        return resumed

    async def stop_managed_inner_sessions(self, *, pause_only: bool = False) -> None:
        """Cooperatively pause (`pause_only=True`, preserving background experiments) or stop inner sessions."""
        for inner_dir in self.list_existing_managed_inner_directories():
            with suppress(OSError, ValueError, RuntimeError):
                rec = WorkflowRunner.read_workflow_session(inner_dir)
                state = str(rec.get("state") or "").strip().lower() if rec else ""
                if not rec:
                    continue
                if pause_only:
                    await pause_inner_session(
                        inner_dir,
                        timeout_seconds=20.0,
                        silent=self._silent_operator_pause,
                        clear_request_on_timeout=False,
                    )
                else:
                    stop_detached_recovery_helpers(inner_dir)
                    if state == WorkflowState.RUNNING.value or bool(rec.get("standby_live")):
                        await stop_session(inner_dir.name, inner_dir.parent, honor_binding=False)
                    if state not in (WorkflowState.RUNNING.value, WorkflowState.COMPLETED.value):
                        await self._cleanup_cls(inner_dir, rec).cleanup_stopped_session_resources(
                            inner_dir,
                            reason=f"Outer RSI session {self.session_directory.name!r} concluded",
                        )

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
        """Reset outer `Supervisor` cleanly when unified `Watchdog` flags drift or over-meddling."""
        _ = requires_restudy, preserve_node
        group, member, saved_short = self._resolve_lead_watchdog_kick_target(target_member)
        if member is None:
            if saved_short is None:
                return False
            self.checkpoint.pending_feedback = f"Watchdog requested a clean reset: {reason}"
            self.checkpoint.pending_wake_reasons.append("watchdog_kick_respawn")
            await self._retire_unspawned_lead_watchdog_kick(
                group, saved_short, briefing=briefing, reason=reason
            )
            return True
        if await member.kick_and_respawn(
            KickDirective(reason=reason, sender=sender, briefing=briefing)
        ):
            self.checkpoint.pending_feedback = f"Watchdog requested a clean reset: {reason}"
            self.checkpoint.pending_wake_reasons.append("watchdog_kick_respawn")
            self.save_checkpoint()
            self.operator_interrupt.set()
            return True
        return False

    async def execute_watchdog_pool_repair(
        self,
        *,
        invalidate_node_ids: Sequence[str],
        demote_mature_node_ids: Sequence[str],
        role_quotas: Mapping[str, int | Literal["unlimited"]],
        reason: str,
    ) -> dict[str, object]:
        return await self._execute_lead_watchdog_pool_repair(
            invalidate_node_ids=invalidate_node_ids,
            demote_mature_node_ids=demote_mature_node_ids,
            role_quotas=role_quotas,
            reason=reason,
            active_id_attr="observing_candidate_id",
        )
