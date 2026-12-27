# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Workflow-layer `RsiDefaultWorkflow` supervising and live-evolving inner task workflows."""

from __future__ import annotations

import asyncio
import json
import re
import sys
from asyncio import CancelledError
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from time import monotonic
from typing import ClassVar, Literal, cast

from forersi.agent_runtimes import find_saved_member_harnesses
from forersi.agent_runtimes.usage import (
    SessionUsageSummary,
    TokenUsage,
    collect_session_usage,
    normalize_harness_usage_map,
    read_saved_session_usage,
)
from forersi.agent_runtimes.usage_store import resolve_canonical_member_target
from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.sessions.manager import stop_session
from forersi.utils.paths import prune_covered_directories, write_private_text
from forersi.workflow_runtimes.base_agent import AgentState, BaseAgent
from forersi.workflow_runtimes.base_workflow import BaseWorkflow
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.lead_checker_workflow import (
    LeadCheckerPoolWorkflow,
    load_pool_checkpoint,
)
from forersi.workflow_runtimes.loader import (
    canonicalize_workflow_spec,
    collect_workflow_files,
    discover_builtin_workflows,
    load_workflow_class,
)
from forersi.workflow_runtimes.oversight_spend import (
    OVERSIGHT_ROLE_NAMES,
    write_parent_outer_session_pointer,
)
from forersi.workflow_runtimes.quota_recovery import (
    effective_quota_auto_resume_enabled,
    quota_auto_resume_due_signature,
    spawn_detached_session_resume,
    stop_detached_recovery_helpers,
)
from forersi.workflow_runtimes.run_state import WorkflowState
from forersi.workflow_runtimes.session_location import read_session_workflow_record
from forersi.workflow_runtimes.session_monitor import (
    SessionMonitor,
    collect_target_accessible_directories,
    resolve_monitored_session_target,
)
from forersi.workflow_runtimes.subworkflows import discover_session_subworkflows
from forersi.workflow_runtimes.task import Task, TaskRevision
from forersi.workflow_runtimes.task_pool_workflow import (
    bump_operator_intent_revision,
    enqueue_coordinator_event,
    operator_intent_file_path,
    split_operator_intent_document,
)
from forersi.workflow_runtimes.task_state import (
    DEFAULT_IMPASSE_RESTUDY_STREAK,
    DEFAULT_KNOWLEDGE_CURATION_INTERVAL,
    DEFAULT_MAX_INFLIGHT_SYNTHESES,
    DEFAULT_MIN_NON_MERGE_NODES_BETWEEN_SYNTHESES,
    ExplorationCadencePolicy,
    enqueue_knowledge_curation_request,
    is_cadence_override_superseded,
    read_latest_task_revision,
    read_latest_task_revision_with_number,
    read_task_cadence_revisions,
    read_task_stop,
    resolve_exploration_cadence_policy,
)
from forersi.workflow_runtimes.turn1_briefing import (
    KickDirective,
    Turn1Briefing,
    write_pending_turn1_briefing,
)
from forersi.workflow_runtimes.turn_errors import first_recoverable_fault
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner
from forersi.workflows.sidecar.knowledge.dossier import collect_settled_empirical_node_ids
from forersi.workflows.sidecar.knowledge.live.attach import AttachedKnowledgeLiveSidecar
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
        self.auto_resumed_inner_quota_signatures: set[tuple[str, tuple[int, int]]] = set()
        self._cadence_synced_inners: set[Path] = set()
        self.watchdog_sidecar_running = False
        self.watchdog_wake = asyncio.Event()
        self.watchdog_wake_reasons: list[str] = []
        self.watchdog_urgent_reasons: set[str] = set()
        self.watchdog_accountability_queue: list[tuple[str, str]] = []
        self.knowledge_live_sidecar = AttachedKnowledgeLiveSidecar(self)

    # ------------------------------------------------------------------
    # Primary lifecycle entry and teardown
    # ------------------------------------------------------------------

    async def run_lead_subflow(self, workspace_id: str) -> None:
        """Drive `RSI_STATE_GRAPH` concurrently with attached `Watchdog` and `Knowledge` sidecars."""
        self.lead_subflow_concluded = False
        if (
            self.resume
            and not self.standby
            and not self.shutting_down
            and not self.stop_requested.is_set()
            and not self.task.should_stop
        ):
            await self.resume_paused_managed_inner_sessions()
        watchdog_task = asyncio.create_task(run_attached_watchdog_sidecar(self))
        knowledge_task = asyncio.create_task(self.knowledge_live_sidecar.run())
        try:
            self.lead_subflow_concluded = await run_supervision_subflow(self, workspace_id)
        finally:
            active_exc = sys.exc_info()[1]
            concluding_completed = self.is_concluding_as_completed()
            if active_exc is not None and not (
                isinstance(active_exc, asyncio.CancelledError) and concluding_completed
            ):
                self.pausing_on_shutdown = True
            await self.knowledge_live_sidecar.close(
                completed=self.lead_subflow_concluded or concluding_completed
            )
            for bg_task in (watchdog_task, knowledge_task):
                if not bg_task.done():
                    bg_task.cancel()
                with suppress(asyncio.CancelledError):
                    await bg_task

    async def after_lead_subflow(self) -> None:
        """Pause or stop managed detached inner sessions on exit and write graduation handoff."""
        active_exc = sys.exc_info()[1]
        is_recoverable_fault = (
            active_exc is not None and first_recoverable_fault(active_exc) is not None
        )
        cancelled_hard_stop = isinstance(active_exc, CancelledError) and not self.standby
        recorded_stop = self.task.recorded_stop
        is_resumable_pause = (
            not self.lead_subflow_concluded
            and not cancelled_hard_stop
            and (
                is_recoverable_fault
                or self.operator_pause_reason is not None
                or (recorded_stop is not None and recorded_stop.is_budget_limit)
            )
            and (recorded_stop is None or recorded_stop.is_budget_limit)
        )
        if self.lead_subflow_concluded or self.task.should_stop or self.stop_requested.is_set():
            await self.stop_managed_inner_sessions(pause_only=is_resumable_pause)
        if not self.storage_abandoned and not self.exploration_pool.is_empty():
            await asyncio.to_thread(self.write_upstream_graduation_handoff)

    @classmethod
    def _iter_saved_managed_inner_directories(
        cls,
        session_directory: Path,
        saved_checkpoint: RsiCheckpoint | None = None,
    ) -> tuple[Path, ...]:
        """Resolve non-reference `managed_inner_sessions` directories recorded on `session_directory`."""
        checkpoint = saved_checkpoint
        if checkpoint is None:
            with suppress(OSError, ValueError, KeyError, TypeError):
                checkpoint = cast(
                    "RsiCheckpoint",
                    load_pool_checkpoint(session_directory, cls.checkpoint_cls),
                )
        if checkpoint is None or not checkpoint.managed_inner_sessions:
            return ()
        resolved_outer = session_directory.resolve()
        readonly_refs: set[Path] = set()
        outer_record = read_session_workflow_record(resolved_outer)
        raw_refs = outer_record.get("references") if isinstance(outer_record, Mapping) else None
        if isinstance(raw_refs, list):
            for entry in raw_refs:
                if isinstance(entry, str) and entry.strip():
                    with suppress(OSError, ValueError):
                        _, _, ref_dir = resolve_monitored_session_target(
                            resolved_outer.parent, entry
                        )
                        readonly_refs.add(ref_dir.resolve())
                    continue
                raw_dir = entry.get("directory") if isinstance(entry, Mapping) else None
                if isinstance(raw_dir, str) and raw_dir.strip():
                    with suppress(OSError):
                        readonly_refs.add(Path(raw_dir).expanduser().resolve())
        output_root = resolved_outer.parent
        found: list[Path] = []
        for raw_ref in checkpoint.managed_inner_sessions:
            with suppress(OSError, ValueError, RuntimeError):
                _, _, inner_dir = resolve_monitored_session_target(output_root, raw_ref)
                resolved_inner = inner_dir.resolve()
                if (
                    resolved_inner.is_dir()
                    and resolved_inner != resolved_outer
                    and resolved_inner not in readonly_refs
                    and resolved_inner not in found
                ):
                    found.append(resolved_inner)
        return tuple(found)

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
        for resolved_inner in cls._iter_saved_managed_inner_directories(session_directory):
            stop_detached_recovery_helpers(resolved_inner)
            inner_session = WorkflowRunner.read_workflow_session(resolved_inner)
            if inner_session is None:
                continue
            inner_state = str(inner_session.get("state") or "").strip().lower()
            if inner_state == WorkflowState.COMPLETED.value:
                continue
            if inner_state == WorkflowState.RUNNING.value or bool(
                inner_session.get("standby_live")
            ):
                stopped_via_manager = False
                with suppress(OSError, ValueError, RuntimeError):
                    await stop_session(
                        resolved_inner.name,
                        resolved_inner.parent,
                        honor_binding=False,
                    )
                    stopped_via_manager = True
                if not stopped_via_manager:
                    with suppress(OSError, ValueError, RuntimeError):
                        await WorkflowRunner.stop_workflow_session(
                            resolved_inner.name,
                            resolved_inner.parent,
                            best_effort=True,
                            teardown_leases=False,
                        )
            inner_cls = WorkflowRunner.resolve_saved_workflow_class(resolved_inner, inner_session)
            target_cls = BaseWorkflow if issubclass(inner_cls, RsiDefaultWorkflow) else inner_cls
            await target_cls.cleanup_stopped_session_resources(
                resolved_inner,
                reason=reason,
                retire=retire,
            )

    @classmethod
    async def finalize_paused_session_stop(cls, session_directory: Path, reason: str) -> None:
        """Finalize a paused `rsi-default` session offline and cascade terminal stop to managed paused inner sessions.

        Cascade flow:
            load saved `RsiCheckpoint` (`managed_inner_sessions`)
                --> `await super().finalize_paused_session_stop` on outer session
                --> for each managed inner session:
                    +-- stop detached quota/guardian recovery helpers
                    +-- live or standby inner host --> write `finish` to `<inner>/runtime/.stop-request`
                    +-- paused non-completed inner session without terminal `TaskStop`
                        --> resolve inner workflow class --> `await inner_cls.finalize_paused_session_stop`
        """
        saved_checkpoint: RsiCheckpoint | None = None
        with suppress(OSError, ValueError, KeyError, TypeError):
            saved_checkpoint = cast(
                "RsiCheckpoint",
                load_pool_checkpoint(session_directory, cls.checkpoint_cls),
            )
        await super().finalize_paused_session_stop(session_directory, reason)
        for resolved_inner in cls._iter_saved_managed_inner_directories(
            session_directory, saved_checkpoint
        ):
            with suppress(OSError, ValueError, RuntimeError):
                stop_detached_recovery_helpers(resolved_inner)
                inner_session = WorkflowRunner.read_workflow_session(resolved_inner)
                if inner_session is None:
                    continue
                inner_state = str(inner_session.get("state") or "").strip().lower()
                if inner_state == WorkflowState.COMPLETED.value:
                    continue
                if inner_state == WorkflowState.RUNNING.value or bool(
                    inner_session.get("standby_live")
                ):
                    write_private_text(
                        WorkflowRunner.stop_request_path(resolved_inner),
                        "finish\n",
                    )
                    continue
                existing_stop = read_task_stop(resolved_inner)
                if existing_stop is not None and not existing_stop.is_budget_limit:
                    WorkflowRunner.stop_request_path(resolved_inner).unlink(missing_ok=True)
                    continue
                inner_cls = WorkflowRunner.resolve_saved_workflow_class(
                    resolved_inner, inner_session
                )
                if issubclass(inner_cls, RsiDefaultWorkflow):
                    await BaseWorkflow.finalize_paused_session_stop(resolved_inner, reason)
                else:
                    await inner_cls.finalize_paused_session_stop(resolved_inner, reason)
                WorkflowRunner.stop_request_path(resolved_inner).unlink(missing_ok=True)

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
        """Resolve the coupled inner Task-layer workflow spec for pre-flight `forersi check` verification.

        Priority order:
            1. First non-`rsi-default` (and non-`sidecar-*`) workflow in `reference_workflow_specs`.
            2. Explicit inner workflow (`--workflow <spec>`, `source_workflow=...`, `task-inference`,
               or custom workflow path) declared in `task_text`.
            3. Default Task-layer workflow `'task-default'`.
        """
        builtins = discover_builtin_workflows()

        def accept_candidate_spec(raw_candidate: str) -> str | None:
            cleaned = raw_candidate.strip().strip("\"'`").rstrip(".,;:)")
            if not cleaned or cleaned == cls.workflow_name or cleaned.startswith("sidecar-"):
                return None
            if cleaned in builtins:
                return cleaned
            with suppress(Exception):
                canonical = canonicalize_workflow_spec(cleaned)
                if canonical == cls.workflow_name or canonical.startswith("sidecar-"):
                    return None
                loaded_cls = load_workflow_class(canonical)
                if (
                    issubclass(loaded_cls, RsiDefaultWorkflow)
                    or loaded_cls.workflow_name == cls.workflow_name
                    or loaded_cls.workflow_name.startswith("sidecar-")
                ):
                    return None
                return canonical
            return None

        for raw_ref_spec in reference_workflow_specs:
            if (matched := accept_candidate_spec(raw_ref_spec)) is not None:
                return matched

        if task_text:
            for flag_match in re.finditer(
                r"(?:--workflow|source_workflow)\s*(?:=|:|\s)\s*[\"'`]?([^\s\"'`,;)]+)",
                task_text,
            ):
                if (matched := accept_candidate_spec(flag_match.group(1))) is not None:
                    return matched
            for quoted_match in re.finditer(r"[`\"']([^`\"'\n]+)[`\"']", task_text):
                token = quoted_match.group(1).strip()
                if ("/" in token or "\\" in token or ":" in token) and (
                    matched := accept_candidate_spec(token)
                ) is not None:
                    return matched
            if re.search(r"\btask-inference\b", task_text):
                return "task-inference"
            if re.search(r"\btask-default\b", task_text):
                return "task-default"

        return WorkflowConfig.LEGACY_SAVED_WORKFLOW_FALLBACK

    def default_outer_wave_events(self, inner_dir: Path | None = None) -> int:
        """Compute default macro wave wakeup size (`max(active_explorer_slots, 6)`) from inner session slots."""
        target_dir = inner_dir
        if target_dir is None and self.checkpoint.active_inner_session:
            with suppress(OSError, ValueError):
                _, _, resolved = resolve_monitored_session_target(
                    self.session_directory.parent.resolve(),
                    self.checkpoint.active_inner_session,
                )
                if resolved.is_dir():
                    target_dir = resolved
        explorer_slots = 0
        if target_dir is not None and target_dir.is_dir():
            states_file = WorkflowRunner.runtime_directory(target_dir) / "agent_states.json"
            if states_file.is_file():
                with suppress(OSError, UnicodeError, json.JSONDecodeError):
                    payload = json.loads(states_file.read_text(encoding="utf-8"))
                    members = payload.get("members") if isinstance(payload, dict) else None
                    if isinstance(members, list):
                        explorer_slots = sum(
                            1
                            for entry in members
                            if isinstance(entry, dict)
                            and entry.get("role") == "Explorer"
                            and entry.get("state") not in ("retired", "failed")
                        )
            if explorer_slots <= 0:
                revision = read_latest_task_revision(target_dir)
                if isinstance(revision, Mapping):
                    submission = revision.get("task_submission", revision)
                    roles = (
                        submission.get("agent_team", {}).get("roles", {})
                        if isinstance(submission, Mapping)
                        and isinstance(submission.get("agent_team"), Mapping)
                        else {}
                    )
                    if isinstance(roles, Mapping):
                        raw_explorers = roles.get("Explorer")
                        if isinstance(raw_explorers, list):
                            for alloc in raw_explorers:
                                if isinstance(alloc, Mapping):
                                    quota = alloc.get("quota")
                                    if isinstance(quota, int) and not isinstance(quota, bool):
                                        explorer_slots += max(0, quota)
        return max(DEFAULT_OUTER_WAKE_EVENTS, MIN_OUTER_WAKE_EVENTS, explorer_slots)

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
        output_root = self.session_directory.parent.resolve()
        for raw_ref in (
            self.checkpoint.active_inner_session or "",
            *self.checkpoint.managed_inner_sessions,
        ):
            cleaned = raw_ref.strip()
            if not cleaned:
                continue
            with suppress(OSError, ValueError):
                _, _, inner_dir = resolve_monitored_session_target(output_root, cleaned)
                resolved = inner_dir.resolve()
                if resolved.is_dir() and resolved != self.session_directory.resolve():
                    return resolved
        return None

    def lead_saved_idle_state(self) -> str:
        """Surface `'waiting'` while a managed inner session is actively running, else `'sleeping'`."""
        return "waiting" if self.has_live_running_inner_session() else "sleeping"

    def has_live_running_inner_session(self) -> bool:
        """Return `True` when the active or any managed inner session is currently `RUNNING`."""
        output_root = self.session_directory.parent.resolve()
        outer_resolved = self.session_directory.resolve()
        seen: set[Path] = set()
        for raw_ref in (
            self.checkpoint.active_inner_session or "",
            *self.checkpoint.managed_inner_sessions,
        ):
            cleaned = raw_ref.strip()
            if not cleaned:
                continue
            with suppress(OSError, ValueError):
                _, _, inner_dir = resolve_monitored_session_target(output_root, cleaned)
                resolved = inner_dir.resolve()
                if not resolved.is_dir() or resolved == outer_resolved or resolved in seen:
                    continue
                seen.add(resolved)
                session = WorkflowRunner.read_workflow_session(resolved)
                if (
                    session is not None
                    and str(session.get("state") or "").strip().lower()
                    == WorkflowState.RUNNING.value
                ):
                    return True
        return False

    def workflow_accessible_directories(self) -> tuple[Path, ...]:
        """Grant read access to managed and active inner session directories."""
        base_dirs = list(super().workflow_accessible_directories())
        output_root = self.session_directory.parent.resolve()
        for raw_inner in (
            self.checkpoint.active_inner_session or "",
            *self.checkpoint.managed_inner_sessions,
        ):
            cleaned = raw_inner.strip()
            if not cleaned:
                continue
            _, _, inner_dir = resolve_monitored_session_target(output_root, cleaned)
            if inner_dir.is_dir():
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
        if not self.checkpoint.managed_inner_sessions:
            return TokenUsage(), {}, {}
        subworkflow_dirs = {
            b.directory.resolve() for b in discover_session_subworkflows(self.session_directory)
        }
        seen: set[Path] = set()
        usage_by_dir: dict[Path, SessionUsageSummary] = {}
        extra_total = TokenUsage()
        extra_by_harness: dict[str, TokenUsage] = {}
        output_root = self.session_directory.parent.resolve()
        for ref in self.checkpoint.managed_inner_sessions:
            with suppress(OSError, ValueError):
                _, _, target_dir = resolve_monitored_session_target(output_root, ref)
                resolved = target_dir.resolve()
                if (
                    resolved == self.session_directory.resolve()
                    or resolved in subworkflow_dirs
                    or resolved in seen
                ):
                    continue
                seen.add(resolved)
                live = collect_session_usage(resolved)
                saved = read_saved_session_usage(resolved)
                chosen = (
                    saved
                    if saved is not None and saved.total.total_tokens > live.total.total_tokens
                    else live
                )
                usage_by_dir[resolved] = chosen
                extra_total = extra_total.add(chosen.total)
                for hk, hu in normalize_harness_usage_map(chosen.by_harness).items():
                    extra_by_harness[hk] = extra_by_harness.get(hk, TokenUsage()).add(hu)
        return extra_total, extra_by_harness, usage_by_dir

    def combined_spend_telemetry(self) -> dict[str, object]:
        """Return outer, managed-inner, combined, and workers-vs-oversight token/cost telemetry."""
        outer = self.cached_usage_summary or self.collect_usage()
        inner_total, _, inner_by_dir = self.collect_managed_inner_usages()
        worker_usage = TokenUsage()
        oversight_usage = TokenUsage()
        for summary in (outer, *inner_by_dir.values()):
            if summary.by_role:
                for role_name, role_usage in summary.by_role.items():
                    if role_name.strip().lower() in OVERSIGHT_ROLE_NAMES:
                        oversight_usage = oversight_usage.add(role_usage)
                    else:
                        worker_usage = worker_usage.add(role_usage)
            elif summary is outer:
                oversight_usage = oversight_usage.add(summary.total)
            else:
                worker_usage = worker_usage.add(summary.total)

        combined_cost = outer.total.cost_usd + inner_total.cost_usd
        combined_tokens = outer.total.total_tokens + inner_total.total_tokens
        if (worker_usage.cost_usd + oversight_usage.cost_usd) > 0.0:
            cost_denom = worker_usage.cost_usd + oversight_usage.cost_usd
            workers_pct = round(worker_usage.cost_usd / cost_denom * 100.0, 1)
            oversight_pct = round(oversight_usage.cost_usd / cost_denom * 100.0, 1)
        elif (worker_usage.total_tokens + oversight_usage.total_tokens) > 0:
            tok_denom = worker_usage.total_tokens + oversight_usage.total_tokens
            workers_pct = round(worker_usage.total_tokens / tok_denom * 100.0, 1)
            oversight_pct = round(oversight_usage.total_tokens / tok_denom * 100.0, 1)
        else:
            workers_pct = 0.0
            oversight_pct = 0.0

        return {
            "outer_active_seconds": round(self.task.elapsed_seconds, 1),
            "outer_turns": outer.total.turns,
            "outer_tokens": outer.total.total_tokens,
            "outer_cost_usd": round(outer.total.cost_usd, 4),
            "managed_inner_tokens": inner_total.total_tokens,
            "managed_inner_cost_usd": round(inner_total.cost_usd, 4),
            "combined_tokens": combined_tokens,
            "combined_cost_usd": round(combined_cost, 4),
            "workers_tokens": worker_usage.total_tokens,
            "workers_cost_usd": round(worker_usage.cost_usd, 4),
            "workers_share_pct": workers_pct,
            "oversight_tokens": oversight_usage.total_tokens,
            "oversight_cost_usd": round(oversight_usage.cost_usd, 4),
            "oversight_share_pct": oversight_pct,
        }

    # ------------------------------------------------------------------
    # State mutations, inner-session bindings, graduation handoff, and budget polling
    # ------------------------------------------------------------------

    def after_checkpoint_restored(self) -> None:
        """Restore resident Coordinator state and refresh combined outer + inner budget accounting."""
        super().after_checkpoint_restored()
        self.refresh_combined_budget_usage()

    def extra_retire_cleanup(self) -> None:
        """Clear `observing_candidate_id` when retiring active candidates."""
        self.checkpoint.observing_candidate_id = None

    def effective_exploration_policy(
        self,
        inner_dir: Path | None = None,
    ) -> ExplorationCadencePolicy:
        """Resolve the single authoritative `ExplorationCadencePolicy` across outer and managed inner sessions."""
        outer_policy = resolve_exploration_cadence_policy(
            self.session_directory,
            checkpoint_data=self.checkpoint.model_dump(mode="json"),
        )
        candidate_inner = inner_dir
        if candidate_inner is None:
            active_ref = self.canonical_inner_session_key(self.checkpoint.active_inner_session)
            if active_ref:
                with suppress(OSError, ValueError, RuntimeError):
                    _, _, resolved = resolve_monitored_session_target(
                        self.session_directory.parent.resolve(),
                        active_ref,
                    )
                    if resolved.resolve().is_dir():
                        candidate_inner = resolved.resolve()
        if (
            candidate_inner is not None
            and candidate_inner != self.session_directory.resolve()
            and read_latest_task_revision_with_number(candidate_inner)[0] > 0
        ):
            inner_policy = resolve_exploration_cadence_policy(candidate_inner)
            return ExplorationCadencePolicy(
                max_inflight_syntheses=inner_policy.max_inflight_syntheses,
                min_non_merge_nodes_between_syntheses=inner_policy.min_non_merge_nodes_between_syntheses,
                impasse_restudy_streak=inner_policy.impasse_restudy_streak,
                knowledge_curation_interval=outer_policy.knowledge_curation_interval,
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
        rev = current or self.task.current_task
        if rev is None:
            return
        ckpt = self.checkpoint
        policy_rev = int(ckpt.exploration_policy_revision or 0)
        recorded_rev = (
            next(
                (cand for cand in self.task.task_revisions if cand.revision_number == policy_rev),
                previous,
            )
            if policy_rev > 0
            else previous
        )
        recorded_c = recorded_rev.task_submission.constraints if recorded_rev is not None else None
        curr_c = rev.task_submission.constraints
        explicit_revs = read_task_cadence_revisions(self.session_directory)
        eff_policy_rev = (
            policy_rev
            if policy_rev > 0
            else (previous.revision_number if previous is not None else 0)
        )
        if is_cadence_override_superseded(
            "knowledge_curation_interval",
            policy_revision=eff_policy_rev,
            latest_revision=rev.revision_number,
            current_value=curr_c.knowledge_curation_interval,
            recorded_value=(
                recorded_c.knowledge_curation_interval if recorded_c is not None else None
            ),
            explicit_cadence_revisions=explicit_revs,
            has_recorded_revision=recorded_c is not None,
        ):
            ckpt.knowledge_curation_interval_override = None
        if is_cadence_override_superseded(
            "watchdog_reflection_interval",
            policy_revision=eff_policy_rev,
            latest_revision=rev.revision_number,
            current_value=curr_c.watchdog_reflection_interval,
            recorded_value=(
                recorded_c.watchdog_reflection_interval if recorded_c is not None else None
            ),
            explicit_cadence_revisions=explicit_revs,
        ):
            ckpt.watchdog_reflection_interval_override = None

        has_override = (
            ckpt.knowledge_curation_interval_override is not None
            or ckpt.watchdog_reflection_interval_override is not None
        )
        ckpt.exploration_policy_revision = rev.revision_number if has_override else 0

        if previous is not None or any(v == rev.revision_number for v in explicit_revs.values()):
            prev_c = previous.task_submission.constraints if previous is not None else None
            new_max = (
                curr_c.max_inflight_syntheses
                if explicit_revs.get("max_inflight_syntheses", 0) == rev.revision_number
                or (
                    prev_c is not None
                    and curr_c.max_inflight_syntheses != prev_c.max_inflight_syntheses
                )
                else None
            )
            new_gap = (
                curr_c.min_non_merge_nodes_between_syntheses
                if explicit_revs.get("min_non_merge_nodes_between_syntheses", 0)
                == rev.revision_number
                or (
                    prev_c is not None
                    and curr_c.min_non_merge_nodes_between_syntheses
                    != prev_c.min_non_merge_nodes_between_syntheses
                )
                else None
            )
            new_streak = (
                curr_c.impasse_restudy_streak
                if explicit_revs.get("impasse_restudy_streak", 0) == rev.revision_number
                or (
                    prev_c is not None
                    and curr_c.impasse_restudy_streak != prev_c.impasse_restudy_streak
                )
                else None
            )
            new_kb = (
                curr_c.knowledge_curation_interval
                if explicit_revs.get("knowledge_curation_interval", 0) == rev.revision_number
                or (
                    prev_c is not None
                    and curr_c.knowledge_curation_interval != prev_c.knowledge_curation_interval
                )
                else None
            )
            new_wd = (
                curr_c.watchdog_reflection_interval
                if explicit_revs.get("watchdog_reflection_interval", 0) == rev.revision_number
                or (
                    prev_c is not None
                    and curr_c.watchdog_reflection_interval != prev_c.watchdog_reflection_interval
                )
                else None
            )
            if new_kb is not None:
                self.notify_knowledge_curation_progress()
            if any(val is not None for val in (new_max, new_gap, new_streak, new_kb, new_wd)):
                for target_inner in self.list_existing_managed_inner_directories():
                    with suppress(OSError, ValueError, RuntimeError):
                        inner_task = Task(target_inner, auto_start_clock=False)
                        if inner_task.current_task is not None:
                            inner_task.update_runtime_preferences(
                                max_inflight_syntheses=new_max,
                                min_non_merge_nodes_between_syntheses=new_gap,
                                impasse_restudy_streak=new_streak,
                                knowledge_curation_interval=new_kb,
                                watchdog_reflection_interval=new_wd,
                            )

    def _flush_pending_inner_knowledge_requests(self, inner_dir: Path) -> None:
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
        with suppress(OSError, ValueError, RuntimeError):
            enqueue_knowledge_curation_request(
                resolved_inner,
                flush_unsettled_batch=self.checkpoint.pending_inner_knowledge_flush,
                scout_focus=tuple(self.checkpoint.pending_inner_scout_focuses),
                reason="deferred_outer_rsi_knowledge_request",
            )
            self.checkpoint.pending_inner_knowledge_flush = False
            self.checkpoint.pending_inner_scout_focuses.clear()
            self.save_checkpoint()

    def sync_outer_cadence_to_managed_inner(self, inner_dir: Path) -> None:
        """Propagate authoritative outer cadence settings onto a newly attached managed inner session."""
        resolved_inner = inner_dir.resolve()
        if (
            not resolved_inner.is_dir()
            or resolved_inner == self.session_directory.resolve()
            or resolved_inner in self.reference_session_directories()
        ):
            return
        self._flush_pending_inner_knowledge_requests(resolved_inner)
        with suppress(OSError, ValueError, RuntimeError):
            inner_task = Task(resolved_inner, auto_start_clock=False)
            inner_rev = inner_task.current_task
            if inner_rev is None:
                return
            self._cadence_synced_inners.add(resolved_inner)
            if inner_rev.revision_number != 1:
                return
            outer_rev_num, outer_rev_payload = read_latest_task_revision_with_number(
                self.session_directory
            )
            outer_pol = resolve_exploration_cadence_policy(
                self.session_directory,
                revision_payload=outer_rev_payload,
                revision_number=outer_rev_num if outer_rev_num > 0 else None,
                checkpoint_data=self.checkpoint.model_dump(mode="json"),
            )
            inner_c = inner_rev.task_submission.constraints
            outer_customized = outer_rev_num > 1 or outer_pol.has_overrides
            upd_max = (
                outer_pol.max_inflight_syntheses
                if (
                    outer_pol.max_inflight_syntheses != DEFAULT_MAX_INFLIGHT_SYNTHESES
                    or outer_customized
                )
                and inner_c.max_inflight_syntheses != outer_pol.max_inflight_syntheses
                else None
            )
            upd_gap = (
                outer_pol.min_non_merge_nodes_between_syntheses
                if (
                    outer_pol.min_non_merge_nodes_between_syntheses
                    != DEFAULT_MIN_NON_MERGE_NODES_BETWEEN_SYNTHESES
                    or outer_customized
                )
                and inner_c.min_non_merge_nodes_between_syntheses
                != outer_pol.min_non_merge_nodes_between_syntheses
                else None
            )
            upd_streak = (
                outer_pol.impasse_restudy_streak
                if (
                    outer_pol.impasse_restudy_streak != DEFAULT_IMPASSE_RESTUDY_STREAK
                    or outer_customized
                )
                and inner_c.impasse_restudy_streak != outer_pol.impasse_restudy_streak
                else None
            )
            upd_kb = (
                outer_pol.knowledge_curation_interval
                if (
                    outer_pol.knowledge_curation_interval != DEFAULT_KNOWLEDGE_CURATION_INTERVAL
                    or outer_customized
                )
                and inner_c.knowledge_curation_interval != outer_pol.knowledge_curation_interval
                else None
            )
            upd_wd = (
                outer_pol.watchdog_reflection_interval
                if inner_c.watchdog_reflection_interval != outer_pol.watchdog_reflection_interval
                else None
            )
            if any(val is not None for val in (upd_max, upd_gap, upd_streak, upd_kb, upd_wd)):
                inner_task.update_runtime_preferences(
                    max_inflight_syntheses=upd_max,
                    min_non_merge_nodes_between_syntheses=upd_gap,
                    impasse_restudy_streak=upd_streak,
                    knowledge_curation_interval=upd_kb,
                    watchdog_reflection_interval=upd_wd,
                )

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

    def reference_session_directories(self) -> frozenset[Path]:
        """Return resolved read-only `--reference` source directories attached to this session."""
        resolved_refs: set[Path] = {ref.directory.resolve() for ref in self.reference_sessions}
        session_record = read_session_workflow_record(self.session_directory)
        raw_refs = session_record.get("references") if isinstance(session_record, Mapping) else None
        if isinstance(raw_refs, list):
            output_root = self.session_directory.parent.resolve()
            for entry in raw_refs:
                if isinstance(entry, str) and entry.strip():
                    with suppress(OSError, ValueError):
                        _, _, ref_dir = resolve_monitored_session_target(output_root, entry)
                        resolved_refs.add(ref_dir.resolve())
                    continue
                raw_dir = entry.get("directory") if isinstance(entry, Mapping) else None
                if isinstance(raw_dir, str) and raw_dir.strip():
                    with suppress(OSError):
                        resolved_refs.add(Path(raw_dir).expanduser().resolve())
        return frozenset(resolved_refs)

    def list_existing_managed_inner_directories(self) -> tuple[Path, ...]:
        """Return deduplicated on-disk directories for active and managed non-reference inner sessions."""
        output_root = self.session_directory.parent.resolve()
        outer_resolved = self.session_directory.resolve()
        readonly_refs = self.reference_session_directories()
        found: list[Path] = []
        for raw_ref in (
            self.checkpoint.active_inner_session or "",
            *self.checkpoint.managed_inner_sessions,
        ):
            cleaned = raw_ref.strip()
            if not cleaned:
                continue
            with suppress(OSError, ValueError):
                _, _, inner_dir = resolve_monitored_session_target(output_root, cleaned)
                resolved_inner = inner_dir.resolve()
                if (
                    resolved_inner.is_dir()
                    and resolved_inner != outer_resolved
                    and resolved_inner not in readonly_refs
                    and resolved_inner not in found
                ):
                    found.append(resolved_inner)
        return tuple(found)

    def sync_outer_operator_intent_to_inner(self, inner_dir: Path | None = None) -> None:
        """Atomically mirror outer `shared/operator_intent.md` entries into managed `<inner>/shared/operator_intent.md` without mutating `--reference` sessions."""
        outer_intent_path = operator_intent_file_path(self.session_directory)
        if not outer_intent_path.is_file():
            return
        try:
            outer_text = outer_intent_path.read_text(encoding="utf-8").strip()
        except OSError:
            return
        if not outer_text:
            return

        readonly_refs = self.reference_session_directories()
        targets = (
            (inner_dir.resolve(),)
            if inner_dir is not None
            else self.list_existing_managed_inner_directories()
        )
        outer_preamble, outer_parsed = split_operator_intent_document(outer_text)
        for target_inner in targets:
            if (
                not target_inner.is_dir()
                or target_inner == self.session_directory.resolve()
                or target_inner in readonly_refs
            ):
                continue
            inner_intent_path = operator_intent_file_path(target_inner)
            inner_record_exists = (
                WorkflowRunner.runtime_directory(target_inner) / WorkflowConfig.SESSION_RECORD_NAME
            ).is_file()
            with suppress(OSError):
                if not inner_intent_path.is_file():
                    inner_intent_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                    write_private_text(inner_intent_path, outer_text + "\n")
                    bump_operator_intent_revision(target_inner)
                    if inner_record_exists:
                        latest_preview = (
                            outer_parsed[-1][0][:600] if outer_parsed else outer_text[:600]
                        )
                        enqueue_coordinator_event(
                            target_inner,
                            kind="intent_notice",
                            source="outer-rsi/coordinator",
                            summary=(
                                f"Outer task requirements synced into `{inner_intent_path.resolve()}`:\n"
                                f"{latest_preview}"
                            ),
                            coalesce_key="outer_operator_intent_sync",
                            relay_to_team=False,
                        )
                    continue
                existing_inner = inner_intent_path.read_text(encoding="utf-8")
                inner_preamble, inner_parsed = split_operator_intent_document(existing_inner)
                existing_bodies = {" ".join(body.split()) for _, _, body in inner_parsed}
                revision_prefixes = (
                    "Task requirements (revision #",
                    "Coordinator expanded task charter (revision #",
                )
                existing_revision_sources = {
                    src for _, src, _ in inner_parsed if src.startswith(revision_prefixes)
                }
                missing_blocks: list[str] = []
                for full_block, outer_source, outer_body in outer_parsed:
                    norm_body = " ".join(outer_body.split())
                    if norm_body in existing_bodies:
                        continue
                    if (
                        outer_source.startswith(revision_prefixes)
                        and outer_source in existing_revision_sources
                    ):
                        continue
                    missing_blocks.append(full_block)
                    existing_bodies.add(norm_body)
                if missing_blocks:
                    preamble = inner_preamble or outer_preamble
                    merged_blocks = [blk for blk, _, _ in inner_parsed] + missing_blocks
                    merged = (
                        "\n\n".join(
                            [preamble, *merged_blocks] if preamble else merged_blocks
                        ).rstrip()
                        + "\n"
                    )
                    write_private_text(inner_intent_path, merged)
                    bump_operator_intent_revision(target_inner)
                    latest_preview = "\n\n".join(missing_blocks)[-900:]
                    enqueue_coordinator_event(
                        target_inner,
                        kind="intent_notice",
                        source="outer-rsi/coordinator",
                        summary=(
                            f"Outer task requirements updated in `{inner_intent_path.resolve()}`:\n"
                            f"{latest_preview}"
                        ),
                        coalesce_key="outer_operator_intent_sync",
                        relay_to_team=False,
                    )

    async def deliver_lead_steering(
        self,
        note: str,
        *,
        interpreted_intent: str | None = None,
        expanded_checks: Sequence[str] | None = None,
    ) -> None:
        """Persist steering to outer `shared/operator_intent.md`, mirror + notify inner `Coordinator`, and wake `Supervisor`."""
        await super().deliver_lead_steering(
            note,
            interpreted_intent=interpreted_intent,
            expanded_checks=list(expanded_checks) if expanded_checks is not None else None,
        )
        self.sync_outer_operator_intent_to_inner()

    async def notify_task_revision_updated(
        self,
        revision: TaskRevision,
        *,
        previous: TaskRevision | None = None,
    ) -> None:
        """Sync outer cadence overrides + task requirements to managed inner sessions and wake `Supervisor` on requirement deltas."""
        self.sync_exploration_policy_from_revision(previous=previous, current=revision)
        if previous is None or not self.same_task_requirements(previous, revision):
            self.sync_outer_operator_intent_to_inner()
        await super().notify_task_revision_updated(revision, previous=previous)

    def bind_active_inner_session(self, session_ref: str) -> None:
        """Set `checkpoint.active_inner_session` and sync outer `operator_intent.md` if the inner session exists."""
        if (canonical := self.canonical_inner_session_key(session_ref)) is not None:
            readonly_refs = self.reference_session_directories()
            with suppress(OSError, ValueError):
                _, _, candidate_dir = resolve_monitored_session_target(
                    self.session_directory.parent.resolve(),
                    canonical,
                )
                if candidate_dir.resolve() in readonly_refs:
                    raise ValueError(
                        f"Refusing to bind read-only `--reference` session `{session_ref}` as `active_inner_session`."
                    )
            self.checkpoint.active_inner_session = canonical
            with suppress(OSError, ValueError):
                _, _, inner_dir = resolve_monitored_session_target(
                    self.session_directory.parent.resolve(),
                    canonical,
                )
                if inner_dir.is_dir():
                    write_parent_outer_session_pointer(inner_dir, self.session_directory)
                    self.sync_outer_operator_intent_to_inner(inner_dir)
                    self._flush_pending_inner_knowledge_requests(inner_dir)

    def register_managed_inner_session(self, session_ref: str, *, make_active: bool = True) -> None:
        """Register `session_ref` in `managed_inner_sessions`, write `parent_outer_session.json`, and sync intent."""
        if (canonical := self.canonical_inner_session_key(session_ref)) is None:
            return
        readonly_refs = self.reference_session_directories()
        with suppress(OSError, ValueError):
            _, _, candidate_dir = resolve_monitored_session_target(
                self.session_directory.parent.resolve(),
                canonical,
            )
            if candidate_dir.resolve() in readonly_refs:
                raise ValueError(
                    f"Refusing to register read-only `--reference` session `{session_ref}` as a managed inner session."
                )
        if canonical not in self.checkpoint.managed_inner_sessions:
            self.checkpoint.managed_inner_sessions.append(canonical)
        if make_active:
            self.checkpoint.active_inner_session = canonical
        with suppress(OSError, ValueError):
            _, _, inner_dir = resolve_monitored_session_target(
                self.session_directory.parent.resolve(),
                canonical,
            )
            if inner_dir.is_dir():
                from forersi.agent_runtimes.session_profiles import (
                    seed_child_session_oauth_profiles,
                )

                write_parent_outer_session_pointer(inner_dir, self.session_directory)
                seed_child_session_oauth_profiles(
                    self.session_directory,
                    inner_dir,
                    fallback_specs=self.config.account_profiles,
                    default_harness=self.config.harness_or_default,
                )
                self.sync_outer_operator_intent_to_inner(inner_dir)
                self.sync_outer_cadence_to_managed_inner(inner_dir)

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
        flush_handoff: bool = True,
    ) -> None:
        """Persist verified host read-only layer `file:line` gaps and update `upstream_graduation.md`."""
        existing = {
            str(e.get("host_file_line") or "").strip() for e in self.checkpoint.upstream_host_gaps
        }
        for raw_gap in gaps:
            loc = str(raw_gap.get("host_file_line") or "").strip()
            summary = str(raw_gap.get("summary") or "").strip()
            if loc and summary and loc not in existing:
                self.checkpoint.upstream_host_gaps.append(
                    {
                        "host_file_line": loc,
                        "evidence_path": str(raw_gap.get("evidence_path") or "").strip(),
                        "summary": summary,
                    }
                )
                existing.add(loc)
        self.save_checkpoint()
        if flush_handoff:
            self.write_upstream_graduation_handoff()

    def write_upstream_graduation_handoff(self) -> Path:
        """Publish `<session>/shared/upstream_graduation.md` for Infrastructure-layer graduation."""
        handoff_path = (self.session_directory / "shared" / "upstream_graduation.md").resolve()
        handoff_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        pool_items = self.exploration_pool.list()
        mature = [
            it
            for it in pool_items
            if it.status == "mature"
            and (it.exploration_id != BASELINE_ID or self.checkpoint.cold_start_baseline)
        ]
        baseline_dir = self.baseline_workspace_path()
        baseline_files = (
            collect_workflow_files(baseline_dir)
            if baseline_dir is not None and baseline_dir.is_dir()
            else {}
        )
        changed_labels: list[str] = []
        for item in mature:
            if not item.code_workspace_path or not Path(item.code_workspace_path).is_dir():
                continue
            cand_dir = Path(item.code_workspace_path).resolve()
            for rel_path, content in sorted(collect_workflow_files(cand_dir).items()):
                if baseline_files.get(rel_path) != content:
                    changed_labels.append(
                        f"- `#{item.exploration_id}` `{rel_path}` (`{cand_dir / rel_path}`)"
                    )

        spend = self.combined_spend_telemetry()
        latest_review_path = (self.session_directory / "shared" / "latest_rsi_review.md").resolve()
        lines = [
            "# Upstream Graduation Handoff",
            "",
            f"- Outer RSI session: `{self.session_directory.resolve()}`",
            f"- Latest principle & raw-evidence diagnosis: `{latest_review_path}`",
            f"- Active inner session: `{self.checkpoint.active_inner_session or 'none'}`",
            f"- Combined usage: {spend['combined_tokens']} tokens (${spend['combined_cost_usd']})",
            "",
            "## Re-Read Principles & Raw Primary-Content Verification Contract",
            "- Before graduating or editing code, re-read `workflows/principles/` and `docs/code-style.md` in full alongside complete workflow `.py` source files, upstream/downstream runtime call chains, full rendered `.j2` prompts outside `git diff`, first-hand inner `shared/target_profile.md` and `knowledge/` articles, complete candidate business source code, and raw experiment/training convergence `artifacts/` (never relying on `git diff` hunks alone, `record.md`, `watchdog` digests, or runtime counters), and state the governing principles and verified raw evidence explicitly in the review and PR record.",
            "",
            "## Verified Mature Delta Files",
            *(changed_labels or ["- None promoted beyond baseline #0 yet."]),
            "",
            "## Verified Host Read-Only Layer Gaps",
            *(
                [
                    f"- `{g.get('host_file_line')}`: {g.get('summary')} (`{g.get('evidence_path')}`)"
                    for g in self.checkpoint.upstream_host_gaps
                ]
                or ["- None recorded."]
            ),
        ]
        write_private_text(handoff_path, "\n".join(lines).rstrip() + "\n")
        return handoff_path

    def on_usage_updated(
        self,
        summary: SessionUsageSummary,
        *,
        precomputed_inner: tuple[TokenUsage, dict[str, TokenUsage]] | None = None,
    ) -> None:
        """Enforce outer `token_budget` / `cost_budget` against outer plus managed inner spend."""
        if self.shutting_down:
            return
        inner_total, inner_by_harness = (
            precomputed_inner
            if precomputed_inner is not None
            else self.collect_managed_inner_usages()[:2]
        )
        merged_by_harness = normalize_harness_usage_map(summary.by_harness)
        for hk, hu in inner_by_harness.items():
            merged_by_harness[hk] = merged_by_harness.get(hk, TokenUsage()).add(hu)
        self.task.record_usage(
            total_tokens=summary.total.total_tokens + inner_total.total_tokens,
            cost_usd=summary.total.cost_usd + inner_total.cost_usd,
            by_harness=merged_by_harness,
            priced_tokens=summary.total.priced_tokens + inner_total.priced_tokens,
            unpriced_tokens=summary.total.unpriced_tokens + inner_total.unpriced_tokens,
        )
        for hk, reason in self.task.exhausted_harness_budgets().items():
            if hk not in self.agent_scheduler.exhausted_harnesses:
                self.subflow_tasks.create_task(self.handle_harness_budget_exhausted(hk, reason))

    def refresh_combined_budget_usage(self) -> None:
        """Poll managed inner `usage.json` during zero-token monitor sleeps."""
        if self.shutting_down or not self.checkpoint.managed_inner_sessions:
            return
        now = monotonic()
        if (now - self.last_combined_budget_refresh_at) < 2.5:
            return
        self.last_combined_budget_refresh_at = now
        for inner_dir in self.list_existing_managed_inner_directories():
            if inner_dir not in self._cadence_synced_inners:
                self.sync_outer_cadence_to_managed_inner(inner_dir)
        inner_total, inner_by_harness, _ = self.collect_managed_inner_usages()
        summary = self.cached_usage_summary or self.collect_usage()
        self.on_usage_updated(summary, precomputed_inner=(inner_total, inner_by_harness))
        if self.task.should_stop:
            self.operator_interrupt.set()
            return

        outer_auto_resume = bool(
            self.config.auto_resume_on_quota_reset
            or effective_quota_auto_resume_enabled(self.session_directory)
        )
        for ref in tuple(self.checkpoint.managed_inner_sessions):
            with suppress(OSError, ValueError, RuntimeError):
                snap = self.inner_monitor.snapshot(ref)
                if snap is not None and snap.exists and snap.state == WorkflowState.RUNNING.value:
                    return
        for ref in (
            (self.checkpoint.active_inner_session,) if self.checkpoint.active_inner_session else ()
        ):
            with suppress(OSError, ValueError, RuntimeError):
                snap = self.inner_monitor.snapshot(ref)
                if snap is None or not snap.exists or snap.state != WorkflowState.STOPPED.value:
                    continue
                inner_dir = Path(snap.session_directory).resolve()
                due_sig = quota_auto_resume_due_signature(
                    inner_dir, fallback_enabled=outer_auto_resume
                )
                if (
                    due_sig is not None
                    and (snap.session_name, due_sig) not in self.auto_resumed_inner_quota_signatures
                ):
                    self.auto_resumed_inner_quota_signatures.add((snap.session_name, due_sig))
                    spawn_detached_session_resume(snap.session_name, inner_dir.parent)

    async def resume_paused_managed_inner_sessions(self) -> list[str]:
        """Symmetrically resume paused managed inner sessions when `forersi resume --session <outer>` runs."""
        if not self.checkpoint.managed_inner_sessions:
            return []
        managed_keys = {
            key
            for ref in self.checkpoint.managed_inner_sessions
            if (key := self.canonical_inner_session_key(ref)) is not None
        }
        active_key = self.canonical_inner_session_key(self.checkpoint.active_inner_session)
        candidates = (
            (active_key,)
            if active_key is not None and active_key in managed_keys
            else tuple(
                key
                for ref in self.checkpoint.managed_inner_sessions
                if (key := self.canonical_inner_session_key(ref)) is not None
            )
        )
        resumed: list[str] = []
        output_root = self.session_directory.parent.resolve()
        for ref in candidates:
            with suppress(OSError, ValueError, RuntimeError):
                _, _, inner_dir = resolve_monitored_session_target(output_root, ref)
                resolved_inner = inner_dir.resolve()
                if (
                    resolved_inner == self.session_directory.resolve()
                    or not resolved_inner.is_dir()
                ):
                    continue
                inner_record = WorkflowRunner.read_workflow_session(resolved_inner)
                if inner_record is None:
                    continue
                if (
                    WorkflowRunner.infer_saved_workflow_name(resolved_inner, inner_record)
                    == self.workflow_name
                ):
                    continue
                inner_state = str(inner_record.get("state") or "").strip().lower()
                if inner_state not in (
                    WorkflowState.STOPPED.value,
                    WorkflowState.INTERRUPTED.value,
                ):
                    continue
                existing_stop = read_task_stop(resolved_inner)
                if existing_stop is not None and not existing_stop.is_budget_limit:
                    continue
                write_parent_outer_session_pointer(resolved_inner, self.session_directory)
                self.sync_outer_operator_intent_to_inner(resolved_inner)
                inner_task = Task(resolved_inner, auto_start_clock=False)
                outer_rev = self.task.current_task
                inner_rev = inner_task.current_task
                if outer_rev is not None and inner_rev is not None:
                    outer_c = outer_rev.task_submission.constraints
                    inner_c = inner_rev.task_submission.constraints
                    budget_updates: dict[str, object] = {}
                    if inner_c.cost_budget is not None:
                        budget_updates["cost_budget"] = outer_c.cost_budget
                    if inner_c.token_budget is not None:
                        budget_updates["token_budget"] = outer_c.token_budget
                    if inner_c.time_budget is not None:
                        budget_updates["time_budget"] = outer_c.time_budget
                    if inner_c.harness_budgets:
                        budget_updates["harness_budgets"] = outer_c.harness_budgets
                    if budget_updates:
                        inner_task.publish_task(
                            inner_rev.task_submission.model_copy(
                                update={"constraints": inner_c.model_copy(update=budget_updates)}
                            ),
                            allow_clear_stop=True,
                        )
                    elif existing_stop is not None and existing_stop.is_budget_limit:
                        inner_task.clear_stop()
                elif existing_stop is not None and existing_stop.is_budget_limit:
                    inner_task.clear_stop()
                if bool(inner_record.get("standby_live")) or bool(
                    inner_record.get("remote_ssh_target")
                ):
                    write_private_text(
                        WorkflowRunner.resume_request_path(resolved_inner),
                        "resume\n",
                    )
                    resumed.append(resolved_inner.name)
                elif await asyncio.to_thread(
                    spawn_detached_session_resume,
                    resolved_inner.name,
                    resolved_inner.parent,
                ):
                    resumed.append(resolved_inner.name)
        return resumed

    async def stop_managed_inner_sessions(self, *, pause_only: bool = False) -> None:
        """Pause (`pause_only=True`) or terminally stop detached managed inner sessions."""
        readonly_refs = self.reference_session_directories()
        for ref in tuple(self.checkpoint.managed_inner_sessions):
            with suppress(OSError, ValueError, RuntimeError):
                snap = self.inner_monitor.snapshot(ref)
                if snap is None or not snap.exists:
                    continue
                inner_dir = Path(snap.session_directory).resolve()
                if inner_dir == self.session_directory.resolve() or inner_dir in readonly_refs:
                    continue
                if pause_only:
                    if snap.state != WorkflowState.RUNNING.value:
                        continue
                    write_private_text(WorkflowRunner.stop_request_path(inner_dir), "pause\n")
                    deadline = monotonic() + 15.0
                    while monotonic() < deadline:
                        current = WorkflowRunner.read_workflow_session(inner_dir)
                        if (
                            current is None
                            or str(current.get("state") or "").strip().lower()
                            != WorkflowState.RUNNING.value
                        ):
                            break
                        await asyncio.sleep(0.15)
                    else:
                        await WorkflowRunner.stop_workflow_session(
                            snap.session_name,
                            inner_dir.parent,
                            best_effort=True,
                            teardown_leases=False,
                        )
                    continue
                if snap.state == WorkflowState.RUNNING.value:
                    await stop_session(snap.session_name, inner_dir.parent)
                elif snap.state != WorkflowState.COMPLETED.value:
                    inner_cls = WorkflowRunner.resolve_saved_workflow_class(inner_dir)
                    target_cls = (
                        BaseWorkflow if issubclass(inner_cls, RsiDefaultWorkflow) else inner_cls
                    )
                    await target_cls.cleanup_stopped_session_resources(
                        inner_dir,
                        reason=f"Outer RSI session {self.session_directory.name!r} concluded",
                    )

    # ------------------------------------------------------------------
    # Optional Layer-2 `sidecar-watchdog` host coordination hooks
    # ------------------------------------------------------------------

    def mark_watchdog_sidecar_running(self, *, running: bool) -> None:
        """Record whether the attached outer `sidecar-watchdog` subworkflow is active."""
        self.watchdog_sidecar_running = running

    def request_watchdog_review(self, reason: str, *, urgent: bool = False) -> None:
        """Wake attached outer `sidecar-watchdog` on a Checker rejection or accountability fault."""
        cleaned = reason.strip()
        if cleaned:
            if cleaned not in self.watchdog_wake_reasons:
                self.watchdog_wake_reasons.append(cleaned)
            if urgent:
                self.watchdog_urgent_reasons.add(cleaned)
        self.watchdog_wake.set()

    def consume_watchdog_wake_reasons(self) -> tuple[str, ...]:
        """Drain pending explicit anomaly wake reasons for outer `sidecar-watchdog`."""
        self.watchdog_wake.clear()
        reasons = tuple(self.watchdog_wake_reasons)
        self.watchdog_wake_reasons.clear()
        return reasons

    def consume_watchdog_urgent_reasons(self) -> frozenset[str]:
        """Drain explicit wake reasons marked `urgent=True` since the last outer Watchdog poll."""
        urgent_set = frozenset(self.watchdog_urgent_reasons)
        self.watchdog_urgent_reasons.clear()
        return urgent_set

    def record_checker_directional_rejection(self, exploration_id: str, reason: str) -> None:
        """Queue a `premise_or_bloat` Checker rejection for outer `Watchdog` missed-interception review."""
        self.watchdog_accountability_queue.append((exploration_id, reason))
        if self.watchdog_sidecar_running:
            self.request_watchdog_review(
                f"Outer Checker rejected workflow candidate #{exploration_id} on premise_or_bloat; check joint accountability.",
                urgent=True,
            )

    def consume_watchdog_accountability_faults(
        self,
        observed_node_ids: Sequence[str],
    ) -> list[tuple[str, str]]:
        """Pop `(node_id, reason)` pairs where outer `Watchdog` previously passed `node_id` via `observe`."""
        observed = set(observed_node_ids)
        matched = [pair for pair in self.watchdog_accountability_queue if pair[0] in observed]
        self.watchdog_accountability_queue.clear()
        return matched

    async def execute_watchdog_steers(
        self,
        steers: Mapping[str, str],
        *,
        sender: str,
        preempt: bool = True,
    ) -> list[str]:
        """Deliver outer `Watchdog` guidance via queued `inbox` or urgent `preempt_and_steer`."""
        delivered: list[str] = []
        queued_for_next_turn = False
        group = self.workgroups.ensure(self.lead_workgroup_name)
        live_members = tuple(
            m
            for m in group.members_of_role(SupervisorAgent)
            if not m.agent_runtime.closed
            and m.state not in (AgentState.RETIRED, AgentState.FAILED)
            and m.role_name in self.watchdog_preemptable_role_names
        )
        members_by_full = {m.get_full_name(): m for m in live_members}
        saved_names = self.saved_workgroup_member_names(self.lead_workgroup_name)
        saved_by_full = {
            f"{self.lead_workgroup_name}/{short_name}": short_name
            for short_name in saved_names
            if f"{self.lead_workgroup_name}/{short_name}" not in members_by_full
        }
        root_wf = self.team_root_workflow()
        for raw_target, text in steers.items():
            target = raw_target.strip().strip("\"'`").strip()
            matched_full = resolve_canonical_member_target(target, tuple(members_by_full))
            member = members_by_full.get(matched_full) if matched_full is not None else None
            if member is not None:
                full_name = member.get_full_name()
                if preempt:
                    steered_in_turn = await member.preempt_and_steer(text, sender=sender)
                    delivered.append(full_name)
                    if not steered_in_turn:
                        queued_for_next_turn = True
                else:
                    root_wf.shared_docs.append_message(
                        sender=sender,
                        scope="member",
                        audience=full_name,
                        message=text,
                    )
                    if await self.deliver_agent_notice(
                        member,
                        text,
                        sender=sender,
                        steer=False,
                        recipient=full_name,
                    ):
                        delivered.append(full_name)
                        queued_for_next_turn = True
                continue

            if not preempt and saved_by_full:
                resolved_saved = resolve_canonical_member_target(target, tuple(saved_by_full))
                if resolved_saved is not None:
                    saved_short = saved_by_full[resolved_saved]
                    root_wf.shared_docs.append_message(
                        sender=sender,
                        scope="member",
                        audience=resolved_saved,
                        message=text,
                    )
                    group.stash_saved_inbox(
                        saved_short,
                        [{"sender": sender, "message": text, "recipient": resolved_saved}],
                    )
                    delivered.append(resolved_saved)
                    queued_for_next_turn = True
        if queued_for_next_turn:
            if "watchdog_queued_steer" not in self.checkpoint.pending_wake_reasons:
                self.checkpoint.pending_wake_reasons.append("watchdog_queued_steer")
            self.save_checkpoint()
            self.notify_operator_interrupt()
        return delivered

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
        target = target_member.strip().strip("\"'`").strip()
        group = self.workgroups.ensure(self.lead_workgroup_name)
        live_members = tuple(
            m
            for m in group.members_of_role(SupervisorAgent)
            if not m.agent_runtime.closed
            and m.state not in (AgentState.RETIRED, AgentState.FAILED)
            and m.role_name in self.watchdog_preemptable_role_names
        )
        members_by_full = {m.get_full_name(): m for m in live_members}
        matched_full = resolve_canonical_member_target(target, tuple(members_by_full))
        member = members_by_full.get(matched_full) if matched_full is not None else None
        if member is None:
            saved_names = self.saved_workgroup_member_names(self.lead_workgroup_name)
            saved_by_full = {
                f"{self.lead_workgroup_name}/{short_name}": short_name for short_name in saved_names
            }
            resolved_saved = resolve_canonical_member_target(target, tuple(saved_by_full))
            if resolved_saved is None:
                return False
            saved_short = saved_by_full[resolved_saved]
            prior_full = f"{self.lead_workgroup_name}/{saved_short}"
            next_short = saved_short
            if find_saved_member_harnesses(
                self.session_directory,
                self.lead_workgroup_name,
                saved_short,
            ):
                next_short = group.allocate_successor_member_name(saved_short)
                if moved_inbox := group.saved_inboxes.pop(saved_short, None):
                    group.stash_saved_inbox(next_short, moved_inbox, prepend=True)
            self.set_saved_lead_agent_name(next_short)
            group.saved_agent_names[SupervisorAgent.role_name] = next_short
            write_pending_turn1_briefing(
                self.workflow_runtime_directory,
                f"{self.lead_workgroup_name}/{next_short}",
                kind=briefing.kind,
                reason=reason,
                role=SupervisorAgent.role_name,
                slot_reserved=True,
                briefing=briefing,
                ledger_member=prior_full,
            )
            self.checkpoint.pending_feedback = (
                f"Outer Watchdog (`{sender}`) triggered an anti-corruption reset: {reason}"
            )
            if "watchdog_kick_respawn" not in self.checkpoint.pending_wake_reasons:
                self.checkpoint.pending_wake_reasons.append("watchdog_kick_respawn")
            self.mark_prenode_cycle_settled()
            self.save_checkpoint()
            self.operator_interrupt.set()
            return True
        kicked = await member.kick_and_respawn(
            KickDirective(
                reason=reason,
                sender=sender,
                briefing=briefing,
            )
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
        invalidated: list[str] = []
        demoted: list[str] = []
        for raw_id in invalidate_node_ids:
            eid = raw_id.strip().lstrip("#")
            if eid and eid != BASELINE_ID:
                with suppress(FileNotFoundError):
                    self.exploration_pool.invalidate_measurements(
                        eid,
                        f"Watchdog invalidated measurements: {reason}",
                    )
                    invalidated.append(eid)
                    if (
                        self.checkpoint.observing_candidate_id == eid
                        and self.exploration_pool.get(eid).status != "mature"
                    ):
                        self.checkpoint.observing_candidate_id = None
        for raw_id in demote_mature_node_ids:
            eid = raw_id.strip().lstrip("#")
            if eid and eid != BASELINE_ID:
                with suppress(FileNotFoundError):
                    item = self.exploration_pool.get(eid)
                    if item.status == "mature":
                        self.exploration_pool.update(
                            eid,
                            status="retired",
                            adopted_conditions=[],
                            branch_stop_reason=f"Demoted by Watchdog: {reason}",
                        )
                        demoted.append(eid)
                        if self.checkpoint.observing_candidate_id == eid:
                            self.checkpoint.observing_candidate_id = None
        updated_quotas = await self.apply_watchdog_role_quotas(
            role_quotas,
            required_role_names=(SupervisorAgent.role_name, CheckerAgent.role_name),
        )
        if invalidated or demoted or updated_quotas:
            self.save_checkpoint()
            if demoted or updated_quotas:
                self.notify_knowledge_curation_progress()
            if updated_quotas:
                self.watchdog_wake.set()
            self.operator_interrupt.set()
        return {
            "invalidated_node_ids": invalidated,
            "demoted_mature_node_ids": demoted,
            "updated_role_quotas": updated_quotas,
        }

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
        applied: dict[str, int] = {}
        if max_inflight_syntheses is not None:
            applied["max_inflight_syntheses"] = max(0, int(max_inflight_syntheses))
        if min_non_merge_nodes_between_syntheses is not None:
            applied["min_non_merge_nodes_between_syntheses"] = max(
                0, int(min_non_merge_nodes_between_syntheses)
            )
        if impasse_restudy_streak is not None:
            applied["impasse_restudy_streak"] = max(1, int(impasse_restudy_streak))
        if knowledge_curation_interval is not None:
            clean_kb = max(0, int(knowledge_curation_interval))
            applied["knowledge_curation_interval"] = clean_kb
            self.checkpoint.knowledge_curation_interval_override = clean_kb
        if watchdog_reflection_interval is not None:
            clean_wd = max(0, int(watchdog_reflection_interval))
            applied["watchdog_reflection_interval"] = clean_wd
            self.checkpoint.watchdog_reflection_interval_override = clean_wd
        if "knowledge_curation_interval" in applied or "watchdog_reflection_interval" in applied:
            rev = self.task.current_task
            self.checkpoint.exploration_policy_revision = (
                rev.revision_number if rev is not None else 1
            )
            self.save_checkpoint()
        if "knowledge_curation_interval" in applied:
            self.notify_knowledge_curation_progress()
        if not applied:
            return {}
        targets = self.list_existing_managed_inner_directories()
        updated_any_inner = False
        for resolved_inner in targets:
            with suppress(OSError, ValueError, RuntimeError):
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
        if updated_any_inner:
            return applied
        return {
            key: applied[key]
            for key in ("knowledge_curation_interval", "watchdog_reflection_interval")
            if key in applied
        }

    def notify_knowledge_curation_progress(self) -> None:
        """Wake `AttachedKnowledgeLiveSidecar` when outer workflow candidates settle."""
        if not self.shutting_down:
            self.knowledge_live_sidecar.notify_progress()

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
            if isinstance(rec := WorkflowRunner.read_workflow_session(cand), Mapping)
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
        """Persistently route knowledge flushes and `scout_focus` to managed inner task sessions, queuing when inner is not yet on disk."""
        if self.shutting_down:
            return
        clean_focus = " ".join((scout_focus or "").split()) or None
        if not flush_unsettled_batch and clean_focus is None:
            return

        if target_layer == "outer":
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
                self.knowledge_live_sidecar.request_flush()
            return

        # Managed inner session directory is not on disk yet (`PARSE_TASK` or `BOOTSTRAP_BASELINE`):
        # buffer inner requests on `RsiCheckpoint` so `_flush_pending_inner_knowledge_requests`
        # delivers them as soon as the managed inner session is prepared or attached.
        changed = False
        if flush_unsettled_batch:
            if (
                target_layer == "auto"
                and clean_focus is None
                and self._has_unprocessed_outer_empirical_nodes()
            ):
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
