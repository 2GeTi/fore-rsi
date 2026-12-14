# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `rsi-default` workflow for creating, supervising, and improving ForeRSI workflows.

`RsiDefaultWorkflow` (`--workflow rsi-default`) runs on `LeadCheckerPoolWorkflow` (`Task`,
`ExplorationPool`, `WatchdogReports`, `KnowledgeBase`, `SharedDocs`) with a cohesive 3-role team
(`Coordinator`, `Supervisor`, `Checker`):
- `Supervisor` maintains one persistent warm architect conversation to diagnose primary inner
  agent conversation transcripts and raw artifacts, branch and edit candidate workflow directories
  directly under `workspaces/<id>-<name>/`, and operate detached inner sessions directly via Bash
  (`forersi` CLI and `runtime/.workflow-switch`) while sleeping at zero LLM cost on
  `SessionMonitor`.
- `Checker` (preferentially a distinct flagship model family, waking lazily in a fresh reset
  conversation) independently audits complete candidate files, untouched callers/consumers,
  symmetric paths, and raw inner `ExplorationPool` + `artifacts/` evidence before any `mature`
  promotion (`promote_candidate`) or session completion (`finish`) lands.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from time import monotonic
from typing import ClassVar, cast

from forersi.agent_runtimes.usage import (
    SessionUsageSummary,
    TokenUsage,
    collect_session_usage,
    read_saved_session_usage,
)
from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.lead_checker_workflow import LeadCheckerPoolWorkflow
from forersi.workflow_runtimes.run_state import WorkflowState
from forersi.workflow_runtimes.session_monitor import (
    SessionMonitor,
    resolve_monitored_session_target,
)
from forersi.workflow_runtimes.subworkflows import discover_session_subworkflows

from . import KNOWLEDGE_BASE_DIR, PROMPTS_DIR
from .agents import CheckerAgent, CoordinatorAgent, SupervisorAgent
from .checkpoint import (
    CHECKERS_WORKGROUP_NAME,
    CHECKPOINT_FILENAME,
    SUPERVISORS_WORKGROUP_NAME,
    RsiCheckpoint,
    load_rsi_checkpoint,
    rsi_checkpoint_path,
    save_rsi_checkpoint,
)
from .subflows import run_supervision_subflow

__all__ = [
    "CHECKERS_WORKGROUP_NAME",
    "CHECKPOINT_FILENAME",
    "SUPERVISORS_WORKGROUP_NAME",
    "RsiCheckpoint",
    "RsiDefaultWorkflow",
    "load_rsi_checkpoint",
    "rsi_checkpoint_path",
    "save_rsi_checkpoint",
]


class RsiDefaultWorkflow(LeadCheckerPoolWorkflow[RsiCheckpoint]):
    """Orchestrate unified workflow authoring/supervision (`Supervisor`) and independent verification (`Checker`).

    End-to-end 3-role RSI workflow flow:
        Coordinator (`global`)     --> `submit_task` (`Supervisor` + `Checker`)
            --> [Unified Supervision & Workflow Authoring Loop (`Supervisor`)]
                  turn 1 (bootstrap):
                    - existing workflow: `create_workflow_candidate(source_workflow=...)` (`#0` `mature`)
                      + attach/start inner session via Bash (`forersi run --detach ...`)
                    - no initial workflow (cold start): `create_workflow_candidate(parent_exploration_ids=[])`
                      + author `workspaces/0-<name>/` directly on disk
                  reactive loop (0 idle tokens via `SessionMonitor`):
                    - inspect primary inner conversation transcripts, full modules/callers, & raw `artifacts/`
                    - `create_workflow_candidate` + edit `workspaces/<id>-<name>/` directly in place
                    - operate inner session via Bash (`forersi`, `runtime/.workflow-switch`, clean `--reference` relaunch)
                    - `retire_candidate` (archives & reclaims falsified drafts directly)
                    - `promote_candidate` / `finish` ----------------------------------+
                                                                                       v
            <-- [Lazy Independent Audit (`Checker`, fresh context, cross-family)] <----+
                  - audit full candidate files, callers, symmetric paths, & inner `ExplorationPool` / `artifacts/`
                  - `submit_workflow_check`:
                      +-- `approved=True`  --> settle `mature` / confirm stop (`COMPLETED`)
                      +-- `approved=False` --> wake `Supervisor` immediately (`0s`) with rework findings
    """

    workflow_name = "rsi-default"
    prompts_dirs: ClassVar[tuple[Path, ...]] = (PROMPTS_DIR,)
    knowledge_base_dirs: ClassVar[tuple[Path, ...]] = (KNOWLEDGE_BASE_DIR,)
    agent_roles: ClassVar[Mapping[str, type[BaseAgent]]] = {
        CoordinatorAgent.role_name: CoordinatorAgent,
        SupervisorAgent.role_name: SupervisorAgent,
        CheckerAgent.role_name: CheckerAgent,
    }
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
        """Initialize shared session stores and reactive `SessionMonitor`."""
        super().__init__(config, session_directory, cache_directory=cache_directory)
        self.inner_monitor = SessionMonitor(self.session_directory.parent.resolve())
        self.lead_subflow_concluded = False
        self.last_combined_budget_refresh_at = 0.0
        self.auto_resumed_inner_quota_sigs: set[tuple[str, tuple[int, int]]] = set()

    async def run_lead_subflow(self, workspace_id: str) -> None:
        """Drive the reactive `Supervisor` + blind `Checker` workflow evolution loop."""
        self.lead_subflow_concluded = False
        await run_supervision_subflow(self, workspace_id)
        self.lead_subflow_concluded = True

    async def after_lead_subflow(self) -> None:
        """Stop still-running detached inner sessions when the outer RSI session stops or concludes."""
        if self.lead_subflow_concluded or self.task.should_stop or self.stop_requested.is_set():
            await self.stop_managed_inner_sessions()

    @classmethod
    def extra_paused_checkpoint_reset(cls) -> dict[str, object]:
        """Clear `observing_candidate_id` when a paused RSI session is finalized offline."""
        return {"observing_candidate_id": None}

    def recover_interrupted_confirmation_status(self, item: ExplorationItem) -> str:
        """Restore `observing_candidate_id` back to `'experimenting'`, otherwise `'exploring'`."""
        return (
            "experimenting"
            if self.checkpoint.observing_candidate_id == item.exploration_id
            else "exploring"
        )

    def after_checkpoint_restored(self) -> None:
        """Re-bind managed inner sessions and enforce combined outer+inner usage budgets on resume."""
        self.sync_inner_session_candidate_bindings()
        self.refresh_combined_budget_usage()

    def extra_retire_cleanup(self) -> None:
        """Clear `observing_candidate_id` when retiring unfinished workflow candidates."""
        self.checkpoint.observing_candidate_id = None

    def active_workflow_source(self) -> str:
        """Return the canonical workflow spec governing this RSI workflow session."""
        return str(self.config.workflow_name)

    def baseline_workspace_path(self) -> Path | None:
        """Return `#0`'s resolved workflow snapshot directory when registered, else `None`."""
        try:
            base = self.exploration_pool.get(BASELINE_ID)
        except FileNotFoundError:
            return None
        if base.code_workspace_path and Path(base.code_workspace_path).is_dir():
            return Path(base.code_workspace_path).resolve()
        return None

    # ------------------------------------------------------------------
    # Managed detached inner-session tracking and combined budget accounting
    # ------------------------------------------------------------------

    def normalize_inner_session_ref(self, session_ref: str | None) -> tuple[str, str] | None:
        """Validate `session_ref` (rejecting empty or self-pointing refs) into `(raw_ref, session_name)`."""
        cleaned = (session_ref or "").strip()
        if not cleaned:
            return None
        resolved_name = cleaned
        with suppress(ValueError):
            resolved_name, _, target_dir = resolve_monitored_session_target(
                self.session_directory.parent.resolve(), cleaned
            )
            if target_dir == self.session_directory.resolve():
                return None
        return cleaned, resolved_name

    def bind_active_inner_session(self, session_ref: str) -> None:
        """Set `active_inner_session` in memory so `SessionMonitor` tracks it."""
        if (normalized := self.normalize_inner_session_ref(session_ref)) is not None:
            self.checkpoint.active_inner_session = normalized[0]

    def register_managed_inner_session(self, session_ref: str, *, make_active: bool = True) -> None:
        """Record a detached inner session started or switched by this outer evolution session."""
        if (normalized := self.normalize_inner_session_ref(session_ref)) is None:
            return
        cleaned, _ = normalized
        if cleaned not in self.checkpoint.managed_inner_sessions:
            self.checkpoint.managed_inner_sessions.append(cleaned)
        if make_active:
            self.checkpoint.active_inner_session = cleaned

    def record_candidate_inner_session(
        self,
        candidate_id: str | None,
        session_ref: str | None,
        *,
        register_managed: bool = False,
    ) -> None:
        """Associate `session_ref` with workflow node `candidate_id` in `checkpoint.candidate_inner_sessions`."""
        cid = (candidate_id or "").strip()
        normalized = self.normalize_inner_session_ref(session_ref)
        if not cid or normalized is None:
            return
        cleaned, session_name = normalized
        if register_managed:
            self.register_managed_inner_session(cleaned, make_active=False)
        existing = self.checkpoint.candidate_inner_sessions.setdefault(cid, [])
        if session_name not in existing:
            existing.append(session_name)

    def match_candidate_id_for_workflow_path(self, raw_path: str | None) -> str | None:
        """Return the exploration `#ID` whose `workspaces/<id>-<name>` contains `raw_path`, or `None`."""
        if not raw_path or not raw_path.strip():
            return None
        candidate_path = Path(raw_path.strip()).expanduser()
        if candidate_path.name == "workflow.py":
            candidate_path = candidate_path.parent
        with suppress(OSError):
            resolved = candidate_path.resolve()
            ws_root = self.workspaces_directory
            if resolved.parent == ws_root:
                prefix, sep, _ = resolved.name.partition("-")
                if sep and prefix.isdigit():
                    return prefix
            for item in self.exploration_pool.list():
                if (
                    item.exploration_id
                    and item.code_workspace_path
                    and Path(item.code_workspace_path).resolve() == resolved
                ):
                    return item.exploration_id
        return None

    def sync_inner_session_candidate_bindings(self) -> None:
        """Bind active, managed, or sibling inner sessions running `<session>/workspaces/<id>-*` to `#ID`."""
        refs: list[str] = []
        if self.checkpoint.active_inner_session:
            refs.append(self.checkpoint.active_inner_session)
        for item in self.checkpoint.managed_inner_sessions:
            if item not in refs:
                refs.append(item)
        out_root = self.session_directory.parent.resolve()
        self_resolved = self.session_directory.resolve()
        with suppress(OSError):
            for child in sorted(out_root.iterdir()):
                if not child.is_dir() or child.resolve() == self_resolved:
                    continue
                if (
                    child / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
                ).is_file() and child.name not in refs:
                    refs.append(child.name)
        for ref in refs:
            snap = self.inner_monitor.snapshot(ref)
            if snap is None or not snap.exists:
                continue
            matched_cid: str | None = None
            for wf_path in (snap.active_workflow_dir, snap.workflow_spec):
                if (cid := self.match_candidate_id_for_workflow_path(wf_path)) is not None:
                    matched_cid = cid
                    self.record_candidate_inner_session(
                        cid,
                        snap.session_name,
                        register_managed=True,
                    )
            if matched_cid is not None and not self.checkpoint.active_inner_session:
                self.checkpoint.active_inner_session = snap.session_name

    def managed_inner_usage_totals(self) -> tuple[int, float, dict[str, TokenUsage]]:
        """Sum token, USD spend, and per-harness usage across detached inner sessions."""
        if not self.checkpoint.managed_inner_sessions:
            return 0, 0.0, {}
        subworkflow_dirs = {
            b.directory.resolve() for b in discover_session_subworkflows(self.session_directory)
        }
        seen_dirs: set[Path] = set()
        extra_tokens = 0
        extra_cost = 0.0
        extra_by_harness: dict[str, TokenUsage] = {}
        out_root = self.session_directory.parent.resolve()
        for ref in self.checkpoint.managed_inner_sessions:
            with suppress(OSError, ValueError):
                _, _, target_dir = resolve_monitored_session_target(out_root, ref)
                resolved = target_dir.resolve()
                if (
                    resolved == self.session_directory.resolve()
                    or resolved in subworkflow_dirs
                    or resolved in seen_dirs
                ):
                    continue
                seen_dirs.add(resolved)
                live = collect_session_usage(resolved)
                saved = read_saved_session_usage(resolved)
                chosen = (
                    saved
                    if saved is not None and saved.total.total_tokens > live.total.total_tokens
                    else live
                )
                extra_tokens += chosen.total.total_tokens
                extra_cost += chosen.total.cost_usd
                for hk, hu in chosen.by_harness.items():
                    extra_by_harness[hk] = extra_by_harness.get(hk, TokenUsage()).add(hu)
        return extra_tokens, extra_cost, extra_by_harness

    def combined_spend_telemetry(self) -> dict[str, object]:
        """Return outer, managed-inner, and combined token/cost/turn telemetry for prompts."""
        outer = self.cached_usage_summary or self.collect_usage()
        inner_tokens, inner_cost, _ = self.managed_inner_usage_totals()
        return {
            "outer_active_seconds": round(self.task.elapsed_seconds, 1),
            "outer_turns": outer.total.turns,
            "outer_tokens": outer.total.total_tokens,
            "outer_cost_usd": round(outer.total.cost_usd, 4),
            "managed_inner_tokens": inner_tokens,
            "managed_inner_cost_usd": round(inner_cost, 4),
            "combined_tokens": outer.total.total_tokens + inner_tokens,
            "combined_cost_usd": round(outer.total.cost_usd + inner_cost, 4),
        }

    def on_usage_updated(self, summary: SessionUsageSummary) -> None:
        """Enforce outer `token_budget` and `cost_budget` against outer plus managed inner spend."""
        if not self.shutting_down:
            from forersi.agent_runtimes.usage import TokenUsage

            inner_tokens, inner_cost, inner_by_harness = self.managed_inner_usage_totals()
            merged_by_harness = dict(summary.by_harness)
            for hk, hu in inner_by_harness.items():
                merged_by_harness[hk] = merged_by_harness.get(hk, TokenUsage()).add(hu)
            self.task.record_usage(
                total_tokens=summary.total.total_tokens + inner_tokens,
                cost_usd=summary.total.cost_usd + inner_cost,
                by_harness=merged_by_harness,
            )
            for hk, reason in self.task.exhausted_harness_budgets().items():
                if hk not in self.agent_scheduler.exhausted_harnesses:
                    self.subflow_tasks.create_task(self.handle_harness_budget_exhausted(hk, reason))

    def refresh_combined_budget_usage(self) -> None:
        """Poll managed inner `usage.json` updates during zero-token monitor waits to enforce budgets."""
        if self.shutting_down or not self.checkpoint.managed_inner_sessions:
            return
        now = monotonic()
        if (now - self.last_combined_budget_refresh_at) < 2.5:
            return
        self.last_combined_budget_refresh_at = now
        summary = self.cached_usage_summary or self.collect_usage()
        self.on_usage_updated(summary)
        if self.task.should_stop:
            self.operator_interrupt.set()
            return
        from forersi.workflow_runtimes.quota_recovery import (
            quota_auto_resume_due_signature,
            spawn_detached_session_resume,
        )

        for ref in tuple(self.checkpoint.managed_inner_sessions):
            with suppress(Exception):
                snap = self.inner_monitor.snapshot(ref)
                if snap is None or not snap.exists or snap.state != WorkflowState.STOPPED.value:
                    continue
                inner_dir = Path(snap.session_directory).resolve()
                due_sig = quota_auto_resume_due_signature(inner_dir)
                if (
                    due_sig is not None
                    and (snap.session_name, due_sig) not in self.auto_resumed_inner_quota_sigs
                ):
                    self.auto_resumed_inner_quota_sigs.add((snap.session_name, due_sig))
                    spawn_detached_session_resume(snap.session_name, inner_dir.parent)

    async def stop_managed_inner_sessions(self) -> None:
        """Stop still-running detached inner sessions when the outer RSI session stops or concludes."""
        if not self.checkpoint.managed_inner_sessions:
            return
        from forersi.sessions.manager import stop_session

        for ref in tuple(self.checkpoint.managed_inner_sessions):
            with suppress(Exception):
                snap = self.inner_monitor.snapshot(ref)
                if snap is not None and snap.exists and snap.state == WorkflowState.RUNNING.value:
                    target_out_root = Path(snap.session_directory).resolve().parent
                    await stop_session(snap.session_name, target_out_root)

    # ------------------------------------------------------------------
    # Role-typed member and steering accessors
    # ------------------------------------------------------------------

    async def ensure_supervisor_member(self, workspace_id: str) -> SupervisorAgent:
        """Ensure one live quota-eligible `SupervisorAgent` in `supervisors` (preferring cross-family)."""
        return cast("SupervisorAgent", await self.ensure_lead_member(workspace_id))

    async def ensure_checker_member(self, workspace_id: str) -> CheckerAgent:
        """Ensure one live quota-eligible `CheckerAgent` in `checkers` (preferring cross-family)."""
        return cast("CheckerAgent", await super().ensure_checker_member(workspace_id))

    async def wake_supervisor(
        self,
        wake_reason: str,
        message: str | None = None,
        *,
        steer: bool = False,
    ) -> None:
        """Deliver or buffer `message` for `Supervisor` and signal `operator_interrupt`."""
        await self.wake_lead_member(wake_reason, message, steer=steer)

    async def deliver_supervisor_steering(self, note: str) -> None:
        """Deliver an operator steering note to `Supervisor` immediately or buffer for next turn."""
        await self.deliver_lead_steering(note)
