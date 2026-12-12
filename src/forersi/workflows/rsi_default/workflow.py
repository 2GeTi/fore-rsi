# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `rsi-default` workflow for creating, supervising, and improving ForeRSI workflows.

`RsiDefaultWorkflow` (`--workflow rsi-default`) runs on the shared runtime (`TaskPoolWorkflow`,
`Task`, `ExplorationPool`, `WatchdogReports`, `KnowledgeBase`, `SharedDocs`) with a cohesive 3-role
team (`Coordinator`, `Supervisor`, `Checker`):
- `Supervisor` maintains one persistent warm architect conversation to diagnose primary inner
  agent conversation transcripts and raw artifacts, branch and edit candidate workflow directories
  directly under `workspaces/<id>-<name>/`, and operate detached inner sessions directly via Bash
  (`forersi` CLI and `runtime/.workflow-switch`) while sleeping at zero LLM cost on
  `InnerSessionMonitor`.
- `Checker` (preferentially a distinct flagship model family, waking lazily in a fresh reset
  conversation) independently audits complete candidate files, untouched callers/consumers,
  symmetric paths, and raw inner `ExplorationPool` + `artifacts/` evidence before any `mature`
  promotion (`promote_candidate`) or session completion (`finish`) lands.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import ClassVar, Literal, TypeVar, cast

from loguru import logger

from forersi.agent_runtimes import canonical_harness_name
from forersi.agent_runtimes.usage import (
    SessionUsageSummary,
    collect_session_usage,
    read_saved_session_usage,
)
from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.agent_scheduler import (
    AgentAllocation,
    infer_model_family,
)
from forersi.workflow_runtimes.base_agent import (
    AgentQuotaExhaustedError,
    AgentState,
    AgentTurnError,
    BaseAgent,
    first_recoverable_fault,
)
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    ExplorationPool,
)
from forersi.workflow_runtimes.run_state import WorkflowState
from forersi.workflow_runtimes.task import Task, TaskRevision
from forersi.workflow_runtimes.task_pool_workflow import TaskPoolWorkflow
from forersi.workflow_runtimes.workspace_provisioning import reclaim_retired_workspaces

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
from .inner_session import InnerSessionMonitor, resolve_inner_session_target
from .subflows import run_supervision_subflow

RoleMemberT = TypeVar("RoleMemberT", bound=BaseAgent)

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


class RsiDefaultWorkflow(TaskPoolWorkflow):
    """Orchestrate unified workflow authoring/supervision (`Supervisor`) and independent verification (`Checker`).

    End-to-end 3-role RSI workflow flow:
        Coordinator (`global`)     --> `submit_task` (`Supervisor` + `Checker`)
            --> [Unified Supervision & Workflow Authoring Loop (`Supervisor`)]
                  turn 1 (bootstrap):
                    - existing workflow: `create_workflow_candidate(source_workflow=...)` (`#0` `mature`)
                      + attach/start inner session via Bash (`forersi run --detach ...`)
                    - no initial workflow (cold start): `create_workflow_candidate(parent_exploration_ids=[])`
                      + author `workspaces/0-<name>/` directly on disk
                  reactive loop (0 idle tokens via `InnerSessionMonitor`):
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

    def __init__(
        self,
        config: WorkflowConfig,
        session_directory: Path,
        *,
        cache_directory: Path | None = None,
    ) -> None:
        """Initialize shared session stores and reactive inner monitor."""
        super().__init__(config, session_directory, cache_directory=cache_directory)
        self.inner_monitor = InnerSessionMonitor(self.session_directory.parent.resolve())
        self.checkpoint = RsiCheckpoint()
        self.coordinator: CoordinatorAgent | None = None
        self.operator_interrupt = asyncio.Event()

    @classmethod
    def validate_saved_session(cls, session_directory: Path) -> None:
        """Verify base session stores and `RsiCheckpoint` compatibility."""
        super().validate_saved_session(session_directory)
        try:
            load_rsi_checkpoint(session_directory)
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise ValueError(
                f"Session {session_directory.name!r} uses an incompatible or corrupted saved format "
                f"and cannot be opened ({error}); delete it with "
                f"'forersi delete --session {session_directory.name}' or choose a new session name."
            ) from error

    @classmethod
    def finalize_paused_session_stop(cls, session_directory: Path, reason: str) -> None:
        """Finalize an already-paused `rsi-default` session offline when terminated from the UI."""
        task = Task(session_directory)
        if task.current_task is None:
            return
        stop = task.record_operator_stop(reason.strip())
        pool = ExplorationPool(session_directory)
        for item in pool.list():
            if item.exploration_id and item.status in ACTIVE_EXPLORATION_STATUSES:
                status = "mature" if item.exploration_id == BASELINE_ID else "retired"
                pool.update(
                    item.exploration_id,
                    status=status,
                    branch_stop_reason=stop.reason,
                )
        ckpt = load_rsi_checkpoint(session_directory)
        save_rsi_checkpoint(
            session_directory,
            ckpt.model_copy(
                update={
                    "observing_candidate_id": None,
                    "pending_feedback": None,
                    "pending_wake_reasons": [],
                    "pending_agent_inboxes": {},
                }
            ),
        )
        cls.finalize_stopped_pool_artifacts(
            session_directory,
            pool,
            task.current_task.task_submission.goal,
            stop.reason,
        )

    def active_workflow_source(self) -> str:
        """Return the canonical workflow spec governing this RSI workflow session."""
        return str(self.config.workflow_name)

    def effective_team_roles(
        self,
        roles: Mapping[str, list[AgentAllocation]],
    ) -> dict[str, list[AgentAllocation]]:
        """Normalize Layer-2 allocations so both `Supervisor` and `Checker` have active quota."""
        normalized = {
            name: list(allocs)
            for name, allocs in roles.items()
            if name != CoordinatorAgent.role_name
        }
        sup_allocs = [
            item for item in normalized.get(SupervisorAgent.role_name, ()) if item.quota != 0
        ]
        chk_allocs = [
            item for item in normalized.get(CheckerAgent.role_name, ()) if item.quota != 0
        ]
        if not chk_allocs and sup_allocs:
            normalized[CheckerAgent.role_name] = [sup_allocs[0].model_copy(update={"quota": 1})]
        elif not sup_allocs and chk_allocs:
            normalized[SupervisorAgent.role_name] = [chk_allocs[0].model_copy(update={"quota": 1})]
        return normalized

    def team_graph_metadata(self) -> dict[str, object]:
        """Expose generic `pool_queues` and `active_links` for `Work progress -> Agent team`."""
        pending_ids = [
            f"#{item.exploration_id}"
            for item in self.exploration_pool.list()
            if item.exploration_id is not None and item.status == "pending_confirmation"
        ]
        chk_group = self.workgroups.workgroups_by_name.get(CHECKERS_WORKGROUP_NAME)
        checker_running = bool(
            chk_group is not None
            and any(m.state == AgentState.RUNNING for m in chk_group.agents.values())
        )
        meta: dict[str, object] = {}
        if pending_ids:
            meta["pool_queues"] = {CHECKERS_WORKGROUP_NAME: pending_ids}
        if pending_ids or checker_running:
            meta["active_links"] = [
                {
                    "from_workgroup": SUPERVISORS_WORKGROUP_NAME,
                    "to_workgroup": CHECKERS_WORKGROUP_NAME,
                }
            ]
        return meta

    def baseline_workspace_path(self) -> Path | None:
        """Return `#0`'s resolved workflow snapshot directory when registered, else `None`."""
        try:
            base = self.exploration_pool.get(BASELINE_ID)
        except FileNotFoundError:
            return None
        if base.code_workspace_path and Path(base.code_workspace_path).is_dir():
            return Path(base.code_workspace_path).resolve()
        return None

    def normalize_inner_session_ref(self, session_ref: str | None) -> tuple[str, str] | None:
        """Validate `session_ref` (rejecting empty or self-pointing refs) into `(raw_ref, session_name)`."""
        cleaned = (session_ref or "").strip()
        if not cleaned:
            return None
        resolved_name = cleaned
        with suppress(ValueError):
            resolved_name, _, target_dir = resolve_inner_session_target(
                self.session_directory.parent.resolve(), cleaned
            )
            if target_dir == self.session_directory.resolve():
                return None
        return cleaned, resolved_name

    def bind_active_inner_session(self, session_ref: str) -> None:
        """Set `active_inner_session` in memory so `InnerSessionMonitor` tracks it."""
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
        """Bind any active, managed, or sibling inner sessions running `<session>/workspaces/<id>-*` to `#ID`."""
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

    # ------------------------------------------------------------------
    # Top-level lifecycle, standby/resume activation, and report publishing
    # ------------------------------------------------------------------

    async def run(self, workspace_id: str) -> WorkflowState:
        """Run `BaseWorkflow.run`, pausing resumably on recoverable turn faults, and write `report.md`."""
        paused_by_fault = False
        outcome = WorkflowState.STOPPED
        try:
            try:
                outcome = await super().run(workspace_id)
            except* AgentTurnError as faults:
                recoverable = first_recoverable_fault(faults)
                if recoverable is None:
                    raise
                paused_by_fault = True
                if not self.stop_reason:
                    self.stop_reason = str(recoverable)
                self.report_outcome = self.stop_reason
                self.save_checkpoint()
                outcome = WorkflowState.STOPPED
            return outcome
        finally:
            if paused_by_fault:
                self.publish_agent_states(paused_all=True)
            if not self.standby and not self.storage_abandoned:
                if self.task.current_task is not None:
                    outcome_text = (
                        self.report_outcome
                        or (self.task.recorded_stop.reason if self.task.recorded_stop else None)
                        or self.stop_reason
                    )
                    await self.publish_task_report(outcome=outcome_text)
                else:
                    self.flush_usage(
                        active_seconds=self.task.elapsed_seconds,
                        items=self.exploration_pool.list(),
                    )

    async def run_workflow(self, workspace_id: str) -> Literal[WorkflowState.STOPPED] | None:
        """Coordinate startup intake, standby/resume recovery, and the unified Supervisor + Checker loop."""
        if self.resume or self.standby:
            self.restore_saved_checkpoint()

        needs_operator_update = (
            self.resume
            and not self.standby
            and (
                self.task.recorded_stop is not None
                or self.prior_state == WorkflowState.COMPLETED
                or (self.task.current_task is None and self.config.task is None)
            )
        )
        self.can_clear_task_stop = bool(self.resume or self.standby)

        coordinator = await self.start_coordinator_or_standby(
            CoordinatorAgent,
            workspace_id,
            saved_coordinator_name=self.checkpoint.coordinator_name,
        )

        if not self.standby and not needs_operator_update:
            if self.task.current_task is not None:
                await self.apply_saved_task_quotas(self.task.current_task)
                self.was_activated = True
                self.active_event.set()
            elif self.config.task is not None:
                self.was_activated = True
                self.active_event.set()

        self.subflow_tasks.create_task(self.watch_stop_requests())
        self.subflow_tasks.create_task(self.watch_resume_requests())
        self.subflow_tasks.create_task(self.publish_task_reports())
        self.subflow_tasks.create_task(coordinator.receive_task())
        if not self.standby and needs_operator_update:
            self.subflow_tasks.create_task(self.prompt_coordinator_for_resume_decision())

        await self.wait_until_active()
        if self.shutting_down or self.stop_requested.is_set():
            if not self.was_activated and self.prior_state is not None:
                return cast("Literal[WorkflowState.STOPPED] | None", self.prior_state)
            return WorkflowState.STOPPED

        revision = self.task.current_task
        if revision is None:
            revision = await self.task.wait_for_revision()
        if revision is None or self.shutting_down or self.stop_requested.is_set():
            if not self.was_activated and self.prior_state is not None:
                return cast("Literal[WorkflowState.STOPPED] | None", self.prior_state)
            return WorkflowState.STOPPED

        self.was_activated = True
        self.can_clear_task_stop = False
        self.task.start_clock()
        self.save_checkpoint()
        self.request_report_refresh()

        sup_task = asyncio.create_task(run_supervision_subflow(self, workspace_id))
        stop_task = asyncio.create_task(self.wait_for_terminal_stop())
        try:
            done, pending = await asyncio.wait(
                {sup_task, stop_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

            if sup_task in done and not sup_task.cancelled():
                exc = sup_task.exception()
                if exc is not None:
                    raise exc
        finally:
            await self.stop_managed_inner_sessions()

        if self.task.recorded_stop is not None or self.operator_pause_reason is not None:
            self.report_outcome = (
                self.task.recorded_stop.reason
                if self.task.recorded_stop is not None
                else self.operator_pause_reason
            )
            if (
                self.task.recorded_stop is not None
                and not self.task.recorded_stop.is_budget_limit
            ):
                self.retire_active_candidates(self.task.recorded_stop.reason)
            self.save_checkpoint()
            return WorkflowState.STOPPED

        self.retire_active_candidates("RSI workflow session concluded.")
        self.workgroups.clear_pending_inboxes()
        self.save_checkpoint()
        return None

    def managed_inner_usage_totals(self) -> tuple[int, float]:
        """Sum live or persisted `(total_tokens, cost_usd)` across managed inner sessions."""
        extra_tokens = 0
        extra_cost = 0.0
        seen_dirs: set[Path] = set()
        out_root = self.session_directory.parent.resolve()
        for ref in self.checkpoint.managed_inner_sessions:
            with suppress(OSError, ValueError):
                _, _, target_dir = resolve_inner_session_target(out_root, ref)
                resolved = target_dir.resolve()
                if resolved == self.session_directory.resolve() or resolved in seen_dirs:
                    continue
                seen_dirs.add(resolved)
                live = collect_session_usage(resolved)
                saved = read_saved_session_usage(resolved)
                tok = max(
                    live.total.total_tokens,
                    saved.total.total_tokens if saved is not None else 0,
                )
                cost = max(
                    live.total.cost_usd,
                    saved.total.cost_usd if saved is not None else 0.0,
                )
                extra_tokens += tok
                extra_cost += cost
        return extra_tokens, extra_cost

    def combined_spend_telemetry(self) -> dict[str, object]:
        """Return outer, managed-inner, and combined token/cost/turn telemetry for prompts."""
        outer = self.cached_usage_summary or self.collect_usage()
        inner_tokens, inner_cost = self.managed_inner_usage_totals()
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
            inner_tokens, inner_cost = self.managed_inner_usage_totals()
            self.task.record_usage(
                total_tokens=summary.total.total_tokens + inner_tokens,
                cost_usd=summary.total.cost_usd + inner_cost,
            )

    def refresh_combined_budget_usage(self) -> None:
        """Poll managed inner `usage.json` updates during zero-token monitor waits to enforce budgets."""
        if self.shutting_down or not self.checkpoint.managed_inner_sessions:
            return
        summary = self.cached_usage_summary or self.collect_usage()
        self.on_usage_updated(summary)
        if self.task.should_stop:
            self.operator_interrupt.set()

    async def stop_managed_inner_sessions(self) -> None:
        """Stop still-running detached inner sessions when the outer RSI session stops or pauses."""
        if not self.checkpoint.managed_inner_sessions:
            return
        from forersi.sessions.manager import stop_session

        out_root = self.session_directory.parent.resolve()
        for ref in tuple(self.checkpoint.managed_inner_sessions):
            with suppress(Exception):
                snap = self.inner_monitor.snapshot(ref)
                if snap is not None and snap.exists and snap.state == WorkflowState.RUNNING.value:
                    await stop_session(snap.session_name, out_root)

    async def close_workflow(self) -> None:
        """Freeze the active task clock and wake any waiting monitors on shutdown."""
        self.task.close_submissions()
        self.stop_requested.set()
        self.active_event.set()
        self.operator_interrupt.set()
        self.report_requested.set()

    # ------------------------------------------------------------------
    # Team member provisioning (cross-vendor family preference) and quota failover
    # ------------------------------------------------------------------

    def preferred_peer_family(self, peer_group_name: str, peer_cls: type[BaseAgent]) -> str | None:
        """Return the model family of an active peer role so `Supervisor` and `Checker` diversify."""
        peer_group = self.workgroups.workgroups_by_name.get(peer_group_name)
        if peer_group is not None:
            members = peer_group.members_of_role(peer_cls)
            if members:
                cfg = members[0].agent_runtime.agent_config
                return infer_model_family(canonical_harness_name(cfg.harness), cfg.model)
        revision = self.task.current_task
        if revision is not None:
            effective = self.effective_team_roles(revision.task_submission.agent_team.roles)
            allocs = [a for a in effective.get(peer_cls.role_name, ()) if a.quota != 0]
            if allocs:
                peer_harness = allocs[0].harness or self.config.harness_or_default
                return infer_model_family(
                    canonical_harness_name(peer_harness), allocs[0].model
                )
        return None

    async def ensure_role_member(
        self,
        workspace_id: str,
        *,
        workgroup_name: str,
        role_cls: type[RoleMemberT],
        peer_workgroup_name: str,
        peer_cls: type[BaseAgent],
        saved_name: str | None,
    ) -> RoleMemberT:
        """Ensure one live quota-eligible `role_cls` member in `workgroup_name` (preferring cross-family)."""
        group = self.workgroups.ensure(workgroup_name)
        await group.reactivate_members(self)
        if group.agents and not self.agent_scheduler.can_reuse_workgroup(group):
            await group.close_members()
        existing = group.members_of_role(role_cls)
        if existing:
            return existing[0]
        peer_family = self.preferred_peer_family(peer_workgroup_name, peer_cls)
        return await self.agent_scheduler.create_agent(
            agent_class=role_cls,
            workgroup=group,
            workflow=self,
            workspace_id=workspace_id,
            is_entry_agent=False,
            saved_agent_name=saved_name,
            preferred_exclude_family=peer_family,
        )

    async def ensure_supervisor_member(self, workspace_id: str) -> SupervisorAgent:
        """Ensure one live quota-eligible `SupervisorAgent` in `supervisors` (preferring cross-family)."""
        supervisor = await self.ensure_role_member(
            workspace_id,
            workgroup_name=SUPERVISORS_WORKGROUP_NAME,
            role_cls=SupervisorAgent,
            peer_workgroup_name=CHECKERS_WORKGROUP_NAME,
            peer_cls=CheckerAgent,
            saved_name=self.checkpoint.supervisor_name,
        )
        self.checkpoint.supervisor_name = supervisor.agent_name
        return supervisor

    async def ensure_checker_member(self, workspace_id: str) -> CheckerAgent:
        """Ensure one live quota-eligible `CheckerAgent` in `checkers` (preferring cross-family)."""
        checker = await self.ensure_role_member(
            workspace_id,
            workgroup_name=CHECKERS_WORKGROUP_NAME,
            role_cls=CheckerAgent,
            peer_workgroup_name=SUPERVISORS_WORKGROUP_NAME,
            peer_cls=SupervisorAgent,
            saved_name=self.checkpoint.checker_name,
        )
        self.checkpoint.checker_name = checker.agent_name
        return checker

    async def failover_exhausted_agent(
        self,
        error: AgentQuotaExhaustedError,
        *,
        required_roles: tuple[type[BaseAgent], ...],
    ) -> bool:
        """Mark the exhausted agent's model depleted and return `True` when a healthy fallback exists."""
        exhausted_agent = error.agent
        if exhausted_agent is not None:
            await self.agent_scheduler.report_quota_exhausted(exhausted_agent)
            await exhausted_agent.workgroup.discard_member(exhausted_agent)
        if self.agent_scheduler.has_healthy_quota(required_roles):
            logger.warning("Failing over after model quota exhaustion: {}", error)
            return True
        return False

    # ------------------------------------------------------------------
    # Standby, operator steering, stop handling, and checkpoint helpers
    # ------------------------------------------------------------------

    def paused_checkpoint_members(self) -> set[tuple[str, str]]:
        """Return `(workgroup_name, agent_name)` pairs active at pause when not `COMPLETED`."""
        if self.prior_state == WorkflowState.COMPLETED:
            return set()
        paused: set[tuple[str, str]] = set()
        if self.checkpoint.coordinator_name:
            paused.add((self.config.GLOBAL_WORKGROUP_NAME, self.checkpoint.coordinator_name))
        if self.checkpoint.supervisor_name:
            paused.add((SUPERVISORS_WORKGROUP_NAME, self.checkpoint.supervisor_name))
        if self.checkpoint.checker_name:
            paused.add((CHECKERS_WORKGROUP_NAME, self.checkpoint.checker_name))
        return paused

    async def activate_from_coordinator(self) -> None:
        """Transition out of `standby` (when needed), restore quotas, and wake `wait_until_active`."""
        if self.task.current_task is not None:
            await self.apply_saved_task_quotas(self.task.current_task)
        await super().activate_from_coordinator()

    async def wait_for_terminal_stop(self) -> None:
        """Block until either `Task.wait_for_stop()` latches or an operator stop is requested."""
        await self.wait_for_first_signal(
            self.task.wait_for_stop(),
            self.stop_requested.wait(),
        )

    def after_operator_stop(self, *, finish_task: bool) -> None:
        """Wake `InnerSessionMonitor` immediately after an operator pause or stop request."""
        _ = finish_task
        self.operator_interrupt.set()

    def notify_operator_interrupt(self) -> None:
        """Wake `Supervisor` immediately after operator steering or task revision updates."""
        self.operator_interrupt.set()

    async def wake_supervisor(
        self,
        wake_reason: str,
        message: str | None = None,
        *,
        steer: bool = False,
    ) -> None:
        """Deliver or buffer `message` for `Supervisor` and signal `operator_interrupt`."""
        sup_group = self.workgroups.workgroups_by_name.get(SUPERVISORS_WORKGROUP_NAME)
        supervisors = sup_group.members_of_role(SupervisorAgent) if sup_group is not None else []
        if message:
            delivered = False
            if supervisors:
                sup = supervisors[0]
                was_running = sup.state == AgentState.RUNNING
                inbox_before = len(sup.inbox)
                delivered = await self.deliver_agent_notice(
                    sup,
                    message,
                    sender=self.coordinator,
                    steer=steer,
                )
                if delivered and steer and was_running and len(sup.inbox) == inbox_before:
                    return
            if not delivered:
                prev = self.checkpoint.pending_feedback
                self.checkpoint.pending_feedback = f"{prev}\n\n{message}" if prev else message
        if wake_reason not in self.checkpoint.pending_wake_reasons:
            self.checkpoint.pending_wake_reasons.append(wake_reason)
        self.save_checkpoint()
        self.notify_operator_interrupt()

    async def notify_task_revision_updated(self, revision: TaskRevision) -> None:
        """Queue a `task_revision_updated` wakeup and notify `Supervisor`."""
        message = (
            f"[Task revision {revision.revision_number} updated] "
            f"Read `{revision.revision_file_path.resolve()}` for the updated requirements and budgets."
        )
        await self.wake_supervisor("task_revision_updated", message, steer=False)

    async def deliver_supervisor_steering(self, note: str) -> None:
        """Deliver an operator steering note to `Supervisor` immediately or buffer it for the next turn."""
        await self.wake_supervisor(
            "operator_steering",
            f"[Operator steering] {note.strip()}",
            steer=True,
        )

    def retire_active_candidates(self, reason: str) -> None:
        """Archive and retire unfinished workflow candidates cleanly when the session concludes."""
        for item in self.exploration_pool.list():
            if item.exploration_id and item.status in ACTIVE_EXPLORATION_STATUSES:
                status = "mature" if item.exploration_id == BASELINE_ID else "retired"
                self.exploration_pool.update(
                    item.exploration_id,
                    status=status,
                    branch_stop_reason=reason,
                )
        self.checkpoint.observing_candidate_id = None
        reclaim_retired_workspaces(
            self.exploration_pool,
            self.workspaces_directory,
            shared_cache=self.shared_cache,
        )

    def restore_saved_checkpoint(self) -> None:
        """Restore saved member names, sequence counters, transcripts, and inboxes."""
        self.checkpoint = load_rsi_checkpoint(self.session_directory)
        for item in self.exploration_pool.list():
            if item.exploration_id and item.status == "pending_confirmation":
                restored = (
                    "experimenting"
                    if self.checkpoint.observing_candidate_id == item.exploration_id
                    else "exploring"
                )
                self.exploration_pool.update(item.exploration_id, status=restored)
        self.agent_scheduler.agent_name_counters.update(self.checkpoint.agent_name_counters)
        if self.checkpoint.coordinator_name:
            self.workgroups.global_workgroup.saved_agent_names[CoordinatorAgent.role_name] = (
                self.checkpoint.coordinator_name
            )
        if self.checkpoint.supervisor_name:
            self.workgroups.ensure(SUPERVISORS_WORKGROUP_NAME).saved_agent_names[
                SupervisorAgent.role_name
            ] = self.checkpoint.supervisor_name
        if self.checkpoint.checker_name:
            self.workgroups.ensure(CHECKERS_WORKGROUP_NAME).saved_agent_names[
                CheckerAgent.role_name
            ] = self.checkpoint.checker_name
        for member_name, paths in self.checkpoint.retired_records.items():
            wg_name, sep, _ = member_name.partition("/")
            group = (
                self.workgroups.global_workgroup
                if not sep or wg_name == self.config.GLOBAL_WORKGROUP_NAME
                else self.workgroups.ensure(wg_name)
            )
            group.retired_records[member_name] = tuple(Path(p) for p in paths)
        self.workgroups.restore_pending_inboxes(self.checkpoint.pending_agent_inboxes)
        self.sync_inner_session_candidate_bindings()
        self.refresh_combined_budget_usage()

    def save_checkpoint(self) -> None:
        """Persist `RsiCheckpoint` and active task runtime to disk."""
        if self.storage_abandoned:
            return
        self.task.flush_elapsed()
        retired_records: dict[str, list[str]] = {
            name: list(paths) for name, paths in self.checkpoint.retired_records.items()
        }
        for group in self.workgroups.values():
            for name, paths in group.retired_records.items():
                if paths:
                    prev = retired_records.get(name, [])
                    retired_records[name] = list(
                        dict.fromkeys((*prev, *(str(p) for p in paths)))
                    )
        self.checkpoint = self.checkpoint.model_copy(
            update={
                "agent_name_counters": dict(self.agent_scheduler.agent_name_counters),
                "coordinator_name": self.workgroups.global_workgroup.saved_agent_names.get(
                    CoordinatorAgent.role_name, self.checkpoint.coordinator_name
                ),
                "pending_agent_inboxes": self.workgroups.snapshot_pending_inboxes(),
                "retired_records": retired_records,
            }
        )
        save_rsi_checkpoint(self.session_directory, self.checkpoint)
