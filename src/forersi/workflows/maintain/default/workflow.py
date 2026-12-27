# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `forersi-maintain` workflow for Infrastructure-layer ForeRSI maintenance and blind review."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import ClassVar, Literal

from forersi.agent_runtimes import canonical_harness_name, find_saved_member_harnesses
from forersi.agent_runtimes.usage_store import resolve_canonical_member_target
from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.utils.paths import prune_covered_directories
from forersi.workflow_runtimes.agent_scheduler import AgentAllocation
from forersi.workflow_runtimes.base_agent import AgentState, BaseAgent
from forersi.workflow_runtimes.lead_checker_workflow import LeadCheckerPoolWorkflow
from forersi.workflow_runtimes.task import (
    TaskRevision,
    check_team_backends_ready,
    find_unpriced_budget_models,
)
from forersi.workflow_runtimes.turn1_briefing import (
    KickDirective,
    Turn1Briefing,
    VerifiedFact,
    write_pending_turn1_briefing,
)
from forersi.workflow_runtimes.turn_errors import snapshot_git_workspace_patch
from forersi.workflow_runtimes.watchdog_reports import WatchdogReports
from forersi.workflow_runtimes.workspace_patches import archive_retired_workspace
from forersi.workflow_runtimes.workspace_provisioning import (
    compute_workspace_fingerprint,
    remove_provisioned_workspace,
)
from forersi.workflows.sidecar.knowledge.live.attach import AttachedKnowledgeLiveSidecar
from forersi.workflows.sidecar.watchdog.attach import run_attached_watchdog_sidecar

from . import KNOWLEDGE_DIR, PROMPTS_DIR
from .checkpoint import (
    CHECKERS_WORKGROUP_NAME,
    CHECKPOINT_FILENAME,
    MAINTAINERS_WORKGROUP_NAME,
    ForersiMaintainCheckpoint,
)
from .maintenance_loop import run_maintenance_subflow
from .tools import CheckerAgent, CoordinatorAgent, MaintainerAgent, ScopeAndDesignPlan
from .worktree import (
    refresh_maintenance_codebase_hotspots,
    resolve_parent_worktree_path,
    resolve_worktree_base_revision,
)

__all__ = [
    "CHECKERS_WORKGROUP_NAME",
    "CHECKPOINT_FILENAME",
    "MAINTAINERS_WORKGROUP_NAME",
    "ForersiMaintainCheckpoint",
    "ForersiMaintainWorkflow",
]


class ForersiMaintainWorkflow(
    LeadCheckerPoolWorkflow[ForersiMaintainCheckpoint, MaintainerAgent, CheckerAgent]
):
    """Orchestrate declarative `MAINTAIN_STATE_GRAPH` work, optional `Watchdog`, and blind `Checker`."""

    workflow_name = "forersi-maintain"
    prompts_dirs: ClassVar[tuple[Path, ...]] = (PROMPTS_DIR,)
    knowledge: ClassVar[tuple[str | Path, ...]] = ("workflows",)
    knowledge_dirs: ClassVar[tuple[Path, ...]] = (KNOWLEDGE_DIR,)
    agent_roles: ClassVar[Mapping[str, type[BaseAgent]]] = {
        CoordinatorAgent.role_name: CoordinatorAgent,
        MaintainerAgent.role_name: MaintainerAgent,
        CheckerAgent.role_name: CheckerAgent,
    }
    companion_role_names: ClassVar[frozenset[str]] = frozenset({"Watchdog", "Knowledge"})
    watchdog_preemptable_role_names: ClassVar[frozenset[str]] = frozenset(
        {MaintainerAgent.role_name}
    )
    checkpoint_cls = ForersiMaintainCheckpoint
    coordinator_role_cls = CoordinatorAgent
    lead_role_cls = MaintainerAgent
    checker_role_cls = CheckerAgent
    lead_workgroup_name = MAINTAINERS_WORKGROUP_NAME
    checker_workgroup_name = CHECKERS_WORKGROUP_NAME
    lead_checkpoint_field = "maintainer_name"
    session_concluded_reason = "ForeRSI repository maintenance and review session concluded."
    uses_resident_coordinator: ClassVar[bool] = True
    binds_launch_repository_cwd: ClassVar[bool] = True

    # ------------------------------------------------------------------
    # Primary lifecycle entry
    # ------------------------------------------------------------------

    def __init__(
        self,
        config: WorkflowConfig,
        session_directory: Path,
        *,
        cache_directory: Path | None = None,
    ) -> None:
        super().__init__(config, session_directory, cache_directory=cache_directory)
        self.watchdog_sidecar_running = False
        self.watchdog_wake = asyncio.Event()
        self._watchdog_wake_reasons: list[str] = []
        self._watchdog_urgent_reasons: set[str] = set()
        self._watchdog_accountability_queue: list[tuple[str, str]] = []
        self.knowledge_live_sidecar = AttachedKnowledgeLiveSidecar(self)

    async def run_lead_subflow(self, workspace_id: str) -> None:
        """Drive `MAINTAIN_STATE_GRAPH` concurrently with attached `Watchdog` and `Knowledge` sidecars."""
        watchdog_task = asyncio.create_task(run_attached_watchdog_sidecar(self))
        knowledge_task = asyncio.create_task(self.knowledge_live_sidecar.run())
        try:
            await run_maintenance_subflow(self, workspace_id)
        finally:
            active_exc = sys.exc_info()[1]
            concluding_completed = self.is_concluding_as_completed()
            if active_exc is not None and not (
                isinstance(active_exc, asyncio.CancelledError) and concluding_completed
            ):
                self.pausing_on_shutdown = True
            await self.knowledge_live_sidecar.close(
                completed=(
                    active_exc is None
                    and not self.task.should_stop
                    and not self.stop_requested.is_set()
                )
                or concluding_completed
            )
            for bg_task in (watchdog_task, knowledge_task):
                if not bg_task.done():
                    bg_task.cancel()
                with suppress(asyncio.CancelledError):
                    await bg_task

    async def close_workflow(self) -> None:
        """Wake and close attached `Watchdog` and `Knowledge` sidecars before releasing workflow resources."""
        self.watchdog_wake.set()
        await self.knowledge_live_sidecar.close()
        await super().close_workflow()

    # ------------------------------------------------------------------
    # Read-only directory, team-quota, compaction, and checkpoint-reset queries
    # ------------------------------------------------------------------

    @classmethod
    def extra_paused_checkpoint_reset(cls) -> dict[str, object]:
        """Clear `active_candidate_id` and `blind_check_candidate_id` when finalized offline."""
        return {"active_candidate_id": None, "blind_check_candidate_id": None}

    def effective_team_roles(
        self,
        roles: Mapping[str, list[AgentAllocation]],
    ) -> dict[str, list[AgentAllocation]]:
        """Keep `Maintainer` and `Checker` active, plus auto-enabled `Watchdog` on `major_structural` runs."""
        normalized = super().effective_team_roles(roles)
        auto_watchdog = self.checkpoint.watchdog_auto_allocation
        if auto_watchdog is None:
            return normalized
        existing_watchdog = normalized.get("Watchdog", [])
        if any(alloc.quota != 0 for alloc in existing_watchdog):
            return normalized
        standby_tail = [
            alloc
            for alloc in existing_watchdog
            if (alloc.harness, alloc.model) != (auto_watchdog.harness, auto_watchdog.model)
        ]
        normalized["Watchdog"] = [auto_watchdog.model_copy(update={"quota": 1}), *standby_tail]
        return normalized

    def active_cycle_review_number(self) -> int:
        """Return the active in-flight cycle number, falling back to settled `checkpoint.review_number`."""
        pending_num = self.checkpoint.pending_cycle_state.get("review_number")
        if isinstance(pending_num, int) and not isinstance(pending_num, bool) and pending_num > 0:
            return pending_num
        return self.checkpoint.review_number

    def published_maintainer_reports(
        self,
        maintainer: MaintainerAgent | None = None,
    ) -> list[Path]:
        """Return `Maintainer`-authored `.md` deliverable reports in publication order (excluding `Watchdog`)."""
        reports_store = WatchdogReports(self.session_directory)
        prefixes = {"maintainer-"}
        if self.checkpoint.maintainer_name:
            prefixes.add(f"{self.checkpoint.maintainer_name}-")
        if maintainer is not None and maintainer.agent_name:
            prefixes.add(f"{maintainer.agent_name}-")
        recorded = set(self.checkpoint.published_report_names)
        prefix_tuple = tuple(sorted(prefixes))
        return [
            path
            for path in reports_store.list()
            if path.name in recorded or path.name.startswith(prefix_tuple)
        ]

    def build_coordinator_candidate_context(self, candidate_id: str | None) -> str:
        """Include the frozen Stage-1 `plan_cycle_<n>.json` path alongside candidate worktree pointers."""
        base = super().build_coordinator_candidate_context(candidate_id)
        plan_file = (
            self.workflow_runtime_directory / f"plan_cycle_{self.active_cycle_review_number()}.json"
        )
        if not plan_file.is_file():
            return base
        plan_clause = f"frozen_plan=`{plan_file}`"
        return f"{base}, {plan_clause}" if base else f"Active cycle {plan_clause}"

    def workflow_accessible_directories(self) -> tuple[Path, ...]:
        """Include `checkpoint.repository_root` when maintaining an external checkout."""
        base_dirs = list(super().workflow_accessible_directories())
        raw_repo = (self.checkpoint.repository_root or "").strip()
        if raw_repo:
            repo_path = Path(raw_repo).expanduser().resolve()
            if repo_path.is_dir() and repo_path not in base_dirs:
                base_dirs.append(repo_path)
        return prune_covered_directories(base_dirs)

    def compaction_reanchor_paths(self, agent: BaseAgent) -> tuple[Path, ...]:
        """Include frozen `plan_cycle_<n>.json` alongside `cycle_state_card.md` for `Maintainer`."""
        if agent.role_name == "Checker":
            return ()
        priority = list(super().compaction_reanchor_paths(agent))
        plan_file = (
            self.workflow_runtime_directory / f"plan_cycle_{self.active_cycle_review_number()}.json"
        )
        if plan_file.is_file() and plan_file not in priority:
            priority.insert(0, plan_file)
        return tuple(priority)

    def telemetry_progress_lines(self) -> tuple[str, ...]:
        """Format single-owner frozen slice, verification, and remote-guard progress bullets."""
        ckpt = self.checkpoint
        planned = [e for e in ckpt.planned_slices if isinstance(e, Mapping)]
        if not planned and self.workflow_runtime_directory.is_dir():
            plan_files = sorted(self.workflow_runtime_directory.glob("plan_cycle_*.json"))
            if plan_files:
                with suppress(OSError, json.JSONDecodeError):
                    obj = json.loads(plan_files[-1].read_text(encoding="utf-8"))
                    if isinstance(obj, Mapping) and isinstance(obj.get("planned_slices"), list):
                        planned = [e for e in obj["planned_slices"] if isinstance(e, Mapping)]

        completed_set = {sid.strip() for sid in ckpt.completed_slice_ids if sid.strip()}
        mature_count = sum(
            1
            for it in self.exploration_pool.list()
            if it.exploration_id != BASELINE_ID and it.status == "mature"
        )
        latest_exec = (
            ckpt.pending_cycle_state.get("execution")
            if isinstance(ckpt.pending_cycle_state, Mapping)
            else None
        )
        verif_txt = "passed on promoted mature worktree" if mature_count > 0 else "not run yet"
        probes_clause = ""
        if isinstance(latest_exec, Mapping):
            if isinstance(latest_exec.get("local_verification_passed"), bool):
                verif_txt = "passed" if latest_exec["local_verification_passed"] else "failed"
            raw_probes = latest_exec.get("fast_probe_commands_executed")
            probe_cnt = len(raw_probes) if isinstance(raw_probes, list) else 0
            raw_defects = latest_exec.get("unresolved_defects")
            defect_cnt = len(raw_defects) if isinstance(raw_defects, list) else 0
            probes_clause = (
                f", {probe_cnt} `<3s` fast probe(s) executed, {defect_cnt} unresolved defect(s)"
            )

        relay_clause = (
            f", {ckpt.slice_relay_count} clean slice relay(s)" if ckpt.slice_relay_count > 0 else ""
        )
        if not planned:
            slice_line = (
                f"- Maintenance slice and verification ledger: Frozen slices: 0/0 completed "
                f"(stage=`{ckpt.current_stage}`, mode=`{ckpt.active_mode}`, "
                f"scope=`{ckpt.active_scope}`, local verification: {verif_txt}{relay_clause})."
            )
        else:
            badges = [
                f"`{str(e.get('slice_id') or '?').strip()}` "
                f"[{'done' if str(e.get('slice_id') or '').strip() in completed_set else 'pending'}, "
                f"expected=`{str(e.get('expected_net_direction') or 'unspecified').strip()}`]"
                for e in planned
            ]
            done_count = sum(
                1 for e in planned if str(e.get("slice_id") or "").strip() in completed_set
            )
            shown = ", ".join(badges[:6])
            extra = f" (+{len(badges) - 6} more)" if len(badges) > 6 else ""
            slice_line = (
                f"- Maintenance slice and verification ledger: Frozen slices: {done_count}/{len(planned)} "
                f"completed ({shown}{extra}); stage=`{ckpt.current_stage}`, "
                f"mode=`{ckpt.active_mode}`, scope=`{ckpt.active_scope}`, "
                f"local verification: {verif_txt}{probes_clause}{relay_clause}."
            )

        proto_clause = (
            f", read-only prototype `{ckpt.readonly_prototype_path}`"
            if ckpt.readonly_prototype_path
            else ""
        )
        guard_line = (
            f"- Maintenance primary references and remote guard: "
            f"{len(ckpt.external_primary_references)} recorded primary external reference(s)"
            f"{proto_clause}, `allow_remote_pr_actions={ckpt.allow_remote_pr_actions}`."
        )
        return (slice_line, guard_line)

    # ------------------------------------------------------------------
    # State mutations, member provisioning, and Watchdog interventions
    # ------------------------------------------------------------------

    def extra_retire_cleanup(self) -> None:
        """Clear `active_candidate_id` and `blind_check_candidate_id` when retiring candidates."""
        self.checkpoint.active_candidate_id = None
        self.checkpoint.blind_check_candidate_id = None

    def sync_watchdog_override_on_revision(
        self,
        previous_roles: Mapping[str, Sequence[AgentAllocation]] | None,
        next_roles: Mapping[str, Sequence[AgentAllocation]],
    ) -> None:
        """Clear `watchdog_auto_allocation` when a newer task revision explicitly disables `Watchdog`."""
        if previous_roles is None or "Watchdog" not in next_roles:
            return
        next_watchdog = list(next_roles.get("Watchdog", ()))
        if any(alloc.quota != 0 for alloc in next_watchdog):
            return
        if next_watchdog != list(previous_roles.get("Watchdog", ())):
            self.checkpoint.watchdog_auto_allocation = None

    async def on_external_task_revision(self, revision: TaskRevision) -> None:
        """Respect explicit external `Watchdog` `quota: 0` and `knowledge_curation_interval` edits."""
        prior_revision = (
            self.task.task_revisions[-2] if len(self.task.task_revisions) >= 2 else None
        )
        self.sync_watchdog_override_on_revision(
            prior_revision.task_submission.agent_team.roles if prior_revision is not None else None,
            revision.task_submission.agent_team.roles,
        )
        await super().on_external_task_revision(revision)

    async def ensure_watchdog_for_major_evolve(self, plan: ScopeAndDesignPlan) -> bool:
        """Auto-enable `Watchdog` (`quota: 1`) when `Maintainer` freezes an `evolve` + `major_structural` plan.

        Called by `run_maintainer_graph_cycle` once Stage-1 `ScopeAndDesignPlan` settles. Wakes the
        sleeping `run_attached_watchdog_sidecar` coroutine via `apply_saved_task_quotas`
        (`agent_scheduler.quota_changed`) whenever `Coordinator` left `Watchdog` at `quota: 0`
        before `Maintainer` classified scope:

            plan.mode == "evolve" & plan.scope == "major_structural"
                +-- [Watchdog already has quota != 0] --> ensure scheduler synced & return False
                +-> [Watchdog quota == 0] --> select verified allocation (preferring ready `Watchdog`
                                              standby entry, else cross-family `Checker`)
                                          --> persist `checkpoint.watchdog_auto_allocation`
                                          --> `apply_saved_task_quotas` pulses `quota_changed`
        """
        if plan.mode != "evolve" or plan.scope != "major_structural":
            return False
        revision = self.task.current_task
        if revision is None:
            return False
        effective_now = self.effective_team_roles(revision.task_submission.agent_team.roles)
        if any(alloc.quota != 0 for alloc in effective_now.get("Watchdog", ())):
            if not any(
                alloc.quota != 0
                for alloc in self.agent_scheduler.companion_allocations.get("Watchdog", ())
            ):
                await self.apply_saved_task_quotas(revision)
            return False

        chosen_alloc = await self._select_auto_watchdog_allocation(revision, effective_now)
        if chosen_alloc is None:
            return False
        self.checkpoint.watchdog_auto_allocation = chosen_alloc
        self.save_checkpoint()
        await self.apply_saved_task_quotas(revision)
        return True

    def mark_watchdog_sidecar_running(self, *, running: bool) -> None:
        """Record whether the attached `sidecar-watchdog` subworkflow is currently running."""
        self.watchdog_sidecar_running = running

    def request_watchdog_review(self, reason: str, *, urgent: bool = False) -> None:
        """Wake attached `sidecar-watchdog` on a blind `Checker` directional rejection or drift fault."""
        cleaned = reason.strip()
        if cleaned:
            if cleaned not in self._watchdog_wake_reasons:
                self._watchdog_wake_reasons.append(cleaned)
            if urgent:
                self._watchdog_urgent_reasons.add(cleaned)
        self.watchdog_wake.set()

    def consume_watchdog_wake_reasons(self) -> tuple[str, ...]:
        """Drain pending explicit anomaly wake reasons for attached `sidecar-watchdog`."""
        self.watchdog_wake.clear()
        reasons = tuple(self._watchdog_wake_reasons)
        self._watchdog_wake_reasons.clear()
        return reasons

    def consume_watchdog_urgent_reasons(self) -> frozenset[str]:
        """Drain explicit wake reasons marked `urgent=True` since the last Watchdog poll."""
        urgent_set = frozenset(self._watchdog_urgent_reasons)
        self._watchdog_urgent_reasons.clear()
        return urgent_set

    def record_checker_directional_rejection(self, exploration_id: str, reason: str) -> None:
        """Queue a `premise_or_bloat` `Checker` rejection for `Watchdog` missed-interception review."""
        self._watchdog_accountability_queue.append((exploration_id, reason))
        if self.watchdog_sidecar_running:
            self.request_watchdog_review(
                f"Blind Checker rejected maintenance candidate #{exploration_id} on "
                "premise_or_bloat; check joint accountability.",
                urgent=True,
            )

    def consume_watchdog_accountability_faults(
        self,
        observed_node_ids: Sequence[str],
    ) -> list[tuple[str, str]]:
        """Pop `(node_id, reason)` pairs where `Watchdog` previously passed `node_id` via `observe`."""
        observed = set(observed_node_ids)
        matched = [pair for pair in self._watchdog_accountability_queue if pair[0] in observed]
        self._watchdog_accountability_queue.clear()
        return matched

    async def execute_watchdog_steers(
        self,
        steers: Mapping[str, str],
        *,
        sender: str,
        preempt: bool = True,
    ) -> list[str]:
        """Deliver `Watchdog` guidance via queued `inbox` or urgent `preempt_and_steer`."""
        delivered: list[str] = []
        queued_for_next_turn = False
        group = self.workgroups.ensure(self.lead_workgroup_name)
        live_members = tuple(
            m
            for m in group.members_of_role(MaintainerAgent)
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
        """Execute `<1s` `kick_and_respawn` on `Maintainer` when `Watchdog` flags Priority-0 drift."""
        _ = requires_restudy
        target = target_member.strip().strip("\"'`").strip()
        group = self.workgroups.ensure(self.lead_workgroup_name)
        live_members = tuple(
            m
            for m in group.members_of_role(MaintainerAgent)
            if not m.agent_runtime.closed
            and m.state not in (AgentState.RETIRED, AgentState.FAILED)
            and m.role_name in self.watchdog_preemptable_role_names
        )
        members_by_full = {m.get_full_name(): m for m in live_members}
        matched_full = resolve_canonical_member_target(target, tuple(members_by_full))
        member = members_by_full.get(matched_full) if matched_full is not None else None
        saved_short: str | None = None
        if member is None:
            saved_names = self.saved_workgroup_member_names(self.lead_workgroup_name)
            saved_by_full = {
                f"{self.lead_workgroup_name}/{short_name}": short_name for short_name in saved_names
            }
            resolved_saved = resolve_canonical_member_target(target, tuple(saved_by_full))
            if resolved_saved is None:
                return False
            saved_short = saved_by_full[resolved_saved]

        cid = (
            (
                (
                    member.current_execution.candidate_id
                    if (member is not None and member.current_execution)
                    else None
                )
                or (member.active_candidate_id if member is not None else None)
                or self.checkpoint.active_candidate_id
                or ""
            )
            .strip()
            .lstrip("#")
        )
        snapshot_ws: str | None = None
        archive_patch: str | None = None
        base_ws: str | None = None
        base_commit: str | None = None
        if preserve_node and cid and cid != BASELINE_ID:
            with suppress(FileNotFoundError):
                cand = self.exploration_pool.get(cid)
                if cand.code_workspace_path and Path(cand.code_workspace_path).is_dir():
                    wt_path = Path(cand.code_workspace_path).resolve()
                    parent_wt = await asyncio.to_thread(
                        resolve_parent_worktree_path,
                        self,
                        wt_path,
                        cand,
                    )
                    base_commit = await asyncio.to_thread(
                        resolve_worktree_base_revision,
                        self,
                        wt_path,
                        cand,
                    )
                    base_repo = (
                        Path(self.checkpoint.repository_root).resolve()
                        if (
                            self.checkpoint.repository_root
                            and Path(self.checkpoint.repository_root).is_dir()
                        )
                        else None
                    )
                    chosen_base = parent_wt or base_repo
                    if chosen_base is not None:
                        base_ws = str(chosen_base)
                    attempts_dir = self.exploration_pool.item_directory(cid, cand.name) / "attempts"
                    seq = (
                        len(list(attempts_dir.glob("attempt-*.patch"))) + 1
                        if attempts_dir.is_dir()
                        else 1
                    )
                    archive_patch = str((attempts_dir / f"attempt-{seq}.patch").resolve())
                    snapshot_ws = str(wt_path)
                    briefing = briefing.model_copy(
                        update={
                            "verified_code_and_env_facts": (
                                *briefing.verified_code_and_env_facts,
                                VerifiedFact(
                                    source=snapshot_ws,
                                    fact=(
                                        f"Preserved maintenance candidate `#{cid}` (`{cand.name}`) "
                                        f"at `{snapshot_ws}` (safety_patch=`{archive_patch}`). "
                                        "Inspect live `git status` and full modified files on disk "
                                        "before planning or continuing slices."
                                    ),
                                ),
                            )
                        }
                    )

        if member is None:
            assert saved_short is not None
            prior_full = f"{self.lead_workgroup_name}/{saved_short}"
            if preserve_node:
                if snapshot_ws and archive_patch:
                    await asyncio.to_thread(
                        snapshot_git_workspace_patch,
                        Path(snapshot_ws),
                        Path(archive_patch),
                        base_checkout=Path(base_ws) if base_ws else None,
                        base_git_commit=base_commit,
                    )
                self.checkpoint.pending_cycle_state.clear()
                if cid and cid != BASELINE_ID:
                    with suppress(FileNotFoundError):
                        if self.exploration_pool.get(cid).status == "pending_confirmation":
                            self.exploration_pool.update(cid, status="exploring")
            else:
                await self._retire_kicked_candidate(None, reason=reason, sender=sender)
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
            group.saved_agent_names[MaintainerAgent.role_name] = next_short
            write_pending_turn1_briefing(
                self.workflow_runtime_directory,
                f"{self.lead_workgroup_name}/{next_short}",
                kind=briefing.kind,
                reason=reason,
                role=MaintainerAgent.role_name,
                slot_reserved=True,
                briefing=briefing,
                ledger_member=prior_full,
            )
            self.mark_prenode_cycle_settled()
            self.save_checkpoint()
            self.operator_interrupt.set()
            return True

        kicked = await member.kick_and_respawn(
            KickDirective(
                reason=reason,
                sender=sender,
                briefing=briefing,
                snapshot_workspace_path=snapshot_ws,
                archive_patch_path=archive_patch,
                base_workspace_path=base_ws,
                base_git_commit=base_commit,
            )
        )
        if kicked:
            self.mark_prenode_cycle_settled()
            if preserve_node:
                self.checkpoint.pending_cycle_state.clear()
                if cid and cid != BASELINE_ID:
                    with suppress(FileNotFoundError):
                        if self.exploration_pool.get(cid).status == "pending_confirmation":
                            self.exploration_pool.update(cid, status="exploring")
                self.save_checkpoint()
            else:
                await self._retire_kicked_candidate(member, reason=reason, sender=sender)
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
        """Invalidate flawed measurements, demote bad `mature` candidates, or update role quotas."""
        invalidated, demoted = await asyncio.to_thread(
            self._apply_watchdog_pool_mutations,
            invalidate_node_ids=invalidate_node_ids,
            demote_mature_node_ids=demote_mature_node_ids,
            reason=reason,
        )
        if role_quotas.get("Watchdog") == 0:
            self.checkpoint.watchdog_auto_allocation = None
        updated_quotas = await self.apply_watchdog_role_quotas(
            role_quotas,
            required_role_names=(MaintainerAgent.role_name, CheckerAgent.role_name),
        )
        if invalidated or demoted or updated_quotas:
            await asyncio.to_thread(self.save_checkpoint)
            if demoted:
                await asyncio.to_thread(refresh_maintenance_codebase_hotspots, self)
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
        """Persist Watchdog-tuned knowledge and reflection cadences on `ForersiMaintainCheckpoint`."""
        _ = (max_inflight_syntheses, min_non_merge_nodes_between_syntheses, impasse_restudy_streak)
        applied: dict[str, int] = {}
        if knowledge_curation_interval is not None:
            clean_kb = max(0, int(knowledge_curation_interval))
            self.checkpoint.knowledge_curation_interval_override = clean_kb
            applied["knowledge_curation_interval"] = clean_kb
        if watchdog_reflection_interval is not None:
            clean_wd = max(0, int(watchdog_reflection_interval))
            self.checkpoint.watchdog_reflection_interval_override = clean_wd
            applied["watchdog_reflection_interval"] = clean_wd
        if not applied:
            return {}
        rev = self.task.current_task
        self.checkpoint.exploration_policy_revision = rev.revision_number if rev is not None else 1
        self.save_checkpoint()
        if "knowledge_curation_interval" in applied:
            self.notify_knowledge_curation_progress()
        self.request_report_refresh()
        return applied

    def notify_knowledge_curation_progress(self) -> None:
        """Wake `AttachedKnowledgeLiveSidecar` to check settled maintenance candidates."""
        if not self.shutting_down:
            self.knowledge_live_sidecar.notify_progress()

    def request_knowledge_curation_flush(
        self,
        *,
        reason: str = "",
        scout_focus: str | None = None,
        flush_unsettled_batch: bool = True,
    ) -> None:
        """Request an immediate `AttachedKnowledgeLiveSidecar` curation flush and/or scout."""
        _ = reason
        if self.shutting_down:
            return
        if flush_unsettled_batch:
            self.knowledge_live_sidecar.request_flush(scout_focus=scout_focus)
        elif scout_focus and scout_focus.strip():
            self.knowledge_live_sidecar.request_scout(scout_focus)

    def _apply_watchdog_pool_mutations(
        self,
        *,
        invalidate_node_ids: Sequence[str],
        demote_mature_node_ids: Sequence[str],
        reason: str,
    ) -> tuple[list[str], list[str]]:
        """Mutate `ExplorationPool` entries synchronously off the asyncio event loop."""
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
                        self.checkpoint.active_candidate_id == eid
                        and self.exploration_pool.get(eid).status != "mature"
                    ):
                        self.checkpoint.active_candidate_id = None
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
                        if self.checkpoint.active_candidate_id == eid:
                            self.checkpoint.active_candidate_id = None
        return invalidated, demoted

    async def _select_auto_watchdog_allocation(
        self,
        revision: TaskRevision,
        effective_roles: Mapping[str, Sequence[AgentAllocation]],
    ) -> AgentAllocation | None:
        """Pick a verified, budget-priced `quota: 1` `Watchdog` allocation preferring cross-family `Checker`."""
        default_harness = canonical_harness_name(self.default_agent_config.harness)
        verified_pairs = {
            (
                canonical_harness_name(alloc.harness)
                if alloc.harness is not None
                else default_harness,
                alloc.model,
            )
            for role_name in (CheckerAgent.role_name, MaintainerAgent.role_name)
            for alloc in effective_roles.get(role_name, ())
            if alloc.quota != 0
        }
        require_priced = revision.task_submission.constraints.cost_budget is not None
        usage_snapshot = self.collect_usage() if require_priced else None

        for raw_wd in effective_roles.get("Watchdog", ()):
            candidate = raw_wd.model_copy(
                update={"quota": 1, "specialty": "", "skills": (), "knowledge": ()}
            )
            pair = (
                canonical_harness_name(candidate.harness)
                if candidate.harness is not None
                else default_harness,
                candidate.model,
            )
            if pair in verified_pairs:
                return candidate
            if (
                require_priced
                and usage_snapshot is not None
                and find_unpriced_budget_models(self, {"Watchdog": [candidate]}, usage_snapshot)
            ):
                continue
            if await check_team_backends_ready(self, {"Watchdog": [candidate]}) is None:
                return candidate

        for donor_role in (CheckerAgent.role_name, MaintainerAgent.role_name):
            for alloc in effective_roles.get(donor_role, ()):
                if alloc.quota != 0:
                    return alloc.model_copy(
                        update={"quota": 1, "specialty": "", "skills": (), "knowledge": ()}
                    )
        return None

    async def _retire_kicked_candidate(
        self,
        member: MaintainerAgent | None,
        *,
        reason: str,
        sender: str,
    ) -> None:
        """Archive and retire a poisoned candidate worktree on `kick_disposition='reset_and_retire'`."""
        cid = (
            (member.active_candidate_id if member is not None else None)
            or self.checkpoint.active_candidate_id
            or ""
        ).strip()
        self.checkpoint.pending_cycle_state.clear()
        self.checkpoint.completed_slice_ids.clear()
        self.checkpoint.active_candidate_id = None
        if member is not None:
            member.active_candidate_id = None
        if cid and cid != BASELINE_ID:
            with suppress(FileNotFoundError):
                cand = self.exploration_pool.get(cid)
                if cand.status not in ("mature", "retired"):
                    base_repo = (
                        Path(self.checkpoint.repository_root)
                        if (
                            self.checkpoint.repository_root
                            and Path(self.checkpoint.repository_root).is_dir()
                        )
                        else None
                    )
                    retired_fp: str | None = None
                    if cand.code_workspace_path and Path(cand.code_workspace_path).is_dir():
                        wt_path = Path(cand.code_workspace_path)
                        retired_fp = await asyncio.to_thread(compute_workspace_fingerprint, wt_path)
                        patch_target = (
                            self.exploration_pool.item_directory(cid, cand.name) / "workspace.patch"
                        )
                        parent_checkout = (
                            await asyncio.to_thread(
                                resolve_parent_worktree_path,
                                self,
                                wt_path,
                                cand,
                            )
                            or base_repo
                        )
                        await asyncio.to_thread(
                            archive_retired_workspace,
                            wt_path,
                            patch_target,
                            base_checkout=parent_checkout,
                        )
                        await asyncio.to_thread(remove_provisioned_workspace, wt_path, base_repo)
                    self.exploration_pool.update(
                        cid,
                        status="retired",
                        verified_workspace_fingerprint=retired_fp
                        or cand.verified_workspace_fingerprint,
                        branch_stop_reason=f"Retired on Watchdog `{sender}` reset: {reason}",
                        analysis_summary=f"Watchdog `{sender}` reset poisoned attempt: {reason}",
                    )
                    await asyncio.to_thread(
                        refresh_maintenance_codebase_hotspots,
                        self,
                        member,
                    )
                    self.notify_knowledge_curation_progress()
        self.save_checkpoint()
