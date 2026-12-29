# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Experimenter role agent (`ExperimenterAgent`) and isolated benchmark measurement MCP tools.

Owns the per-seat MCP submission surface for `EXPERIMENTER_STATE_GRAPH`:

    STUDY_ENVIRONMENT --> complete_environment_study (runbook + optional DeterministicEvalContract)
    RUN_EXPERIMENT / CHECK_EXPERIMENTS
        --> claim_experiment / track_experiment / release_experiment_units
        --> submit_experiment_report | return_queued_experiment | release_interrupted_lease
        --> register_evaluation_contract / set_experiment_capacity / record_baseline_reference_measurements
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from contextlib import suppress
from typing import TYPE_CHECKING, Literal

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from forersi.agent_runtimes.tools.tool_mcp import register_agent_tool
from forersi.config import AgentConfig
from forersi.reporting import BASELINE_ID
from forersi.utils.process import is_pid_alive
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.evaluation.ladder import (
    DeterministicEvalContract,
    private_eval_directory_for_item,
)
from forersi.workflow_runtimes.evaluation.report import (
    EXPERIMENT_REPORT_FILENAME,
    ExecutionMode,
    ExperimentMetricResult,
)
from forersi.workflow_runtimes.types import RequiredText
from forersi.workflow_runtimes.workgroup import Workgroup

from .deterministic_scheduler import SharedCommitResult
from .experiment_timing import (
    resolve_tracked_lease_duration_targets,
    settle_lease_standby_wait,
)
from .lease_teardown import (
    InterruptedLeaseDisposition,
    find_units_requiring_cleanup_command,
    teardown_experiment_lease,
    verify_and_release_interrupted_lease,
)
from .state_machine import ExperimenterStep

if TYPE_CHECKING:
    from .workflow import TaskDefaultWorkflow

__all__ = [
    "ExperimenterAgent",
]

_DOMAIN_TOOL_ERRORS = (ValidationError, ValueError, OSError, RuntimeError)


class ResourceUnitSpec(BaseModel):
    """Structured hardware resource unit entry avoiding free-key JSON maps under MCP schemas."""

    model_config = ConfigDict(extra="forbid")

    unit_id: RequiredText = Field(
        description="Resource unit identifier (e.g. `'gpu0'`, `'cpu_slot_0'`)."
    )
    description: RequiredText = Field(
        description="Objective hardware or concurrency topology description (never transient node IDs or scores)."
    )


class ExperimenterAgent(BaseAgent):
    """Execution-host environment and isolated benchmark measurement owner."""

    role_name = "Experimenter"
    activity_kind = "measuring"

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: TaskDefaultWorkflow,
    ) -> None:
        self.workflow = workflow
        self.claimed_in_turn: set[str] = set()
        self.settled_in_turn: set[str] = set()
        self.tracked_in_turn: set[str] = set()
        self.completed_infra_ready: bool | None = None
        self.run_turn_started_monotonic: float | None = None
        self.concurrent_maintenance_epoch: int | None = None

        tools = [
            register_agent_tool(self.complete_environment_study),
            register_agent_tool(self.register_evaluation_contract),
            register_agent_tool(self.claim_experiment),
            register_agent_tool(self.release_experiment_units),
            register_agent_tool(self.set_experiment_capacity),
            register_agent_tool(self.track_experiment),
            register_agent_tool(self.release_interrupted_lease),
            register_agent_tool(self.return_queued_experiment),
            register_agent_tool(self.submit_experiment_report),
            register_agent_tool(self.record_baseline_reference_measurements),
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.refresh_system_prompt()

    # ------------------------------------------------------------------
    # Read-only queries
    # ------------------------------------------------------------------

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Expose leased node IDs actively executing on this Experimenter for `agent_states.json` and usage attribution."""
        owned = [
            (eid, lease)
            for eid, lease in self.workflow.experiments.active_leases.items()
            if lease.owner == self.agent_name
        ]
        non_standby = [(eid, lease) for eid, lease in owned if not lease.co_lease_standby]
        candidates = non_standby if non_standby else owned
        executing = tuple(
            eid
            for eid, lease in candidates
            if lease.pid is not None or bool(lease.experiment_commands)
        )
        return executing if executing else tuple(eid for eid, _ in candidates)

    def has_inflight_external_wait(self) -> bool:
        """Return `True` while holding active hardware leases or waiting on busy capacity for queued runs."""
        table = self.workflow.experiments
        if any(lease.owner == self.agent_name for lease in table.active_leases.values()):
            return True
        return bool(table.fifo_queue and table.active_leases)

    def handoff_state_lines(self) -> tuple[str, ...]:
        """Surface active persisted hardware leases, live PIDs, free units, and queued items across rotations."""
        table = self.workflow.experiments
        owned = [
            (eid, lease)
            for eid, lease in table.active_leases.items()
            if lease.owner == self.agent_name
        ]
        lines = [
            f"- Experimenter `{self.agent_name}`: owned_leases={len(owned)}, "
            f"free_units={table.free_units()}, queued_items={list(table.fifo_queue)}"
        ]
        for eid, lease in owned:
            with suppress(FileNotFoundError):
                item = self.workflow.exploration_pool.get(eid)
                item_dir = self.workflow.exploration_pool.item_directory(eid, item.name)
                extra_flags = ""
                if lease.interrupted:
                    extra_flags += ", interrupted=True"
                if lease.cleanup_command:
                    extra_flags += f", cleanup_command={lease.cleanup_command!r}"
                if lease.last_cleanup_status:
                    extra_flags += f", last_cleanup_status={lease.last_cleanup_status!r}"
                private_eval_dir = private_eval_directory_for_item(
                    self.workflow.session_directory, eid
                )
                lines.append(
                    f"- Active lease `#{eid}` (`{item.name}`): units={list(lease.units)}, "
                    f"mode=`{lease.evaluation_mode}`"
                    f"{f', execution_mode=`{lease.execution_mode}`' if lease.execution_mode else ''}, "
                    f"pid={lease.pid}{extra_flags}, "
                    f"estimated_seconds={lease.estimated_seconds}, note={lease.note!r}, "
                    f"artifacts=`{item_dir / 'artifacts'}`, "
                    f"private_eval_dir=`{private_eval_dir}`, "
                    f"report_json=`{item_dir / EXPERIMENT_REPORT_FILENAME}`"
                )
        return tuple(lines)

    # ------------------------------------------------------------------
    # Inbox wakeup and MCP tool mutations
    # ------------------------------------------------------------------

    def on_inbox_message(self, *, sender: BaseAgent | None) -> None:
        """Wake `ExperimentLeaseTable` immediately when an inbox or steer notice arrives."""
        _ = sender
        self.workflow.experiments.notify_queue()

    async def complete_environment_study(
        self,
        resource_units: list[ResourceUnitSpec] | None = None,
        summary: str = "",
        *,
        infra_ready: bool | None = None,
        evaluation_contract: DeterministicEvalContract | None = None,
        shared_file_updates: dict[str, str] | None = None,
        clear_evaluation_contract: bool = False,
    ) -> dict[str, object]:
        """Complete `STUDY_ENVIRONMENT` after writing `shared/experiment_runbook.md`.

        Pass `evaluation_contract` whenever the task's `EvaluationLadder` (`ladder={"rungs": [...]}`)
        runs via parameterized `shared/` commands consuming host-injected `FRSI_*` env vars
        (`FRSI_SESSION_DIR`, `FRSI_SHARED_DIR`, `FRSI_ITEM_DIR`, `FRSI_ARTIFACTS_DIR`,
        `FRSI_PRIVATE_EVAL_DIR`, `FRSI_REPORT_JSON`, `FRSI_MILESTONES_FILE`, `FRSI_WORKSPACE`,
        `FRSI_PARENT_WORKSPACE`, `FRSI_RESIDENT_TOPOLOGY`, `FRSI_EXPECTED_EXECUTION_MODE`,
        `FRSI_TOPOLOGY_KEY`, `FRSI_EXPLORATION_ID`, `FRSI_EVALUATION_MODE`, `FRSI_EVALUATION_RUNG`,
        `FRSI_EVALUATION_SCOPE`, `FRSI_LEASED_UNITS`, and `FRSI_UNIT_COUNT`, or `{workspace}` /
        `{units}` / `{private_eval_dir}` / `{report_json}` placeholders) and atomically writing
        `ExperimentReportSubmission` JSON to the file path `$FRSI_REPORT_JSON`, so the runtime's
        0-token `DeterministicEvalScheduler` and read-only integrity guard execute routine batches
        without waking LLM turns (or pass `clear_evaluation_contract=True` when custom interactive
        `Experimenter` orchestration is required). Keep blind/unseen holdout splits under
        `runtime/private_eval/splits/` (or an external read-only host path) sealed via
        `readonly_paths`, route per-item blind holdout traces to `$FRSI_PRIVATE_EVAL_DIR`, and
        emit only aggregate holdout scores in `$FRSI_ARTIFACTS_DIR` and `$FRSI_REPORT_JSON`. Pass
        `shared_file_updates` mapping target paths under `shared/` to staged source files
        (`{"shared/run_eval.py": "runtime/eval_staging/..."}`) to atomically replace sealed
        `shared/` scripts under the host's short write lock and re-seal immediately. When updating
        `resource_units`, pass `[{"unit_id": ..., "description": ...}]` describing only objective
        hardware or concurrency topology.
        """
        self.require_tool_submission("complete_environment_study")
        if not self.workflow.runbook_path.is_file():
            raise ToolError(
                f"Write `{self.workflow.runbook_path}` on disk before calling `complete_environment_study`."
            )
        if clear_evaluation_contract and (
            evaluation_contract is not None or bool(shared_file_updates)
        ):
            raise ToolError(
                "Pass either `evaluation_contract` / `shared_file_updates` or "
                "`clear_evaluation_contract=True`, not both."
            )
        if resource_units is not None:
            self._apply_resource_units(resource_units)
        commit_result = await self._commit_shared_contract_update(
            evaluation_contract=evaluation_contract,
            shared_file_updates=shared_file_updates,
            clear=clear_evaluation_contract,
        )
        self.completed_infra_ready = None if infra_ready is None else bool(infra_ready)
        self.workflow.experiments.runbook_ready = True
        self.workflow.experiments.deterministic.ensure_wave_supervisor()
        self.workflow.experiments.notify_queue()
        self.workflow.explorers.wake_all()
        self.workflow.save_checkpoint()
        payload: dict[str, object] = {
            "runbook_ready": True,
            "infra_ready": bool(self.completed_infra_ready),
            "units": list(self.workflow.experiments.resource_units),
            "deterministic_contract_active": (
                commit_result.contract_active
                if commit_result is not None
                else self.workflow.experiments.deterministic.contract is not None
            ),
            "summary": summary.strip(),
        }
        if commit_result is not None:
            if commit_result.deferred:
                payload["deferred_until_active_runs_drain"] = True
                payload["active_readers"] = commit_result.active_readers
                if commit_result.promoted_files:
                    payload["pending_shared_files"] = list(commit_result.promoted_files)
                payload["note"] = (
                    "Validated and staged atomically; the host will apply and re-seal these "
                    "updates automatically as soon as active evaluations drain. Do not retry."
                )
            else:
                if commit_result.sealed_files is not None:
                    payload["readonly_sealed_files"] = commit_result.sealed_files
                if commit_result.promoted_files:
                    payload["promoted_shared_files"] = list(commit_result.promoted_files)
        return payload

    async def register_evaluation_contract(
        self,
        evaluation_contract: DeterministicEvalContract | None = None,
        *,
        shared_file_updates: dict[str, str] | None = None,
        clear: bool = False,
        reason: str = "",
    ) -> dict[str, object]:
        """Register, update, replace `shared/` files for, or clear the 0-token `DeterministicEvalContract`.

        Contract commands receive all 18 `DETERMINISTIC_ENV_VAR_NAMES` (`FRSI_SESSION_DIR`,
        `FRSI_SHARED_DIR`, `FRSI_ITEM_DIR`, `FRSI_ARTIFACTS_DIR`, `FRSI_PRIVATE_EVAL_DIR`,
        `FRSI_REPORT_JSON` as the output file path for `ExperimentReportSubmission` JSON,
        `FRSI_MILESTONES_FILE`, `FRSI_WORKSPACE`, `FRSI_PARENT_WORKSPACE`,
        `FRSI_RESIDENT_TOPOLOGY`, `FRSI_EXPECTED_EXECUTION_MODE`, `FRSI_TOPOLOGY_KEY`,
        `FRSI_EXPLORATION_ID`, `FRSI_EVALUATION_MODE`, `FRSI_EVALUATION_RUNG`,
        `FRSI_EVALUATION_SCOPE`, `FRSI_LEASED_UNITS`, and `FRSI_UNIT_COUNT`, plus matching
        `{workspace}` / `{units}` / `{private_eval_dir}` / `{report_json}` placeholders). Pass
        `shared_file_updates={"shared/...": "<staged_path>"}` (alone or alongside
        `evaluation_contract`) to atomically swap verified staged files into sealed `shared/` paths
        and re-seal `ReadonlyIntegrityManifest` under a short write lock.
        """
        has_updates = evaluation_contract is not None or bool(shared_file_updates)
        if has_updates == bool(clear):
            raise ToolError(
                "Pass `evaluation_contract={...}` and/or `shared_file_updates={...}` to arm, "
                "update, or atomically replace sealed `shared/` files, or `clear=True` to fall "
                "back to `Experimenter` LLM orchestration."
            )
        commit_result = await self._commit_shared_contract_update(
            evaluation_contract=evaluation_contract,
            shared_file_updates=shared_file_updates,
            clear=clear,
        )
        assert commit_result is not None
        if commit_result.deferred:
            payload: dict[str, object] = {
                "deterministic_contract_active": commit_result.contract_active,
                "deferred_until_active_runs_drain": True,
                "active_readers": commit_result.active_readers,
                "reason": reason.strip(),
                "note": (
                    "Validated and staged atomically; the host will apply and re-seal these "
                    "updates automatically as soon as active evaluations drain. Do not retry."
                ),
            }
            if commit_result.promoted_files:
                payload["pending_shared_files"] = list(commit_result.promoted_files)
            return payload
        if clear:
            return {
                "deterministic_contract_active": False,
                "reason": reason.strip(),
            }
        if evaluation_contract is None:
            payload = {
                "deterministic_contract_active": commit_result.contract_active,
                "promoted_shared_files": list(commit_result.promoted_files),
                "reason": reason.strip(),
            }
            if commit_result.sealed_files is not None:
                payload["readonly_sealed_files"] = commit_result.sealed_files
            return payload
        payload = {
            "deterministic_contract_active": True,
            "readonly_sealed_files": commit_result.sealed_files,
            "exclusive_service": evaluation_contract.exclusive_service,
            "supports_hot_reload": evaluation_contract.supports_hot_reload,
            "supports_warm_reuse": evaluation_contract.supports_warm_reuse,
            "reason": reason.strip(),
        }
        if commit_result.promoted_files:
            payload["promoted_shared_files"] = list(commit_result.promoted_files)
        return payload

    async def set_experiment_capacity(
        self,
        resource_units: list[ResourceUnitSpec],
        reason: str = "",
    ) -> dict[str, object]:
        """Update live assignable `experiment_resources.units` with objective hardware topology descriptions."""
        self._apply_resource_units(resource_units)
        if self.workflow.runbook_path.is_file():
            self.workflow.experiments.runbook_ready = True
        return {"units": list(self.workflow.experiments.resource_units), "reason": reason.strip()}

    async def claim_experiment(
        self,
        exploration_id: str | None = None,
        exploration_ids: list[str] | None = None,
        resource_ids: list[str] | None = None,
        execution_mode: ExecutionMode | None = None,
        reason: str = "",
    ) -> dict[str, object]:
        """Claim one or more queued nodes without ending the turn.

        Omit `resource_ids` or pass `[]` to share work fairly with idle peers.
        Explicit IDs select units for the batch, including units you already hold.
        Pass `execution_mode` (`'hot_reload'`, `'warm_reuse'`, or `'cold_start'`) when known so
        live duration estimates immediately calibrate startup-load vs active-eval components.
        """
        calls = self.active_step_calls
        if calls is None or calls.expected.step not in (
            ExperimenterStep.RUN_EXPERIMENT,
            ExperimenterStep.CHECK_EXPERIMENTS,
        ):
            raise ToolError(
                "`claim_experiment` is only available during active experiment measurement turns; "
                "finish this environment or maintenance turn first and claim queued runs on the "
                "next measurement turn."
            )
        targets: list[str] = []
        if exploration_id and exploration_id.strip():
            clean_single = exploration_id.strip().lstrip("#")
            if clean_single:
                targets.append(clean_single)
        for raw_id in exploration_ids or ():
            clean_id = str(raw_id).strip().lstrip("#")
            if clean_id and clean_id not in targets:
                targets.append(clean_id)
        if not targets:
            raise ToolError(
                "Pass `exploration_id` or non-empty `exploration_ids=[...]` to `claim_experiment`."
            )

        experiments = self.workflow.experiments
        if experiments.deterministic.fault_reason is not None:
            raise ToolError(
                "A deterministic evaluator fault is currently awaiting `STUDY_ENVIRONMENT` repair "
                f"({experiments.deterministic.fault_reason}); settle due leases first without "
                "claiming new queued runs until the shared harness or contract is repaired."
            )
        automatic = not resource_ids
        automatic_limit: int | None = None
        if automatic:
            allowance, ready_peers, _ = experiments.recommended_batch_claim_limit(
                owner=self.agent_name, target_ids=targets
            )
            if ready_peers:
                automatic_limit = allowance

        leases = []
        already_claimed_by_peer: list[str] = []
        deferred_for_idle_peers: list[str] = []
        hard_errors: list[str] = []
        newly_claimed_count = 0

        for target_eid in targets:
            existing_lease = experiments.active_leases.get(target_eid)
            if existing_lease is not None and existing_lease.owner == self.agent_name:
                if execution_mode is not None and existing_lease.execution_mode != execution_mode:
                    experiments.claim_units(
                        target_eid,
                        owner=self.agent_name,
                        resource_ids=resource_ids,
                        note=reason.strip(),
                        experimenter_model=self.agent_runtime.agent_config.model,
                        execution_mode=execution_mode,
                    )
                if automatic:
                    self.claimed_in_turn.add(existing_lease.item_id)
                    leases.append(existing_lease)
                    continue
            elif existing_lease is not None and existing_lease.owner:
                already_claimed_by_peer.append(target_eid)
                continue

            if automatic_limit is not None and newly_claimed_count >= automatic_limit:
                deferred_for_idle_peers.append(target_eid)
                continue

            try:
                lease = experiments.claim_units(
                    target_eid,
                    owner=self.agent_name,
                    resource_ids=resource_ids,
                    note=reason.strip(),
                    experimenter_model=self.agent_runtime.agent_config.model,
                    execution_mode=execution_mode,
                )
            except ValueError as error:
                err_msg = str(error)
                if "already leased by" in err_msg or "not `queued_for_experiment`" in err_msg:
                    already_claimed_by_peer.append(target_eid)
                    continue
                hard_errors.append(err_msg)
                break
            self.claimed_in_turn.add(lease.item_id)
            leases.append(lease)
            newly_claimed_count += 1

        if leases:
            self.workflow.save_checkpoint()
            payload: dict[str, object] = {
                "claimed": leases[0].item_id,
                "claimed_ids": [lease.item_id for lease in leases],
                "leased_units": list(leases[0].units),
                "leases": {lease.item_id: list(lease.units) for lease in leases},
                "estimated_seconds": {lease.item_id: lease.estimated_seconds for lease in leases},
            }
            if already_claimed_by_peer:
                payload["already_claimed_by_peer"] = already_claimed_by_peer
            if deferred_for_idle_peers:
                payload["deferred_for_idle_peers"] = deferred_for_idle_peers
            return payload

        owned_now = [
            eid
            for eid, active_lease in experiments.active_leases.items()
            if active_lease.owner == self.agent_name
        ]
        if deferred_for_idle_peers and owned_now:
            return {
                "claimed": None,
                "claimed_ids": [],
                "leases": {},
                "deferred_for_idle_peers": deferred_for_idle_peers,
                "active_owned_leases": owned_now,
            }
        if already_claimed_by_peer and not hard_errors:
            remaining_queued = [
                qid
                for qid in experiments.ordered_queued_ids(exclude_deferred=True)
                if qid not in already_claimed_by_peer
            ]
            if not remaining_queued and not owned_now:
                if (
                    not self.claimed_in_turn
                    and not self.tracked_in_turn
                    and not self.settled_in_turn
                ):
                    calls.outcome = "submitted"
                    self.agent_runtime.notify_step_completed()
                return {
                    "claimed": None,
                    "claimed_ids": [],
                    "leases": {},
                    "already_claimed_by_peer": already_claimed_by_peer,
                    "queue_drained_by_peer": True,
                }
            if owned_now and not remaining_queued:
                return {
                    "claimed": None,
                    "claimed_ids": [],
                    "leases": {},
                    "already_claimed_by_peer": already_claimed_by_peer,
                    "active_owned_leases": owned_now,
                }
            raise ToolError(
                f"Candidate(s) {already_claimed_by_peer} were just claimed by a peer Experimenter; "
                f"remaining queued candidate(s) available to claim now: {remaining_queued}."
            )
        raise ToolError(
            hard_errors[0] if hard_errors else "No eligible queued candidate could be claimed."
        )

    async def release_experiment_units(
        self,
        exploration_id: str,
    ) -> dict[str, object]:
        """Free `exploration_id`'s leased hardware units mid-turn when batching multiple runs before final report submission."""
        try:
            freed = self.workflow.experiments.reports.finish_hardware_run_and_release_units(
                exploration_id,
                owner=self.agent_name,
            )
        except ValueError as error:
            raise ToolError(str(error)) from error
        self.workflow.save_checkpoint()
        return {
            "exploration_id": exploration_id.strip(),
            "released_units": freed,
        }

    async def track_experiment(
        self,
        exploration_id: str,
        state: Literal["running", "waiting_for_capacity"] = "running",
        experiment_commands: list[str] | None = None,
        execution_mode: ExecutionMode | None = None,
        estimated_seconds: int | None = None,
        remaining_seconds: int | None = None,
        note: str = "",
        pid: int | None = None,
        cleanup_command: str = "",
        required_units: int | None = None,
        check_after_seconds: float | None = None,
    ) -> dict[str, object]:
        """Track a detached background run (with optional `execution_mode`, `remaining_seconds`, or remote `cleanup_command`) or defer awaiting capacity."""
        self.require_tool_submission("track_experiment", allow_multiple=True)
        eid = exploration_id.strip()
        if state == "waiting_for_capacity":
            if required_units is not None and required_units >= 1:
                self.workflow.exploration_pool.update(eid, required_units=int(required_units))
            if eid in self.workflow.experiments.active_leases:
                cleaned_ok, cleanup_detail = await teardown_experiment_lease(
                    self.workflow.experiments,
                    eid,
                    reason=f"Deferred waiting_for_capacity ({self.agent_name})",
                    requeue=True,
                    deferred=True,
                )
                if not cleaned_ok:
                    raise ToolError(
                        f"Could not free active lease on `#{eid}` ({cleanup_detail}); "
                        "verify process termination and call `release_interrupted_lease`."
                    )
            else:
                self.workflow.experiments.release_item_lease(eid, requeue=True, deferred=True)
            self.tracked_in_turn.add(eid)
            self.workflow.save_checkpoint()
            return {"exploration_id": eid, "state": "waiting_for_capacity"}

        item = self.workflow.exploration_pool.get(eid)
        if item.status not in ("queued_for_experiment", "experimenting"):
            raise ToolError(
                f"Item `#{eid}` is `{item.status}`, not active; verify host cleanup and call "
                "`release_interrupted_lease` to free its leased units."
            )

        lease = self.workflow.experiments.active_leases.get(eid)
        prospective_units = (
            list(lease.units)
            if lease is not None
            else self.workflow.experiments.free_units()[: max(1, item.required_units)]
        )
        effective_commands = (
            tuple(experiment_commands)
            if experiment_commands
            else (lease.experiment_commands if lease is not None else ())
        )
        effective_cleanup = cleanup_command.strip() or (
            lease.cleanup_command if lease is not None else ""
        )
        remote_units = find_units_requiring_cleanup_command(
            prospective_units,
            lease.unit_descriptions
            if lease is not None
            else self.workflow.experiments.resource_units,
            experiment_commands=effective_commands,
        )
        if remote_units and not effective_cleanup:
            raise ToolError(
                f"Remote or unidentified unit(s) {remote_units} require a non-empty "
                "`cleanup_command` in `track_experiment` (for example `colab-pool -a <acct> "
                "stop -s <job>` or `ssh <host> 'kill -TERM -<pgid>'`) so interrupted, "
                "invalidated, or paused runs tear down remote compute cleanly."
            )

        live_pool_updates: dict[str, object] = {}
        if item.status == "queued_for_experiment" and lease is not None:
            live_pool_updates.update(
                status="experimenting",
                experimenter_name=self.agent_name,
                experimenter_model=self.agent_runtime.agent_config.model,
            )
        if lease is None:
            try:
                lease = self.workflow.experiments.claim_units(
                    eid,
                    owner=self.agent_name,
                    resource_ids=None,
                    note=note.strip(),
                    experimenter_model=self.agent_runtime.agent_config.model,
                    execution_mode=execution_mode,
                )
            except ValueError as error:
                raise ToolError(str(error)) from error
        elif lease.co_lease_standby:
            lease_unit_set = set(lease.units)
            overlapping_runners = [
                other
                for other in self.workflow.experiments.active_leases.values()
                if other.item_id != lease.item_id
                and not other.co_lease_standby
                and (
                    bool(set(other.units) & lease_unit_set)
                    if (other.units and lease_unit_set)
                    else True
                )
            ]
            if not overlapping_runners:
                settle_lease_standby_wait(self.workflow.experiments, lease)
            else:
                runners_desc = ", ".join(
                    f"`#{o.item_id}` (units={list(o.units)}, pid={o.pid})"
                    for o in overlapping_runners
                )
                active_runner_pids = {o.pid for o in overlapping_runners if o.pid is not None}
                active_runner_cleanups = {
                    " ".join(o.cleanup_command.split())
                    for o in overlapping_runners
                    if o.cleanup_command.strip()
                }
                active_runner_cmds = {
                    " ".join(cmd.split())
                    for o in overlapping_runners
                    for cmd in o.experiment_commands
                    if str(cmd).strip()
                }
                effective_pid = pid if pid is not None else lease.pid
                norm_cleanup = " ".join(effective_cleanup.split())
                norm_cmds = [
                    " ".join(str(cmd).split())
                    for cmd in effective_commands
                    if str(cmd).strip()
                ]
                standby_declares_execution = (
                    effective_pid is not None or bool(norm_cleanup) or bool(norm_cmds)
                )
                primary_has_anchor = bool(
                    active_runner_pids or active_runner_cleanups or active_runner_cmds
                )
                if standby_declares_execution and not primary_has_anchor:
                    raise ToolError(
                        f"Call `track_experiment` on the primary active runner(s) {runners_desc} "
                        f"before tracking co-leased standby `#{eid}` (`co_lease_standby=true`): "
                        "the primary runner has no recorded `pid`, `cleanup_command`, or "
                        "`experiment_commands` yet, so shared sequential pipeline anchoring "
                        "cannot be verified."
                    )
                has_independent_pid = (
                    effective_pid is not None and effective_pid not in active_runner_pids
                )
                has_independent_remote = (
                    effective_pid is None
                    and bool(norm_cleanup)
                    and norm_cleanup not in active_runner_cleanups
                )
                has_independent_commands = (
                    effective_pid is None
                    and bool(norm_cmds)
                    and (
                        not active_runner_cmds
                        or any(c not in active_runner_cmds for c in norm_cmds)
                    )
                )
                if has_independent_pid or has_independent_remote or has_independent_commands:
                    if has_independent_pid and effective_pid is not None:
                        pid_state = "live " if is_pid_alive(effective_pid) else ""
                        conflict_clause = (
                            f"with an independent {pid_state}PID `{effective_pid}` while "
                            f"overlapping active runner(s) {runners_desc} still hold the same "
                            "hardware unit(s)"
                        )
                    elif has_independent_remote:
                        conflict_clause = (
                            "with an independent remote `cleanup_command` while overlapping "
                            f"active runner(s) {runners_desc} still hold the same hardware unit(s)"
                        )
                    else:
                        conflict_clause = (
                            "with independent `experiment_commands` and no shared runner PID while "
                            f"overlapping active runner(s) {runners_desc} still hold the same "
                            "hardware unit(s)"
                        )
                    raise ToolError(
                        f"Refusing to run standby co-lease `#{eid}` (`co_lease_standby=true`) "
                        f"{conflict_clause}. Concurrent execution on shared hardware units starves "
                        "the active runner and invalidates timings: terminate the conflicting "
                        "process (or settle/release the active runner first via "
                        f"`submit_experiment_report` / `release_experiment_units` so `#{eid}` "
                        "promotes out of standby, or claim free uncontended units)."
                    )
        prev_exec_mode = lease.execution_mode
        lease.owner = self.agent_name
        if pid is not None:
            lease.pid = pid
        lease.note = note.strip()
        if execution_mode is not None and lease.execution_mode != execution_mode:
            lease.execution_mode = execution_mode
            live_pool_updates["execution_mode"] = execution_mode
        if cleanup_command.strip():
            lease.cleanup_command = cleanup_command.strip()
        lease.interrupted = False
        lease.last_cleanup_status = ""
        if experiment_commands:
            cleaned_cmds = [cmd.strip() for cmd in experiment_commands if str(cmd).strip()]
            if cleaned_cmds:
                lease.experiment_commands = tuple(cleaned_cmds)
                live_pool_updates["experiment_commands"] = cleaned_cmds
        baseline_estimate, live_target = resolve_tracked_lease_duration_targets(
            self.workflow.exploration_pool.list(),
            lease=lease,
            explorer_expected_seconds=item.expected_duration_seconds,
            target_conditions=[tm.condition for tm in item.target_metrics],
            target_scopes=[tm.scope for tm in item.target_metrics],
            topology_key=lease.topology_key,
            required_units=item.required_units,
            execution_mode=execution_mode,
            previous_execution_mode=prev_exec_mode,
            explicit_estimated_seconds=estimated_seconds,
            remaining_seconds=remaining_seconds,
        )
        if lease.estimated_seconds != baseline_estimate:
            lease.estimated_seconds = baseline_estimate
            live_pool_updates["estimated_seconds"] = baseline_estimate
        lease.live_target_seconds = live_target
        if live_pool_updates:
            self.workflow.exploration_pool.update(eid, live_pool_updates)
        lease.check_after_seconds = max(1.0, float(check_after_seconds or 10.0))
        lease.due_at_monotonic = time.monotonic() + lease.check_after_seconds
        self.tracked_in_turn.add(eid)
        self.workflow.save_checkpoint()
        self.workflow.publish_agent_states()
        return {
            "exploration_id": eid,
            "state": "running",
            "leased_units": list(lease.units),
            "execution_mode": lease.execution_mode,
            "estimated_seconds": lease.estimated_seconds,
            "live_target_seconds": lease.live_target_seconds,
            "cleanup_command": lease.cleanup_command,
        }

    async def release_interrupted_lease(
        self,
        exploration_id: str,
        verification_note: str,
        *,
        disposition: InterruptedLeaseDisposition = "requeue",
        run_cleanup_command: bool = True,
    ) -> dict[str, object]:
        """Verify local/remote process termination and release an interrupted hardware lease directly."""
        self.require_tool_submission("release_interrupted_lease", allow_multiple=True)
        eid = exploration_id.strip()
        try:
            result = await verify_and_release_interrupted_lease(
                self.workflow.experiments,
                eid,
                experimenter_name=self.agent_name,
                verification_note=verification_note,
                disposition=disposition,
                run_cleanup_command=run_cleanup_command,
            )
        except ValueError as error:
            raise ToolError(str(error)) from error
        self.settled_in_turn.add(eid)
        return result

    async def return_queued_experiment(
        self,
        exploration_id: str,
        reason: str,
        *,
        disposition: Literal["bounce", "retire", "supersede", "defer"] = "bounce",
        retire: bool = False,
        resources_released: bool = True,
    ) -> dict[str, object]:
        """Bounce a pre-launch build fault back to `Explorer`, or retire/defer a redundant queued item."""
        self.require_tool_submission("return_queued_experiment", allow_multiple=True)
        if not resources_released:
            raise ToolError(
                "Terminate item processes and set `resources_released=True` before returning an experiment."
            )
        eid = exploration_id.strip()
        try:
            cur_item = self.workflow.exploration_pool.get(eid)
        except FileNotFoundError as error:
            raise ToolError(str(error)) from error
        if cur_item.status not in ("queued_for_experiment", "experimenting"):
            raise ToolError(
                f"Item `#{eid}` is `{cur_item.status}`, not awaiting measurement; verify host "
                "cleanup and call `release_interrupted_lease` to free any residual leased units."
            )
        if eid == BASELINE_ID and (retire or disposition in ("retire", "supersede")):
            raise ToolError("Baseline `#0` cannot be retired by `return_queued_experiment`.")
        should_retire = retire or disposition in ("retire", "supersede")
        cleaned_reason = reason.strip()
        if eid in self.workflow.experiments.active_leases:
            if disposition == "defer":
                cleaned_ok, cleanup_detail = await teardown_experiment_lease(
                    self.workflow.experiments,
                    eid,
                    reason=f"Deferred by {self.agent_name}: {cleaned_reason}",
                    requeue=True,
                    deferred=True,
                    owner_confirmed_released=resources_released,
                )
            else:
                cleaned_ok, cleanup_detail = await teardown_experiment_lease(
                    self.workflow.experiments,
                    eid,
                    reason=cleaned_reason,
                    retire_reason=cleaned_reason if should_retire else None,
                    bounce_reason=(
                        None if should_retire else f"Bounced before measurement: {cleaned_reason}"
                    ),
                    owner_confirmed_released=resources_released,
                )
            if not cleaned_ok:
                self.workflow.save_checkpoint()
                raise ToolError(
                    f"Could not free active lease on `#{eid}` ({cleanup_detail}); "
                    "verify process termination and call `release_interrupted_lease`."
                )
            self.settled_in_turn.add(eid)
            self.workflow.save_checkpoint()
            self.workflow.explorers.wake_all()
            return {"exploration_id": eid, "disposition": disposition}

        if disposition == "defer":
            self.workflow.experiments.release_item_lease(eid, requeue=True, deferred=True)
        else:
            try:
                self.workflow.experiments.return_queued_item(
                    eid,
                    reason=cleaned_reason,
                    retire=should_retire,
                )
            except _DOMAIN_TOOL_ERRORS as error:
                raise ToolError(str(error)) from error
        self.settled_in_turn.add(eid)
        self.workflow.save_checkpoint()
        self.workflow.explorers.wake_all()
        return {"exploration_id": eid, "disposition": disposition}

    async def submit_experiment_report(self, exploration_id: str) -> dict[str, object]:
        """Validate `experiment_report.json` (plus optional `experiment_report.md`), persist metrics, and free units."""
        self.require_tool_submission("submit_experiment_report", allow_multiple=True)
        eid = exploration_id.strip()
        try:
            report = await self.workflow.experiments.reports.publish_report_from_disk_async(
                eid,
                experimenter_name=self.agent_name,
                experimenter_model=self.agent_runtime.agent_config.model,
                fallback_started_monotonic=self.run_turn_started_monotonic,
            )
        except _DOMAIN_TOOL_ERRORS as error:
            raise ToolError(str(error)) from error
        self.settled_in_turn.add(eid)
        self.workflow.save_checkpoint()
        self.workflow.explorers.wake_all()
        return {
            "exploration_id": eid,
            "measurements_recorded": len(report.measurements),
        }

    async def record_baseline_reference_measurements(
        self,
        measurements: list[ExperimentMetricResult],
        summary: str = "",
        experiment_commands: list[str] | None = None,
    ) -> dict[str, object]:
        """Incrementally record or update `status='reference'` fast-screen baselines on `#0` without altering `#0.status` or `valid` metrics."""
        try:
            recorded_count, conditions = await asyncio.to_thread(
                self.workflow.experiments.reports.record_baseline_reference_measurements,
                measurements,
                summary=summary,
                experiment_commands=experiment_commands or (),
                experimenter_name=self.agent_name,
                experimenter_model=self.agent_runtime.agent_config.model,
            )
        except _DOMAIN_TOOL_ERRORS as error:
            raise ToolError(str(error)) from error
        self.workflow.explorers.wake_all()
        return {
            "exploration_id": BASELINE_ID,
            "reference_measurements_recorded": recorded_count,
            "conditions": conditions,
        }

    # ------------------------------------------------------------------
    # Private capacity helper
    # ------------------------------------------------------------------

    async def _commit_shared_contract_update(
        self,
        *,
        evaluation_contract: DeterministicEvalContract | None,
        shared_file_updates: dict[str, str] | None,
        clear: bool,
    ) -> SharedCommitResult | None:
        """Commit contract clear/update or `shared/` file swap non-blockingly without stalling MCP."""
        if not clear and evaluation_contract is None and not shared_file_updates:
            return None
        det = self.workflow.experiments.deterministic
        expected_epoch = self.concurrent_maintenance_epoch
        allow_clear_fault = det.shared_rw_lock.is_write_owner(self.agent_name)
        try:
            result = await det.commit_shared_update(
                evaluation_contract,
                owner_id=self.agent_name,
                shared_file_updates=shared_file_updates,
                clear=clear,
                allow_clear_fault=allow_clear_fault,
                expected_shared_epoch=expected_epoch,
            )
            if expected_epoch is not None:
                self.concurrent_maintenance_epoch = det.shared_write_epoch
            return result
        except _DOMAIN_TOOL_ERRORS as error:
            raise ToolError(str(error)) from error

    def _apply_resource_units(self, resource_units: Sequence[ResourceUnitSpec]) -> None:
        """Convert structured `ResourceUnitSpec` entries and persist them onto `workflow.experiments`."""
        try:
            self.workflow.experiments.update_resource_units(
                {entry.unit_id: entry.description for entry in resource_units}
            )
        except ValueError as error:
            raise ToolError(str(error)) from error
