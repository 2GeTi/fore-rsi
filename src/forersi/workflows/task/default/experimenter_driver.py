# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner `ExperimentLeaseTable` and `EXPERIMENTER_STATE_GRAPH` pool driver."""

from __future__ import annotations

import asyncio
import json
import os
from collections import deque
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

from forersi.reporting import BASELINE_ID
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import (
    AgentKickedTurnError,
    AgentQuotaExhaustedError,
    AgentState,
    AgentTransientTurnError,
    ExpectedToolCalls,
)
from forersi.workflow_runtimes.experiment_report import (
    EXPERIMENT_REPORT_FILENAME,
    EXPERIMENT_REPORT_MARKDOWN_FILENAME,
    ExperimentReportSubmission,
)
from forersi.workflow_runtimes.metric_comparisons import compute_ancestors_map
from forersi.workflow_runtimes.workspace_provisioning import compute_workspace_fingerprint

from .checkpoint import (
    EXPERIMENTERS_WORKGROUP_NAME,
    EvaluationMode,
    InterruptedRunCheckpoint,
)
from .state_machine import (
    EXPERIMENTER_STATE_GRAPH,
    ActiveExperimentLease,
    ExperimenterStep,
)
from .tools import ExperimenterAgent

if TYPE_CHECKING:
    from .workflow import TaskDefaultWorkflow

__all__ = [
    "ExperimentLeaseTable",
]

ARTIFACTS_DIR_NAME = "artifacts"


def is_pid_alive(pid: int | None) -> bool:
    """Return `True` when local `pid` exists and has not exited."""
    if pid is None or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


class ExperimentLeaseTable:
    """Single natural owner of assignable hardware units, active leases, and the experiment queue."""

    def __init__(self, workflow: TaskDefaultWorkflow) -> None:
        self.workflow = workflow
        self.resource_units: dict[str, str] = {"default": "Shared execution slot"}
        self.active_leases: dict[str, ActiveExperimentLease] = {}
        self.fifo_queue: deque[str] = deque()
        self.queued_modes: dict[str, EvaluationMode] = {}
        self.item_events: dict[str, asyncio.Event] = {}
        self.condition = asyncio.Condition()
        self.runbook_ready: bool = False
        self.study_in_progress: bool = False
        self.reference_adoption_resolved: bool = False
        self.saved_agent_names: list[str] = []

    def sync_units_from_revision(self) -> None:
        """Load configured `experiment_resources.units` from the latest `TaskRevision`."""
        rev = self.workflow.task.current_task
        if rev is None:
            return
        configured = dict(rev.task_submission.constraints.resources.experiment_resources.units)
        self.resource_units = (
            {str(k).strip(): str(v).strip() for k, v in configured.items() if str(k).strip()}
            if configured
            else {"default": "Shared execution slot"}
        )

    def update_resource_units(self, units: dict[str, str]) -> None:
        """Update `self.resource_units` while preserving any unit IDs currently leased in flight."""
        merged = dict(units)
        for lease in self.active_leases.values():
            for uid in lease.units:
                merged.setdefault(uid, self.resource_units.get(uid, "Active leased unit"))
        self.resource_units = merged
        self.notify_queue()

    def restore_from_checkpoint(self) -> None:
        """Reconstruct `fifo_queue`, `active_leases`, and `runbook_ready` on resume."""
        self.sync_units_from_revision()
        self.runbook_ready = self.workflow.runbook_path.is_file()
        self.reference_adoption_resolved = self.workflow.has_baseline_item()
        self.saved_agent_names = list(self.workflow.checkpoint.experimenter_pool_agents)
        for eid, saved in self.workflow.checkpoint.interrupted_runs.items():
            with suppress(FileNotFoundError):
                item = self.workflow.exploration_pool.get(eid)
                if item.status == "experimenting":
                    self.active_leases[eid] = ActiveExperimentLease(
                        item_id=eid,
                        owner=saved.owner or "",
                        units=tuple(saved.units),
                        evaluation_mode=saved.evaluation_mode or "full",
                        pid=saved.pid,
                        note=saved.note,
                    )
        for item in self.workflow.exploration_pool.list():
            eid = item.exploration_id
            if not eid:
                continue
            if item.status == "queued_for_experiment" and eid not in self.fifo_queue:
                if eid == BASELINE_ID:
                    self.fifo_queue.appendleft(eid)
                else:
                    self.fifo_queue.append(eid)
            elif item.status == "experimenting" and eid not in self.active_leases:
                self.workflow.exploration_pool.update(eid, status="queued_for_experiment")
                self.fifo_queue.appendleft(eid)

    def snapshot_interrupted_runs(self) -> dict[str, InterruptedRunCheckpoint]:
        """Serialize active hardware leases for `checkpoint.json` and `Work progress` TUI."""
        return {
            eid: InterruptedRunCheckpoint(
                owner=lease.owner or None,
                units=list(lease.units),
                pid=lease.pid,
                note=lease.note,
                evaluation_mode=lease.evaluation_mode,
            )
            for eid, lease in self.active_leases.items()
        }

    def snapshot_agent_names(self) -> list[str]:
        """Return active/saved `Experimenter` member names for `checkpoint.json`."""
        group = self.workflow.workgroups.workgroups_by_name.get(EXPERIMENTERS_WORKGROUP_NAME)
        if group is None:
            return list(self.saved_agent_names)
        names = [m.agent_name for m in group.members_of_role(ExperimenterAgent)]
        return names or list(self.saved_agent_names)

    def free_units(self) -> list[str]:
        """Return currently unleased unit IDs in deterministic configuration order."""
        leased = {u for lease in self.active_leases.values() for u in lease.units}
        return [u for u in self.resource_units if u not in leased]

    def notify_queue(self) -> None:
        """Wake sleeping `Experimenter` workers when queue or unit availability changes."""
        with suppress(RuntimeError):
            asyncio.get_running_loop()
            self.workflow.subflow_tasks.create_task(self.broadcast_condition())

    async def broadcast_condition(self) -> None:
        """Notify all waiters on `self.condition`."""
        async with self.condition:
            self.condition.notify_all()

    def enqueue_experiment(
        self,
        exploration_id: str,
        *,
        evaluation_mode: EvaluationMode = "full",
    ) -> None:
        """Add `exploration_id` to the measurement queue (`#0` and `screen` probes prioritized)."""
        eid = exploration_id.strip()
        self.queued_modes[eid] = evaluation_mode
        event = self.item_events.setdefault(eid, asyncio.Event())
        event.clear()
        if eid not in self.fifo_queue and eid not in self.active_leases:
            if eid == BASELINE_ID or evaluation_mode == "screen":
                self.fifo_queue.appendleft(eid)
            else:
                self.fifo_queue.append(eid)
        self.notify_queue()

    async def wait_until_measured(self, exploration_id: str) -> None:
        """Sleep at 0 LLM tokens until `exploration_id` leaves `queued_for_experiment`/`experimenting`."""
        eid = exploration_id.strip()
        while not self.workflow.should_stop_execution():
            item = self.workflow.exploration_pool.get(eid)
            if item.status not in ("queued_for_experiment", "experimenting"):
                return
            event = self.item_events.setdefault(eid, asyncio.Event())
            await self.workflow.wait_for_first_signal(
                event.wait(),
                self.workflow.stop_requested.wait(),
                self.workflow.task.wait_for_stop(),
            )
            event.clear()

    def claim_units(
        self,
        exploration_id: str,
        *,
        owner: str,
        resource_ids: list[str] | None,
        note: str = "",
        experimenter_model: str | None = None,
    ) -> ActiveExperimentLease:
        """Atomically lease free hardware units onto `exploration_id` for `owner`."""
        eid = exploration_id.strip()
        if existing := self.active_leases.get(eid):
            if existing.owner == owner:
                return existing
            raise ValueError(f"Item `#{eid}` is already leased by `{existing.owner}`.")

        item = self.workflow.exploration_pool.get(eid)
        if item.status not in ("queued_for_experiment", "experimenting"):
            raise ValueError(f"Item `#{eid}` is `{item.status}`, not `queued_for_experiment`.")

        available = self.free_units()
        needed = max(1, min(int(item.required_units or 1), len(self.resource_units)))
        if resource_ids:
            requested = [u.strip() for u in resource_ids if u.strip()]
            busy = [u for u in requested if u not in available]
            if busy:
                raise ValueError(
                    f"Requested unit(s) {busy} are not currently free (free: {available})."
                )
            chosen_units = tuple(requested)
        else:
            if len(available) < needed:
                raise ValueError(
                    f"Need {needed} free unit(s) for `#{eid}`, only {len(available)} free."
                )
            chosen_units = tuple(available[:needed])

        if eid in self.fifo_queue:
            self.fifo_queue.remove(eid)
        mode = self.queued_modes.get(eid, "full")
        lease = ActiveExperimentLease(
            item_id=eid,
            owner=owner,
            units=chosen_units,
            evaluation_mode=mode,
            note=note,
        )
        self.active_leases[eid] = lease
        self.workflow.exploration_pool.update(
            eid,
            status="experimenting",
            experimenter_name=owner,
            experimenter_model=experimenter_model,
        )
        return lease

    def release_item_lease(self, exploration_id: str, *, requeue: bool = False) -> None:
        """Release any hardware units held by `exploration_id`."""
        eid = exploration_id.strip()
        self.active_leases.pop(eid, None)
        if requeue:
            with suppress(FileNotFoundError):
                item = self.workflow.exploration_pool.get(eid)
                if item.status == "experimenting":
                    self.workflow.exploration_pool.update(eid, status="queued_for_experiment")
                if eid not in self.fifo_queue:
                    self.fifo_queue.append(eid)
        self.notify_queue()

    def return_queued_item(
        self,
        exploration_id: str,
        *,
        reason: str,
        retire: bool = False,
    ) -> None:
        """Return a queued/active item back to `exploring` (or `retired`) and wake its Explorer."""
        eid = exploration_id.strip()
        self.active_leases.pop(eid, None)
        if eid in self.fifo_queue:
            self.fifo_queue.remove(eid)
        self.queued_modes.pop(eid, None)
        if retire:
            self.workflow.exploration_pool.update(
                eid,
                status="retired",
                branch_stop_reason=reason,
            )
        else:
            self.workflow.exploration_pool.update(
                eid,
                status="exploring",
                experiment_summary=f"Bounced before measurement: {reason}",
            )
        if ev := self.item_events.get(eid):
            ev.set()
        self.notify_queue()

    def publish_report_from_disk(
        self,
        exploration_id: str,
        *,
        experimenter_name: str,
        experimenter_model: str | None,
    ) -> ExperimentReportSubmission:
        """Validate `<item_dir>/experiment_report.json` + `.md`, update `ExplorationPool`, and free lease."""
        eid = exploration_id.strip()
        item = self.workflow.exploration_pool.get(eid)
        item_dir = self.workflow.exploration_pool.item_directory(eid, item.name)
        report_json = item_dir / EXPERIMENT_REPORT_FILENAME
        report_md = item_dir / EXPERIMENT_REPORT_MARKDOWN_FILENAME
        if not report_json.is_file():
            raise ValueError(f"Write `{report_json}` before calling `submit_experiment_report`.")
        if not report_md.is_file():
            raise ValueError(f"Write `{report_md}` before calling `submit_experiment_report`.")

        raw_payload = json.loads(report_json.read_text(encoding="utf-8"))
        submission = ExperimentReportSubmission.model_validate(raw_payload)
        if submission.exploration_id.strip() != eid:
            raise ValueError(
                f"`experiment_report.json` exploration_id {submission.exploration_id!r} mismatches {eid!r}."
            )
        report = submission.report_for(eid, report_markdown_path=report_md)
        ancestors_map = compute_ancestors_map(self.workflow.exploration_pool.list())
        local_roots = [item_dir, self.workflow.session_directory]
        if item.code_workspace_path and Path(item.code_workspace_path).is_dir():
            local_roots.append(Path(item.code_workspace_path).resolve())
        report.validate_measurements(
            ancestor_ids=ancestors_map.get(eid, frozenset()),
            local_roots=tuple(local_roots),
            relative_base=item_dir,
        )
        self.workflow.validate_experiment_report(item, report)

        verified_fp = (
            compute_workspace_fingerprint(Path(item.code_workspace_path))
            if item.code_workspace_path and Path(item.code_workspace_path).is_dir()
            else item.submitted_workspace_fingerprint
        )
        self.active_leases.pop(eid, None)
        if eid in self.fifo_queue:
            self.fifo_queue.remove(eid)
        self.queued_modes.pop(eid, None)

        self.workflow.exploration_pool.update(
            eid,
            {
                "status": "exploring",
                "experiment_result": str(report_json),
                "experiment_summary": submission.experiment_summary,
                "measurements": list(submission.measurements),
                "estimated_seconds": submission.estimated_seconds,
                "experimenter_name": experimenter_name,
                "experimenter_model": experimenter_model,
                "verified_workspace_fingerprint": verified_fp,
            },
            parent_entries=report.parent_record_entries(),
        )
        if ev := self.item_events.get(eid):
            ev.set()
        self.notify_queue()
        return submission

    def build_item_prompt_entry(self, eid: str) -> dict[str, Any]:
        """Build template dictionary for one queued or leased experiment item."""
        item = self.workflow.exploration_pool.get(eid)
        item_dir = self.workflow.exploration_pool.item_directory(eid, item.name)
        lease = self.active_leases.get(eid)
        return {
            "exploration_id": eid,
            "name": item.name,
            "exploration_item": item,
            "ancestor_ids": list(item.parent_exploration_ids),
            "code_workspace_path": item.code_workspace_path,
            "exploration_record_path": item_dir / item.exploration_record_path,
            "artifacts_directory": item_dir / ARTIFACTS_DIR_NAME,
            "report_path": item_dir / EXPERIMENT_REPORT_FILENAME,
            "report_markdown_path": item_dir / EXPERIMENT_REPORT_MARKDOWN_FILENAME,
            "leased_units": list(lease.units) if lease is not None else [],
            "units": list(lease.units) if lease is not None else [],
            "resource_grant": ", ".join(lease.units) if lease is not None else "menu_claim",
            "evaluation_mode": (
                lease.evaluation_mode if lease is not None else self.queued_modes.get(eid, "full")
            ),
            "requested_direction": False,
            "warm_free_units": self.free_units(),
            "coalescing_capacity": False,
            "resumed_interrupted": bool(lease and lease.note),
            "interrupted_note": lease.note if lease else "",
            "elapsed_seconds": 0,
            "pid": lease.pid if lease else None,
            "pid_running": is_pid_alive(lease.pid) if lease else False,
            "note": lease.note if lease else "",
            "experiment_commands": list(lease.experiment_commands) if lease else [],
            "estimated_seconds": lease.estimated_seconds if lease else None,
        }

    def snapshot_status_for_agent(self, agent_name: str) -> dict[str, object]:
        """Return structured status for `list_experiments` MCP tool calls."""
        queued_entries = []
        for eid in list(self.fifo_queue):
            with suppress(FileNotFoundError):
                entry = self.build_item_prompt_entry(eid)
                queued_entries.append(
                    {
                        "exploration_id": eid,
                        "name": entry["name"],
                        "required_units": entry["exploration_item"].required_units,
                        "code_workspace_path": str(entry["code_workspace_path"] or ""),
                        "exploration_record_path": str(entry["exploration_record_path"]),
                        "evaluation_mode": entry["evaluation_mode"],
                    }
                )
        active_entries = []
        for eid, lease in list(self.active_leases.items()):
            if lease.owner == agent_name or not lease.owner:
                with suppress(FileNotFoundError):
                    entry = self.build_item_prompt_entry(eid)
                    active_entries.append(
                        {
                            "exploration_id": eid,
                            "name": entry["name"],
                            "leased_units": list(lease.units),
                            "code_workspace_path": str(entry["code_workspace_path"] or ""),
                            "artifacts_directory": str(entry["artifacts_directory"]),
                            "exploration_record_path": str(entry["exploration_record_path"]),
                            "report_path": str(entry["report_path"]),
                            "report_markdown_path": str(entry["report_markdown_path"]),
                        }
                    )
        return {
            "free_resources": self.free_units(),
            "resource_inventory": dict(self.resource_units),
            "queued_items": queued_entries,
            "active_runs": active_entries,
        }

    async def run_experimenter_worker(
        self,
        worker_index: int,
        workspace_id: str,
    ) -> None:
        """Drive one `Experimenter` worker slot across `EXPERIMENTER_STATE_GRAPH`."""
        state = (
            ExperimenterStep.STUDY_ENVIRONMENT
            if (worker_index == 0 and not self.runbook_ready)
            else ExperimenterStep.AWAIT_QUEUE
        )
        agent: ExperimenterAgent | None = None

        while not self.workflow.should_stop_execution():
            max_exp = self.workflow.authorized_experimenter_slots()
            desired_workers = min(max_exp, max(1, len(self.resource_units)))
            my_leases = [
                eid
                for eid, lease in self.active_leases.items()
                if agent is not None and lease.owner == agent.agent_name
            ]
            if (
                worker_index >= desired_workers
                and not my_leases
                and state != ExperimenterStep.STUDY_ENVIRONMENT
            ):
                async with self.condition:
                    await self.workflow.wait_for_first_signal(
                        self.condition.wait(),
                        self.workflow.stop_requested.wait(),
                        self.workflow.task.wait_for_stop(),
                    )
                continue

            if state == ExperimenterStep.STUDY_ENVIRONMENT:
                if self.workflow.runbook_path.is_file():
                    self.runbook_ready = True
                if self.runbook_ready or self.study_in_progress:
                    state = ExperimenterStep.AWAIT_QUEUE
                    continue
                if (
                    self.workflow.reference_sessions
                    and not self.reference_adoption_resolved
                    and not self.workflow.has_baseline_item()
                ):
                    async with self.condition:
                        await self.workflow.wait_for_first_signal(
                            self.condition.wait(),
                            self.workflow.stop_requested.wait(),
                            self.workflow.task.wait_for_stop(),
                        )
                    continue
                self.study_in_progress = True
                try:
                    agent = await self.ensure_worker_agent(worker_index, workspace_id, agent)
                    rev = self.workflow.task.current_task
                    assert rev is not None
                    baseline_item = (
                        self.workflow.exploration_pool.get(BASELINE_ID)
                        if self.workflow.has_baseline_item()
                        else None
                    )
                    user_hdr = self.workflow.render_role_prompt(
                        "common/user.j2",
                        {
                            "viewer_workgroup": agent.workgroup.workgroup_name,
                            "viewer_member": agent.get_full_name(),
                        },
                    )
                    study_body = self.workflow.render_role_prompt(
                        "experimenter/study_framework.j2",
                        {
                            "task_file": rev.revision_file_path.resolve(),
                            "workspaces_directory": self.workflow.workspaces_directory,
                            "resource_units": dict(self.resource_units),
                            "free_units": self.free_units(),
                            "allocations": {},
                            "refresh_existing": self.workflow.runbook_path.is_file(),
                            "baseline_registered": baseline_item is not None,
                            "baseline_workspace_path": (
                                baseline_item.code_workspace_path
                                if baseline_item is not None
                                else None
                            ),
                            "baseline_experiment_spec": (
                                baseline_item.experiment_spec
                                if baseline_item is not None
                                else None
                            ),
                            "baseline_experiment_commands": (
                                list(baseline_item.experiment_commands)
                                if baseline_item is not None
                                else []
                            ),
                        },
                    )
                    # Support both structured `complete_environment_study` and unstructured runbook creation.
                    await agent.run_unstructured_turn(
                        merge_prompts([user_hdr, study_body]),
                        step="study_environment",
                    )
                    if self.workflow.runbook_path.is_file():
                        self.runbook_ready = True
                    else:
                        spec = EXPERIMENTER_STATE_GRAPH.get(ExperimenterStep.STUDY_ENVIRONMENT)
                        await agent.request_submission(
                            f"Write `{self.workflow.runbook_path}` and call `complete_environment_study` now.",
                            spec.expected_tool_calls(),
                        )
                        self.runbook_ready = self.workflow.runbook_path.is_file()
                    self.workflow.wake_explorers()
                    EXPERIMENTER_STATE_GRAPH.validate_transition(
                        state, ExperimenterStep.AWAIT_QUEUE
                    )
                    state = ExperimenterStep.AWAIT_QUEUE
                except (AgentKickedTurnError, AgentTransientTurnError):
                    await asyncio.sleep(0.5)
                except AgentQuotaExhaustedError as quota_err:
                    agent = await self.handle_experimenter_quota_failover(agent, quota_err)
                finally:
                    self.study_in_progress = False
                continue

            if state == ExperimenterStep.AWAIT_QUEUE:
                if worker_index > 0 and not self.runbook_ready:
                    await asyncio.sleep(0.2)
                    continue
                if my_leases:
                    EXPERIMENTER_STATE_GRAPH.validate_transition(
                        state, ExperimenterStep.CHECK_EXPERIMENTS
                    )
                    state = ExperimenterStep.CHECK_EXPERIMENTS
                    continue
                # Purge any stale queue items no longer in `queued_for_experiment`.
                while self.fifo_queue:
                    head = self.fifo_queue[0]
                    try:
                        if (
                            self.workflow.exploration_pool.get(head).status
                            == "queued_for_experiment"
                        ):
                            break
                    except FileNotFoundError:
                        pass
                    self.fifo_queue.popleft()

                has_claimable = bool(self.fifo_queue and self.free_units())
                has_inbox = bool(agent is not None and agent.inbox)
                if not has_claimable and not has_inbox:
                    async with self.condition:
                        await self.workflow.wait_for_first_signal(
                            self.condition.wait(),
                            self.workflow.stop_requested.wait(),
                            self.workflow.task.wait_for_stop(),
                        )
                    continue

                if has_inbox and not has_claimable and agent is not None:
                    rev = self.workflow.task.current_task
                    assert rev is not None
                    user_hdr = self.workflow.render_role_prompt(
                        "common/user.j2",
                        {
                            "viewer_workgroup": agent.workgroup.workgroup_name,
                            "viewer_member": agent.get_full_name(),
                        },
                    )
                    maint_body = self.workflow.render_role_prompt(
                        "experimenter/study_framework.j2",
                        {
                            "maintenance_mode": "inbox_request",
                            "task_file": rev.revision_file_path.resolve(),
                            "resource_units": dict(self.resource_units),
                            "free_units": self.free_units(),
                            "allocations": {
                                eid: list(lease.units) for eid, lease in self.active_leases.items()
                            },
                        },
                    )
                    with suppress(Exception):
                        await agent.run_unstructured_turn(
                            merge_prompts([user_hdr, maint_body]),
                            step="host_maintenance",
                        )
                    continue

                EXPERIMENTER_STATE_GRAPH.validate_transition(state, ExperimenterStep.RUN_EXPERIMENT)
                state = ExperimenterStep.RUN_EXPERIMENT
                continue

            agent = await self.ensure_worker_agent(worker_index, workspace_id, agent)
            rev = self.workflow.task.current_task
            assert rev is not None
            agent.settled_in_turn.clear()
            agent.tracked_in_turn.clear()
            user_hdr = self.workflow.render_role_prompt(
                "common/user.j2",
                {
                    "viewer_workgroup": agent.workgroup.workgroup_name,
                    "viewer_member": agent.get_full_name(),
                },
            )

            try:
                if state == ExperimenterStep.RUN_EXPERIMENT:
                    # Pre-lease `#0` directly onto available unit(s); use concurrent menu mode for `#1+`.
                    direct_id: str | None = None
                    if self.fifo_queue and self.fifo_queue[0] == BASELINE_ID and self.free_units():
                        with suppress(ValueError):
                            self.claim_units(
                                BASELINE_ID,
                                owner=agent.agent_name,
                                resource_ids=None,
                                experimenter_model=agent.agent_runtime.agent_config.model,
                            )
                            direct_id = BASELINE_ID
                            self.workflow.save_checkpoint()

                    menu_ids = [
                        eid
                        for eid in list(self.fifo_queue)
                        if self.workflow.exploration_pool.get(eid).status == "queued_for_experiment"
                    ]
                    if direct_id is None and not menu_ids:
                        state = ExperimenterStep.AWAIT_QUEUE
                        continue

                    common_ctx: dict[str, Any] = {
                        "task_file": rev.revision_file_path.resolve(),
                        "inventory": dict(self.resource_units),
                        "free_units": self.free_units(),
                        "allocations": {
                            eid: {"owner": lease.owner, "units": list(lease.units)}
                            for eid, lease in self.active_leases.items()
                        },
                        "active_experiments": [],
                        "peer_active_experiments": [],
                        "queued_experiments": menu_ids,
                        "comparison_catalog": self.workflow.comparison_catalog_summary(),
                        "tool": "submit_experiment_report",
                        "track_tool": "track_experiment",
                        "claim_tool": "claim_experiment",
                        "return_tool": "return_queued_experiment",
                    }
                    if direct_id is not None:
                        entry = self.build_item_prompt_entry(direct_id)
                        body = self.workflow.render_role_prompt(
                            "experimenter/run_experiment.j2",
                            {
                                **common_ctx,
                                **entry,
                                "menu_mode": False,
                                "batch_assignments": None,
                                "node_spend": None,
                            },
                            exploration_id=direct_id,
                        )
                    else:
                        body = self.workflow.render_role_prompt(
                            "experimenter/run_experiment.j2",
                            {
                                **common_ctx,
                                "menu_mode": True,
                                "menu_entries": [
                                    self.build_item_prompt_entry(eid) for eid in menu_ids
                                ],
                                "batch_assignments": None,
                            },
                        )

                    spec = EXPERIMENTER_STATE_GRAPH.get(ExperimenterStep.RUN_EXPERIMENT)
                    await agent.request_submission(
                        merge_prompts([user_hdr, body]),
                        ExpectedToolCalls(
                            step="run_experiment",
                            tools=spec.exit_tools,
                        ),
                        retry_prompt=(
                            "Settle or track your claimed/queued experiment via "
                            "`submit_experiment_report`, `track_experiment`, or `return_queued_experiment`."
                        ),
                    )
                else:
                    owned_ids = [
                        eid
                        for eid, lease in list(self.active_leases.items())
                        if lease.owner == agent.agent_name or not lease.owner
                    ]
                    if not owned_ids:
                        state = ExperimenterStep.AWAIT_QUEUE
                        continue
                    await self.wait_for_due_leases(owned_ids)
                    if self.workflow.should_stop_execution():
                        return
                    due_runs = [self.build_item_prompt_entry(eid) for eid in owned_ids if eid in self.active_leases]
                    if not due_runs:
                        state = ExperimenterStep.AWAIT_QUEUE
                        continue
                    your_resources = {
                        uid: self.resource_units.get(uid, "")
                        for eid in owned_ids
                        for uid in self.active_leases[eid].units
                    }
                    peer_active = [
                        self.build_item_prompt_entry(eid)
                        for eid, lease in self.active_leases.items()
                        if lease.owner and lease.owner != agent.agent_name
                    ]
                    body = self.workflow.render_role_prompt(
                        "experimenter/check_experiments.j2",
                        {
                            "task_file": rev.revision_file_path.resolve(),
                            "your_resources": your_resources,
                            "free_units": self.free_units(),
                            "allocations": {
                                eid: {"owner": lease.owner, "units": list(lease.units)}
                                for eid, lease in self.active_leases.items()
                            },
                            "due_runs": due_runs,
                            "other_active_runs": [],
                            "peer_active_experiments": peer_active,
                            "queued_experiments": list(self.fifo_queue),
                            "comparison_catalog": self.workflow.comparison_catalog_summary(),
                            "tool": "submit_experiment_report",
                            "track_tool": "track_experiment",
                            "return_tool": "return_queued_experiment",
                        },
                    )
                    spec = EXPERIMENTER_STATE_GRAPH.get(ExperimenterStep.CHECK_EXPERIMENTS)
                    await agent.request_submission(
                        merge_prompts([user_hdr, body]),
                        ExpectedToolCalls(
                            step="check_experiments",
                            tools=spec.exit_tools,
                        ),
                        retry_prompt=(
                            "Call `submit_experiment_report`, `track_experiment`, or "
                            "`return_queued_experiment` for your tracked run(s)."
                        ),
                    )

                still_owned = [
                    eid
                    for eid, lease in self.active_leases.items()
                    if lease.owner == agent.agent_name
                ]
                next_state = (
                    ExperimenterStep.CHECK_EXPERIMENTS
                    if still_owned
                    else ExperimenterStep.AWAIT_QUEUE
                )
                EXPERIMENTER_STATE_GRAPH.validate_transition(state, next_state)
                state = next_state
                if not still_owned:
                    await agent.rotate_conversation_if_needed()
            except AgentKickedTurnError:
                for eid in [
                    k
                    for k, lease in list(self.active_leases.items())
                    if lease.owner == agent.agent_name
                ]:
                    self.release_item_lease(eid, requeue=True)
                state = ExperimenterStep.AWAIT_QUEUE
            except AgentTransientTurnError:
                await asyncio.sleep(1.0)
            except AgentQuotaExhaustedError as quota_err:
                agent = await self.handle_experimenter_quota_failover(agent, quota_err)
                state = ExperimenterStep.AWAIT_QUEUE

    async def wait_for_due_leases(self, owned_ids: list[str]) -> None:
        """Sleep at 0 LLM tokens until `check_after_seconds` elapses, a local tracked PID exits, or shutdown."""
        wait_seconds = max(
            1.0,
            min(
                (
                    self.active_leases[eid].check_after_seconds
                    for eid in owned_ids
                    if eid in self.active_leases
                ),
                default=1.0,
            ),
        )
        loop = asyncio.get_running_loop()
        deadline = loop.time() + wait_seconds
        while not self.workflow.should_stop_execution():
            if any(
                (lease := self.active_leases.get(eid)) is not None
                and lease.pid is not None
                and not is_pid_alive(lease.pid)
                for eid in owned_ids
            ):
                return
            remaining = deadline - loop.time()
            if remaining <= 0:
                return
            await asyncio.sleep(min(0.5, remaining))

    async def ensure_worker_agent(
        self,
        worker_index: int,
        workspace_id: str,
        current: ExperimenterAgent | None,
    ) -> ExperimenterAgent:
        """Return a live quota-eligible `ExperimenterAgent` for `worker_index`."""
        group = self.workflow.workgroups.ensure(EXPERIMENTERS_WORKGROUP_NAME)
        await group.reactivate_members(self.workflow)
        if current is not None and current.state not in (AgentState.RETIRED, AgentState.FAILED):
            return current
        saved_name = (
            self.saved_agent_names[worker_index]
            if worker_index < len(self.saved_agent_names)
            else None
        )
        created = await self.workflow.agent_scheduler.create_agent(
            agent_class=ExperimenterAgent,
            workgroup=group,
            workflow=self.workflow,
            workspace_id=workspace_id,
            is_entry_agent=False,
            saved_agent_name=saved_name,
        )
        if created.agent_name not in self.saved_agent_names:
            self.saved_agent_names.append(created.agent_name)
        self.workflow.save_checkpoint()
        return created

    async def handle_experimenter_quota_failover(
        self,
        agent: ExperimenterAgent | None,
        error: AgentQuotaExhaustedError,
    ) -> None:
        """Fail over an exhausted `ExperimenterAgent`, releasing its in-flight leases for requeue."""
        if agent is not None:
            for eid in [
                k
                for k, lease in list(self.active_leases.items())
                if lease.owner == agent.agent_name
            ]:
                self.release_item_lease(eid, requeue=True)
            await self.workflow.agent_scheduler.report_quota_exhausted(agent, reason=str(error))
            await agent.workgroup.discard_member(agent)
        if not self.workflow.agent_scheduler.has_healthy_quota((ExperimenterAgent,)):
            raise error
        return None
