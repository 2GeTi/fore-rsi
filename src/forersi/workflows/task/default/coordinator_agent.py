# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Coordinator role agent (`CoordinatorAgent`) and task-intake MCP tools for `task-default`."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, ValidationError

from forersi.config import AgentConfig
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.evaluation.report import (
    EXPERIMENT_REPORT_FILENAME,
    EXPERIMENT_REPORT_MARKDOWN_FILENAME,
    ExperimentReportSubmission,
)
from forersi.workflow_runtimes.exploration_pool.coordinator import BaseCoordinatorAgent
from forersi.workflow_runtimes.exploration_pool.operator_intent import record_operator_intent
from forersi.workflow_runtimes.exploration_pool.task_submission import (
    SubmissionFileInput,
    TaskSubmissionInput,
    commit_coordinator_task_submission,
    resolve_coordinator_task_submission,
)
from forersi.workflow_runtimes.workgroup import Workgroup

if TYPE_CHECKING:
    from .workflow import TaskDefaultWorkflow

__all__ = [
    "CoordinatorAgent",
]

_DOMAIN_TOOL_ERRORS = (ValidationError, ValueError, OSError, RuntimeError)


class RoleQuotaTarget(BaseModel):
    """Target concurrency quota for one team role adjusted via `CoordinatorAgent.rebalance_team_quotas`."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["Explorer", "Experimenter", "Checker", "Watchdog", "Knowledge"] = Field(
        description="Team role whose concurrency quota should be adjusted."
    )
    quota: NonNegativeInt = Field(
        description=(
            "Target concurrency quota (`>= 1` for required roles `Explorer` and `Checker`)."
        )
    )


class CoordinatorAgent(BaseCoordinatorAgent):
    """Task-requirements author and zero-blocking read-only `GlobalSituationSnapshot` interface."""

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: TaskDefaultWorkflow,
    ) -> None:
        super().__init__(
            agent_name,
            workgroup,
            agent_config,
            workflow=workflow,
            coordinator_tools=(
                self.submit_task,
                self.rebalance_team_quotas,
                self.request_exploration_direction,
                self.relay_experiment_result,
            ),
        )

    async def submit_task(
        self,
        task_submission: TaskSubmissionInput = None,
        submission_file: SubmissionFileInput = None,
        *,
        flush_knowledge_curation: bool = False,
        knowledge_scout_focus: str | None = None,
        workflow: TaskDefaultWorkflow,
    ) -> dict[str, object]:
        """Publish or revise the task declaration via `task_submission` or `submission_file`, persisting `shared/operator_intent.md`.

        Called by the Coordinator MCP server on initial task intake or live task revisions.
        Validates allowed/required team roles, commits the revision to `workflow.task`, activates
        or updates worker pools, and applies any knowledge-curation directive. Raises `ToolError`
        without mutating live pools if role declarations are invalid.
        """
        resolved_submission = resolve_coordinator_task_submission(
            task_submission,
            submission_file,
            session_directory=workflow.session_directory,
        )
        roles = resolved_submission.agent_team.roles
        if CoordinatorAgent.role_name in roles:
            raise ToolError(
                "Omit `Coordinator` from `agent_team.roles` (Coordinator uses the entry `--harness`/`--model`)."
            )
        allowed = {*workflow.agent_roles, *workflow.companion_role_names} - {
            CoordinatorAgent.role_name
        }
        unknown = sorted(set(roles) - allowed)
        if unknown:
            raise ToolError(f"Unknown role(s) {unknown}; allowed roles: {sorted(allowed)}.")
        effective_roles = workflow.effective_team_roles(roles)
        for req_role in workflow.required_team_role_names:
            if not any(a.quota != 0 for a in effective_roles.get(req_role, ())):
                raise ToolError(f"`agent_team.roles.{req_role}` must allocate quota >= 1.")

        previous, revision = await commit_coordinator_task_submission(
            workflow,
            resolved_submission,
            effective_roles,
        )
        await workflow.activate_from_coordinator()
        if previous is not None:
            await workflow.on_coordinator_task_revised(previous, revision)
        return {
            "revision_number": revision.revision_number,
            "operator_intent_path": str(
                (workflow.session_directory / "shared" / "operator_intent.md").resolve()
            ),
            **workflow.apply_coordinator_knowledge_curation_directive(
                reason=f"coordinator_revision_{revision.revision_number}",
                flush_knowledge_curation=flush_knowledge_curation,
                knowledge_scout_focus=knowledge_scout_focus,
            ),
        }

    async def rebalance_team_quotas(
        self,
        role_quotas: list[RoleQuotaTarget],
        reason: str,
        *,
        operator_override: bool = False,
        workflow: TaskDefaultWorkflow,
    ) -> dict[str, object]:
        """Rebalance `Explorer`, `Experimenter`, or `Checker` concurrency quotas without interrupting active turns.

        Called by the Coordinator MCP server after `#0` lands or on stage transitions based on
        live physical supply-demand ratios in `Team queueing & supply-demand ledger`
        (`t_explore / t_eval`, hardware utilization, `queued / free_units`, `pending_check_count`,
        0-token contract state, and Explorer wait share). Enforces physical-cycle hysteresis
        cooldown (`max(t_explore, t_eval, 60s)`) and graceful draining on shrink so in-flight
        exploration nodes and active hardware leases finish with intact KV context. Pass
        `operator_override=True` only when the human operator explicitly requested an immediate
        concurrency change in chat.
        """
        quota_map: dict[str, int] = {str(entry.role): int(entry.quota) for entry in role_quotas}
        return await workflow.apply_coordinator_team_ratio_rebalance(
            quota_map,
            reason=reason,
            operator_override=operator_override,
        )

    async def request_exploration_direction(
        self,
        direction: str,
        suggested_parallel_explorers: int | None = None,
        *,
        workflow: TaskDefaultWorkflow,
    ) -> dict[str, object]:
        """Queue an explicit user/Coordinator strategic direction for autonomous Explorer pickup.

        Called by the Coordinator MCP server when steering future exploration tracks. Persists the
        request to `checkpoint.requested_directions` and `shared/operator_intent.md`, then wakes
        idle `SELECT_DIRECTION` Explorer slots without interrupting active coding or benchmarks.
        """
        cleaned = direction.strip()
        if not cleaned:
            raise ToolError("`direction` must be non-empty.")
        already_claimed = any(
            s.active_item_id is None and s.suggested_direction == cleaned
            for s in workflow.explorers.slots
        )
        if not already_claimed and cleaned not in workflow.checkpoint.requested_directions:
            workflow.checkpoint.requested_directions.append(cleaned)
        if suggested_parallel_explorers is not None and suggested_parallel_explorers >= 1:
            workflow.checkpoint.suggested_orthogonal_tracks = int(suggested_parallel_explorers)
        record_operator_intent(
            workflow.session_directory,
            source="User direction request (`Coordinator`)",
            note=cleaned,
        )
        intent_path = (workflow.session_directory / "shared" / "operator_intent.md").resolve()
        relayed = workflow.notify_operator_direction_queued(
            f"New direction recorded in `{intent_path}`: {cleaned}",
            sender=self.get_full_name(),
        )
        return {
            "queued_direction": cleaned,
            "pending_count": len(workflow.checkpoint.requested_directions),
            "relayed_to": relayed,
        }

    async def relay_experiment_result(
        self,
        exploration_id: str,
        report_submission: ExperimentReportSubmission,
        report_markdown: str | None = None,
        *,
        workflow: TaskDefaultWorkflow,
    ) -> dict[str, object]:
        """Relay an externally executed `ExperimentReportSubmission` when `Experimenter` is omitted.

        Called by the Coordinator MCP server in sessions without a dedicated `Experimenter`.
        Writes `experiment_report.json` (and optional `experiment_report.md`) into the exploration
        item directory and settles measurements via `publish_report_from_disk_async`, converting
        domain validation/I/O errors into `ToolError`.
        """
        item = workflow.exploration_pool.get(exploration_id.strip())
        eid = item.exploration_id or exploration_id.strip()
        item_dir = workflow.exploration_pool.item_directory(eid, item.name)
        if report_markdown and report_markdown.strip():
            write_private_text(
                item_dir / EXPERIMENT_REPORT_MARKDOWN_FILENAME,
                report_markdown.strip() + "\n",
            )
        write_private_text(
            item_dir / EXPERIMENT_REPORT_FILENAME,
            report_submission.model_dump_json(indent=2) + "\n",
        )
        try:
            await workflow.experiments.reports.publish_report_from_disk_async(
                eid,
                experimenter_name="coordinator",
                experimenter_model=self.agent_runtime.agent_config.model,
            )
        except _DOMAIN_TOOL_ERRORS as error:
            raise ToolError(str(error)) from error
        return {"settled_experiment_id": eid}
