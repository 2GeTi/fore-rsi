# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Role agents (`CoordinatorAgent`, `ExplorerAgent`, `ExperimenterAgent`) and step-gated MCP tools."""

from __future__ import annotations

import shutil
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from mcp.server.mcpserver.exceptions import ToolError

from forersi.agent_runtimes.tool_mcp import register_agent_tool
from forersi.config import AgentConfig
from forersi.reporting import BASELINE_ID
from forersi.utils.paths import write_private_text
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.experiment_report import (
    EXPERIMENT_REPORT_FILENAME,
    EXPERIMENT_REPORT_MARKDOWN_FILENAME,
    ExperimentReportSubmission,
    MetricTarget,
)
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationSubmission,
)
from forersi.workflow_runtimes.shared_docs import SharedVisibilityScope
from forersi.workflow_runtimes.task import TaskSubmission
from forersi.workflow_runtimes.task_pool_workflow import (
    BaseCoordinatorAgent,
    commit_coordinator_task_submission,
    record_operator_intent,
    resume_pool_workflow,
    stop_pool_workflow,
)
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflow_runtimes.workspace_patches import resolve_parent_checkout_source
from forersi.workflow_runtimes.workspace_provisioning import (
    compute_workspace_fingerprint,
    provision_workspace_checkout,
)
from forersi.workflows.sidecar.checker.checker import KnowledgeNoteProposal

from .checkpoint import EvaluationMode, NextAction, TargetProfileStudyMode
from .reference_adoption import (
    ReferenceAdoptionSubmission,
    ReferenceNodeSelection,
    commit_reference_adoption,
    format_adoption_plan_for_review,
    plan_reference_adoption,
)
from .state_machine import ExplorerSlot, ExplorerStep, PendingConclusionSubmission

if TYPE_CHECKING:
    from .workflow import TaskDefaultWorkflow

__all__ = [
    "CoordinatorAgent",
    "ExperimenterAgent",
    "ExplorerAgent",
]


def slugify_workspace_label(name: str) -> str:
    """Convert an exploration `name` into a clean filesystem directory suffix."""
    chars = [ch if ch.isalnum() else "-" for ch in name.strip()]
    collapsed = "-".join(part for part in "".join(chars).split("-") if part)
    return (collapsed[:48] or "node").strip("-")


async def send_scoped_team_message(
    sender: BaseAgent,
    workflow: TaskDefaultWorkflow,
    *,
    scope: SharedVisibilityScope,
    message: str,
    target: str | None = None,
) -> dict[str, object]:
    """Persist and deliver a concise Stigmergy team message across `workgroup`, `global`, or `member`."""
    cleaned = message.strip()
    if not cleaned:
        raise ToolError("`message` must be non-empty.")
    resolved_target = (
        sender.workgroup.workgroup_name
        if scope == "workgroup" and not (target and target.strip())
        else (target.strip() if target else None)
    )
    workflow.shared_docs.append_message(
        sender=sender.get_full_name(),
        scope=scope,
        audience=resolved_target or "global",
        message=cleaned,
    )
    delivered: list[str] = []
    for member in (
        *workflow.agent_scheduler.active_agents,
        *workflow.agent_scheduler.dormant_agents,
    ):
        if member is sender or member.role_name in ("Coordinator", "Checker"):
            continue
        matches = (
            scope == "global"
            or (scope == "workgroup" and member.workgroup.workgroup_name == resolved_target)
            or (
                scope == "member" and resolved_target in (member.get_full_name(), member.agent_name)
            )
        )
        if matches:
            member.add_to_inbox(cleaned, sender=sender.get_full_name())
            delivered.append(member.get_full_name())
    return {"posted": True, "scope": scope, "delivered_to": delivered}


class CoordinatorAgent(BaseCoordinatorAgent):
    """Global-charter author and zero-blocking read-only `GlobalSituationSnapshot` interface."""

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: TaskDefaultWorkflow,
    ) -> None:
        async def submit_task(
            task_submission: TaskSubmission,
            *,
            workflow: TaskDefaultWorkflow,
        ) -> dict[str, object]:
            """Publish or revise the task declaration and persist `shared/operator_intent.md`."""
            roles = task_submission.agent_team.roles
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
                task_submission,
                effective_roles,
            )
            charter_body = "\n".join(
                [
                    *task_submission.task_comments,
                    f"Stop conditions: {list(task_submission.constraints.stop_conditions)}",
                    f"Invariants: {dict(task_submission.constraints.common_constraints)}",
                ]
            )
            record_operator_intent(
                workflow.session_directory,
                source=f"Coordinator expanded task charter (revision #{revision.revision_number})",
                note=task_submission.goal,
                interpreted_intent=charter_body,
            )
            await workflow.activate_from_coordinator()
            if previous is not None:
                await workflow.on_coordinator_task_revised(previous, revision)
            return {
                "revision_number": revision.revision_number,
                "operator_intent_path": str(
                    (workflow.session_directory / "shared" / "operator_intent.md").resolve()
                ),
            }

        async def request_exploration_direction(
            direction: str,
            suggested_parallel_explorers: int | None = None,
            *,
            workflow: TaskDefaultWorkflow,
        ) -> dict[str, object]:
            """Queue an explicit user/Coordinator strategic direction for autonomous Explorer pickup."""
            cleaned = direction.strip()
            if not cleaned:
                raise ToolError("`direction` must be non-empty.")
            if cleaned not in workflow.checkpoint.requested_directions:
                workflow.checkpoint.requested_directions.append(cleaned)
            if suggested_parallel_explorers is not None and suggested_parallel_explorers >= 1:
                workflow.checkpoint.suggested_orthogonal_tracks = int(suggested_parallel_explorers)
            record_operator_intent(
                workflow.session_directory,
                source="Operator direction request (`Coordinator`)",
                note=cleaned,
            )
            workflow.save_checkpoint()
            workflow.wake_explorers()
            return {
                "queued_direction": cleaned,
                "pending_count": len(workflow.checkpoint.requested_directions),
            }

        async def relay_experiment_result(
            exploration_id: str,
            report_submission: ExperimentReportSubmission,
            report_markdown: str | None = None,
            *,
            workflow: TaskDefaultWorkflow,
        ) -> dict[str, object]:
            """Relay an externally executed `ExperimentReportSubmission` when `Experimenter` is omitted."""
            item = workflow.exploration_pool.get(exploration_id.strip())
            eid = item.exploration_id or exploration_id.strip()
            item_dir = workflow.exploration_pool.item_directory(eid, item.name)
            write_private_text(
                item_dir / EXPERIMENT_REPORT_MARKDOWN_FILENAME,
                (report_markdown or report_submission.experiment_summary).strip() + "\n",
            )
            write_private_text(
                item_dir / EXPERIMENT_REPORT_FILENAME,
                report_submission.model_dump_json(indent=2) + "\n",
            )
            workflow.experiments.publish_report_from_disk(
                eid,
                experimenter_name="coordinator",
                experimenter_model=self.agent_runtime.agent_config.model,
            )
            return {"settled_experiment_id": eid}

        async def confirm_experiment_cleanup(
            exploration_id: str,
            *,
            workflow: TaskDefaultWorkflow,
        ) -> dict[str, object]:
            """Release any interrupted hardware lease held by `exploration_id`."""
            workflow.experiments.release_item_lease(exploration_id.strip())
            workflow.save_checkpoint()
            return {"released_exploration_id": exploration_id.strip()}

        async def resume_workflow(*, workflow: TaskDefaultWorkflow) -> dict[str, int]:
            """Resume a paused `TaskDefaultWorkflow` session."""
            rev = await resume_pool_workflow(workflow)
            await workflow.activate_from_coordinator()
            workflow.wake_explorers()
            workflow.experiments.notify_queue()
            return {"resumed_revision_number": rev.revision_number}

        async def stop_workflow(
            reason: str,
            finish_task: bool = False,
            *,
            workflow: TaskDefaultWorkflow,
        ) -> dict[str, object]:
            """Pause (`finish_task=False`) or conclude (`finish_task=True`) the active session."""
            return stop_pool_workflow(workflow, reason, finish_task=finish_task)

        super().__init__(
            agent_name,
            workgroup,
            agent_config,
            workflow=workflow,
            coordinator_tools=(
                submit_task,
                request_exploration_direction,
                relay_experiment_result,
                confirm_experiment_cleanup,
                resume_workflow,
                stop_workflow,
            ),
        )


class ExplorerAgent(BaseAgent):
    """Stateful research and engineering worker driven by `EXPLORER_STATE_GRAPH`."""

    role_name = "Explorer"

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: TaskDefaultWorkflow,
    ) -> None:
        self.workflow = workflow
        self.bound_slot: ExplorerSlot | None = None
        self.record_draft_path: Path | None = None
        self.spec_draft_path: Path | None = None
        self.step_next_state: ExplorerStep | None = None

        tools = [
            register_agent_tool(self.complete_primary_study),
            register_agent_tool(self.submit_reference_adoption),
            register_agent_tool(self.submit_exploration_item),
            register_agent_tool(self.request_primary_study),
            register_agent_tool(self.report_no_viable_direction),
            register_agent_tool(self.announce_exploration_focus),
            register_agent_tool(self.submit_exploration_update),
            register_agent_tool(self.switch_primary_parent),
            register_agent_tool(self.submit_next_action),
            register_agent_tool(self.send_team_message),
            *workflow.extra_role_tools(self),
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.refresh_system_prompt()

    def refresh_system_prompt(self, *, exploration_id: str | None = None) -> None:
        """Render `common/system.j2` + `explorer/system.j2` across active/node-pinned overlays."""
        prompt = merge_prompts(
            [
                self.workflow.render_role_prompt("common/system.j2", exploration_id=exploration_id),
                self.workflow.render_role_prompt(
                    "explorer/system.j2",
                    {"role_name": self.role_name},
                    exploration_id=exploration_id,
                ),
            ]
        )
        self.update_system_prompt(prompt)

    def handoff_state_lines(self) -> tuple[str, ...]:
        """Surface active slot step, node checkout, record, and artifacts on Turn-1 boundary rotation cards."""
        slot = self.bound_slot
        if slot is None:
            return ()
        lines = [
            f"- Slot #{slot.slot_index}: next_step=`{slot.state}`, active_item=`{slot.active_item_id or 'none'}`"
        ]
        if slot.active_item_id:
            with suppress(FileNotFoundError):
                item = self.workflow.exploration_pool.get(slot.active_item_id)
                item_dir = self.workflow.exploration_pool.item_directory(
                    slot.active_item_id, item.name
                )
                lines.append(
                    f"- Active node `#{slot.active_item_id}` (`{item.name}`, status=`{item.status}`, "
                    f"parents={list(item.parent_exploration_ids)}): workspace=`{item.code_workspace_path}`, "
                    f"record=`{item_dir / item.exploration_record_path}`, artifacts=`{item_dir / 'artifacts'}`"
                )
        if slot.feedback:
            lines.append(f"- Pending step feedback: {slot.feedback[:400]}")
        return tuple(lines)

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Expose the active node ID bound to this Explorer for `agent_states.json`, usage, and `InFlightPulseMonitor`."""
        if self.bound_slot is not None and self.bound_slot.active_item_id:
            return (self.bound_slot.active_item_id,)
        return ()

    def read_draft_text(self, draft_path: Path | None) -> str:
        """Read and strip text written to a temporary step draft path if present."""
        if draft_path is None or not draft_path.is_file():
            return ""
        with suppress(OSError):
            return draft_path.read_text(encoding="utf-8").strip()
        return ""

    async def send_team_message(
        self,
        scope: SharedVisibilityScope,
        message: str,
        target: str | None = None,
    ) -> dict[str, object]:
        """Broadcast or direct a concise factual finding to teammates."""
        return await send_scoped_team_message(
            self,
            self.workflow,
            scope=scope,
            message=message,
            target=target,
        )

    async def announce_exploration_focus(self, focus: str) -> dict[str, object]:
        """Publish a short 1-line live direction focus for `report.md` and `Work progress`."""
        cleaned = " ".join(focus.split())[:140]
        if self.bound_slot is not None and cleaned:
            self.bound_slot.live_focus = cleaned
        return {"focus": cleaned}

    async def complete_primary_study(
        self,
        study_mode: TargetProfileStudyMode = "cold_start",
        orthogonal_parallel_tracks: int | None = None,
        summary: str = "",
    ) -> dict[str, object]:
        """Complete `STUDY_PRIMARY` after writing or calibrating `shared/target_profile.md`."""
        self.require_tool_submission("complete_primary_study")
        if not self.workflow.target_profile_path.is_file():
            raise ToolError(
                f"Write `{self.workflow.target_profile_path}` on disk before calling `complete_primary_study`."
            )
        if study_mode == "calibrate_baseline":
            self.workflow.checkpoint.target_profile_baseline_calibrated = True
        elif study_mode == "restudy_impasse":
            self.workflow.checkpoint.impasse_restudy_pending = False
        if orthogonal_parallel_tracks is not None and orthogonal_parallel_tracks >= 1:
            self.workflow.checkpoint.suggested_orthogonal_tracks = int(orthogonal_parallel_tracks)

        has_baseline = self.workflow.has_baseline_item()
        if not has_baseline and self.workflow.reference_sessions:
            self.step_next_state = ExplorerStep.ADOPT_REFERENCE
            if self.bound_slot is not None:
                self.workflow.explorers.baseline_claim_owner_slot = self.bound_slot.slot_index
        elif not has_baseline:
            self.step_next_state = ExplorerStep.PREPARE_BASELINE
            if self.bound_slot is not None:
                self.workflow.explorers.baseline_claim_owner_slot = self.bound_slot.slot_index
        else:
            self.step_next_state = ExplorerStep.SELECT_DIRECTION
            self.workflow.wake_explorers()
        return {
            "completed_study_mode": study_mode,
            "next_step": str(self.step_next_state),
            "summary": summary.strip(),
        }

    async def request_primary_study(self, knowledge_gap: str) -> dict[str, object]:
        """Self-select transition from `SELECT_DIRECTION` into `STUDY_PRIMARY` to fill a primary-source gap."""
        self.require_tool_submission("request_primary_study")
        cleaned = knowledge_gap.strip()
        if not cleaned:
            raise ToolError("`knowledge_gap` must describe what primary paper or repo to study.")
        if self.bound_slot is not None:
            self.bound_slot.study_mode = "self_requested"
            self.bound_slot.feedback = cleaned
        self.step_next_state = ExplorerStep.STUDY_PRIMARY
        return {"next_step": str(ExplorerStep.STUDY_PRIMARY), "knowledge_gap": cleaned}

    async def report_no_viable_direction(self, reason: str) -> dict[str, object]:
        """Park this Explorer slot at 0 tokens until the frontier or requested directions change."""
        self.require_tool_submission("report_no_viable_direction")
        if self.bound_slot is not None:
            self.bound_slot.no_viable_direction_parked = True
            self.bound_slot.live_focus = None
        self.step_next_state = ExplorerStep.SELECT_DIRECTION
        return {"parked": True, "reason": reason.strip()}

    async def submit_reference_adoption(
        self,
        nodes: list[ReferenceNodeSelection],
        rationale: str,
        knowledge_sessions: list[str] | None = None,
    ) -> dict[str, object]:
        """Adopt verified `--reference` frontier nodes after blind `Checker` verification."""
        self.require_tool_submission("submit_reference_adoption")
        if self.workflow.has_baseline_item():
            raise ToolError(
                "Baseline `#0` already exists; `--reference` adoption runs only on an empty pool."
            )
        try:
            submission = ReferenceAdoptionSubmission(
                nodes=nodes,
                knowledge_sessions=knowledge_sessions or [],
                rationale=rationale,
            )
            plan = plan_reference_adoption(submission, workflow=self.workflow)
        except Exception as error:
            raise ToolError(str(error)) from error

        plan_text = format_adoption_plan_for_review(plan)
        (
            approved,
            checker_reason,
            checker_name,
            checker_model,
        ) = await self.workflow.checker_sidecar.review_reference_adoption(self, plan_text)
        if not approved:
            raise ToolError(f"Blind Checker rejected `--reference` adoption: {checker_reason}")

        committed_ids = commit_reference_adoption(
            plan,
            workflow=self.workflow,
            workgroup_name=self.workgroup.workgroup_name,
            explorer_name=self.agent_name,
            checker_name=checker_name,
            checker_reason=checker_reason,
            checker_model=checker_model,
        )
        self.workflow.experiments.reference_adoption_resolved = True
        if self.workflow.runbook_path.is_file():
            self.workflow.experiments.runbook_ready = True
        self.workflow.experiments.notify_queue()
        if committed_ids:
            self.workflow.checkpoint.baseline_settled = True
            if self.workflow.target_profile_path.is_file():
                self.workflow.checkpoint.target_profile_baseline_calibrated = True
            self.step_next_state = ExplorerStep.SELECT_DIRECTION
            self.workflow.wake_explorers()
        else:
            self.step_next_state = ExplorerStep.PREPARE_BASELINE
        return {"adopted_ids": committed_ids, "checker": checker_name}

    async def submit_exploration_item(
        self,
        name: str,
        description: str,
        parent_exploration_ids: list[str] | None = None,
        code_workspace_path: str | None = None,
        required_units: int = 1,
        target_metrics: list[MetricTarget] | None = None,
        primary_parent_id: str | None = None,
        orthogonal_parallel_tracks: int | None = None,
    ) -> dict[str, object]:
        """Register `#0` baseline (`PREPARE_BASELINE`) or a new candidate `#k` (`SELECT_DIRECTION`)."""
        self.require_tool_submission("submit_exploration_item")
        slot = self.bound_slot
        assert slot is not None
        is_baseline = not self.workflow.has_baseline_item()
        parents = (
            []
            if is_baseline
            else [p.strip() for p in (parent_exploration_ids or ["0"]) if p.strip()]
        )
        if not is_baseline and not parents:
            parents = [BASELINE_ID]

        record_md = self.read_draft_text(self.record_draft_path) or description.strip()
        spec_md = self.read_draft_text(self.spec_draft_path) or None

        try:
            sub = ExplorationSubmission(
                name=name.strip(),
                description=description.strip(),
                parent_exploration_ids=parents,
                code_workspace_path=code_workspace_path,
                required_units=max(1, int(required_units)),
                target_metrics=target_metrics or [],
            )
            if not is_baseline:
                self.workflow.validate_direction_submission(sub, record_md)
        except Exception as error:
            raise ToolError(str(error)) from error

        rev = self.workflow.task.current_task
        rev_num = rev.revision_number if rev is not None else 1

        if is_baseline:
            if not code_workspace_path or not Path(code_workspace_path).expanduser().is_dir():
                raise ToolError(
                    f"Create `#0` workspace under `{self.workflow.workspaces_directory}/0-<name>` "
                    "and pass its path in `code_workspace_path`."
                )
            ws_path = Path(code_workspace_path).expanduser().resolve()
            fp = compute_workspace_fingerprint(ws_path)
            has_eval = spec_md is not None or bool(sub.target_metrics)
            initial_status = (
                "queued_for_experiment"
                if (has_eval and self.workflow.has_team_experimenter())
                else "exploring"
            )
            eid = self.workflow.exploration_pool.add(
                ExplorationItem(
                    name=sub.name,
                    description=sub.description,
                    parent_exploration_ids=[],
                    code_workspace_path=str(ws_path),
                    experiment_spec=spec_md,
                    required_units=sub.required_units,
                    target_metrics=sub.target_metrics,
                    status=initial_status,
                    workgroup_name=self.workgroup.workgroup_name,
                    explorer_name=self.agent_name,
                    explorer_model=self.agent_runtime.agent_config.model,
                    workflow_source=self.workflow.active_workflow_source(),
                    submitted_workspace_fingerprint=fp,
                ),
                task_revision_number=rev_num,
                record_entry=record_md,
            )
            item = self.workflow.exploration_pool.get(eid)
            self.workflow.validate_exploration_submission(
                item,
                record_markdown=record_md,
                experiment_spec=spec_md,
                evaluation_mode="full",
            )
            slot.active_item_id = eid
            slot.prose_fix_used = False
            slot.live_focus = None
            self.workflow.experiments.reference_adoption_resolved = True
            if initial_status == "queued_for_experiment":
                self.workflow.experiments.enqueue_experiment(eid, evaluation_mode="full")
                self.step_next_state = ExplorerStep.AWAIT_EXPERIMENT
            else:
                self.workflow.experiments.notify_queue()
                self.step_next_state = ExplorerStep.CONCLUDE_EXPLORATION
            return {"exploration_id": eid, "status": initial_status}

        chosen_parent = (
            primary_parent_id.strip()
            if (primary_parent_id and primary_parent_id.strip() in parents)
            else parents[0]
        )
        parent_source = resolve_parent_checkout_source(
            self.workflow.exploration_pool,
            chosen_parent,
        )
        eid = self.workflow.exploration_pool.add(
            ExplorationItem(
                name=sub.name,
                description=sub.description,
                parent_exploration_ids=parents,
                provisioned_from_parent_id=chosen_parent,
                required_units=sub.required_units,
                target_metrics=sub.target_metrics,
                status="exploring",
                workgroup_name=self.workgroup.workgroup_name,
                explorer_name=self.agent_name,
                explorer_model=self.agent_runtime.agent_config.model,
                workflow_source=self.workflow.active_workflow_source(),
            ),
            task_revision_number=rev_num,
            record_entry=record_md,
        )
        target_ws = (
            Path(code_workspace_path).expanduser().resolve()
            if (code_workspace_path and Path(code_workspace_path).expanduser().is_dir())
            else (
                self.workflow.workspaces_directory / f"{eid}-{slugify_workspace_label(sub.name)}"
            ).resolve()
        )
        if not target_ws.exists() and parent_source is not None:
            provision_workspace_checkout(parent_source[0], target_ws)
        elif not target_ws.exists():
            target_ws.mkdir(mode=0o700, parents=True, exist_ok=True)

        self.workflow.exploration_pool.update(
            eid,
            code_workspace_path=str(target_ws),
        )
        self.workflow.pin_node_workflow(eid)
        if orthogonal_parallel_tracks is not None and orthogonal_parallel_tracks >= 1:
            self.workflow.checkpoint.suggested_orthogonal_tracks = int(orthogonal_parallel_tracks)
        slot.active_item_id = eid
        slot.prose_fix_used = False
        slot.live_focus = None
        slot.feedback = None
        self.step_next_state = ExplorerStep.IMPLEMENT_AND_PROBE
        self.workflow.wake_explorers()
        return {"exploration_id": eid, "code_workspace_path": str(target_ws)}

    async def switch_primary_parent(
        self,
        exploration_id: str,
        primary_parent_id: str,
        reason: str,
        target_metrics: list[MetricTarget] | None = None,
    ) -> dict[str, object]:
        """Re-provision an `exploring` multi-parent checkout onto a different `primary_parent_id`."""
        item = self.workflow.exploration_pool.get(exploration_id.strip())
        if primary_parent_id.strip() not in item.parent_exploration_ids:
            raise ToolError(
                f"`primary_parent_id` {primary_parent_id!r} must be in {item.parent_exploration_ids!r}."
            )
        parent_src = resolve_parent_checkout_source(
            self.workflow.exploration_pool,
            primary_parent_id.strip(),
        )
        if parent_src is None or not item.code_workspace_path:
            raise ToolError(f"Parent `#{primary_parent_id}` has no reconstructible checkout.")
        ws = Path(item.code_workspace_path)
        backup = ws.with_name(f".{ws.name}.bak")
        shutil.rmtree(backup, ignore_errors=True)
        if ws.exists():
            ws.rename(backup)
        try:
            provision_workspace_checkout(parent_src[0], ws)
        except Exception as error:
            shutil.rmtree(ws, ignore_errors=True)
            if backup.exists():
                backup.rename(ws)
            raise ToolError(f"Failed to switch primary parent checkout: {error}") from error
        finally:
            shutil.rmtree(backup, ignore_errors=True)
        updates: dict[str, object] = {"provisioned_from_parent_id": primary_parent_id.strip()}
        if target_metrics is not None:
            updates["target_metrics"] = target_metrics
        self.workflow.exploration_pool.update(exploration_id.strip(), updates)
        return {"switched_to": primary_parent_id.strip(), "reason": reason.strip()}

    async def submit_exploration_update(
        self,
        exploration_id: str,
        has_experiment: bool = True,
        required_units: int = 1,
        evaluation_mode: EvaluationMode = "full",
        target_metrics: list[MetricTarget] | None = None,
        parent_notes: dict[str, str] | None = None,
        supersede_queued_ids: list[str] | None = None,
        parent_exploration_ids: list[str] | None = None,
        continue_exploring: bool = False,
        disproof_summary: str | None = None,
    ) -> dict[str, object]:
        """Complete `IMPLEMENT_AND_PROBE` by queueing for measurement, checkpointing, or retiring on local probe disproof."""
        self.require_tool_submission("submit_exploration_update")
        eid = exploration_id.strip()
        item = self.workflow.exploration_pool.get(eid)
        record_md = self.read_draft_text(self.record_draft_path)
        if parent_notes:
            formatted_notes = "\n".join(
                f"- Parent `#{pid.strip().lstrip('#')}`: {note.strip()}"
                for pid, note in parent_notes.items()
                if str(pid).strip() and str(note).strip()
            )
            if formatted_notes:
                record_md = (
                    f"{record_md}\n\n### Parent Comparison Notes\n{formatted_notes}"
                    if record_md
                    else f"### Parent Comparison Notes\n{formatted_notes}"
                )
        spec_md = self.read_draft_text(self.spec_draft_path) or item.experiment_spec

        if supersede_queued_ids:
            for sup_id in supersede_queued_ids:
                with suppress(FileNotFoundError):
                    sup_item = self.workflow.exploration_pool.get(sup_id.strip())
                    if sup_item.status == "queued_for_experiment":
                        self.workflow.experiments.return_queued_item(
                            sup_id.strip(),
                            reason=f"Superseded by #{eid}",
                            retire=True,
                        )

        updates: dict[str, Any] = {"required_units": max(1, int(required_units))}
        if target_metrics is not None:
            updates["target_metrics"] = target_metrics
        if parent_exploration_ids is not None and eid != BASELINE_ID:
            updates["parent_exploration_ids"] = [
                p.strip() for p in parent_exploration_ids if p.strip()
            ]
        if item.code_workspace_path and Path(item.code_workspace_path).is_dir():
            updates["submitted_workspace_fingerprint"] = compute_workspace_fingerprint(
                Path(item.code_workspace_path)
            )
        if spec_md:
            updates["experiment_spec"] = spec_md

        if continue_exploring and not has_experiment:
            self.workflow.exploration_pool.update(eid, updates, record_entry=record_md or None)
            self.step_next_state = ExplorerStep.IMPLEMENT_AND_PROBE
            return {"exploration_id": eid, "status": "exploring", "checkpointed": True}

        if not has_experiment and disproof_summary and eid != BASELINE_ID:
            reason_text = disproof_summary.strip()
            self.workflow.exploration_pool.update(
                eid,
                updates,
                record_entry=record_md or None,
            )
            updated_item = self.workflow.exploration_pool.get(eid)
            if self.bound_slot is not None:
                self.workflow.settle_retired_candidate(
                    self.bound_slot,
                    updated_item,
                    reason=reason_text,
                )
                self.step_next_state = (
                    ExplorerStep.STUDY_PRIMARY
                    if self.workflow.should_route_slot_to_impasse_study(self.bound_slot)
                    else ExplorerStep.SELECT_DIRECTION
                )
            else:
                self.workflow.exploration_pool.update(
                    eid,
                    status="retired",
                    branch_stop_reason=reason_text,
                    analysis_summary=reason_text,
                )
                self.step_next_state = ExplorerStep.SELECT_DIRECTION
                self.workflow.wake_explorers()
            return {"exploration_id": eid, "status": "retired"}

        try:
            self.workflow.validate_exploration_submission(
                item,
                record_markdown=record_md or item.description,
                experiment_spec=spec_md if has_experiment else None,
                evaluation_mode=evaluation_mode if has_experiment else None,
            )
        except ValueError as error:
            raise ToolError(str(error)) from error

        if has_experiment and self.workflow.has_team_experimenter():
            updates["status"] = "queued_for_experiment"
            self.workflow.exploration_pool.update(eid, updates, record_entry=record_md or None)
            self.workflow.experiments.enqueue_experiment(eid, evaluation_mode=evaluation_mode)
            self.step_next_state = ExplorerStep.AWAIT_EXPERIMENT
            return {"exploration_id": eid, "status": "queued_for_experiment"}

        self.workflow.exploration_pool.update(eid, updates, record_entry=record_md or None)
        self.step_next_state = ExplorerStep.CONCLUDE_EXPLORATION
        return {"exploration_id": eid, "status": item.status}

    async def submit_next_action(
        self,
        exploration_id: str,
        action: NextAction,
        analysis_summary: str,
        adopted_conditions: list[str] | None = None,
        publish: bool = False,
        knowledge_note: KnowledgeNoteProposal | None = None,
        orthogonal_parallel_tracks: int | None = None,
    ) -> dict[str, object]:
        """Complete `CONCLUDE_EXPLORATION` by advancing evaluation tier, requesting blind promotion, or retiring."""
        self.require_tool_submission("submit_next_action")
        slot = self.bound_slot
        assert slot is not None
        eid = exploration_id.strip()
        item = self.workflow.exploration_pool.get(eid)
        clean_adopted = [c.strip() for c in (adopted_conditions or []) if c.strip()]
        record_md = self.read_draft_text(self.record_draft_path)

        if knowledge_note is not None:
            try:
                knowledge_note.validated_markdown()
            except Exception as error:
                raise ToolError(f"Invalid `knowledge_note`: {error}") from error

        try:
            self.workflow.validate_conclusion_submission(
                item,
                action=action,
                analysis_summary=analysis_summary.strip(),
                adopted_conditions=clean_adopted,
                publish=bool(publish or action == "finish"),
                conclusion_markdown=record_md or None,
            )
        except ValueError as error:
            raise ToolError(str(error)) from error

        if orthogonal_parallel_tracks is not None and orthogonal_parallel_tracks >= 1:
            self.workflow.checkpoint.suggested_orthogonal_tracks = int(orthogonal_parallel_tracks)

        if record_md:
            self.workflow.exploration_pool.update(eid, record_entry=record_md)

        if action in ("retry_experiment", "advance_experiment") and not publish:
            self.workflow.exploration_pool.update(
                eid,
                status="exploring",
                experiment_result=None,
            )
            slot.feedback = analysis_summary.strip()
            self.step_next_state = ExplorerStep.IMPLEMENT_AND_PROBE
            return {"exploration_id": eid, "next_step": "implement_and_probe"}

        if publish or action == "finish" or eid == BASELINE_ID:
            self.workflow.exploration_pool.update(eid, status="pending_confirmation")
            slot.pending_conclusion = PendingConclusionSubmission(
                exploration_id=eid,
                action=action,
                analysis_summary=analysis_summary.strip(),
                adopted_conditions=tuple(clean_adopted),
                publish=True,
                knowledge_note=knowledge_note,
            )
            self.step_next_state = ExplorerStep.BLIND_CHECK
            return {"exploration_id": eid, "next_step": "blind_check"}

        self.workflow.settle_retired_candidate(
            slot,
            item,
            reason=analysis_summary.strip(),
            continue_as_parent=(action == "continue_exploration"),
        )
        self.step_next_state = (
            ExplorerStep.STUDY_PRIMARY
            if self.workflow.should_route_slot_to_impasse_study(slot)
            else ExplorerStep.SELECT_DIRECTION
        )
        return {"exploration_id": eid, "status": "retired"}


class ExperimenterAgent(BaseAgent):
    """Execution-host environment and isolated benchmark measurement owner."""

    role_name = "Experimenter"

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: TaskDefaultWorkflow,
    ) -> None:
        self.workflow = workflow
        self.settled_in_turn: set[str] = set()
        self.tracked_in_turn: set[str] = set()

        tools = [
            register_agent_tool(self.complete_environment_study),
            register_agent_tool(self.list_experiments),
            register_agent_tool(self.claim_experiment),
            register_agent_tool(self.set_experiment_capacity),
            register_agent_tool(self.track_experiment),
            register_agent_tool(self.return_queued_experiment),
            register_agent_tool(self.submit_experiment_report),
            register_agent_tool(self.send_team_message),
            *workflow.extra_role_tools(self),
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.refresh_system_prompt()

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Expose leased node IDs owned by this Experimenter for `agent_states.json` and usage attribution."""
        return tuple(
            eid
            for eid, lease in self.workflow.experiments.active_leases.items()
            if lease.owner == self.agent_name
        )

    def refresh_system_prompt(self) -> None:
        """Render `common/system.j2` + `experimenter/system.j2`."""
        prompt = merge_prompts(
            [
                self.workflow.render_role_prompt("common/system.j2"),
                self.workflow.render_role_prompt(
                    "experimenter/system.j2",
                    {"role_name": self.role_name},
                ),
            ]
        )
        self.update_system_prompt(prompt)

    async def send_team_message(
        self,
        scope: SharedVisibilityScope,
        message: str,
        target: str | None = None,
    ) -> dict[str, object]:
        """Broadcast or reply to teammate host/dependency requests."""
        return await send_scoped_team_message(
            self,
            self.workflow,
            scope=scope,
            message=message,
            target=target,
        )

    async def complete_environment_study(
        self,
        resource_units: dict[str, str] | None = None,
        summary: str = "",
    ) -> dict[str, object]:
        """Complete `STUDY_ENVIRONMENT` after writing `shared/experiment_runbook.md`."""
        self.require_tool_submission("complete_environment_study")
        if resource_units:
            self.workflow.experiments.update_resource_units(resource_units)
        if not self.workflow.runbook_path.is_file():
            raise ToolError(
                f"Write `{self.workflow.runbook_path}` on disk before calling `complete_environment_study`."
            )
        self.workflow.experiments.runbook_ready = True
        self.workflow.wake_explorers()
        return {"runbook_ready": True, "summary": summary.strip()}

    async def set_experiment_capacity(
        self,
        resource_units: dict[str, str],
        reason: str = "",
    ) -> dict[str, object]:
        """Update live assignable `experiment_resources.units` discovered on execution hosts."""
        clean = {k.strip(): v.strip() for k, v in resource_units.items() if k.strip() and v.strip()}
        if not clean:
            raise ToolError("`resource_units` must contain at least one unit ID and description.")
        self.workflow.experiments.update_resource_units(clean)
        if self.workflow.runbook_path.is_file():
            self.workflow.experiments.runbook_ready = True
        return {"units": list(clean), "reason": reason.strip()}

    async def list_experiments(self) -> dict[str, object]:
        """List free hardware units, queued candidate items, and active runs owned by this Experimenter."""
        return self.workflow.experiments.snapshot_status_for_agent(self.agent_name)

    async def claim_experiment(
        self,
        exploration_id: str,
        resource_ids: list[str] | None = None,
        reason: str = "",
    ) -> dict[str, object]:
        """Atomically lease free `resource_ids` and claim a `queued_for_experiment` node."""
        try:
            lease = self.workflow.experiments.claim_units(
                exploration_id.strip(),
                owner=self.agent_name,
                resource_ids=resource_ids,
                note=reason.strip(),
                experimenter_model=self.agent_runtime.agent_config.model,
            )
        except ValueError as error:
            raise ToolError(str(error)) from error
        self.workflow.save_checkpoint()
        return {
            "claimed": lease.item_id,
            "leased_units": list(lease.units),
        }

    async def track_experiment(
        self,
        exploration_id: str,
        state: Literal["running", "waiting_for_capacity"] = "running",
        experiment_commands: list[str] | None = None,
        estimated_seconds: int | None = None,
        note: str = "",
        pid: int | None = None,
        required_units: int | None = None,
        check_after_seconds: float | None = None,
    ) -> dict[str, object]:
        """Track a detached background run or defer an item awaiting occupied capacity."""
        self.require_tool_submission("track_experiment", allow_multiple=True)
        eid = exploration_id.strip()
        if state == "waiting_for_capacity":
            self.workflow.experiments.release_item_lease(eid, requeue=True)
            if required_units is not None and required_units >= 1:
                self.workflow.exploration_pool.update(eid, required_units=int(required_units))
            self.tracked_in_turn.add(eid)
            self.workflow.save_checkpoint()
            return {"exploration_id": eid, "state": "waiting_for_capacity"}

        lease = self.workflow.experiments.active_leases.get(eid)
        if lease is None:
            lease = self.workflow.experiments.claim_units(
                eid,
                owner=self.agent_name,
                resource_ids=None,
                note=note.strip(),
                experimenter_model=self.agent_runtime.agent_config.model,
            )
        lease.pid = pid
        lease.note = note.strip()
        if experiment_commands:
            lease.experiment_commands = tuple(experiment_commands)
        if estimated_seconds is not None:
            lease.estimated_seconds = int(estimated_seconds)
        lease.check_after_seconds = max(1.0, float(check_after_seconds or 10.0))
        self.tracked_in_turn.add(eid)
        self.workflow.save_checkpoint()
        return {"exploration_id": eid, "state": "running", "leased_units": list(lease.units)}

    async def return_queued_experiment(
        self,
        exploration_id: str,
        reason: str,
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
        if eid == BASELINE_ID and (retire or disposition in ("retire", "supersede")):
            raise ToolError("Baseline `#0` cannot be retired by `return_queued_experiment`.")
        should_retire = retire or disposition in ("retire", "supersede")
        if disposition == "defer":
            self.workflow.experiments.release_item_lease(eid, requeue=True)
        else:
            self.workflow.experiments.return_queued_item(
                eid,
                reason=reason.strip(),
                retire=should_retire,
            )
        self.settled_in_turn.add(eid)
        self.workflow.save_checkpoint()
        self.workflow.wake_explorers()
        return {"exploration_id": eid, "disposition": disposition}

    async def submit_experiment_report(self, exploration_id: str) -> dict[str, object]:
        """Validate `experiment_report.json` + `experiment_report.md`, persist metrics, and free units."""
        self.require_tool_submission("submit_experiment_report", allow_multiple=True)
        eid = exploration_id.strip()
        try:
            report = self.workflow.experiments.publish_report_from_disk(
                eid,
                experimenter_name=self.agent_name,
                experimenter_model=self.agent_runtime.agent_config.model,
            )
        except Exception as error:
            raise ToolError(str(error)) from error
        self.settled_in_turn.add(eid)
        self.workflow.save_checkpoint()
        self.workflow.wake_explorers()
        return {
            "exploration_id": eid,
            "measurements_recorded": len(report.measurements),
        }
