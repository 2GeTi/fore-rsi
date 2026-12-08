# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Role agents (`Coordinator`, `Designer`, `Supervisor`) for the Layer-2 `meta-default` meta-workflow.

Layer 2 uses a focused 3-role team without Task-Layer `Explorer`, `Experimenter`, or separate
`Checker` roles:
- `CoordinatorAgent`: parses startup `--task` declarations and relays live operator steering.
- `DesignerAgent`: authors initial `v1` workflow directories when no starting workflow exists and
  refactors upstream workflow candidates (`workspaces/<id>-<name>/`) per `DesignOrder`, retaining
  warm context across `Supervisor` pre-cut-in rework feedback and archiving every revision.
- `SupervisorAgent`: owns continuous inner-session supervision, full inner workflow runtime
  operations (`start`, `steer`, `hot_switch`, `resume`, `relaunch_with_reference`, `stop`),
  independent pre-cut-in candidate review (`review_workflow_candidate`), and post-run empirical
  `mature` settlement (`submit_supervision_turn`) without directly editing candidate workflow code.
"""

from __future__ import annotations

from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.agent_runtimes.tool_mcp import register_agent_tool
from forersi.config import AgentConfig
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import (
    BaseAgent,
    ExpectedToolCalls,
    first_recoverable_fault,
)
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.knowledge_base import (
    record_knowledge_entry,
    remove_knowledge_entry,
)
from forersi.workflow_runtimes.task import TaskRevision
from forersi.workflow_runtimes.trajectory_digest import (
    build_trajectory_digest,
    inspect_session_trajectories,
)
from forersi.workflow_runtimes.watchdog_reports import WatchdogReports
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflow_runtimes.workspace_provisioning import read_bounded_markdown

from .inner_session import InnerSessionSnapshot, resolve_inner_session_target
from .preflight import preflight_workflow_directory
from .tools import (
    DesignerSubmission,
    SupervisionTurnDecision,
    cancel_design_order,
    dispatch_design_order,
    manage_inner_session,
    prepare_workflow_candidate,
    register_baseline_workflow,
    resume_workflow,
    review_workflow_candidate,
    steer_supervisor,
    stop_workflow,
    submit_supervision_turn,
    submit_task,
    submit_workflow_candidate,
)

if TYPE_CHECKING:
    from .checkpoint import DesignOrder
    from .workflow import DefaultMetaWorkflow

__all__ = [
    "CoordinatorAgent",
    "DesignerAgent",
    "SupervisorAgent",
    "build_compact_inner_forensics",
]


class CoordinatorAgent(BaseAgent):
    """User-facing entry agent publishing Layer-2 meta-task declarations and relaying steering.

    Interaction flows:
        [with `--task FILE`]  --> `receive_task()` prompts `parse_task.j2` --> `submit_task`
        [interactive session] --> user chats in Coordinator pane          --> `submit_task`
        [live steering]       --> `steer_supervisor` / `resume_workflow` / `stop_workflow`
    """

    role_name = "Coordinator"
    parse_task_tools = ExpectedToolCalls(
        step="parse_task",
        tools=frozenset({submit_task.__name__}),
    )

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: DefaultMetaWorkflow,
    ) -> None:
        """Bind Layer-2 Coordinator MCP tools and render its system prompt."""
        self.workflow = workflow
        self.task = workflow.task
        tools = [
            *(
                register_agent_tool(tool, workflow=workflow)
                for tool in (submit_task, steer_supervisor, resume_workflow, stop_workflow)
            ),
            *workflow.extra_role_tools(self),
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.system_prompt = merge_prompts(
            [
                workflow.render_role_prompt("common/system.j2"),
                workflow.render_role_prompt(
                    "coordinator/system.j2",
                    {"role_name": self.role_name},
                ),
            ]
        )

    async def receive_task(self) -> None:
        """Parse `--task` once when supplied; subsequent Coordinator turns are operator-driven."""
        task_file = self.workflow_config.task
        if task_file is None or self.task.current_task is not None:
            return
        if self.workflow.standby:
            await self.workflow.wait_until_active()
        if self.workflow.shutting_down or self.task.current_task is not None:
            return
        prompt = merge_prompts(
            [
                self.workflow.render_role_prompt("common/user.j2"),
                self.workflow.render_role_prompt(
                    "coordinator/parse_task.j2",
                    {"startup_task_file": str(task_file)},
                ),
            ]
        )
        try:
            submitted = await self.request_submission(
                prompt,
                self.parse_task_tools,
                max_attempts=2,
                retry_prompt=(
                    f"Using the task declaration you already read at `{task_file}`, call "
                    "`submit_task` now without re-reading unchanged files."
                ),
            )
        except BaseException as error:
            if first_recoverable_fault(error) is not None:
                self.workflow.shutting_down = True
            raise
        if not submitted:
            attempts = min(self.workflow_config.max_attempts, 2)
            raise RuntimeError(
                f"{self.agent_name} did not submit {task_file} after {attempts} attempts."
            )


class SupervisorAgent(BaseAgent):
    """Lead supervisor owning live Layer-1 runtime lifecycle, pre-cut-in review, and settlement.

    Supervision turn flow:
        allocate `<session>/watchdog/<agent>-review-<N>.md`
            --> inject compact live inner metric-progress, retired-win, ruler, & cohort digest
            --> render `supervisor/bootstrap.j2` (turn 1) or `supervisor/supervise.j2`
            --> review any `pending_confirmation` candidates (`review_workflow_candidate`)
            --> operate inner workflow lifecycle (`manage_inner_session`: `start` / `steer` /
                `hot_switch` / `resume` / `relaunch_with_reference` / `stop`)
            --> dispatch non-blocking `dispatch_design_order` to `Designer` when upstream fixes are needed
            --> write supervision report & commit `observe` / `settle_candidate` / `finish_evolution`
    """

    role_name = "Supervisor"
    supervise_tools = ExpectedToolCalls(
        step="supervise_workflow",
        tools=frozenset({submit_supervision_turn.__name__}),
    )

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: DefaultMetaWorkflow,
    ) -> None:
        """Bind inner-session lifecycle, pre-cut-in review, order-dispatch, and settlement MCP tools."""
        self.workflow = workflow
        self.reports = WatchdogReports(workflow.session_directory)
        self.review_number = workflow.checkpoint.supervisor_review_number
        self.review_path: Path | None = None
        self.last_decision: SupervisionTurnDecision | None = None
        self.turn_initial_pending_reviews: tuple[str, ...] = ()
        tools = [
            register_agent_tool(register_baseline_workflow, supervisor=self),
            register_agent_tool(dispatch_design_order, supervisor=self),
            register_agent_tool(cancel_design_order, supervisor=self),
            register_agent_tool(review_workflow_candidate, supervisor=self),
            register_agent_tool(manage_inner_session, supervisor=self),
            register_agent_tool(submit_supervision_turn, supervisor=self),
            register_agent_tool(preflight_workflow_directory, caller=self),
            register_agent_tool(inspect_session_trajectories, caller=self),
            register_agent_tool(record_knowledge_entry, knowledge_base=workflow.knowledge_base),
            register_agent_tool(remove_knowledge_entry, knowledge_base=workflow.knowledge_base),
            *workflow.extra_role_tools(self),
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.system_prompt = merge_prompts(
            [
                workflow.render_role_prompt("common/system.j2"),
                workflow.render_role_prompt(
                    "supervisor/system.j2",
                    {"role_name": self.role_name},
                ),
            ]
        )

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Attribute active supervision token spend to the candidate currently under observation."""
        cid = self.workflow.checkpoint.observing_candidate_id
        return (cid,) if cid else ()

    async def run_supervision_turn(
        self,
        revision: TaskRevision,
        *,
        wake_reasons: tuple[str, ...],
        inner_snapshot: InnerSessionSnapshot | None,
        feedback: str | None = None,
    ) -> SupervisionTurnDecision:
        """Execute one reactive supervision & review turn and return its `SupervisionTurnDecision`."""
        reset_limit = (
            self.workflow.role_conversation_reset_tokens(self.role_name, continuous=True)
            or 180_000
        )
        await self.reset_conversation_if_bloated(max_prompt_tokens=reset_limit, continuous=True)
        published_count = len(self.reports.published_names())
        self.review_number = max(self.review_number, published_count) + 1
        review_path = self.reports.start_review(self.agent_name, self.review_number)
        self.review_path = review_path
        self.last_decision = None

        await self.workflow.ensure_fresh_report()
        pool_items = self.workflow.exploration_pool.list()
        pending_review_candidates = [
            it for it in pool_items if it.status == "pending_confirmation"
        ]
        self.turn_initial_pending_reviews = tuple(
            it.exploration_id for it in pending_review_candidates if it.exploration_id is not None
        )
        approved_candidates = [it for it in pool_items if it.status == "approved"]

        pending_review_bundles: list[dict[str, object]] = []
        for cand in pending_review_candidates:
            assert cand.exploration_id is not None
            item_dir = self.workflow.exploration_pool.item_directory(
                cand.exploration_id, cand.name
            )
            patch_path = item_dir / "workspace.patch"
            record_path = item_dir / cand.exploration_record_path
            pending_review_bundles.append(
                {
                    "candidate": cand,
                    "item_dir": item_dir,
                    "archive_dir": item_dir / "archive",
                    "patch_path": patch_path,
                    "patch_excerpt": read_bounded_markdown(patch_path, max_chars=8_000),
                    "record_path": record_path,
                    "record_excerpt": read_bounded_markdown(record_path, max_chars=6_000),
                }
            )

        is_bootstrap = (
            self.workflow.exploration_pool.is_empty()
            and not self.workflow.checkpoint.design_orders
        )
        template_name = "supervisor/bootstrap.j2" if is_bootstrap else "supervisor/supervise.j2"
        inner_digest = build_compact_inner_forensics(
            self.workflow.session_directory.parent,
            self.workflow.checkpoint.active_inner_session,
        )
        orders_payload = [
            order.model_dump(mode="json") for order in self.workflow.checkpoint.design_orders
        ]
        context = {
            "revision": revision.revision_number,
            "task_file": revision.revision_file_path.resolve(),
            "wake_reasons": wake_reasons,
            "inner_snapshot": inner_snapshot.to_dict() if inner_snapshot is not None else None,
            "inner_digest": inner_digest,
            "active_inner_session": self.workflow.checkpoint.active_inner_session,
            "managed_inner_sessions": tuple(self.workflow.checkpoint.managed_inner_sessions),
            "observing_candidate_id": self.workflow.checkpoint.observing_candidate_id,
            "design_orders": orders_payload,
            "pending_review_bundles": pending_review_bundles,
            "approved_candidates": approved_candidates,
            "feedback": feedback,
            "profile_path": self.workflow.profile_path,
            "profile_excerpt": read_bounded_markdown(self.workflow.profile_path, max_chars=8_000),
            "pool_items": pool_items,
            "prior_reports": self.reports.list(),
            "review_path": review_path,
            "workspaces_directory": self.workflow.workspaces_directory,
            "output_directory": self.workflow.session_directory.parent.resolve(),
            "reference_sessions": self.workflow.reference_sessions,
            "stop_conditions": tuple(revision.task_submission.constraints.stop_conditions),
            "budget_status": self.workflow.task.budget_status(),
            "tool": submit_supervision_turn.__name__,
        }
        prompt = merge_prompts(
            [
                self.workflow.render_role_prompt("common/user.j2"),
                self.workflow.render_role_prompt(template_name, context),
            ]
        )
        submitted = await self.request_submission(
            prompt,
            self.supervise_tools,
            retry_prompt=(
                "Complete any pending candidate reviews (`review_workflow_candidate`), write your "
                f"supervision report to `{review_path}`, and submit its absolute path via "
                f"`{submit_supervision_turn.__name__}`."
            ),
        )
        if not submitted or self.last_decision is None:
            raise RuntimeError(
                f"{self.agent_name} failed to complete `{submit_supervision_turn.__name__}` "
                f"for review #{self.review_number}."
            )
        return self.last_decision


class DesignerAgent(BaseAgent):
    """Lead workflow designer authoring cold-start `v1` and iterative candidate workflow directories.

    Design flow (one fresh conversation per `DesignOrder`, preserved across pre-cut-in rework):
        receive `DesignOrder` (`D1..Dn`) from `Supervisor`
            --> [cold start `parent_exploration_ids=[]`] research target task, domain constraints,
                and ForeRSI hooks (`DefaultWorkflow` / `BaseWorkflow`)
            --> [refinement `parent_exploration_ids=['0', ...]`] inspect cited primary inner
                artifacts (`inspect_session_trajectories`), `shared/workflow_profile.md`, & KB
            --> trace live upstream callers, downstream consumers, & symmetric paths
            --> `prepare_workflow_candidate` (`workspaces/<id>-<name>/`) & author/refactor cohesively
            --> run `<5s` `preflight_workflow_directory` (`ruff`, templates, overlay, replay)
            --> `submit_workflow_candidate` (archiving `archive/rev-<k>/` + `workspace.patch`)
            --> `Supervisor` pre-cut-in review (`review_workflow_candidate`)
    """

    role_name = "Designer"
    design_tools = ExpectedToolCalls(
        step="design_workflow",
        tools=frozenset({submit_workflow_candidate.__name__}),
    )

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: DefaultMetaWorkflow,
    ) -> None:
        """Bind candidate preparation, preflight/replay, trajectory forensics, and KB tools."""
        self.workflow = workflow
        self.conversation_order_id: str | None = None
        self.active_order_id: str | None = None
        self.active_candidate_id: str | None = None
        self.last_submission: DesignerSubmission | None = None
        tools = [
            register_agent_tool(prepare_workflow_candidate, designer=self),
            register_agent_tool(submit_workflow_candidate, designer=self),
            register_agent_tool(preflight_workflow_directory, caller=self),
            register_agent_tool(inspect_session_trajectories, caller=self),
            register_agent_tool(record_knowledge_entry, knowledge_base=workflow.knowledge_base),
            register_agent_tool(remove_knowledge_entry, knowledge_base=workflow.knowledge_base),
            *workflow.extra_role_tools(self),
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.system_prompt = merge_prompts(
            [
                workflow.render_role_prompt("common/system.j2"),
                workflow.render_role_prompt(
                    "designer/system.j2",
                    {"role_name": self.role_name},
                ),
            ]
        )

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Attribute `Designer` authoring token spend directly to the active candidate `#ID`."""
        return (self.active_candidate_id,) if self.active_candidate_id else ()

    async def run_design_turn(
        self,
        revision: TaskRevision,
        *,
        order: DesignOrder,
        review_feedback: str | None = None,
    ) -> DesignerSubmission:
        """Execute one workflow-design or `Supervisor`-rework turn for `order`."""
        self.active_order_id = order.order_id
        self.active_candidate_id = order.candidate_id
        self.last_submission = None

        existing_candidate: ExplorationItem | None = None
        archive_dir: Path | None = None
        if order.candidate_id:
            with suppress(FileNotFoundError):
                existing_candidate = self.workflow.exploration_pool.get(order.candidate_id)
                archive_dir = (
                    self.workflow.exploration_pool.item_directory(
                        order.candidate_id, existing_candidate.name
                    )
                    / "archive"
                )

        inner_digest = build_compact_inner_forensics(
            self.workflow.session_directory.parent,
            self.workflow.checkpoint.active_inner_session,
        )
        context = {
            "revision": revision.revision_number,
            "task_file": revision.revision_file_path.resolve(),
            "order": order.model_dump(mode="json"),
            "is_cold_start_order": (
                not order.parent_exploration_ids and self.workflow.exploration_pool.is_empty()
            ),
            "existing_candidate": existing_candidate,
            "existing_archive_dir": archive_dir,
            "review_feedback": review_feedback,
            "baseline_path": self.workflow.baseline_workspace_path(),
            "workspaces_directory": self.workflow.workspaces_directory,
            "active_inner_session": self.workflow.checkpoint.active_inner_session,
            "inner_digest": inner_digest,
            "profile_path": self.workflow.profile_path,
            "profile_excerpt": read_bounded_markdown(self.workflow.profile_path, max_chars=8_000),
            "pool_items": self.workflow.exploration_pool.list(),
            "reference_sessions": self.workflow.reference_sessions,
            "tool": submit_workflow_candidate.__name__,
        }
        prompt = merge_prompts(
            [
                self.workflow.render_role_prompt("common/user.j2"),
                self.workflow.render_role_prompt("designer/design_workflow.j2", context),
            ]
        )
        submitted = await self.request_submission(
            prompt,
            self.design_tools,
            retry_prompt=(
                "Complete your workflow implementation, verify `preflight_workflow_directory` "
                f"passes with zero issues, and call `{submit_workflow_candidate.__name__}` now."
            ),
        )
        if not submitted or self.last_submission is None:
            raise RuntimeError(
                f"{self.agent_name} failed to complete `{submit_workflow_candidate.__name__}` "
                f"for order {order.order_id}."
            )
        return self.last_submission


def build_compact_inner_forensics(
    default_output_dir: Path,
    session_ref: str | None,
) -> dict[str, object] | None:
    """Extract objective metric-progress, retired-win, ruler, cohort, & live-agent digest."""
    if not session_ref or not session_ref.strip():
        return None
    with suppress(Exception):
        _, _, session_dir = resolve_inner_session_target(default_output_dir, session_ref.strip())
        if not session_dir.is_dir():
            return None
        full = build_trajectory_digest(session_dir)
        exp = full.get("explorations")
        usage = full.get("usage")
        if not isinstance(exp, dict) or not isinstance(usage, dict):
            return None
        return {
            "session_directory": str(session_dir),
            "usage": {
                k: usage.get(k)
                for k in (
                    "active_seconds",
                    "configured_resource_units",
                    "time_weighted_unit_utilization",
                    "total_turns",
                    "cost_usd",
                    "by_role",
                )
            },
            "metric_progress": exp.get("metric_progress", []),
            "retired_submetric_wins": exp.get("retired_submetric_wins", []),
            "ruler_and_protocol_forensics": exp.get("ruler_and_protocol_forensics", {}),
            "workflow_cohorts": exp.get("workflow_cohorts", []),
            "high_cost_or_retry_items": exp.get("high_cost_or_retry_items", []),
            "active_items": exp.get("active_items", []),
            "live_agents": full.get("live_agents", []),
            "tool_and_turn_friction": full.get("tool_and_turn_friction", {}),
        }
    return None
