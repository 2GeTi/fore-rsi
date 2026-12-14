# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Transactional MCP tools and turn submission schema for `SupervisorAgent`."""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from forersi.reporting import BASELINE_ID
from forersi.utils.paths import write_private_text
from forersi.utils.text import contains_cjk
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.base_workflow import BaseWorkflow
from forersi.workflow_runtimes.experiment_report import (
    ExperimentMetricResult,
    ExperimentReport,
    MetricTarget,
)
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationSubmission,
)
from forersi.workflow_runtimes.knowledge_base import (
    KNOWLEDGE_BASE_DIR_NAME,
    validate_knowledge_tree,
)
from forersi.workflow_runtimes.knowledge_trees import copy_knowledge_tree
from forersi.workflow_runtimes.loader import (
    copy_workflow_tree,
    discover_builtin_workflows,
    load_workflow_class,
    load_workflow_class_from_directory,
)
from forersi.workflow_runtimes.types import RequiredText

if TYPE_CHECKING:
    from ...workflow import RsiDefaultWorkflow
    from .agent import SupervisorAgent

__all__ = [
    "SupervisionAction",
    "SupervisionTurnDecision",
    "commit_supervision_turn",
    "create_workflow_candidate",
    "require_candidate_item",
    "resolve_parent_workspace_path",
    "verify_workflow_directory",
]

type SupervisionAction = Literal[
    "observe",
    "retire_candidate",
    "promote_candidate",
    "finish",
]


class SupervisionTurnDecision(BaseModel):
    """Commit this turn's supervision decision and optional Markdown review report.

    - `'observe'`: sleep at zero LLM cost on `SessionMonitor` (`next_check_after_seconds >= 10`).
    - `'retire_candidate'`: retire `candidate_id` (`status='retired'`) and archive/reclaim its workspace.
    - `'promote_candidate'`: submit `candidate_id` for independent `Checker` audit to promote to `'mature'`.
    - `'finish'`: request independent `Checker` audit to conclude the RSI session once at least one
      authored or refined workflow directory has been promoted to `'mature'`.
    """

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_supervision_turn"

    action: SupervisionAction = Field(
        description="Turn outcome: 'observe', 'retire_candidate', 'promote_candidate', or 'finish'."
    )
    report_path: str | None = Field(
        default=None,
        description="Absolute path of the supervision Markdown review written for this turn, if any.",
    )
    next_check_after_seconds: int = Field(
        default=1800,
        description="Maximum zero-token fallback sleep interval in seconds (`>= 60`) when `action='observe'`.",
    )
    wake_after_inner_events: int = Field(
        default=4,
        description="Number of inner stage/node settlements (`>= 1`) triggering routine wakeup (baseline, Watchdog reports, and faults wake immediately).",
    )
    active_inner_session: str | None = Field(
        default=None,
        description="Inner session name or directory monitored by `SessionMonitor`.",
    )
    observing_candidate_id: str | None = Field(
        default=None,
        description="Candidate workflow `#ID` currently deployed onto `active_inner_session`.",
    )
    candidate_id: str | None = Field(
        default=None,
        description="Target candidate workflow `#ID` for `retire_candidate` or `promote_candidate`.",
    )
    analysis_summary: str | None = Field(
        default=None,
        description="Causal mechanism and empirical summary for `retire_candidate`, `promote_candidate`, or `finish`.",
    )
    experiment_summary: str | None = Field(
        default=None,
        description="Short single-line empirical outcome label recorded on the candidate node.",
    )
    measurements: list[ExperimentMetricResult] = Field(
        default_factory=list,
        description="Quantitative inner-run metrics recorded when settling `candidate_id`.",
    )
    confirmed_stop_condition: str | None = Field(
        default=None,
        description="Exact string from `constraints.stop_conditions` when `action='finish'` satisfies one.",
    )
    continue_immediately: bool = Field(
        default=False,
        description=(
            "When `True` on `action='promote_candidate'` or `action='retire_candidate'`, wake "
            "`Supervisor` immediately after settlement (`0s` delay) to branch and deploy the next "
            "stage from a `'mature'` parent."
        ),
    )


async def create_workflow_candidate(
    name: RequiredText,
    description: RequiredText,
    source_workflow: str | None = None,
    parent_exploration_ids: list[str] | None = None,
    target_inner_session: str | None = None,
    target_metrics: list[MetricTarget] | None = None,
    measurements: list[ExperimentMetricResult] | None = None,
    *,
    supervisor: SupervisorAgent,
) -> dict[str, object]:
    """Allocate `#0` or a branched candidate workflow directory `workspaces/<id>-<slug>/`.

    - Existing starting workflow (`ExplorationPool` empty + `source_workflow` set to
      `'task-inference'`, `'task-default'`, `'rsi-default'`, or an existing workflow directory
      path): snapshots that workflow into `workspaces/0-<slug>/` as `#0` (`status='mature'`).
    - Cold-start from scratch (`ExplorationPool` empty + `source_workflow` omitted): allocates an
      empty `workspaces/0-<slug>/` directory (`#0`, `status='exploring'`) for direct authoring.
    - Iterative evolution (`ExplorationPool` non-empty): copies the primary parent workflow
      directory (`parent_exploration_ids`, default `['0']`) into `workspaces/<id>-<slug>/`
      (`status='exploring'`) for direct editing.
    """
    workflow = supervisor.workflow
    revision = workflow.task.current_task
    if revision is None:
        raise ToolError("Cannot create a workflow candidate before a task revision is active.")

    clean_source = source_workflow.strip() if source_workflow and source_workflow.strip() else None
    raw_parents = [p.strip() for p in (parent_exploration_ids or ()) if p and p.strip()]
    is_pool_empty = workflow.exploration_pool.is_empty()

    source_dir: Path | None = None
    builtin_decl = (
        discover_builtin_workflows().get(clean_source)
        if clean_source is not None and not Path(clean_source).exists()
        else None
    )
    if is_pool_empty:
        if raw_parents:
            raise ToolError(
                "ExplorationPool is empty: omit `parent_exploration_ids` and either pass "
                "`source_workflow` to snapshot an existing starting workflow as `#0` or leave "
                "`source_workflow` unset to create `#0` from scratch."
            )
        parent_ids: list[str] = []
        if clean_source is not None:
            if builtin_decl is not None:
                source_dir = (
                    Path(inspect.getfile(load_workflow_class(clean_source))).resolve().parent
                )
            else:
                candidate_src = Path(clean_source).expanduser()
                if not candidate_src.is_absolute():
                    in_session = (workflow.session_directory / candidate_src).resolve()
                    candidate_src = in_session if in_session.exists() else candidate_src.resolve()
                else:
                    candidate_src = candidate_src.resolve()
                if not candidate_src.is_dir():
                    raise ToolError(
                        f"Baseline workflow directory does not exist: {candidate_src} "
                        "(pass an existing directory path, 'task-inference', 'task-default', or "
                        "'rsi-default', or omit `source_workflow` for cold-start creation)."
                    )
                source_dir = candidate_src
            try:
                verify_workflow_directory(source_dir)
            except Exception as error:
                raise ToolError(
                    f"Baseline workflow at {source_dir} could not be loaded: {error}"
                ) from error
    else:
        if clean_source is not None:
            base_item = workflow.exploration_pool.get(BASELINE_ID)
            raise ToolError(
                f"Baseline #0 is already registered at {base_item.code_workspace_path}; "
                "omit `source_workflow` and branch `#1..#N` via `parent_exploration_ids`."
            )
        parent_ids = list(dict.fromkeys(raw_parents or [BASELINE_ID]))
        for pid in parent_ids:
            parent_item = require_candidate_item(workflow, pid)
            if parent_item.status != "mature":
                raise ToolError(
                    f"Parent workflow #{pid} has status {parent_item.status!r} (only 'mature' "
                    f"workflows may be branched). Refine #{pid} in place inside "
                    f"`{parent_item.code_workspace_path}`, promote a verified #{pid} to 'mature' "
                    "first via `submit_supervision_turn(action='promote_candidate', "
                    f"candidate_id={pid!r}, continue_immediately=True)`, or retire a falsified "
                    "draft and branch from a 'mature' ancestor."
                )

    try:
        submission = ExplorationSubmission(
            name=name.strip(),
            description=description.strip(),
            parent_exploration_ids=parent_ids,
            target_metrics=list(target_metrics or ()),
        )
    except ValidationError as error:
        raise ToolError(f"Invalid candidate metadata: {error}") from error

    cfg = supervisor.agent_runtime.agent_config
    is_seeded_baseline = is_pool_empty and source_dir is not None and clean_source is not None
    if is_seeded_baseline:
        assert clean_source is not None
        valid_conditions = list(
            dict.fromkeys(m.condition for m in (measurements or ()) if m.status == "valid")
        )
        is_zh = contains_cjk(
            revision.task_submission.goal if revision is not None else submission.name
        )
        item = ExplorationItem(
            **submission.model_dump(),
            status="mature",
            experiment_result="succeeded",
            experiment_summary=(
                f"基线工作流快照（{clean_source}）。"
                if is_zh
                else f"Baseline workflow snapshot ({clean_source})."
            ),
            analysis_summary=(
                "已登记初始工作流基线 #0。"
                if is_zh
                else "Registered starting workflow baseline #0."
            ),
            measurements=list(measurements or ()),
            adopted_conditions=valid_conditions,
            workgroup_name=supervisor.workgroup.workgroup_name,
            explorer_name=supervisor.agent_name,
            explorer_model=cfg.model,
            checker_name=supervisor.agent_name,
            checker_model=cfg.model,
            workflow_source=clean_source,
        )
        record_entry = (
            f"# Baseline #0 — {submission.name}\n\n"
            f"- Source spec: `{clean_source}`\n\n{submission.description}\n"
        )
    else:
        item = ExplorationItem(
            **submission.model_dump(),
            status="exploring",
            workgroup_name=supervisor.workgroup.workgroup_name,
            explorer_name=supervisor.agent_name,
            explorer_model=cfg.model,
            workflow_source=workflow.active_workflow_source(),
        )
        record_entry = (
            f"# Candidate #{len(workflow.exploration_pool.list())} — {submission.name}\n\n"
            f"{submission.description}\n"
        )

    workflow.workspaces_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    assigned_id = workflow.exploration_pool.add(
        item,
        task_revision_number=revision.revision_number,
        record_entry=record_entry,
        workspace_root=workflow.workspaces_directory,
    )
    assert item.code_workspace_path is not None
    canonical_ws = Path(item.code_workspace_path).resolve()
    if source_dir is not None:
        if builtin_decl is not None and clean_source in ("task-default", "task-inference"):
            scaffold_overlay_workflow_directory(
                canonical_ws,
                builtin_name=clean_source,
                source_dir=source_dir,
            )
        else:
            copy_workflow_tree(source_dir, canonical_ws)
    else:
        parent_ws = resolve_parent_workspace_path(workflow, item)
        if parent_ws is not None and parent_ws.is_dir():
            copy_workflow_tree(parent_ws, canonical_ws)
        else:
            canonical_ws.mkdir(mode=0o700, parents=True, exist_ok=True)

    if target_inner_session and target_inner_session.strip():
        clean_target = target_inner_session.strip()
        workflow.bind_active_inner_session(clean_target)
        workflow.record_candidate_inner_session(
            assigned_id,
            clean_target,
            register_managed=True,
        )
    if assigned_id == BASELINE_ID:
        workflow.checkpoint.cold_start_baseline = not is_seeded_baseline
    if not is_seeded_baseline:
        supervisor.active_candidate_id = assigned_id

    workflow.shared_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    record_path = (
        workflow.exploration_pool.item_directory(assigned_id, item.name)
        / item.exploration_record_path
    )
    workflow.save_checkpoint()
    return {
        "candidate_id": assigned_id,
        "status": item.status,
        "workspace_path": str(canonical_ws),
        "record_path": str(record_path),
    }


def commit_supervision_turn(
    supervisor: SupervisorAgent,
    raw: SupervisionTurnDecision,
) -> SupervisionTurnDecision:
    """Validate `raw`, optionally publish `report_path`, and update `ExplorationPool` observation state."""
    workflow = supervisor.workflow
    if workflow.exploration_pool.is_empty():
        raise ToolError(
            "Before ending bootstrap, initialize `#0` via `create_workflow_candidate` "
            "(pass `source_workflow` for an existing starting workflow, or omit `source_workflow` "
            "to author `#0` from scratch)."
        )
    if raw.next_check_after_seconds < 10:
        raise ToolError("`next_check_after_seconds` must be an integer >= 10 seconds.")
    if raw.wake_after_inner_events < 1:
        raise ToolError("`wake_after_inner_events` must be an integer >= 1.")

    clean_cid = raw.candidate_id.strip() if raw.candidate_id and raw.candidate_id.strip() else None
    if raw.measurements:
        known_ids = {
            it.exploration_id
            for it in workflow.exploration_pool.list()
            if it.exploration_id is not None
        }
        if clean_cid and clean_cid in known_ids:
            anc_ids = workflow.exploration_pool.ancestor_ids(clean_cid)
        else:
            anc_ids = known_ids
        try:
            ExperimentReport(
                text="",
                summary=None,
                resources_released=True,
                measurements=list(raw.measurements),
            ).validate_measurements(anc_ids)
        except ValueError as error:
            raise ToolError(f"Invalid `measurements`: {error}") from error

    prior_obs = workflow.checkpoint.observing_candidate_id
    clean_inner = (
        raw.active_inner_session.strip()
        if raw.active_inner_session and raw.active_inner_session.strip()
        else workflow.checkpoint.active_inner_session
    )
    clean_obs = (
        raw.observing_candidate_id.strip()
        if raw.observing_candidate_id and raw.observing_candidate_id.strip()
        else (prior_obs if raw.action == "observe" else None)
    )

    if clean_obs is not None:
        obs_item = require_candidate_item(workflow, clean_obs)
        if obs_item.status == "retired":
            raise ToolError(
                f"Candidate #{clean_obs} is `retired` and cannot be observed; branch a new "
                "candidate via `create_workflow_candidate`."
            )
        if obs_item.status in ("exploring", "experimenting") and obs_item.code_workspace_path:
            try:
                verify_workflow_directory(Path(obs_item.code_workspace_path))
            except Exception as error:
                raise ToolError(
                    f"Candidate #{clean_obs} workflow directory failed load verification: {error}"
                ) from error

    revision = workflow.task.current_task
    clean_stop = (
        raw.confirmed_stop_condition.strip()
        if raw.confirmed_stop_condition and raw.confirmed_stop_condition.strip()
        else None
    )
    if clean_stop is not None:
        if raw.action not in ("promote_candidate", "finish"):
            raise ToolError(
                "`confirmed_stop_condition` may only be set with `action='promote_candidate'` "
                "or `action='finish'`."
            )
        declared = (
            revision.task_submission.constraints.stop_conditions if revision is not None else ()
        )
        if clean_stop not in declared:
            raise ToolError(
                f"`confirmed_stop_condition` {clean_stop!r} does not match any declared "
                f"`constraints.stop_conditions`: {list(declared)}."
            )

    if raw.action in ("retire_candidate", "promote_candidate"):
        if not clean_cid:
            raise ToolError(f"`{raw.action}` requires `candidate_id`.")
        item = require_candidate_item(workflow, clean_cid)
        if item.status in ("mature", "retired"):
            raise ToolError(f"Candidate #{clean_cid} is already finalized ({item.status}).")
        if raw.action == "retire_candidate" and clean_cid == BASELINE_ID:
            raise ToolError(
                "Cold-start baseline `#0` cannot be retired; refine `#0` in place inside "
                f"`{item.code_workspace_path}` or promote `#0` to `'mature'` and branch `#1`."
            )
        if not raw.analysis_summary or not raw.analysis_summary.strip():
            raise ToolError(f"`{raw.action}` requires a non-empty `analysis_summary`.")
        if raw.action == "promote_candidate":
            if not item.code_workspace_path or not Path(item.code_workspace_path).is_dir():
                raise ToolError(f"Candidate #{clean_cid} has no workflow directory on disk.")
            try:
                verify_workflow_directory(Path(item.code_workspace_path))
            except Exception as error:
                raise ToolError(
                    f"Cannot promote #{clean_cid} to `mature`; workflow load failed: {error}"
                ) from error

    elif raw.action == "finish":
        pool_items = workflow.exploration_pool.list()
        verified_authored_mature = [
            it
            for it in pool_items
            if it.status == "mature"
            and (it.exploration_id != BASELINE_ID or workflow.checkpoint.cold_start_baseline)
        ]
        if not verified_authored_mature:
            raise ToolError(
                "Promote at least one authored or refined workflow directory to `mature` via "
                "`action='promote_candidate'` (audited by `Checker`) before calling `finish`."
            )

    published_str: str | None = None
    raw_report = raw.report_path.strip() if raw.report_path and raw.report_path.strip() else None
    if raw_report is not None:
        try:
            published_path = supervisor.reports.publish(Path(raw_report), supervisor.review_path)
            published_str = str(published_path)
        except (OSError, ValueError) as error:
            raise ToolError(str(error)) from error
    elif (
        supervisor.review_path is not None
        and supervisor.review_path.is_file()
        and supervisor.review_path.stat().st_size > 0
    ):
        try:
            published_path = supervisor.reports.publish(
                supervisor.review_path, supervisor.review_path
            )
            published_str = str(published_path)
        except (OSError, ValueError) as error:
            raise ToolError(str(error)) from error

    resolved_obs = clean_obs
    if prior_obs and prior_obs != clean_obs:
        with suppress(ToolError):
            prev_obs_item = require_candidate_item(workflow, prior_obs)
            if prev_obs_item.status == "experimenting":
                workflow.exploration_pool.update(prior_obs, status="exploring")
    if clean_obs is not None:
        obs_item = require_candidate_item(workflow, clean_obs)
        sup_cfg = supervisor.agent_runtime.agent_config
        if clean_inner:
            workflow.record_candidate_inner_session(
                clean_obs,
                clean_inner,
                register_managed=True,
            )
        resolved_obs = None if obs_item.status in ("mature", "retired") else clean_obs
        workflow.checkpoint.observing_candidate_id = resolved_obs
        if raw.action == "observe" and obs_item.status == "exploring":
            is_zh = contains_cjk(
                revision.task_submission.goal if revision is not None else obs_item.name
            )
            target_label = clean_inner or "inner"
            workflow.exploration_pool.update(
                clean_obs,
                status="experimenting",
                experimenter_name=supervisor.agent_name,
                experimenter_model=sup_cfg.model,
                experiment_summary=(
                    f"已部署至内层会话 `{target_label}`。"
                    if is_zh
                    else f"Deployed onto inner session `{target_label}`."
                ),
                record_entry=(
                    f"\n## Supervisor Inner Deployment\n\n"
                    f"Activated on inner session `{clean_inner or 'inner'}`.\n"
                ),
            )
    elif raw.action == "observe":
        workflow.checkpoint.observing_candidate_id = None
    if raw.action in ("retire_candidate", "promote_candidate") and clean_cid and clean_inner:
        workflow.record_candidate_inner_session(
            clean_cid,
            clean_inner,
            register_managed=True,
        )

    return raw.model_copy(
        update={
            "report_path": published_str,
            "active_inner_session": clean_inner,
            "observing_candidate_id": resolved_obs,
            "candidate_id": clean_cid,
            "analysis_summary": raw.analysis_summary.strip() if raw.analysis_summary else None,
            "experiment_summary": raw.experiment_summary.strip()
            if raw.experiment_summary
            else None,
            "confirmed_stop_condition": clean_stop,
        }
    )


def verify_workflow_directory(workflow_dir: Path) -> type[BaseWorkflow]:
    """Verify `<workflow_dir>/workflow.py` imports cleanly and satisfies core `BaseWorkflow` contracts."""
    resolved = workflow_dir.expanduser().resolve()
    if not resolved.is_dir():
        raise ValueError(f"Workflow directory does not exist: {resolved}")
    workflow_cls = load_workflow_class_from_directory(resolved)
    if not getattr(workflow_cls, "workflow_name", "").strip():
        raise ValueError(f"{workflow_cls.__name__} must define a non-empty `workflow_name`.")
    agent_roles = getattr(workflow_cls, "agent_roles", None)
    if not isinstance(agent_roles, Mapping) or not agent_roles:
        raise ValueError(
            f"{workflow_cls.__name__} must register at least one role in `agent_roles`."
        )
    for role_key, role_cls in agent_roles.items():
        if not isinstance(role_cls, type) or not issubclass(role_cls, BaseAgent):
            raise TypeError(
                f"{workflow_cls.__name__}.agent_roles[{role_key!r}] must subclass `BaseAgent`."
            )
    kb_dir = resolved / KNOWLEDGE_BASE_DIR_NAME
    if kb_dir.is_dir():
        validate_knowledge_tree(kb_dir, source="builtin")
    return workflow_cls


def require_candidate_item(workflow: RsiDefaultWorkflow, candidate_id: str) -> ExplorationItem:
    """Fetch `candidate_id` from `ExplorationPool` or raise an actionable `ToolError`."""
    try:
        return workflow.exploration_pool.get(candidate_id)
    except FileNotFoundError as error:
        raise ToolError(f"Candidate #{candidate_id} does not exist in ExplorationPool.") from error


def resolve_parent_workspace_path(
    workflow: RsiDefaultWorkflow,
    item: ExplorationItem,
) -> Path | None:
    """Resolve `item`'s primary parent workflow directory on disk (or `#0` / `None` for cold start)."""
    for pid in item.parent_exploration_ids:
        try:
            parent = workflow.exploration_pool.get(pid)
        except FileNotFoundError:
            parent = None
        if (
            parent is not None
            and parent.code_workspace_path
            and Path(parent.code_workspace_path).is_dir()
        ):
            return Path(parent.code_workspace_path).resolve()
    if item.exploration_id != BASELINE_ID:
        return workflow.baseline_workspace_path()
    return None


def scaffold_overlay_workflow_directory(
    destination_dir: Path,
    *,
    builtin_name: str,
    source_dir: Path,
) -> None:
    """Scaffold a clean hot-switchable & standalone workflow directory extending `builtin_name`."""
    destination_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    prompts_root = destination_dir / "prompts"
    prompts_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    for role_subdir in (
        "common",
        "coordinator",
        "explorer",
        "experimenter",
        "checker",
        "verifier",
        "auditor",
    ):
        (prompts_root / role_subdir).mkdir(mode=0o700, parents=True, exist_ok=True)
    if builtin_name == "task-inference":
        base_import = "from forersi.workflows.task.inference import TaskInferenceWorkflow"
        base_cls = "TaskInferenceWorkflow"
        sub_cls = "EvolvedInferenceWorkflow"
    else:
        base_import = "from forersi.workflows.task.default import TaskDefaultWorkflow"
        base_cls = "TaskDefaultWorkflow"
        sub_cls = "EvolvedTaskWorkflow"

    workflow_py = (
        "# SPDX-License-Identifier: Apache-2.0\n"
        "# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project\n\n"
        f'"""Runnable & hot-switchable workflow candidate derived from `{builtin_name}`."""\n\n'
        "from pathlib import Path\n"
        "from typing import ClassVar\n\n"
        f"{base_import}\n\n"
        '__all__ = ["' + sub_cls + '"]\n\n'
        "WORKFLOW_DIR = Path(__file__).resolve().parent\n\n\n"
        f"class {sub_cls}({base_cls}):\n"
        f'    """Customize `{base_cls}` hooks, sibling modules, `prompts/`, and `knowledge_base/`."""\n\n'
        f'    workflow_name = "{builtin_name}"\n'
        f"    prompts_dirs: ClassVar[tuple[Path, ...]] = (\n"
        f'        WORKFLOW_DIR / "prompts",\n'
        f"        *{base_cls}.prompts_dirs,\n"
        f"    )\n"
        f"    knowledge_base_dirs: ClassVar[tuple[Path, ...]] = (\n"
        f'        WORKFLOW_DIR / "knowledge_base",\n'
        f"        *{base_cls}.knowledge_base_dirs,\n"
        f"    )\n"
    )
    write_private_text(destination_dir / "workflow.py", workflow_py, newline="\n")
    src_kb = source_dir / KNOWLEDGE_BASE_DIR_NAME
    if src_kb.is_dir():
        copy_knowledge_tree(src_kb, destination_dir / KNOWLEDGE_BASE_DIR_NAME)
