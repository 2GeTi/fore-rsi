# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""MCP tool handlers and Markdown draft readers for `ExplorerAgent`.

Explorers write long Markdown bodies (`record`, `experiment_spec`) directly to assigned `.md`
files on disk and pass lightweight structured metadata as typed MCP tool parameters so multi-KB
prose and code blocks never require JSON string escaping. MCP tool docstrings are presented
directly to the Explorer LLM; candidate workspace claim and reclamation policies live in
`workflows.task.default.workspaces`.
"""

from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from loguru import logger
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, PositiveInt, ValidationError

from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.experiment_report import (
    MetricTarget,
    validate_local_evidence,
)
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    ExplorationItem,
    ExplorationPool,
    ExplorationSubmission,
)
from forersi.workflow_runtimes.types import RequiredText, SingleLineText

from ...checkpoint import EvaluationMode
from ...reference_adoption import (
    ReferenceAdoptionSubmission,
    ReferenceNodeSelection,
    plan_reference_adoption,
)
from ...workspaces import (
    check_workspace_claim,
    frontier_leader_exploration_ids,
    release_empty_checkout,
    require_populated_checkout,
    same_directory,
)

if TYPE_CHECKING:
    from .agent import ExplorerAgent

__all__ = [
    "MAX_MARKDOWN_DRAFT_BYTES",
    "ConclusionDecision",
    "NextAction",
    "ParentNote",
    "announce_exploration_focus",
    "find_unmerged_component_leaders",
    "is_screen_verified_lookahead",
    "read_markdown_draft",
    "report_no_viable_direction",
    "submit_exploration_item",
    "submit_exploration_update",
    "submit_next_action",
    "submit_reference_adoption",
    "validate_required_units",
]


type NextAction = Literal[
    "continue_exploration",
    "start_new_round",
    "advance_experiment",
    "retry_experiment",
    "finish",
]

MAX_MARKDOWN_DRAFT_BYTES = 1024 * 1024


@dataclass(frozen=True)
class ConclusionDecision:
    """Validated Explorer conclusion decision returned by `submit_next_action`."""

    action: NextAction
    summary: str
    publish: bool


class ParentNote(BaseModel):
    """Attributed observation about an ancestor configuration discovered while implementing a child item."""

    model_config = ConfigDict(extra="forbid", strict=True)

    exploration_id: RequiredText
    note: RequiredText
    evidence: RequiredText


# ------------------------------------------------------------------
# Explorer MCP tools
# ------------------------------------------------------------------


async def submit_exploration_item(
    name: SingleLineText,
    description: RequiredText,
    parent_exploration_ids: list[RequiredText] | None = None,
    code_workspace_path: str | None = None,
    required_units: PositiveInt = 1,
    target_metrics: list[MetricTarget] | None = None,
    *,
    explorer: "ExplorerAgent",
) -> dict[str, str]:
    """Register baseline `#0` or a proposed direction after writing your Markdown record draft file.

    Write the proposal/baseline Markdown directly to your assigned `record` `.md` file (and for
    `#0`, write the baseline `experiment_spec` Markdown to your assigned `spec` `.md` file when a
    baseline benchmark applies), then pass `name` (concise plain-language phrase without cryptic
    abbreviations, <= 32 Chinese or <= 64 English chars), `description` (2-3 plain-language bullets),
    `parent_exploration_ids`, `code_workspace_path` (absolute path for `#0`, or `null` to
    auto-allocate `<session>/workspaces/<id>-<name>`), `required_units` (minimum units required by
    one candidate instance—`1` for single-device deliverables; `Experimenter` dynamically claims
    extra idle units when parallelizing conditions), and `target_metrics`. Returns the registered
    `exploration_id`, `code_workspace_path`, and `exploration_record_path`.
    """
    explorer.require_tool_submission(submit_exploration_item.__name__)
    if explorer.workflow.task.should_stop:
        raise ToolError("The task has stopped; no new exploration can be registered.")
    try:
        record_text = read_markdown_draft(explorer.record_draft_path, required=True, label="record")
        assert record_text is not None
        spec_text = (
            read_markdown_draft(explorer.spec_draft_path, required=False, label="experiment_spec")
            if explorer.spec_draft_path is not None
            else None
        )
        item = ExplorationSubmission(
            name=name,
            description=description,
            parent_exploration_ids=list(parent_exploration_ids or ()),
            code_workspace_path=code_workspace_path,
            experiment_spec=spec_text,
            required_units=required_units,
            target_metrics=list(target_metrics or ()),
        )
    except (OSError, ValidationError, ValueError) as error:
        raise ToolError(str(error)) from error

    exploration_pool = explorer.workflow.exploration_pool
    revision = explorer.workflow.task.current_task
    assert revision is not None
    try:
        validate_required_units(revision.task_submission, item.required_units)
    except ValueError as error:
        raise ToolError(str(error)) from error

    checkout: Path | None = None
    if item.code_workspace_path is not None:
        if not Path(item.code_workspace_path).is_absolute():
            raise ToolError(
                "Supply an absolute code_workspace_path, or null for an auto-allocated workspace."
            )
        checkout = Path(item.code_workspace_path).resolve()

    # Stage 1: Validate parent lineage and workspace exclusivity (baseline `#0` vs candidate branch).
    if exploration_pool.is_empty():
        if checkout is None:
            raise ToolError("Supply an absolute code_workspace_path for baseline #0.")
        if same_directory(checkout, explorer.workspaces_directory):
            raise ToolError("Use a baseline checkout, not the shared workspaces directory itself.")
        if item.parent_exploration_ids:
            raise ToolError("The baseline must be the first item and have no parents.")
        require_populated_checkout(checkout)
        status = "exploring"  # Baseline `#0` enters static Checker review and optional measurement.
    else:
        required_parent_id = explorer.required_parent_exploration_id
        if not item.parent_exploration_ids:
            raise ToolError(
                "Choose at least one parent for the proposed direction, such as the baseline."
            )
        existing_items = exploration_pool.list()
        items_by_id = {
            existing_item.exploration_id: existing_item
            for existing_item in existing_items
            if existing_item.exploration_id is not None
        }
        if required_parent_id is not None and required_parent_id not in item.parent_exploration_ids:
            req_item = items_by_id.get(required_parent_id)
            if req_item is None or req_item.status != "mature":
                raise ToolError(
                    f"Include the completed item {required_parent_id} as a direct parent, "
                    "or call `report_no_viable_direction` to release that retired continuation."
                )
        leader_ids = frontier_leader_exploration_ids(exploration_pool)
        settled_trunk_ids = {
            eid
            for eid, existing_item in items_by_id.items()
            if eid == BASELINE_ID
            or existing_item.status == "mature"
            or (existing_item.status == "retired" and eid in leader_ids)
        }
        for parent_id in item.parent_exploration_ids:
            parent = items_by_id.get(parent_id)
            if parent is None:
                raise ToolError(f"Parent {parent_id!r} is not in this exploration pool.")
            # Parallel branches may fork from `#0`, `mature` nodes, preserved metric-leading
            # (`best_source`) nodes, or multi-layer screen-verified in-flight lookahead subtrees.
            if parent_id in settled_trunk_ids or is_screen_verified_lookahead(
                parent_id, items_by_id, settled_trunk_ids
            ):
                continue
            # Allow continuations to build on a retired parent that completed analysis or experiments.
            if (
                parent_id == required_parent_id
                and parent.status == "retired"
                and (parent.analysis_summary or parent.experiment_result)
            ):
                continue
            if parent_id == required_parent_id:
                raise ToolError(
                    f"Continuation parent {parent_id!r} must be mature or a completed retired item."
                )
            raise ToolError(
                f"Parent {parent_id!r} is not mature, a current metric-leading node, or a "
                "screen-verified in-flight lookahead branch rooted on `#0`/`mature`/metric-leading "
                "ancestors. Run at least one fast screening stage on an in-flight parent before "
                "opening deeper child layers from it."
            )
        if checkout is not None:
            check_workspace_claim(
                checkout, existing_items, required_parent_id, explorer.workspaces_directory
            )
        normalized_name = " ".join(item.name.split()).casefold()
        for existing_item in existing_items:
            if existing_item.status == "rejected":
                continue
            if " ".join(existing_item.name.split()).casefold() == normalized_name:
                raise ToolError(
                    f"Direction name {item.name!r} duplicates existing item #{existing_item.exploration_id} "
                    f"({existing_item.status}, parents={existing_item.parent_exploration_ids}): "
                    f"{existing_item.description}. Re-check active in-flight siblings "
                    f"{exploration_pool.active_items_summary()} and either pursue an orthogonal direction "
                    "or give a genuinely distinct mechanism its own specific name."
                )
        try:
            explorer.workflow.validate_direction_submission(item, record_text)
        except ValueError as error:
            raise ToolError(str(error)) from error
        status = "exploring"

    # Stage 2: Reserve or auto-allocate `<session>/workspaces/<id>-<name>` and register the node in SQLite.
    subflow = getattr(explorer.workflow, "exploration", None)
    slot = subflow.slot_for_explorer(explorer) if subflow is not None else None
    round_started_at = slot.round_started_at if slot is not None else None
    exploration_item = ExplorationItem.model_validate(
        item.model_dump()
        | {
            "code_workspace_path": str(checkout) if checkout is not None else None,
            "workgroup_name": explorer.workgroup.workgroup_name,
            "explorer_name": explorer.agent_name,
            "explorer_model": explorer.agent_runtime.agent_config.model,
            "workflow_source": explorer.workflow.active_workflow_source(),
            "started_at_seconds": round(round_started_at, 3)
            if round_started_at is not None
            else None,
            "status": status,
        }
    )
    try:
        with ExitStack() as rollback:
            if not exploration_pool.is_empty() and checkout is not None and not checkout.exists():
                checkout.mkdir(parents=True, exist_ok=True)
                rollback.callback(
                    release_empty_checkout, str(checkout), explorer.workspaces_directory
                )
            exploration_item_id = exploration_pool.add(
                exploration_item,
                task_revision_number=revision.revision_number,
                record_entry=record_text,
                workspace_root=explorer.workspaces_directory if checkout is None else None,
            )
            rollback.pop_all()
    except (OSError, ValueError) as error:
        raise ToolError(str(error)) from error
    if slot is not None:
        slot.round_started_at = None
        slot.working_focus = None
    explorer.workflow.pin_node_workflow(exploration_item_id)
    explorer.current_exploration_item_id = exploration_item_id
    await explorer.workflow.refresh_frontier_brief()
    if exploration_item_id != BASELINE_ID:
        explorer.workflow.maybe_request_foundation_watchdog_review()
    exploration_record_path = exploration_pool.exploration_record_path(
        exploration_item_id, name=item.name
    )
    return {
        "exploration_id": exploration_item_id,
        "code_workspace_path": str(exploration_item.code_workspace_path or ""),
        "exploration_record_path": str(exploration_record_path),
    }


async def announce_exploration_focus(
    focus: SingleLineText,
    *,
    explorer: "ExplorerAgent",
) -> dict[str, str]:
    """Broadcast a 1-line summary of the bottleneck or synthesis you are currently investigating.

    Call or update this freely while investigating or running quick probes during direction
    selection so concurrent peer Explorers immediately see your active area and avoid duplicating
    the same direction before you formally register a node.
    """
    cleaned = focus.strip()[:160]
    if hasattr(explorer.workflow, "exploration"):
        slot = explorer.workflow.exploration.slot_for_explorer(explorer)
        if slot is not None:
            slot.working_focus = cleaned or None
    await explorer.workflow.refresh_frontier_brief()
    active_branches = [
        f"#{it.exploration_id} {it.name} ({it.explorer_name or 'unassigned'})"
        for it in explorer.workflow.exploration_pool.list()
        if it.status in ACTIVE_EXPLORATION_STATUSES and it.exploration_id != BASELINE_ID
    ]
    return {
        "working_focus": cleaned,
        "selecting_peers": (
            ", ".join(explorer.workflow.exploration.selecting_peer_names(exclude=explorer))
            if hasattr(explorer.workflow, "exploration")
            else ""
        ),
        "active_in_flight_branches": ", ".join(active_branches),
    }


async def report_no_viable_direction(
    reason: RequiredText, *, explorer: "ExplorerAgent"
) -> dict[str, bool]:
    """End this direction search without creating an item. Explain why no distinct, feasible work remains."""
    explorer.require_tool_submission(report_no_viable_direction.__name__)
    explorer.reported_no_viable_direction = True
    logger.info("{} found no viable direction: {}", explorer.get_full_name(), reason)
    return {"submitted": True}


async def submit_reference_adoption(
    rationale: RequiredText,
    nodes: list[ReferenceNodeSelection] | None = None,
    knowledge_sessions: list[SingleLineText] | None = None,
    *,
    explorer: "ExplorerAgent",
) -> dict[str, object]:
    """Stage selected `mature` or `valid`-verified nodes and/or `knowledge_base/` sessions from `--reference`.

    Pass `nodes=[{"session": "<ref>", "exploration_id": "<strongest_id>"}]` to seed `#0` directly
    from the strongest verified prior node without re-benchmarking old `#0` (or include `'0'`
    alongside orthogonal unmerged frontier nodes; use `[]` when importing only
    `knowledge_sessions`), `knowledge_sessions=["<ref>", ...]`, and a concise `rationale`
    justifying constraint and evaluation parity.
    """
    explorer.require_tool_submission(submit_reference_adoption.__name__)
    if explorer.workflow.task.should_stop:
        raise ToolError("The task has stopped; no reference adoption can be submitted.")
    if not explorer.workflow.exploration_pool.is_empty():
        raise ToolError("Reference nodes can only be adopted before baseline #0 is registered.")
    try:
        submission = ReferenceAdoptionSubmission(
            nodes=list(nodes or ()),
            knowledge_sessions=list(knowledge_sessions or ()),
            rationale=rationale,
        )
        plan = plan_reference_adoption(submission, workflow=explorer.workflow)
    except (ValidationError, ValueError) as error:
        raise ToolError(str(error)) from error
    explorer.staged_reference_adoption = plan
    return {
        "staged_nodes": [
            {
                "reference_session": node.reference.name,
                "source_id": node.source_id,
                "new_id": node.new_id,
                "projected_parents": node.remapped_parents,
            }
            for node in plan.nodes
        ],
        "knowledge_sessions": [ref.name for ref in plan.knowledge_sessions],
    }


async def submit_exploration_update(
    exploration_id: RequiredText,
    has_experiment: bool = True,
    required_units: PositiveInt | None = None,
    evaluation_mode: EvaluationMode | None = None,
    target_metrics: list[MetricTarget] | None = None,
    parent_notes: list[ParentNote] | None = None,
    supersede_queued_ids: list[SingleLineText] | None = None,
    *,
    explorer: "ExplorerAgent",
) -> dict[str, str]:
    """Submit an item's Markdown implementation notes and optional experiment spec.

    Write implementation notes directly to your assigned `record` `.md` file, and when
    `has_experiment=True`, write the evaluation request directly to your assigned `spec` `.md` file
    (pass `has_experiment=False` when no measurement run is needed). Optionally set
    `evaluation_mode` to `"screen"` for a fast targeted single-unit `reference` probe or `"full"`
    for full task evaluation, and pass `supersede_queued_ids` to withdraw any of your own
    still-queued weaker branches when compute slots are scarce.
    """
    explorer.require_tool_submission(submit_exploration_update.__name__)
    exploration_item_id = explorer.current_exploration_item_id
    assert exploration_item_id is not None
    exploration_pool = explorer.workflow.exploration_pool
    exploration_item = exploration_pool.get(exploration_item_id)
    if exploration_item.status != "exploring":
        raise ToolError("Only an active exploration item can submit work for review.")

    # Stage 1: Verify the claimed workspace still resolves to the registered path.
    assert exploration_item.code_workspace_path is not None
    checkout = Path(exploration_item.code_workspace_path)
    if checkout.resolve() != checkout:
        raise ToolError("Restore the registered checkout; its path now resolves elsewhere.")
    if exploration_item_id == BASELINE_ID:
        require_populated_checkout(checkout)
    elif not checkout.is_dir():
        raise ToolError(f"Prepare the registered workspace directory {checkout} before submitting.")

    # Stage 2: Read `.md` draft files, run workflow submission checks, and persist to `ExplorationPool`.
    try:
        if exploration_id != exploration_item_id:
            raise ValueError(
                f"Submission must target active exploration {exploration_item_id!r}, not {exploration_id!r}."
            )
        record_text = read_markdown_draft(explorer.record_draft_path, required=True, label="record")
        assert record_text is not None
        experiment_spec = (
            read_markdown_draft(explorer.spec_draft_path, required=True, label="experiment_spec")
            if has_experiment
            else None
        )
        effective_units = (
            (required_units or exploration_item.required_units) if has_experiment else 1
        )
        revision = explorer.workflow.task.current_task
        if has_experiment and revision is not None:
            validate_required_units(revision.task_submission, effective_units)
        exp_subflow = getattr(explorer.workflow, "experiments", None)
        superseded_targets: list[str] = []
        for raw_sid in supersede_queued_ids or ():
            sid = raw_sid.strip().lstrip("#")
            if not sid or sid in (BASELINE_ID, exploration_item_id):
                raise ValueError(f"Invalid `supersede_queued_ids` entry {raw_sid!r}.")
            try:
                queued_item = exploration_pool.get(sid)
            except (FileNotFoundError, KeyError) as exc:
                raise ValueError(
                    f"Unknown exploration item {sid!r} in `supersede_queued_ids`."
                ) from exc
            if queued_item.explorer_name and queued_item.explorer_name != explorer.agent_name:
                raise ValueError(
                    f"Cannot supersede #{sid} owned by peer {queued_item.explorer_name!r}; "
                    "only your own unstarted queued branches may be superseded."
                )
            if sid not in superseded_targets:
                superseded_targets.append(sid)

        explorer.workflow.validate_exploration_submission(
            exploration_item,
            record_markdown=record_text,
            experiment_spec=experiment_spec,
            evaluation_mode=evaluation_mode,
        )
        notes_list = list(parent_notes or ())
        ancestors = exploration_pool.ancestor_ids(exploration_item_id) if notes_list else set()
        notes: dict[str, list[str]] = {}
        for note in notes_list:
            if note.exploration_id not in ancestors:
                raise ValueError(
                    f"Exploration {note.exploration_id!r} is not an ancestor of {exploration_item_id!r}."
                )
            validate_local_evidence(
                note.evidence,
                local_roots=(explorer.workflow.session_directory, checkout),
                relative_base=exploration_pool.item_directory(
                    exploration_item_id, exploration_item.name
                ),
            )
            notes.setdefault(note.exploration_id, []).append(
                f"{note.note}\n\nEvidence: {note.evidence}"
            )
        parent_entries = {parent_id: "\n\n".join(entries) for parent_id, entries in notes.items()}
        if exploration_item_id == BASELINE_ID:
            heading = "Baseline evaluation request"
        else:
            stage_number = len(exploration_item.prior_stage_durations) + 1
            if exploration_item.experiment_result is not None:
                heading = "Experiment request revision"
            elif exploration_item.prior_stage_durations and has_experiment:
                heading = f"Stage {stage_number} submission"
            elif exploration_item.prior_stage_durations and not has_experiment:
                heading = f"Stage {stage_number} submission (no experiment)"
            else:
                heading = "Exploration submission"

        record = f"\n## {heading}\n\n{record_text}\n"
        for parent_id, entry in parent_entries.items():
            record += f"\n**Finding about parent #{parent_id}:**\n\n{entry}\n"
        if exploration_item.experiment_result is not None:
            if not experiment_spec:
                raise ValueError(
                    f"Experiment retry requires has_experiment=true and a non-empty spec file; conclude item #{exploration_item_id} instead if no run is needed."
                )
            exploration_pool.prepare_experiment_retry(
                exploration_item_id,
                experiment_spec=experiment_spec,
                record_entry=record,
                required_units=effective_units,
                target_metrics=target_metrics,
            )
            if parent_entries:
                exploration_pool.update(
                    exploration_item_id,
                    parent_entries=parent_entries,
                )
        else:
            extra: dict[str, object] = {
                "experiment_spec": experiment_spec,
                "required_units": effective_units,
            }
            if not has_experiment:
                extra["estimated_seconds"] = None
            if target_metrics is not None:
                extra["target_metrics"] = target_metrics
            exploration_pool.update(
                exploration_item_id,
                extra,
                record_entry=record,
                parent_entries=parent_entries or None,
            )
    except (OSError, ValidationError, ValueError) as error:
        raise ToolError(str(error)) from error
    if exp_subflow is not None and superseded_targets:
        for sid in superseded_targets:
            exp_subflow.cancel_queued_experiment(
                sid,
                f"Superseded by #{exploration_item_id} ({exploration_item.name})",
                actor=explorer.agent_name,
            )
    explorer.submitted_evaluation_mode = evaluation_mode if has_experiment else None
    return {"exploration_id": exploration_item_id}


async def submit_next_action(
    exploration_id: RequiredText,
    action: NextAction,
    analysis_summary: RequiredText,
    adopted_conditions: list[SingleLineText],
    publish: bool,
    *,
    explorer: "ExplorerAgent",
) -> dict[str, str]:
    """Record an item's conclusion, adopted conditions, and requested next workflow action.

    Write concise quantitative diagnostics and scoped boundary assumptions directly to your
    assigned `conclusion` `.md` file before calling this tool; pass a 1-2 sentence plain-language
    `analysis_summary`, `adopted_conditions` (`valid`-measured conditions where this node improves
    target metrics over `#0` and the frontier, or `[]` when banking any verified non-metric
    milestone—such as `shared/` evaluation/diagnostic infrastructure, a verified conceptual or
    theoretical paradigm, or a clean component/architectural foundation—without overwriting
    `best_value`), `publish` (`true` to promote any verified, durable milestone into `mature` via
    batch Checker review, `false` to self-retire), and `action`.
    """
    explorer.require_tool_submission(submit_next_action.__name__)
    item_id = explorer.current_exploration_item_id
    assert item_id is not None
    pool = explorer.workflow.exploration_pool
    item = pool.get(item_id)

    # Validate conclusion invariants, ensure every adopted condition has all-valid metrics,
    # and persist `analysis_summary` and `adopted_conditions` before returning `action` to `conclude_item`.
    try:
        if exploration_id != item_id:
            raise ValueError(
                f"Submission must target active exploration {item_id!r}, not {exploration_id!r}."
            )
        conclusion_record = read_markdown_draft(
            explorer.record_draft_path, required=False, label="conclusion record"
        )
        clear_empty_workspace = False
        if action in ("retry_experiment", "advance_experiment"):
            if item_id == BASELINE_ID and action == "advance_experiment":
                raise ValueError(
                    "Baseline item '0' cannot use 'advance_experiment'; use 'retry_experiment' to revise "
                    "baseline setup or finalize '#0' with publish=true."
                )
            if action == "retry_experiment" and item.experiment_result is None:
                raise ValueError(
                    "Cannot use 'retry_experiment' when no experiment report has been recorded on this item; "
                    "use 'advance_experiment' to continue to the next stage in place."
                )
            if adopted_conditions:
                raise ValueError(
                    f"Do not adopt conditions while requesting {action!r}; continue iterating first and adopt when finalizing the node."
                )
            if item_id != BASELINE_ID and publish:
                raise ValueError(
                    f"Set publish=false when requesting {action!r}; publish only when finalizing the node."
                )
        elif item_id == BASELINE_ID and not publish:
            raise ValueError(
                "Baseline item '0' must set publish=true so descendants retain the root reference node "
                "(or use action='retry_experiment' to fix broken baseline setup)."
            )
        elif item_id != BASELINE_ID and publish:
            checkout = Path(item.code_workspace_path) if item.code_workspace_path else None
            has_populated_checkout = bool(
                checkout is not None
                and checkout.is_dir()
                and any(path.name != ".git" for path in checkout.iterdir())
            )
            if adopted_conditions and not has_populated_checkout:
                raise ValueError(
                    f"Workspace {checkout} is empty; populate the candidate source checkout before adopting conditions ({adopted_conditions})."
                )
            if not has_populated_checkout and item.code_workspace_path:
                release_empty_checkout(item.code_workspace_path, explorer.workspaces_directory)
                clear_empty_workspace = True
        adoptable_conditions = item.adoptable_conditions if item.experiment_result else []
        if unknown := set(adopted_conditions).difference(adoptable_conditions):
            raise ValueError(
                f"Only conditions with valid measurements can be adopted. Check: {', '.join(sorted(unknown))}."
            )
        dedup_adopted = list(dict.fromkeys(adopted_conditions))
        explorer.workflow.validate_conclusion_submission(
            item,
            action=action,
            analysis_summary=analysis_summary,
            adopted_conditions=dedup_adopted,
            publish=publish,
            conclusion_markdown=conclusion_record,
        )
        record = f"\n**Next action — {action}:** {analysis_summary}\n"
        if conclusion_record:
            record += f"\n{conclusion_record}\n"
        update_fields: dict[str, object] = {
            "analysis_summary": analysis_summary,
            "adopted_conditions": dedup_adopted,
        }
        if clear_empty_workspace:
            update_fields["code_workspace_path"] = None
        pool.update(
            item_id,
            update_fields,
            record_entry=record,
        )
    except (OSError, ValidationError, ValueError) as error:
        raise ToolError(str(error)) from error
    explorer.next_action = ConclusionDecision(
        action=action,
        summary=analysis_summary,
        publish=publish,
    )
    return {"action": action}


# ------------------------------------------------------------------
# Lookahead lineage, Markdown draft, and resource-unit validation helpers
# ------------------------------------------------------------------


def is_screen_verified_lookahead(
    item_id: str,
    items_by_id: Mapping[str, ExplorationItem],
    settled_trunk_ids: frozenset[str] | set[str],
    *,
    visiting: frozenset[str] = frozenset(),
) -> bool:
    """Return True when `item_id` is an active screen-measured branch rooted on `settled_trunk_ids`."""
    if item_id in settled_trunk_ids:
        return True
    if item_id in visiting:
        return False
    candidate = items_by_id.get(item_id)
    if (
        candidate is None
        or candidate.status not in ACTIVE_EXPLORATION_STATUSES
        or not candidate.code_workspace_path
        or not Path(candidate.code_workspace_path).is_dir()
        or not candidate.prior_stage_evaluations
        or not candidate.parent_exploration_ids
    ):
        return False
    latest_stage = candidate.prior_stage_evaluations[-1]
    if not any(m.status != "failed" and m.value is not None for m in latest_stage.measurements):
        return False
    next_visiting = visiting | {item_id}
    return all(
        is_screen_verified_lookahead(
            parent_id,
            items_by_id,
            settled_trunk_ids,
            visiting=next_visiting,
        )
        for parent_id in candidate.parent_exploration_ids
    )


def find_unmerged_component_leaders(
    exploration_pool: ExplorationPool,
) -> list[dict[str, object]]:
    """Return `mature` per-metric leaders not yet combined into the primary `valid` leader trunk."""
    catalog = exploration_pool.comparison_catalog()
    if not catalog:
        return []
    items = exploration_pool.list()
    items_by_id = {it.exploration_id: it for it in items if it.exploration_id is not None}
    raw_primary = str(catalog[0].get("best_source") or "").lstrip("#").strip()
    primary_id = raw_primary if raw_primary in items_by_id else BASELINE_ID
    primary_covered = (
        {primary_id, *exploration_pool.ancestor_ids(primary_id)}
        if primary_id in items_by_id and primary_id != BASELINE_ID
        else {BASELINE_ID}
    )

    leaders_by_id: dict[str, dict[str, object]] = {}
    for row in catalog:
        for src_key, val_key, gain_key, m_status in (
            ("best_source", "best_value", "best_vs_baseline", "valid"),
            (
                "best_reference_source",
                "best_reference_value",
                "best_reference_vs_baseline",
                "reference",
            ),
        ):
            raw_src = str(row.get(src_key) or "").lstrip("#").strip()
            if not raw_src or raw_src == BASELINE_ID or raw_src in primary_covered:
                continue
            cand = items_by_id.get(raw_src)
            if cand is None or cand.status != "mature":
                continue
            entry = leaders_by_id.setdefault(
                raw_src,
                {
                    "exploration_id": raw_src,
                    "name": cand.name,
                    "leading_metrics": [],
                },
            )
            metric_list = entry["leading_metrics"]
            if isinstance(metric_list, list):
                metric_list.append(
                    {
                        "condition": row.get("condition"),
                        "metric": row.get("metric"),
                        "status": m_status,
                        "value": row.get(val_key),
                        "vs_baseline": row.get(gain_key),
                    }
                )

    candidate_ids = set(leaders_by_id)
    if primary_id != BASELINE_ID and items_by_id[primary_id].status == "mature":
        candidate_ids.add(primary_id)
    has_reference_only_leader = len(leaders_by_id) == 1 and any(
        isinstance(m, dict) and m.get("status") == "reference"
        for row in leaders_by_id.values()
        if isinstance(row_metrics := row.get("leading_metrics"), list)
        for m in row_metrics
    )
    if len(candidate_ids) < 2 and not has_reference_only_leader:
        return []

    for active in items:
        if active.status in ACTIVE_EXPLORATION_STATUSES:
            active_ancestors = {
                *active.parent_exploration_ids,
                *(
                    exploration_pool.ancestor_ids(active.exploration_id)
                    if active.exploration_id
                    else ()
                ),
            }
            if candidate_ids.issubset(active_ancestors):
                return []

    if (
        primary_id != BASELINE_ID
        and primary_id not in leaders_by_id
        and items_by_id[primary_id].status == "mature"
        and leaders_by_id
    ):
        primary_item = items_by_id[primary_id]
        return [
            {
                "exploration_id": primary_id,
                "name": primary_item.name,
                "leading_metrics": [
                    {
                        "condition": catalog[0].get("condition"),
                        "metric": catalog[0].get("metric"),
                        "status": "valid",
                        "value": catalog[0].get("best_value"),
                        "vs_baseline": catalog[0].get("best_vs_baseline"),
                    }
                ],
            },
            *leaders_by_id.values(),
        ]
    return list(leaders_by_id.values())


def read_markdown_draft(path: Path | None, *, required: bool, label: str) -> str | None:
    """Read a regular UTF-8 Markdown draft file (`<= 1 MiB`), enforcing `required` non-emptiness."""
    if path is None or path.is_symlink() or not path.is_file():
        if required:
            raise ValueError(
                f"Write the Markdown {label} directly to `{path}` before calling this tool."
            )
        return None
    size = path.stat().st_size
    if size > MAX_MARKDOWN_DRAFT_BYTES:
        raise ValueError(
            f"Markdown {label} file `{path}` ({size} bytes) exceeds the 1 MiB limit; keep raw logs in artifacts or remote storage."
        )
    content = path.read_text(encoding="utf-8").strip()
    if not content:
        if required:
            raise ValueError(f"Markdown {label} file `{path}` must not be empty.")
        return None
    return content


def validate_required_units(task_submission: object, required_units: int) -> None:
    """Verify `required_units` fits within `experiment_resources.units` when Experimenters run in-team."""
    from forersi.workflow_runtimes.task import TaskSubmission

    assert isinstance(task_submission, TaskSubmission)
    if task_submission.agent_team.roles.get("Experimenter"):
        configured_units = max(
            1, len(task_submission.constraints.resources.experiment_resources.units)
        )
        if required_units > configured_units:
            raise ValueError(
                f"required_units ({required_units}) exceeds the {configured_units} configured "
                "experiment_resources.units; keep required_units within the declared pool."
            )
