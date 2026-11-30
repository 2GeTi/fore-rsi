# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""MCP tool handlers, JSON submission schemas, and checkout-ownership guards for `ExplorerAgent`.

MCP tool docstrings (`submit_exploration_item`, `report_no_viable_direction`,
`submit_exploration_update`, `submit_next_action`) are presented directly to the Explorer
LLM; filesystem reservation and rollback invariants are documented in `#` comments and
helper docstrings below.
"""

from contextlib import ExitStack, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from loguru import logger
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from fore_rsi.reporting import BASELINE_ID
from fore_rsi.workflow_runtimes.experiment_report import (
    EXPERIMENT_TIER_ORDER,
    ExperimentTier,
    MetricTarget,
    validate_local_evidence,
)
from fore_rsi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationSubmission,
    read_submission,
)
from fore_rsi.workflow_runtimes.types import RequiredText, SingleLineText

if TYPE_CHECKING:
    from .agent import ExplorerAgent


type NextAction = Literal[
    "continue_exploration",
    "start_new_round",
    "advance_experiment",
    "retry_experiment",
    "finish",
]

EXPLORATION_UPDATE_FILENAME = "exploration_update.json"
EXPLORATION_CONCLUSION_FILENAME = "exploration_conclusion.json"


class ExplorationProposal(ExplorationSubmission):
    """JSON payload written to `.exploration_proposal.json` when registering baseline `#0` or a new direction."""

    record: RequiredText


class ParentNote(BaseModel):
    """Attributed observation about an ancestor configuration discovered while implementing a child item."""

    model_config = ConfigDict(extra="forbid", strict=True)

    exploration_id: RequiredText
    note: RequiredText
    evidence: RequiredText


class ExplorationUpdate(BaseModel):
    """JSON payload (`exploration_update.json`) submitting implementation notes and experiment commands."""

    model_config = ConfigDict(extra="forbid", strict=True)

    exploration_id: RequiredText
    record: RequiredText
    experiment_commands: list[RequiredText]
    experiment_tier: ExperimentTier | None = None
    required_units: PositiveInt = 1
    target_metrics: list[MetricTarget] | None = None
    parent_notes: list[ParentNote] = Field(default_factory=list)


class ExplorationConclusion(BaseModel):
    """JSON payload (`exploration_conclusion.json`) recording analysis, adopted conditions, and next action."""

    model_config = ConfigDict(extra="forbid", strict=True)

    exploration_id: RequiredText
    action: NextAction
    analysis_summary: RequiredText
    adopted_conditions: list[SingleLineText]
    publish: bool
    record: RequiredText | None = None


# ------------------------------------------------------------------
# Explorer MCP tools
# ------------------------------------------------------------------


async def submit_exploration_item(*, explorer: "ExplorerAgent") -> dict[str, str]:
    """Read the baseline or proposal from your assigned file and return the registered ID and record path."""
    explorer.require_tool_submission(submit_exploration_item.__name__)
    if explorer.workflow.task.should_stop:
        raise ToolError("The task has stopped; no new exploration can be registered.")
    assert explorer.submission_path is not None
    try:
        item = read_submission(explorer.submission_path, ExplorationProposal)
    except ValueError as error:
        raise ToolError(str(error)) from error
    exploration_pool = explorer.workflow.exploration_pool
    revision = explorer.workflow.task.current_task
    assert revision is not None
    if revision.task_submission.agent_team.roles.get("Experimenter"):
        configured_units = max(
            1, len(revision.task_submission.constraints.resources.experiment_resources.units)
        )
        if item.required_units > configured_units:
            raise ToolError(
                f"required_units ({item.required_units}) exceeds the {configured_units} configured "
                "experiment_resources.units; keep required_units within the declared pool."
            )
    if not item.code_workspace_path or not Path(item.code_workspace_path).is_absolute():
        raise ToolError("Supply an absolute code_workspace_path.")
    checkout = Path(item.code_workspace_path).resolve()

    # Stage 1: Validate parent lineage and workspace exclusivity (baseline `#0` vs candidate branch).
    if exploration_pool.is_empty():
        if same_directory(checkout, explorer.code_directory):
            raise ToolError("Use a baseline checkout, not the shared code directory itself.")
        if item.parent_exploration_ids:
            raise ToolError("The baseline must be the first item and have no parents.")
        if item.experiment_tier != "full":
            raise ToolError("Baseline item '0' must use experiment_tier='full'.")
        require_populated_checkout(checkout)
        status = "exploring"  # Baseline `#0` enters static Checker review and optional measurement.
    else:
        required_parent_id = explorer.required_parent_exploration_id
        if required_parent_id is not None and required_parent_id not in item.parent_exploration_ids:
            raise ToolError(f"Include the completed item {required_parent_id} as a direct parent.")
        if not item.parent_exploration_ids:
            raise ToolError("Choose at least one parent for the proposed direction, such as the baseline.")
        existing_items = exploration_pool.list()
        items_by_id = {existing_item.exploration_id: existing_item for existing_item in existing_items}
        for parent_id in item.parent_exploration_ids:
            parent = items_by_id.get(parent_id)
            if parent is None:
                raise ToolError(f"Parent {parent_id!r} is not in this exploration pool.")
            # Parallel branches may fork from `#0`'s clean read-only checkout while `#0` is being measured.
            if parent.status == "mature" or parent_id == BASELINE_ID:
                continue
            # Allow continuations to build on a retired parent that completed analysis or experiments.
            if (parent_id == required_parent_id and parent.status == "retired"
                    and (parent.analysis_summary or parent.experiment_result)):
                continue
            if parent_id == required_parent_id:
                raise ToolError(f"Continuation parent {parent_id!r} must be mature or a completed retired item.")
            raise ToolError(f"Parent {parent_id!r} is not mature. Choose a mature item in this pool.")
        check_workspace_claim(checkout, existing_items, required_parent_id, explorer.code_directory)
        status = "pending_confirmation"

    # Stage 2: Create the checkout directory (for `samefile` alias detection by concurrent peers) and
    # register the node in `ExplorationPool`, unwinding any empty checkout if SQLite registration fails.
    exploration_item = ExplorationItem(
        **(item.model_dump(exclude={"record"}) | {"code_workspace_path": str(checkout)}),
        status=status,
    )
    try:
        with ExitStack() as rollback:
            if status == "pending_confirmation" and not checkout.exists():
                checkout.mkdir(parents=True, exist_ok=True)
                rollback.callback(release_empty_checkout, str(checkout), explorer.code_directory)
            exploration_item_id = exploration_pool.add(
                exploration_item, task_revision_number=revision.revision_number, record_entry=item.record,
            )
            rollback.pop_all()
    except (OSError, ValueError) as error:
        raise ToolError(str(error)) from error
    explorer.current_exploration_item_id = exploration_item_id
    exploration_record_path = exploration_pool.exploration_record_path(exploration_item_id, name=item.name)
    return {"exploration_id": exploration_item_id, "exploration_record_path": str(exploration_record_path)}


async def report_no_viable_direction(reason: RequiredText, *, explorer: "ExplorerAgent") -> dict[str, bool]:
    """End this direction search without creating an item. Explain why no distinct, feasible work remains."""
    explorer.require_tool_submission(report_no_viable_direction.__name__)
    logger.info("{} found no viable direction: {}", explorer.get_full_name(), reason)
    return {"submitted": True}


async def submit_exploration_update(*, explorer: "ExplorerAgent") -> dict[str, str]:
    """Read the assigned item file and submit its work and experiment plan for Checker review."""
    explorer.require_tool_submission(submit_exploration_update.__name__)
    exploration_item_id = explorer.current_exploration_item_id
    assert exploration_item_id is not None and explorer.submission_path is not None
    exploration_pool = explorer.workflow.exploration_pool
    exploration_item = exploration_pool.get(exploration_item_id)
    if exploration_item.status != "exploring":
        raise ToolError("Only an active exploration item can submit work for review.")

    # Stage 1: Verify the claimed checkout still resolves to the registered path and contains source files.
    assert exploration_item.code_workspace_path is not None
    checkout = Path(exploration_item.code_workspace_path)
    if checkout.resolve() != checkout:
        raise ToolError("Restore the registered checkout; its path now resolves elsewhere.")
    require_populated_checkout(checkout)

    # Stage 2: Validate `exploration_update.json`, verify parent note citations, and persist to `ExplorationPool`.
    # Invariant: `submitted_parent_entries` are stashed on `explorer` and written to parent records only
    # after Checker approves the implementation in `ExplorationSubflow.implement_and_review_item`.
    try:
        update = read_submission(explorer.submission_path, ExplorationUpdate)
        if update.exploration_id != exploration_item_id:
            raise ValueError(f"This file must describe exploration {exploration_item_id!r}.")
        effective_units = update.required_units if update.experiment_commands else 1
        revision = explorer.workflow.task.current_task
        if (
            update.experiment_commands
            and revision is not None
            and revision.task_submission.agent_team.roles.get("Experimenter")
        ):
            configured_units = max(
                1, len(revision.task_submission.constraints.resources.experiment_resources.units)
            )
            if effective_units > configured_units:
                raise ValueError(
                    f"required_units ({effective_units}) exceeds the {configured_units} configured "
                    "experiment_resources.units; keep required_units within the declared pool."
                )
        ancestors = exploration_pool.ancestor_ids(exploration_item_id) if update.parent_notes else set()
        notes: dict[str, list[str]] = {}
        for note in update.parent_notes:
            if note.exploration_id not in ancestors:
                raise ValueError(f"Exploration {note.exploration_id!r} is not an ancestor of {exploration_item_id!r}.")
            validate_local_evidence(
                note.evidence, local_roots=(explorer.workflow.session_directory, checkout),
                relative_base=exploration_pool.item_directory(exploration_item_id, exploration_item.name),
            )
            notes.setdefault(note.exploration_id, []).append(f"{note.note}\n\nEvidence: {note.evidence}")
        parent_entries = {parent_id: "\n\n".join(entries) for parent_id, entries in notes.items()}
        if exploration_item_id == BASELINE_ID:
            if update.experiment_tier is not None and update.experiment_tier != "full":
                raise ValueError(
                    "Baseline item '0' must use experiment_tier='full' (or omit experiment_tier)."
                )
            heading = "Baseline command revision"
        else:
            if update.experiment_commands:
                if update.experiment_tier is None:
                    raise ValueError(
                        "Specify experiment_tier ('micro', 'probe', or 'full') whenever experiment_commands is non-empty."
                    )
                if exploration_item.prior_experiment_tiers:
                    last_tier = exploration_item.prior_experiment_tiers[-1]
                    if EXPERIMENT_TIER_ORDER[update.experiment_tier] <= EXPERIMENT_TIER_ORDER[last_tier]:
                        higher = [
                            repr(tier)
                            for tier, rank in EXPERIMENT_TIER_ORDER.items()
                            if rank > EXPERIMENT_TIER_ORDER[last_tier]
                        ]
                        raise ValueError(
                            f"Stage promotion must escalate experiment_tier above {last_tier!r} "
                            f"(choose {' or '.join(higher)})."
                        )
            stage_number = len(exploration_item.prior_experiment_tiers) + 1
            if exploration_item.prior_experiment_tiers and update.experiment_commands and update.experiment_tier is not None:
                heading = f"Stage {stage_number} submission (tier: `{update.experiment_tier}`)"
            elif exploration_item.prior_experiment_tiers and not update.experiment_commands:
                heading = f"Stage {stage_number} conclusion submission (no additional experiment)"
            elif update.experiment_commands and update.experiment_tier is not None:
                heading = f"Implementation submission (tier: `{update.experiment_tier}`)"
            else:
                heading = "Implementation submission"

        record = f"\n## {heading}\n\n{update.record}\n"
        for parent_id, entry in parent_entries.items():
            record += f"\n**Finding about parent #{parent_id}:**\n\n{entry}\n"
        if exploration_item_id == BASELINE_ID and exploration_item.experiment_result is not None:
            if not update.experiment_commands:
                raise ValueError(
                    "Baseline retry requires non-empty experiment_commands; conclude baseline #0 instead if no command should run."
                )
            exploration_pool.prepare_experiment_retry(
                exploration_item_id,
                experiment_commands=update.experiment_commands,
                record_entry=record,
                required_units=effective_units,
                target_metrics=update.target_metrics,
            )
        else:
            extra: dict[str, object] = {"required_units": effective_units}
            if update.experiment_tier is not None:
                extra["experiment_tier"] = update.experiment_tier
            if update.target_metrics is not None:
                extra["target_metrics"] = update.target_metrics
            exploration_pool.update(
                exploration_item_id,
                record_entry=record,
                experiment_commands=update.experiment_commands,
                **extra,
            )
    except (OSError, ValueError) as error:
        raise ToolError(str(error)) from error
    explorer.submitted_parent_entries = parent_entries
    return {"exploration_id": exploration_item_id}


async def submit_next_action(*, explorer: "ExplorerAgent") -> dict[str, str]:
    """Read the item's conclusion file and pass its requested next action to the workflow."""
    explorer.require_tool_submission(submit_next_action.__name__)
    item_id = explorer.current_exploration_item_id
    assert item_id is not None and explorer.submission_path is not None
    pool = explorer.workflow.exploration_pool
    item = pool.get(item_id)

    # Validate `exploration_conclusion.json`, ensure every adopted condition has all-valid metrics,
    # and persist `analysis_summary` and `adopted_conditions` before returning `action` to `conclude_item`.
    try:
        conclusion = read_submission(explorer.submission_path, ExplorationConclusion)
        if conclusion.exploration_id != item_id:
            raise ValueError(f"This file must describe exploration {item_id!r}.")
        if conclusion.action == "retry_experiment":
            if item_id != BASELINE_ID:
                raise ValueError(
                    "Only baseline item '0' may use 'retry_experiment'; conclude this item and propose a child exploration instead."
                )
            if item.experiment_result is None:
                raise ValueError(
                    "Cannot retry baseline experiment when no experiment report has been recorded."
                )
            if conclusion.adopted_conditions:
                raise ValueError(
                    "Do not adopt conditions while requesting 'retry_experiment'; retry first."
                )
        elif conclusion.action == "advance_experiment":
            if item_id == BASELINE_ID:
                raise ValueError(
                    "Baseline item '0' already runs at 'full' tier; use 'retry_experiment' only for broken baseline commands."
                )
            if item.experiment_result is None:
                raise ValueError(
                    "Cannot use 'advance_experiment' when no experiment report has been recorded on this item."
                )
            if item.experiment_tier == "full":
                raise ValueError(
                    "Item already ran at 'full' tier; choose 'continue_exploration', 'start_new_round', or 'finish'."
                )
            if item.measurements and all(m.status == "failed" for m in item.measurements):
                raise ValueError(
                    "Cannot promote an item via 'advance_experiment' when all recorded screening measurements failed; "
                    "conclude this item and revise the implementation in a child exploration."
                )
            if conclusion.adopted_conditions:
                raise ValueError(
                    "Do not adopt conditions on a screening stage; escalate to 'full' evaluation first."
                )
            if conclusion.publish:
                raise ValueError(
                    "Set publish=false when requesting 'advance_experiment'; publish only when finalizing the item."
                )
        elif item_id == BASELINE_ID and not conclusion.publish:
            raise ValueError(
                "Baseline item '0' must set publish=true so descendants retain the root reference node "
                "(or use action='retry_experiment' to fix broken baseline commands)."
            )
        elif item_id != BASELINE_ID:
            only_screened = (
                item.experiment_result is not None and item.experiment_tier != "full"
            ) or (bool(item.prior_experiment_tiers) and item.experiment_result is None)
            if conclusion.publish and only_screened:
                stage_label = (
                    item.experiment_tier
                    if item.experiment_result is not None
                    else item.prior_experiment_tiers[-1]
                )
                raise ValueError(
                    f"Cannot publish item {item_id!r} as mature from a {stage_label!r} screening run; "
                    "escalate with action='advance_experiment' to 'full' before publishing, or set publish=false."
                )
            if conclusion.adopted_conditions and (only_screened or item.experiment_tier != "full"):
                raise ValueError(
                    "Only 'full' evaluations may adopt conditions; leave adopted_conditions empty on screening items."
                )
        adoptable_conditions = item.adoptable_conditions if item.experiment_result else []
        if unknown := set(conclusion.adopted_conditions).difference(adoptable_conditions):
            raise ValueError(f"Only conditions with valid measurements can be adopted. Check: {', '.join(sorted(unknown))}.")
        record = f"\n**Next action — {conclusion.action}:** {conclusion.analysis_summary}\n"
        if conclusion.record:
            record += f"\n{conclusion.record}\n"
        pool.update(
            item_id, record_entry=record, analysis_summary=conclusion.analysis_summary,
            adopted_conditions=list(dict.fromkeys(conclusion.adopted_conditions)),
        )
    except (OSError, ValueError) as error:
        raise ToolError(str(error)) from error
    explorer.next_action = conclusion.action, conclusion.analysis_summary, conclusion.publish
    return {"action": conclusion.action}


# ------------------------------------------------------------------
# Candidate source-checkout claim and cleanup helpers
# ------------------------------------------------------------------


def check_workspace_claim(
    checkout: Path, existing_items: list[ExplorationItem], required_parent_id: str | None, code_directory: Path,
) -> None:
    """Verify `checkout` is either an unused path under `code_directory` or a valid retired-parent handoff.

    Called by `submit_exploration_item` for every non-baseline proposal.

    Ownership rules:
        `checkout` overlaps another item's parent/child path --> reject (`ToolError`)
        `checkout` matches an existing item's path:
            +-- single leaf owner is `required_parent_id` with `status == "retired"` --> allow handoff
            +-- otherwise (mature baseline, active peer, or already handed off)      --> reject
        `checkout` is unclaimed:
            +-- empty/non-existent path inside `<session>/code/` --> allow new checkout
            +-- outside `code_directory` or already non-empty    --> reject
    """
    existing = next(path for path in (checkout, *checkout.parents) if path.exists())
    if not existing.is_dir():
        raise ToolError(f"Cannot create a checkout at {checkout}: {existing} is not a directory.")
    if same_directory(checkout, code_directory) or inside_directory(code_directory, checkout):
        raise ToolError("Choose a checkout for this item, not the shared code directory or its parent.")
    managed = inside_directory(checkout, code_directory)
    checkout_history = []
    for item in existing_items:
        if not item.code_workspace_path:
            continue
        occupied = Path(item.code_workspace_path).resolve()
        if same_directory(occupied, checkout):
            checkout_history.append(item)
        elif inside_directory(checkout, occupied) or inside_directory(occupied, checkout):
            # Permit `<session>/code/<candidate>` when the session cache lives inside baseline `#0`'s repo.
            if not item.parent_exploration_ids and managed and inside_directory(code_directory, occupied):
                continue
            raise ToolError(f"The checkout overlaps item {item.exploration_id} at {occupied}.")
    if checkout_history:
        # Invariant: Ancestors retain their historical `code_workspace_path`; only the unique leaf
        # of that path's lineage may transfer ownership, and only when retired for continuation.
        predecessors = {parent_id for item in checkout_history for parent_id in item.parent_exploration_ids}
        owners = [item for item in checkout_history if item.exploration_id not in predecessors]
        if len(owners) != 1 or owners[0].exploration_id != required_parent_id or owners[0].status != "retired":
            raise ToolError(
                f"Only a continuation of the current retired owner can reuse {checkout}. Choose an independent checkout."
            )
        require_populated_checkout(checkout)
    elif not managed:
        raise ToolError(f"Choose a new checkout under {code_directory} or reuse the continuation parent's checkout.")
    elif checkout.is_dir() and any(checkout.iterdir()):
        raise ToolError("Choose an unused directory for the new checkout.")


def same_directory(left: Path, right: Path) -> bool:
    """Return True if `left` and `right` share the same path string or existing filesystem inode."""
    if str(left) == str(right):
        return True
    try:
        return left.samefile(right)
    except FileNotFoundError:
        return False


def inside_directory(path: Path, directory: Path) -> bool:
    """Return True if `directory` is an ancestor of `path` (by string or `samefile` identity)."""
    return any(same_directory(parent, directory) for parent in path.parents)


def release_empty_checkout(checkout_path: str | None, code_directory: Path) -> None:
    """Remove an empty directory under `code_directory` when a direction proposal is rejected or rolled back.

    Called by `submit_exploration_item`, `submit_direction_check`, and
    `ExplorationSubflow.retire_pending_direction`; never follows symlinks or deletes files.
    """
    if not checkout_path:
        return
    checkout = Path(checkout_path)
    with suppress(OSError):
        if checkout.is_symlink():
            return
        if inside_directory(checkout.resolve(), code_directory.resolve()):
            checkout.rmdir()


def require_populated_checkout(checkout: Path) -> None:
    """Raise `ToolError` unless `checkout` is a directory containing at least one entry besides `.git`."""
    if not checkout.is_dir() or not any(path.name != ".git" for path in checkout.iterdir()):
        raise ToolError(f"Prepare the source files in {checkout} before submitting.")
