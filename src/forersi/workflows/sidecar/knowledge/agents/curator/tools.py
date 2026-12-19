# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""MCP tools and step schema owned by `SidecarKnowledgeWorkflow`'s continuous `Curator` role."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationSubmission,
)
from forersi.workflow_runtimes.knowledge_base import (
    KNOWLEDGE_BASE_DIR_NAME,
    KNOWLEDGE_KIND,
    validate_knowledge_tree,
)
from forersi.workflow_runtimes.knowledge_trees import (
    copy_knowledge_tree,
    diff_knowledge_trees,
    initialize_empty_knowledge_tree,
    mirror_knowledge_tree,
    resolve_source_knowledge_dir,
)
from forersi.workflow_runtimes.types import RequiredText

if TYPE_CHECKING:
    from forersi.workflow_runtimes.task import TaskRevision

    from ...workflow import SidecarKnowledgeWorkflow
    from .agent import CuratorAgent

__all__ = [
    "CurationAction",
    "CurationTurnDecision",
    "commit_curation_turn",
    "create_knowledge_batch",
    "effective_sync_target_dir",
    "require_batch_item",
    "resolve_parent_knowledge_dir",
    "resolve_parent_knowledge_dirs",
]

SLUG_CLEAN_RE = re.compile(r"[^a-z0-9]+")

type CurationAction = Literal[
    "continue_curation",
    "promote_batch",
    "retire_batch",
    "finish",
]


class CurationTurnDecision(BaseModel):
    """Commit this turn's knowledge-curation decision.

    - `'promote_batch'`: validate `candidate_id`'s `knowledge_base/` tree and submit it to `Checker`
      for independent blind verification and `mature` promotion.
    - `'continue_curation'`: continue researching or editing an open batch in the next turn.
    - `'retire_batch'`: discard `candidate_id` (`status='retired'`) and reclaim its workspace.
    - `'finish'`: request holistic `Checker` audit (and optional formal `sync_target_dir` write-back)
      once at least one non-baseline batch is `'mature'`.
    """

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_curation_turn"

    action: CurationAction = Field(
        description="Turn outcome: 'promote_batch', 'continue_curation', 'retire_batch', or 'finish'."
    )
    analysis_summary: RequiredText = Field(
        description="Concise summary of primary sources verified, entries added/merged/pruned, and invariants preserved."
    )
    candidate_id: str | None = Field(
        default=None,
        description="Target batch `#ID` for `promote_batch`, `continue_curation`, or `retire_batch`.",
    )
    sync_target_dir: str | None = Field(
        default=None,
        description=(
            "Optional formal target `knowledge_base/` directory (or workflow directory) to mirror the "
            "verified `mature` knowledge tree into after independent `Checker` approval."
        ),
    )
    confirmed_stop_condition: str | None = Field(
        default=None,
        description="Exact string from `constraints.stop_conditions` when `action='finish'` satisfies one.",
    )


async def create_knowledge_batch(
    name: RequiredText,
    description: RequiredText,
    parent_exploration_ids: list[str] | None = None,
    source_knowledge: str | None = None,
    *,
    curator: CuratorAgent,
) -> dict[str, object]:
    """Create `#0` baseline (snapshotting `source_knowledge` or initializing clean empty indices) or branch a new batch `#ID`.

    For `#0` (when the pool is empty), pass `parent_exploration_ids=[]` and optional
    `source_knowledge` (a built-in workflow name such as `'task-inference'` or `'task-default'`, a
    workflow directory path, or an existing `knowledge_base/` directory path). `#0` is validated
    and settled immediately as `'mature'` so you can branch `#1` right away.
    For derived batches (`#1`, `#2`, ...), pass `parent_exploration_ids=['0']` (or a later `'mature'`
    batch ID) to clone its `knowledge_base/` into `workspaces/<id>-<slug>/knowledge_base/` for editing.
    """
    workflow = curator.workflow
    revision = workflow.task.current_task
    if revision is None:
        raise ToolError("No active task revision exists yet.")

    parent_ids = [pid.strip() for pid in (parent_exploration_ids or ()) if pid and pid.strip()]
    slug = SLUG_CLEAN_RE.sub("-", name.lower()).strip("-")[:36].strip("-") or "knowledge"
    try:
        validated_sub = ExplorationSubmission(name=name, description=description)
    except ValidationError as error:
        raise ToolError(str(error)) from error

    if workflow.exploration_pool.is_empty():
        return initialize_baseline_knowledge_batch(
            curator,
            revision=revision,
            submission=validated_sub,
            slug=slug,
            parent_ids=parent_ids,
            source_knowledge=source_knowledge,
        )
    return branch_derived_knowledge_batch(
        curator,
        revision=revision,
        submission=validated_sub,
        slug=slug,
        parent_ids=parent_ids,
        source_knowledge=source_knowledge,
    )


def commit_curation_turn(
    curator: CuratorAgent,
    decision: CurationTurnDecision,
) -> CurationTurnDecision:
    """Validate `decision` deterministically against `ExplorationPool` and `validate_knowledge_tree`."""
    workflow = curator.workflow
    curator.last_validated_diff = None
    pool = workflow.exploration_pool
    if pool.is_empty():
        raise ToolError(
            f"Create baseline `#0` via `{create_knowledge_batch.__name__}` before submitting the turn."
        )

    if decision.sync_target_dir is not None:
        if not decision.sync_target_dir.strip():
            decision = decision.model_copy(update={"sync_target_dir": ""})
        else:
            resolved_sync = resolve_sync_target_path(decision.sync_target_dir)
            if resolved_sync == (workflow.session_directory / KNOWLEDGE_BASE_DIR_NAME).resolve():
                decision = decision.model_copy(update={"sync_target_dir": ""})
            else:
                decision = decision.model_copy(update={"sync_target_dir": str(resolved_sync)})

    if decision.action == "continue_curation":
        if decision.sync_target_dir == "":
            workflow.checkpoint.sync_target_dir = None
        cid = (
            (
                decision.candidate_id
                or curator.active_candidate_id
                or workflow.checkpoint.active_candidate_id
                or ""
            )
            .strip()
            .lstrip("#")
        )
        if cid:
            cand = require_batch_item(workflow, cid)
            if cand.status == "exploring":
                workflow.checkpoint.active_candidate_id = cid
                curator.active_candidate_id = cid
            return decision.model_copy(update={"candidate_id": cid})
        return decision

    if decision.action == "retire_batch":
        cid = (
            (
                decision.candidate_id
                or curator.active_candidate_id
                or workflow.checkpoint.active_candidate_id
                or ""
            )
            .strip()
            .lstrip("#")
        )
        if not cid or cid == BASELINE_ID:
            raise ToolError("Pass a non-baseline `candidate_id` when `action='retire_batch'`.")
        cand = require_batch_item(workflow, cid)
        if cand.status == "mature":
            raise ToolError(f"Batch #{cid} is already `'mature'` and cannot be retired.")
        curator.active_candidate_id = cid
        return decision.model_copy(update={"candidate_id": cid})

    if decision.action == "promote_batch":
        cid = (
            (
                decision.candidate_id
                or curator.active_candidate_id
                or workflow.checkpoint.active_candidate_id
                or ""
            )
            .strip()
            .lstrip("#")
        )
        if not cid or cid == BASELINE_ID:
            raise ToolError(
                "Pass a non-baseline `candidate_id` (`#1`, `#2`, ...) when `action='promote_batch'`."
            )
        cand = require_batch_item(workflow, cid)
        if cand.status not in ("exploring", "pending_confirmation"):
            raise ToolError(f"Batch #{cid} has status {cand.status!r} and cannot be promoted.")
        kb_dir = workflow.item_knowledge_dir(cand)
        if kb_dir is None or not kb_dir.is_dir():
            raise ToolError(f"Batch #{cid} has no `knowledge_base/` directory on disk.")
        parent_kb = resolve_parent_knowledge_dir(workflow, cand)
        try:
            diff = diff_knowledge_trees(parent_kb, kb_dir)
        except ValueError as error:
            raise ToolError(f"Knowledge tree validation failed in `{kb_dir}`: {error}") from error
        if not diff.has_changes:
            raise ToolError(
                f"Batch #{cid} makes zero entry additions, updates, or removals relative to its parent; "
                "edit `knowledge_base/` before promoting or use `action='retire_batch'`."
            )
        curator.active_candidate_id = cid
        curator.last_validated_diff = diff
        return decision.model_copy(update={"candidate_id": cid})

    # `action == "finish"`
    active_items = [
        f"#{it.exploration_id} ({it.status})"
        for it in pool.list()
        if it.exploration_id and it.status in ("exploring", "pending_confirmation")
    ]
    if active_items:
        raise ToolError(
            f"Settle or retire active batches before `action='finish'`: {', '.join(active_items)}."
        )
    mature_batches = [
        it
        for it in pool.list()
        if it.exploration_id and it.exploration_id != BASELINE_ID and it.status == "mature"
    ]
    if not mature_batches:
        raise ToolError(
            "Promote at least one curated knowledge batch (`#1` or later) to `'mature'` before `action='finish'`."
        )
    consumed_parent_ids = {
        pid for it in pool.list() if it.status == "mature" for pid in it.parent_exploration_ids
    }
    mature_leaves = [it for it in mature_batches if it.exploration_id not in consumed_parent_ids]
    if len(mature_leaves) > 1:
        leaf_labels = ", ".join(f"#{it.exploration_id}" for it in mature_leaves)
        raise ToolError(
            f"Multiple unmerged `mature` knowledge leaves exist ({leaf_labels}); "
            "branch and promote one unified synthesis batch merging them before `action='finish'`."
        )
    revision = workflow.task.current_task
    if decision.confirmed_stop_condition and revision is not None:
        allowed = tuple(revision.task_submission.constraints.stop_conditions)
        if decision.confirmed_stop_condition not in allowed:
            raise ToolError(
                f"`confirmed_stop_condition` must match one of {allowed!r} or be omitted."
            )
    return decision


# ----------------------------------------------------------------------
# Batch initialization, branching, and path-validation helpers
# ----------------------------------------------------------------------


def initialize_baseline_knowledge_batch(
    curator: CuratorAgent,
    *,
    revision: TaskRevision,
    submission: ExplorationSubmission,
    slug: str,
    parent_ids: list[str],
    source_knowledge: str | None,
) -> dict[str, object]:
    """Snapshot `source_knowledge` (or create an empty tree) and settle `#0` as `'mature'`."""
    if parent_ids:
        raise ToolError("Baseline `#0` must be created first with `parent_exploration_ids=[]`.")
    workflow = curator.workflow
    pool = workflow.exploration_pool
    curator_model, _ = curator.agent_runtime.model_selection()
    ws_dir = (workflow.workspaces_directory / f"{BASELINE_ID}-{slug}").resolve()
    kb_dir = ws_dir / KNOWLEDGE_BASE_DIR_NAME
    resolved_source_str: str | None = None
    try:
        if source_knowledge and source_knowledge.strip():
            src_kb = resolve_source_knowledge_dir(source_knowledge)
            resolved_source_str = str(src_kb)
            copy_knowledge_tree(src_kb, kb_dir)
            validated_tree = validate_knowledge_tree(kb_dir, source="builtin")
            domain_n = len(validated_tree.get(KNOWLEDGE_KIND, ()))
            meta_n = sum(len(v) for k, v in validated_tree.items() if k != KNOWLEDGE_KIND)
        else:
            initialize_empty_knowledge_tree(kb_dir)
            domain_n = 0
            meta_n = 0
    except ValueError as error:
        raise ToolError(f"Cannot initialize `#0` knowledge base: {error}") from error

    total_n = domain_n + meta_n
    summary = (
        f"Snapshotted baseline knowledge tree from {resolved_source_str} "
        f"({total_n} entries: {domain_n} domain, {meta_n} meta-knowledge)."
        if resolved_source_str
        else "Initialized clean empty baseline knowledge tree (0 entries)."
    )
    mirror_knowledge_tree(kb_dir, workflow.session_directory / KNOWLEDGE_BASE_DIR_NAME)
    baseline_item = ExplorationItem(
        exploration_id=BASELINE_ID,
        name=submission.name,
        description=submission.description,
        status="mature",
        parent_exploration_ids=[],
        code_workspace_path=str(ws_dir),
        workflow_source=resolved_source_str,
        experiment_summary=f"{total_n} baseline entries ({domain_n} domain, {meta_n} meta)",
        analysis_summary=summary,
        workgroup_name=curator.workgroup.workgroup_name,
        explorer_name=curator.agent_name,
        explorer_model=curator_model,
    )
    pool.add(baseline_item, task_revision_number=revision.revision_number)
    curator.attribute_unbound_turn_work(BASELINE_ID)
    pool.append_record(BASELINE_ID, f"## Baseline Inventory\n\n{summary}")
    workflow.request_report_refresh()
    return {
        "exploration_id": BASELINE_ID,
        "status": "mature",
        "workspace_dir": str(ws_dir),
        "workspace_knowledge_dir": str(kb_dir),
        "source_knowledge_dir": resolved_source_str,
        "domain_entries": domain_n,
        "meta_entries": meta_n,
        "total_entries": total_n,
    }


def branch_derived_knowledge_batch(
    curator: CuratorAgent,
    *,
    revision: TaskRevision,
    submission: ExplorationSubmission,
    slug: str,
    parent_ids: list[str],
    source_knowledge: str | None,
) -> dict[str, object]:
    """Clone a `'mature'` parent's `knowledge_base/` into `workspaces/<id>-<slug>/knowledge_base/`."""
    if source_knowledge and source_knowledge.strip():
        raise ToolError(
            "`source_knowledge` is only accepted when creating baseline `#0`; "
            "branch derived batches from an existing `mature` batch via `parent_exploration_ids`."
        )
    workflow = curator.workflow
    pool = workflow.exploration_pool
    if not parent_ids:
        latest = workflow.latest_mature_item()
        if latest is None or latest.exploration_id is None:
            raise ToolError("Pass `parent_exploration_ids` naming at least one `mature` batch.")
        parent_ids = [latest.exploration_id]

    parent_items: list[ExplorationItem] = []
    for pid in dict.fromkeys(parent_ids):
        p_item = require_batch_item(workflow, pid)
        if p_item.status != "mature":
            raise ToolError(
                f"Parent batch #{pid} has status {p_item.status!r}; only `'mature'` batches can be branched."
            )
        parent_items.append(p_item)

    primary_parent_kb = workflow.item_knowledge_dir(parent_items[0])
    if primary_parent_kb is None or not primary_parent_kb.is_dir():
        raise ToolError(
            f"Parent batch #{parent_items[0].exploration_id} has no readable `knowledge_base/` directory."
        )

    existing_ids = [
        int(it.exploration_id)
        for it in pool.list()
        if it.exploration_id is not None and it.exploration_id.isdigit()
    ]
    next_id = str((max(existing_ids) + 1) if existing_ids else 1)
    ws_dir = (workflow.workspaces_directory / f"{next_id}-{slug}").resolve()
    kb_dir = ws_dir / KNOWLEDGE_BASE_DIR_NAME
    copy_knowledge_tree(primary_parent_kb, kb_dir)

    curator_model, _ = curator.agent_runtime.model_selection()
    resolved_parents = [p.exploration_id for p in parent_items if p.exploration_id]
    created_id = pool.add(
        ExplorationItem(
            exploration_id=next_id,
            name=submission.name,
            description=submission.description,
            status="exploring",
            parent_exploration_ids=resolved_parents,
            code_workspace_path=str(ws_dir),
            workgroup_name=curator.workgroup.workgroup_name,
            explorer_name=curator.agent_name,
            explorer_model=curator_model,
        ),
        task_revision_number=revision.revision_number,
    )
    curator.active_candidate_id = created_id
    workflow.checkpoint.active_candidate_id = created_id
    workflow.save_checkpoint()
    workflow.request_report_refresh()
    return {
        "exploration_id": created_id,
        "status": "exploring",
        "parent_exploration_ids": resolved_parents,
        "workspace_dir": str(ws_dir),
        "workspace_knowledge_dir": str(kb_dir),
    }


def require_batch_item(workflow: SidecarKnowledgeWorkflow, candidate_id: str) -> ExplorationItem:
    """Fetch `candidate_id` from `ExplorationPool` or raise an actionable `ToolError`."""
    try:
        return workflow.exploration_pool.get(candidate_id)
    except FileNotFoundError as error:
        raise ToolError(f"Batch #{candidate_id} does not exist in ExplorationPool.") from error


def resolve_parent_knowledge_dirs(
    workflow: SidecarKnowledgeWorkflow,
    item: ExplorationItem,
) -> list[tuple[str, Path]]:
    """Resolve all readable `(parent_id, knowledge_base_dir)` pairs for `item`."""
    resolved: list[tuple[str, Path]] = []
    for pid in dict.fromkeys(item.parent_exploration_ids):
        try:
            parent = workflow.exploration_pool.get(pid)
        except FileNotFoundError:
            parent = None
        if parent is not None:
            kb_dir = workflow.item_knowledge_dir(parent)
            if kb_dir is not None and kb_dir.is_dir():
                resolved.append((pid, kb_dir))
    return resolved


def resolve_parent_knowledge_dir(
    workflow: SidecarKnowledgeWorkflow,
    item: ExplorationItem,
) -> Path | None:
    """Resolve `item`'s primary parent `knowledge_base/` directory on disk, or `None` for `#0`."""
    parent_dirs = resolve_parent_knowledge_dirs(workflow, item)
    return parent_dirs[0][1] if parent_dirs else None


def effective_sync_target_dir(
    workflow: SidecarKnowledgeWorkflow,
    decision: CurationTurnDecision,
) -> str | None:
    """Resolve the formal write-back `knowledge_base/` path for `decision` (`''` clears stored target)."""
    if decision.sync_target_dir is not None:
        return decision.sync_target_dir or None
    if decision.action == "finish":
        return workflow.checkpoint.sync_target_dir
    return None


def resolve_sync_target_path(raw_target: str) -> Path:
    """Validate an optional formal `knowledge_base/` write-back target directory path."""
    cleaned = raw_target.strip()
    if not cleaned:
        raise ToolError("`sync_target_dir` must not be blank when supplied.")
    target = Path(cleaned).expanduser().resolve()
    if target.is_file():
        raise ToolError(f"`sync_target_dir` must be a directory path, not a file: {target}")
    if (target / "workflow.py").is_file() and target.name != KNOWLEDGE_BASE_DIR_NAME:
        target = (target / KNOWLEDGE_BASE_DIR_NAME).resolve()
    if target.name != KNOWLEDGE_BASE_DIR_NAME:
        raise ToolError(
            f"`sync_target_dir` must point to a `{KNOWLEDGE_BASE_DIR_NAME}` directory "
            f"(or a workflow directory containing `workflow.py`), got `{target}`."
        )
    if not target.parent.is_dir():
        raise ToolError(f"Parent directory of `sync_target_dir` does not exist: {target.parent}")
    return target
