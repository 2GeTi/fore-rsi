# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Selective migration of baseline `#0`, frontier/plateau/partial nodes, and knowledge from `--reference` sessions.

When a session starts with `--reference <session> [...]` and an empty `ExplorationPool`,
`ExplorationSubflow` lets `explorers/explorer-1` propose which settled `mature` nodes, `retired`
frontier/plateau/stepping-stone nodes, or interrupted in-flight/queued code snapshots (including
seeding `#0` directly from the strongest verified prior node without re-benchmarking an older `#0`,
and reconstructing reclaimed checkouts from Git snapshots or archived `workspace.patch`) should be
adopted into the new pool, verified by `Checker` before any node is committed. Imported non-`mature`
plateau and half-finished nodes are committed as immutable `status="retired"` snapshots so subsequent
work opens a new child node anchored on a `mature` frontier node or `"0"` alongside the snapshot
(`parent_exploration_ids=["0", "<imported_id>"]`, `primary_parent_id="<imported_id>"`) instead of
mutating them in place:

    Explorer calls `submit_reference_adoption(nodes=[...], knowledge_sessions=[...], rationale=...)`
        --> `plan_reference_adoption()` validates root ancestry, verified checkouts, & projected DAG
        --> Checker inspects compatibility & frontier selection (`submit_reference_check`)
            +-- approved & non-empty `nodes` --> `commit_reference_adoption()` clones checkouts,
            |                                    archives `<reference>/shared/` read-only while
            |                                    importing only landmarks/promotion hooks,
            |                                    remaps IDs/parents/measurements, & settles `#0`
            +-- approved & `nodes == []`     --> import any approved `knowledge_sessions` &
                                                 fall back to fresh `prepare_baseline` (`#0`)
"""

from __future__ import annotations

import ast
import json
import re
import shutil
import sqlite3
from collections import deque
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID, compute_ancestors_map
from forersi.utils.paths import is_foreign_os_path, read_json_object, write_private_text
from forersi.workflow_runtimes.evaluation.report import (
    EXPERIMENT_REPORT_FILENAME,
    EXPERIMENT_REPORT_MARKDOWN_FILENAME,
    ExperimentMetricResult,
    ExperimentReportSubmission,
    ParentMetricValue,
)
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationPool,
    adoptable_conditions_for_measurements,
    parse_exploration_record,
)
from forersi.workflow_runtimes.exploration_pool.git_lineage import (
    NodeSnapshotRef,
    materialize_snapshot_ref_readonly,
    resolve_node_snapshot_ref,
)
from forersi.workflow_runtimes.exploration_pool.lineage_queries import (
    relativize_session_external_refs,
)
from forersi.workflow_runtimes.exploration_pool.task_state import REFERENCE_LANDMARKS_FILENAME
from forersi.workflow_runtimes.knowledge.markdown import validate_knowledge_markdown
from forersi.workflow_runtimes.knowledge.publication import (
    prune_shadowed_mounted_knowledge,
    rebuild_knowledge_index,
)
from forersi.workflow_runtimes.knowledge.shared_docs import (
    CODE_EXTENSIONS,
    EPHEMERAL_SHARED_DIRS,
    MAX_SHARED_PREVIEW_BYTES,
    MESSAGES_DIR_NAME,
    PER_ITEM_WRAPPER_RE,
    TEXT_EXTENSIONS,
    SharedDocs,
)
from forersi.workflow_runtimes.knowledge.store import (
    IGNORED_KNOWLEDGE_ASSET_NAMES,
    INDEX_FILENAME,
    KNOWLEDGE_DIR_NAME,
)
from forersi.workflow_runtimes.monitoring.telemetry_snapshot import resolve_cache_subdirs
from forersi.workflow_runtimes.types import RequiredText, SingleLineText
from forersi.workflow_runtimes.workspaces.patches import apply_archived_workspace_patch
from forersi.workflow_runtimes.workspaces.provisioning import (
    commit_dirty_git_checkout,
    compute_workspace_fingerprint,
    provision_workspace_checkout_readonly,
    remove_provisioned_workspace,
)
from forersi.workflow_runtimes.workspaces.reclamation import (
    resolve_live_item_checkout,
    resolve_parent_checkout_source,
)

from .promotion_hooks import MATURE_PROMOTION_HOOK_FILENAME

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_workflow import ReferenceSession

    from .workflow import TaskDefaultWorkflow

__all__ = [
    "ADOPTED_TARGET_PROFILE_STUB_MARKER",
    "PlannedReferenceNode",
    "ReferenceAdoptionPlan",
    "ReferenceAdoptionSubmission",
    "ReferenceNodeSelection",
    "commit_reference_adoption",
    "copy_reference_shared_docs",
    "format_adoption_plan_for_review",
    "import_reference_session_knowledge",
    "is_uncalibrated_shell_target_profile",
    "plan_reference_adoption",
]

ADOPTED_TARGET_PROFILE_STUB_MARKER = "# Target Profile (Adopted Baseline `#0`)"
_MAX_IMPORTED_SHARED_HELPER_FILES = 24

MAX_COPIED_ARTIFACT_BYTES = 64 * 1024 * 1024
AUTHORITATIVE_SHARED_DOCS: tuple[str, ...] = (
    REFERENCE_LANDMARKS_FILENAME,
    MATURE_PROMOTION_HOOK_FILENAME,
)
WORKGROUP_CHAT_SHARED_FILENAMES: frozenset[str] = frozenset(
    {
        "explorers.md",
        "experimenters.md",
        "watchdogs.md",
        "checkers.md",
        "supervisors.md",
        "maintainers.md",
        "knowledge.md",
    }
)
ADOPTION_HEADER_RE = re.compile(
    r"^(?:\*\*|###\s+)Adopted from reference session `[^`]+`[^\n]*\n(?:.*?\n)?---\s*\n+",
    flags=re.DOTALL,
)
ADOPTION_SUPPLEMENT_BLOCK_RE = re.compile(
    r"(?:^|\n+)###\s+Adopted from reference session `[^`]+`[^\n]*"
    r"(?:\n.*?- Reference record: `[^`\n]+`[ \t]*(?=\n|$)|\n.*$|$)",
    flags=re.DOTALL,
)
ADOPTION_FOOTER_RE = re.compile(
    r"\n+---\s*\n+(?:\*\*|###\s+)Adopted from reference session `[^`]+`.*$",
    flags=re.DOTALL,
)


class ReferenceNodeSelection(BaseModel):
    """Identifier of one exploration node in an attached `--reference` session."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    session: SingleLineText = Field(
        description="Name of the attached `--reference` session holding this node."
    )
    exploration_id: RequiredText = Field(
        description=(
            "Exploration ID in that reference session (pass the strongest `mature` node alone to "
            "seed `#0` directly, or include `'0'` / a `mature` root ancestor when adopting "
            "frontier, plateau, stepping-stone, or interrupted partial/pending branches)."
        )
    )


class ReferenceAdoptionSubmission(BaseModel):
    """Structured selection submitted by the seed Explorer via `submit_reference_adoption`."""

    model_config = ConfigDict(extra="forbid", strict=True)

    nodes: list[ReferenceNodeSelection] = Field(
        default_factory=list,
        description=(
            "Selected nodes from one compatible `--reference` session to materialize in this "
            "session's pool (`nodes` must include at least one `status == 'mature'` node or "
            "baseline `'0'` from the reference session): pass the strongest `mature` prior node "
            "alone to seed `#0` directly, or include `'0'` / a `mature` ancestor alongside "
            "`retired` plateau/stepping-stone or interrupted partial/queued snapshots; use `[]` "
            "when protocols differ."
        ),
    )
    knowledge_sessions: list[SingleLineText] = Field(
        default_factory=list,
        description=(
            "Attached `--reference` session names whose session `knowledge/` articles should "
            "be imported into this session (`[]` imports zero prior session knowledge)."
        ),
    )
    rationale: RequiredText = Field(
        description=(
            "Concise justification of constraint/evaluation compatibility and why these frontier "
            "nodes (or `[]`) were selected."
        )
    )


@dataclass(frozen=True)
class PlannedReferenceNode:
    """Validated reference node paired with its assigned new ID, projected parents, and optional patch."""

    reference: ReferenceSession
    source_id: str
    new_id: str
    remapped_parents: list[str]
    source_item: ExplorationItem
    source_item_dir: Path
    source_workspace: Path
    original_workspace: Path | None = None
    patch_path: Path | None = None
    snapshot_ref: NodeSnapshotRef | None = None
    keep_evaluation: bool = True


@dataclass(frozen=True)
class ReferenceAdoptionPlan:
    """Validated, immutable reference-adoption plan awaiting Checker review and atomic commit."""

    nodes: tuple[PlannedReferenceNode, ...]
    knowledge_sessions: tuple[ReferenceSession, ...]
    rationale: str


# ------------------------------------------------------------------
# Primary planning, review formatting, and atomic commit entry points
# ------------------------------------------------------------------


def plan_reference_adoption(
    submission: ReferenceAdoptionSubmission,
    *,
    workflow: TaskDefaultWorkflow,
) -> ReferenceAdoptionPlan:
    """Validate `submission` against `workflow.reference_sessions` and build a projected DAG plan.

    Called by `submit_reference_adoption` before waking `CheckerAgent.review_reference_adoption`.
    Raises `ValueError` with actionable diagnostics when a session name, node status, root-ancestor
    projection, or source checkout is invalid.
    """
    ref_by_name = {ref.name: ref for ref in workflow.reference_sessions}
    if not ref_by_name:
        raise ValueError("No `--reference` sessions are attached to this workflow.")

    knowledge_refs = [
        require_reference_session(ref_by_name, name, "knowledge_sessions")
        for name in dict.fromkeys(submission.knowledge_sessions)
    ]

    if not submission.nodes and not knowledge_refs:
        raise ValueError(
            "Provide at least one adoptable node in `nodes` (or `knowledge_sessions` to import); "
            "to start from scratch without importing, write a baseline proposal and call "
            "`submit_exploration_item` instead."
        )

    if not submission.nodes:
        return ReferenceAdoptionPlan(
            nodes=(),
            knowledge_sessions=tuple(knowledge_refs),
            rationale=submission.rationale,
        )

    # Stage 1: Require all adopted pool nodes to come from one reference session with a common root
    # so all imported measurements share a single, self-consistent comparison basis.
    node_sessions = {
        require_reference_session(ref_by_name, entry.session, "nodes").name
        for entry in submission.nodes
    }
    if len(node_sessions) > 1:
        raise ValueError(
            "All adopted pool nodes must come from a single `--reference` session so baseline #0 "
            "and candidate measurements share one consistent evaluation basis."
        )

    ref = ref_by_name[next(iter(node_sessions))]
    seen_ids: set[str] = set()
    for entry in submission.nodes:
        if entry.exploration_id in seen_ids:
            raise ValueError(f"Duplicate exploration_id {entry.exploration_id!r} in nodes.")
        seen_ids.add(entry.exploration_id)

    # Stage 2: Load the reference pool read-only and verify every selected node is non-rejected,
    # free of pending cleanup, rooted on a verified settled node (or reference `#0`), and backed
    # by an intact checkout, Git snapshot, or `workspace.patch`.
    ref_pool = ExplorationPool(ref.directory, read_only=True)
    try:
        ref_items = ref_pool.list()
    except (
        sqlite3.Error,
        IndexError,
        KeyError,
        TypeError,
        ValidationError,
        ValueError,
        OSError,
    ) as error:
        raise ValueError(
            f"Reference session {ref.name!r} uses an incompatible or corrupted pool format ({error})."
        ) from error
    items_by_id = {
        item.exploration_id: item for item in ref_items if item.exploration_id is not None
    }
    ordered_selected: list[ExplorationItem] = []
    for old_id in [item.exploration_id for item in ref_items if item.exploration_id in seen_ids]:
        assert old_id is not None
        ordered_selected.append(items_by_id[old_id])
    missing = seen_ids.difference(items_by_id)
    if missing:
        raise ValueError(
            f"Exploration ID(s) not found in reference session {ref.name!r}: {', '.join(sorted(missing))}."
        )

    has_mature_or_baseline_anchor = any(
        item.status == "mature"
        or (
            item.exploration_id == BASELINE_ID
            and item.status != "rejected"
            and not item.cleanup_pending
        )
        for item in ordered_selected
    )
    if not has_mature_or_baseline_anchor:
        selected_desc = ", ".join(
            f"#{item.exploration_id} ({item.status})" for item in ordered_selected
        )
        raise ValueError(
            f"Selected reference node(s) [{selected_desc}] in {ref.name!r} contain neither a "
            "`status == 'mature'` node nor baseline `'0'`; include at least one `mature` frontier "
            "node or `'0'` as a verified anchor when adopting non-mature snapshots."
        )

    ancestors_map = compute_ancestors_map(ref_items)
    root_old_id = ordered_selected[0].exploration_id
    assert root_old_id is not None
    if root_old_id != BASELINE_ID and len(ordered_selected) > 1:
        unrooted = [
            it.exploration_id
            for it in ordered_selected[1:]
            if it.exploration_id is not None
            and root_old_id not in ancestors_map.get(it.exploration_id, frozenset())
        ]
        if unrooted:
            raise ValueError(
                f"When omitting baseline '0' to seed directly from strongest node #{root_old_id}, "
                f"all additional adopted nodes must descend from #{root_old_id} (unrooted: "
                f"{', '.join(f'#{u}' for u in unrooted)}); either select #{root_old_id} alone or "
                "include '0' as the common root."
            )

    resolved_sources: dict[str, tuple[Path, Path | None, NodeSnapshotRef | None, bool]] = {}
    for idx, item in enumerate(ordered_selected):
        assert item.exploration_id is not None
        old_id = item.exploration_id
        has_valid_measurements = any(m.status == "valid" for m in item.measurements)
        if item.cleanup_pending or item.status == "rejected":
            raise ValueError(
                f"Reference node #{old_id} ({item.name!r}) has status={item.status!r} "
                f"(cleanup_pending={item.cleanup_pending}) and cannot be adopted."
            )
        item_dir = ref_pool.item_directory(old_id, item.name)
        resolved_source = resolve_reference_node_source(ref_pool, old_id)
        source_drifted = resolved_source[3] if resolved_source is not None else False
        submitted_matches_verified = (
            item.verified_workspace_fingerprint is None
            or item.submitted_workspace_fingerprint is None
            or item.submitted_workspace_fingerprint == item.verified_workspace_fingerprint
        )
        is_verified_settled = (
            (item.status == "mature" or (item.status == "retired" and has_valid_measurements))
            and not item.drifted_during_measurement()
            and not source_drifted
            and submitted_matches_verified
        )
        if idx == 0 and old_id != BASELINE_ID and not is_verified_settled:
            raise ValueError(
                f"Reference node #{old_id} ({item.name!r}, status={item.status!r}) cannot replace "
                "root baseline #0 directly without an intact verified checkout and 'valid' "
                "measurements or 'mature' status; include '0' (or a verified settled ancestor) as "
                "the common root to import plateau, stepping-stone, or drifted/partial branches."
            )
        if resolved_source is not None:
            resolved_sources[old_id] = resolved_source
            continue

        patch_candidate = item_dir / "workspace.patch"
        if is_verified_settled and not item.code_workspace_path and not patch_candidate.is_file():
            anc_ids = ancestors_map.get(old_id, frozenset()) | {BASELINE_ID}
            fallback_source = next(
                (
                    resolved_ancestor_source
                    for anc in reversed(ref_items)
                    if anc.exploration_id in anc_ids
                    and anc.exploration_id is not None
                    and (
                        resolved_ancestor_source := resolve_reference_node_source(
                            ref_pool, anc.exploration_id
                        )
                    )
                    is not None
                    and not resolved_ancestor_source[3]
                ),
                None,
            )
            if fallback_source is not None:
                resolved_sources[old_id] = fallback_source
                continue
        raise ValueError(
            f"Reference node #{old_id} ({item.name!r}, status={item.status!r}) has no live checkout, "
            f"Git snapshot, or `{patch_candidate}` to adopt."
        )

    # Stage 3: Assign sequential IDs (`0`, `1`, ..., `K`) in pool/topological order and project
    # `parent_exploration_ids` onto the nearest selected ancestors so skipped intermediate nodes
    # never leave dangling parent links or break multi-parent convergence lineages.
    new_id_map: dict[str, str] = {}
    for idx, item in enumerate(ordered_selected):
        assert item.exploration_id is not None
        new_id_map[item.exploration_id] = BASELINE_ID if idx == 0 else str(idx)

    ordered_old_ids = [
        item.exploration_id for item in ordered_selected if item.exploration_id is not None
    ]
    planned_nodes: list[PlannedReferenceNode] = []
    for idx, item in enumerate(ordered_selected):
        old_id = item.exploration_id
        assert old_id is not None
        src_ws, patch_path, snapshot_ref, src_drifted = resolved_sources[old_id]
        has_valid = any(m.status == "valid" for m in item.measurements)
        fp_consistent = (
            item.verified_workspace_fingerprint is None
            or item.submitted_workspace_fingerprint is None
            or item.submitted_workspace_fingerprint == item.verified_workspace_fingerprint
        )
        keep_eval = (
            (item.status == "mature" or (item.status == "retired" and (idx != 0 or has_valid)))
            and not item.drifted_during_measurement()
            and not src_drifted
            and fp_consistent
        )
        if idx == 0:
            projected_parents: list[str] = []
        else:
            selected_ancs = ancestors_map.get(old_id, frozenset()) & seen_ids
            prior_ids = ordered_old_ids[:idx]
            nearest_old = [
                anc
                for anc in prior_ids
                if anc in selected_ancs
                and not any(
                    anc in ancestors_map.get(mid, frozenset())
                    for mid in selected_ancs
                    if mid != anc
                )
            ]
            if not nearest_old:
                nearest_old = [ordered_old_ids[0]]
            elif len(nearest_old) > 1 and item.parent_exploration_ids:
                prior_rank = {anc: pos for pos, anc in enumerate(prior_ids)}
                declared_parents = list(dict.fromkeys(item.parent_exploration_ids))
                order_by_anc = {
                    anc: (
                        next(
                            (
                                parent_pos
                                for parent_pos, pid in enumerate(declared_parents)
                                if anc == pid or anc in ancestors_map.get(pid, frozenset())
                            ),
                            len(declared_parents),
                        ),
                        prior_rank[anc],
                    )
                    for anc in nearest_old
                }
                nearest_old.sort(key=order_by_anc.__getitem__)
            projected_parents = [new_id_map[anc] for anc in nearest_old]

        planned_nodes.append(
            PlannedReferenceNode(
                reference=ref,
                source_id=old_id,
                new_id=new_id_map[old_id],
                remapped_parents=projected_parents,
                source_item=item,
                source_item_dir=ref_pool.item_directory(old_id, item.name),
                source_workspace=src_ws,
                original_workspace=(
                    Path(item.code_workspace_path).resolve() if item.code_workspace_path else src_ws
                ),
                patch_path=patch_path,
                snapshot_ref=snapshot_ref,
                keep_evaluation=keep_eval,
            )
        )

    return ReferenceAdoptionPlan(
        nodes=tuple(planned_nodes),
        knowledge_sessions=tuple(knowledge_refs),
        rationale=submission.rationale,
    )


def format_adoption_plan_for_review(plan: ReferenceAdoptionPlan) -> str:
    """Render a concise Markdown summary of `plan` for `CheckerAgent.review_reference_adoption`."""
    kb_names = ", ".join(f"`{ref.name}`" for ref in plan.knowledge_sessions) or "none"
    lines = [
        f"- Knowledge import sessions: {kb_names}",
        f"- Explorer rationale: {plan.rationale}",
    ]
    if not plan.nodes:
        lines.insert(
            0, "- Proposed pool nodes to adopt: `[]` (build fresh baseline `#0` from scratch)"
        )
        return "\n".join(lines)

    ref = plan.nodes[0].reference
    task_dir = ref.directory / "runtime" / "task"
    ref_revisions = sorted(task_dir.glob("revision_*.json")) if task_dir.is_dir() else []
    latest_ref_task = str(ref_revisions[-1]) if ref_revisions else "not found"
    lines.insert(
        0,
        f"- Source reference session: `{ref.name}` (`{ref.directory}`, latest task file: `{latest_ref_task}`)",
    )
    lines.append("\nProposed node mapping (`reference #old -> new #id`):")
    for node in plan.nodes:
        item = node.source_item
        parents_str = (
            ", ".join(f"#{pid}" for pid in node.remapped_parents)
            if node.remapped_parents
            else "none (root baseline)"
        )
        adopted_str = ", ".join(item.adopted_conditions) if item.adopted_conditions else "none"
        valid_count = (
            sum(1 for m in item.measurements if m.status == "valid") if node.keep_evaluation else 0
        )
        ref_count = (
            sum(1 for m in item.measurements if m.status == "reference")
            if node.keep_evaluation
            else 0
        )
        patch_note = f" + patch `{node.patch_path}`" if node.patch_path is not None else ""
        if node.snapshot_ref is not None:
            source_desc = (
                f"git snapshot: `{node.snapshot_ref.ref_name}` "
                f"({node.snapshot_ref.commit_sha[:12]}) from `{node.source_workspace}`{patch_note}"
            )
        else:
            source_desc = f"checkout: `{node.source_workspace}`{patch_note}"
        lines.append(
            f"- `{ref.name}` `#{node.source_id}` (`{item.status}`) -> `#{node.new_id}` `{item.name}` "
            f"(projected parents: {parents_str}; adopted_conditions: [{adopted_str}]; "
            f"measurements: {valid_count} valid, {ref_count} reference; "
            f"record: `{node.source_item_dir / 'record.md'}`; {source_desc})"
        )
    return "\n".join(lines)


def commit_reference_adoption(
    plan: ReferenceAdoptionPlan,
    *,
    workflow: TaskDefaultWorkflow,
    workgroup_name: str,
    explorer_name: str,
    checker_name: str,
    checker_model: str | None = None,
    checker_reason: str,
) -> list[str]:
    """Materialize approved `plan` checkouts, pool records, artifacts, and knowledge entries.

    Called by `ExplorationSubflow.adopt_reference_frontier` after `CheckerAgent` approves `plan`.
    Returns the list of newly registered exploration IDs (`['0', '1', ...]` or `[]`).

    Commit & rollback flow:
        import validated `knowledge_sessions` entries into `<session>/knowledge/`
            --> [if `plan.nodes` empty] return `[]`
            --> under `ExitStack`:
                for each `PlannedReferenceNode` in topological order:
                    --> `clone_reference_workspace()` into `<session>/workspaces/<id>-<name>`
                    --> remap `measurements` parent IDs & local evidence paths
                    --> `ExplorationPool.add()` (`mature` for verified winners/milestones,
                        `retired` immutable snapshots for non-`mature` plateau/WIP branches, or
                        `exploring` when re-queuing an unsettled reference `#0`) & zeroed compute time
                    --> copy bounded `artifacts/` & write `experiment_report.json`
                --> `rollback.pop_all()` on full success (or unwind created workspaces on error)
    """

    for ref in plan.knowledge_sessions:
        _import_reference_knowledge(ref.directory, workflow.knowledge_store.directory)
    if plan.knowledge_sessions:
        prune_shadowed_mounted_knowledge(workflow.session_directory)
        workflow.refresh_session_knowledge()
        workflow.on_session_knowledge_refreshed()

    if not plan.nodes:
        copy_extra_knowledge_shared_docs(plan.knowledge_sessions, workflow=workflow)
        return []

    revision = workflow.task.current_task
    assert revision is not None
    pool = workflow.exploration_pool
    workspaces_root = workflow.workspaces_directory.resolve()
    workspaces_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    new_id_map = {node.source_id: node.new_id for node in plan.nodes}
    created_ids: list[str] = []

    with ExitStack() as rollback:
        for node in plan.nodes:
            src_item = node.source_item
            target_dir = pool.item_directory(node.new_id, src_item.name)
            dest_ws = reserve_workspace_directory(workspaces_root, target_dir.name)
            seed_commit_msg = (
                f"Seed from {node.reference.name} #{node.source_id}: {src_item.name}"
                if node.new_id == BASELINE_ID and node.source_id != BASELINE_ID
                else None
            )
            if node.snapshot_ref is not None:
                if not materialize_snapshot_ref_readonly(
                    node.snapshot_ref, dest_ws, overwrite_non_empty=True
                ):
                    raise RuntimeError(
                        f"Failed to materialize Git snapshot `{node.snapshot_ref.ref_name}` "
                        f"for reference node #{node.source_id}."
                    )
                rollback.callback(remove_provisioned_workspace, dest_ws)
                if seed_commit_msg is not None:
                    commit_dirty_git_checkout(dest_ws, seed_commit_msg)
            else:
                if not provision_workspace_checkout_readonly(
                    node.source_workspace, dest_ws, overwrite_non_empty=True
                ):
                    raise RuntimeError(
                        f"Failed to clone reference checkout `{node.source_workspace}` "
                        f"for reference node #{node.source_id}."
                    )
                rollback.callback(remove_provisioned_workspace, dest_ws)
                if node.patch_path is not None:
                    apply_archived_workspace_patch(
                        dest_ws,
                        node.patch_path,
                        commit_message=seed_commit_msg,
                    )
                elif seed_commit_msg is not None:
                    commit_dirty_git_checkout(dest_ws, seed_commit_msg)

            remapped_measurements = remap_measurements(
                src_item.measurements,
                new_id_map=new_id_map,
                source_item_dir=node.source_item_dir,
                source_workspace=node.original_workspace or node.source_workspace,
                dest_item_dir=target_dir,
                dest_workspace=dest_ws,
            )
            source_record_path = node.source_item_dir / "record.md"
            raw_source_record = (
                source_record_path.read_text(encoding="utf-8", errors="replace")
                if source_record_path.is_file()
                else ""
            )
            parsed_source_record = parse_exploration_record(raw_source_record, src_item)
            has_valid_measurements = any(m.status == "valid" for m in remapped_measurements)
            is_settled_baseline_source = node.keep_evaluation and (
                src_item.status == "mature"
                or (src_item.status == "retired" and has_valid_measurements)
            )
            keep_snapshot_evaluation = node.keep_evaluation
            if node.new_id == BASELINE_ID:
                if is_settled_baseline_source:
                    adopted_status = "mature"
                    adopted_conds = (
                        list(src_item.adopted_conditions)
                        if src_item.adopted_conditions
                        else adoptable_conditions_for_measurements(remapped_measurements)
                    )
                else:
                    adopted_status = "exploring"
                    adopted_conds = []
            elif src_item.status == "mature" and keep_snapshot_evaluation:
                adopted_status = "mature"
                adopted_conds = list(src_item.adopted_conditions)
            else:
                # Non-`mature` plateau, stepping-stone, and interrupted partial/queued nodes import
                # as immutable `retired` snapshots: follow-up work always opens a new child node
                # (`parent_exploration_ids=[node.new_id]`) instead of modifying them in place.
                adopted_status = "retired"
                adopted_conds = []

            is_unsettled_baseline = node.new_id == BASELINE_ID and adopted_status == "exploring"
            clear_source_evaluation = is_unsettled_baseline or (
                node.new_id != BASELINE_ID and not keep_snapshot_evaluation
            )
            adopted_exp_spec = (
                rewrite_reference_local_paths(
                    src_item.experiment_spec,
                    source_session_dir=node.reference.directory,
                    source_item_dir=node.source_item_dir,
                    source_workspace=node.original_workspace or node.source_workspace,
                    dest_session_dir=workflow.session_directory,
                    dest_item_dir=target_dir,
                    dest_workspace=dest_ws,
                )
                if src_item.experiment_spec
                else None
            )
            adopted_exp_commands = [] if clear_source_evaluation else src_item.experiment_commands
            adopted_exp_summary = None if clear_source_evaluation else src_item.experiment_summary
            adopted_measurements = [] if clear_source_evaluation else remapped_measurements
            if clear_source_evaluation:
                adopted_exp_result: str | None = None
            elif adopted_status == "mature":
                adopted_exp_result = src_item.experiment_result or (
                    "succeeded" if adopted_measurements else None
                )
            else:
                adopted_exp_result = src_item.experiment_result
            adopted_analysis = None if clear_source_evaluation else src_item.analysis_summary
            adopted_checker_name = None if clear_source_evaluation else checker_name
            adopted_checker_model = None if clear_source_evaluation else checker_model

            status_note = (
                f"- Reference status: `{src_item.status}` -> `{adopted_status}` "
                "(immutable snapshot; open a new child node to continue or evaluate)\n"
                if node.new_id != BASELINE_ID and adopted_status == "retired"
                else ""
            )
            provenance = (
                f"### Adopted from reference session `{node.reference.name}` "
                f"(exploration `#{node.source_id}` -> `#{node.new_id}`)\n\n"
                f"{status_note}"
                f"- Explorer rationale: {plan.rationale}\n"
                f"- Checker review: {checker_reason}\n"
                f"- Reference record: `{source_record_path}`\n"
            )
            if parsed_source_record.is_structured:
                prior_supplement = strip_adoption_provenance(parsed_source_record.supplement)
                combined_record = (
                    f"{prior_supplement}\n\n{provenance}" if prior_supplement else provenance
                )
            else:
                source_record = strip_adoption_provenance(raw_source_record)
                legacy_excerpt = "\n".join(source_record.splitlines()[:24]).strip()
                if len(legacy_excerpt) > 900:
                    legacy_excerpt = legacy_excerpt[:900].rsplit(" ", 1)[0].rstrip() + "..."
                combined_record = (
                    f"{legacy_excerpt}\n\n{provenance}" if legacy_excerpt else provenance
                )
            origin_model = resolve_reference_explorer_model(
                src_item,
                node.reference.directory,
                reference_dirs={ref.name: ref.directory for ref in workflow.reference_sessions},
            )

            # Reset `estimated_seconds` and `experiment_duration_seconds`
            # so `sum_experiment_compute` attributes 0s of prior-session GPU time to this session.
            adopted_targets = (
                [t.model_copy(update={"expected_value": None}) for t in src_item.target_metrics]
                if node.new_id == BASELINE_ID
                else list(src_item.target_metrics)
            )
            adopted_probe_cmd = (
                rewrite_reference_local_paths(
                    src_item.probe_command,
                    source_session_dir=node.reference.directory,
                    source_item_dir=node.source_item_dir,
                    source_workspace=node.original_workspace or node.source_workspace,
                    dest_session_dir=workflow.session_directory,
                    dest_item_dir=target_dir,
                    dest_workspace=dest_ws,
                )
                if src_item.probe_command
                else ""
            )
            adopted_probe_summary = (
                rewrite_reference_local_paths(
                    src_item.probe_summary,
                    source_session_dir=node.reference.directory,
                    source_item_dir=node.source_item_dir,
                    source_workspace=node.original_workspace or node.source_workspace,
                    dest_session_dir=workflow.session_directory,
                    dest_item_dir=target_dir,
                    dest_workspace=dest_ws,
                )
                if src_item.probe_summary
                else ""
            )
            adopted_causal_notes = (
                ""
                if clear_source_evaluation
                else (
                    rewrite_reference_local_paths(
                        src_item.causal_notes,
                        source_session_dir=node.reference.directory,
                        source_item_dir=node.source_item_dir,
                        source_workspace=node.original_workspace or node.source_workspace,
                        dest_session_dir=workflow.session_directory,
                        dest_item_dir=target_dir,
                        dest_workspace=dest_ws,
                    )
                    if src_item.causal_notes
                    else ""
                )
            )
            adopted_reusable = [
                rewrite_reference_local_paths(
                    entry,
                    source_session_dir=node.reference.directory,
                    source_item_dir=node.source_item_dir,
                    source_workspace=node.original_workspace or node.source_workspace,
                    dest_session_dir=workflow.session_directory,
                    dest_item_dir=target_dir,
                    dest_workspace=dest_ws,
                )
                for entry in src_item.reusable_contributions
            ]
            ref_lit_dir, ref_repos_dir = _resolve_reference_cache_dirs(node.reference.directory)
            adopted_item = ExplorationItem.model_validate(
                {
                    "exploration_id": node.new_id,
                    "name": src_item.name,
                    "description": src_item.description,
                    "status": adopted_status,
                    "reused_from": f"{node.reference.name} #{node.source_id}",
                    "parent_exploration_ids": node.remapped_parents,
                    "code_workspace_path": str(dest_ws),
                    "experiment_spec": adopted_exp_spec,
                    "experiment_commands": adopted_exp_commands,
                    "expected_duration_seconds": (
                        None
                        if (clear_source_evaluation or node.new_id == BASELINE_ID)
                        else src_item.expected_duration_seconds
                    ),
                    "estimated_seconds": None,
                    "experiment_duration_seconds": None,
                    "experiment_unit_seconds": None,
                    "execution_mode": (
                        None
                        if (clear_source_evaluation or node.new_id == BASELINE_ID)
                        else src_item.execution_mode
                    ),
                    "startup_load_seconds": None,
                    "active_eval_seconds": None,
                    "active_work_seconds": None,
                    "active_work_started_at_seconds": None,
                    "required_units": src_item.required_units,
                    "target_metrics": adopted_targets,
                    "mechanism_family": src_item.mechanism_family,
                    "external_refs": relativize_session_external_refs(
                        src_item.external_refs,
                        session_dir=node.reference.directory,
                        literature_dir=(workflow.shared_cache.literature_dir, ref_lit_dir),
                        repos_dir=(workflow.shared_cache.repos_dir, ref_repos_dir),
                    ),
                    "knowledge_refs": list(src_item.knowledge_refs),
                    "probe_command": adopted_probe_cmd,
                    "probe_summary": adopted_probe_summary,
                    "reusable_contributions": adopted_reusable,
                    "experiment_result": adopted_exp_result,
                    "experiment_summary": adopted_exp_summary,
                    "measurements": adopted_measurements,
                    "analysis_summary": adopted_analysis,
                    "causal_notes": adopted_causal_notes,
                    "adopted_conditions": adopted_conds,
                    "workgroup_name": workgroup_name,
                    "explorer_name": explorer_name,
                    "explorer_model": origin_model,
                    "checker_name": adopted_checker_name,
                    "checker_model": adopted_checker_model,
                    "experimenter_name": None,
                    "experimenter_model": (
                        None if clear_source_evaluation else src_item.experimenter_model
                    ),
                },
                context={"from_storage": True},
            )
            assigned_id = pool.add(
                adopted_item,
                task_revision_number=revision.revision_number,
                record_entry=combined_record,
            )
            if not clear_source_evaluation:
                copy_item_artifacts(node.source_item_dir, target_dir)
            if adopted_exp_result is not None:
                write_private_text(
                    target_dir / EXPERIMENT_REPORT_MARKDOWN_FILENAME,
                    adopted_exp_result.rstrip() + "\n",
                )
                report_payload = ExperimentReportSubmission(
                    exploration_id=assigned_id,
                    experiment_commands=adopted_exp_commands,
                    estimated_seconds=None,
                    execution_mode=(
                        None
                        if (clear_source_evaluation or node.new_id == BASELINE_ID)
                        else src_item.execution_mode
                    ),
                    experiment_summary=adopted_exp_summary or "Adopted from reference session",
                    resources_released=True,
                    measurements=adopted_measurements,
                )
                write_private_text(
                    target_dir / EXPERIMENT_REPORT_FILENAME,
                    report_payload.model_dump_json(indent=2, exclude_none=True) + "\n",
                )
            created_ids.append(assigned_id)
        rollback.pop_all()

    copy_reference_shared_docs(
        plan.nodes[0].reference.directory,
        workflow.shared_directory,
        dest_session_dir=workflow.session_directory,
        reference_name=plan.nodes[0].reference.name,
    )
    copy_extra_knowledge_shared_docs(
        plan.knowledge_sessions,
        workflow=workflow,
        exclude_dir=plan.nodes[0].reference.directory,
    )
    root_adopted = pool.get(BASELINE_ID)
    if root_adopted.status == "mature":
        _seed_adopted_baseline_shared_stubs(
            workflow,
            reference=plan.nodes[0].reference,
            source_id=plan.nodes[0].source_id,
            adopted_root=root_adopted,
        )
    workflow.refresh_codebase_hotspots()

    logger.info(
        "Adopted {} node(s) ({}) from reference session '{}'.",
        len(created_ids),
        ", ".join(f"#{cid}" for cid in created_ids),
        plan.nodes[0].reference.name,
    )
    return created_ids


# ------------------------------------------------------------------
# Workspace cloning, evidence remapping, and knowledge import helpers
# ------------------------------------------------------------------


def _resolve_reference_cache_dirs(reference_dir: Path) -> tuple[Path | str, Path | str]:
    """Return `(literature_dir, repos_dir)` for `reference_dir`, preserving foreign-OS `cache_dir` verbatim."""
    record_roots = (
        reference_dir,
        *([reference_dir.parent.parent] if reference_dir.parent.name == "subworkflows" else ()),
    )
    for root_dir in record_roots:
        payload = read_json_object(
            root_dir / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
        )
        if (
            payload is not None
            and isinstance(raw_cache := payload.get("cache_dir"), str)
            and (clean_cache := raw_cache.strip())
        ):
            if is_foreign_os_path(clean_cache):
                trimmed = clean_cache.rstrip("/\\")
                return f"{trimmed}/literature", f"{trimmed}/repos"
            return resolve_cache_subdirs(reference_dir)
    return resolve_cache_subdirs(reference_dir)


def resolve_reference_node_source(
    ref_pool: ExplorationPool,
    target_id: str,
) -> tuple[Path, Path | None, NodeSnapshotRef | None, bool] | None:
    """Resolve live checkout, Git snapshot, or parent+patch source for `target_id` in `ref_pool`."""
    target_item = ref_pool.get(target_id)
    live_ws = resolve_live_item_checkout(ref_pool, target_id)
    live_drifted = (
        live_ws is not None
        and target_item.verified_workspace_fingerprint is not None
        and compute_workspace_fingerprint(live_ws) != target_item.verified_workspace_fingerprint
    )
    if live_ws is not None and not live_drifted:
        return live_ws, None, None, False
    target_patch = ref_pool.item_directory(target_id, target_item.name) / "workspace.patch"
    real_patch = (
        target_patch.resolve() if target_patch.is_file() and not target_patch.is_symlink() else None
    )
    if node_snapshot := resolve_node_snapshot_ref(
        ref_pool,
        target_id,
        exclude_workspace=live_ws if live_drifted else None,
    ):
        real_source = (
            node_snapshot.repo_checkout or node_snapshot.bundle_path or node_snapshot.common_dir
        )
        if real_source is not None and real_source.exists():
            return real_source, real_patch, node_snapshot, False
    if resolved := resolve_parent_checkout_source(
        ref_pool,
        target_id,
        exclude_workspace=live_ws if live_drifted else None,
    ):
        return resolved[0], resolved[1], None, False
    if live_ws is not None:
        return live_ws, None, None, live_drifted
    return None


def reserve_workspace_directory(workspaces_root: Path, directory_name: str) -> Path:
    """Return an unused `<workspaces_root>/<directory_name>[--N]` target path without creating it."""
    candidate = workspaces_root / directory_name
    suffix = 2
    while candidate.exists():
        candidate = workspaces_root / f"{directory_name}--{suffix}"
        suffix += 1
    return candidate


def copy_item_artifacts(source_item_dir: Path, dest_item_dir: Path) -> None:
    """Copy regular files `<= 64 MiB` under `<source_item_dir>/artifacts/` into `<dest_item_dir>/artifacts/`."""
    src_artifacts = source_item_dir / "artifacts"
    if not src_artifacts.is_dir() or src_artifacts.is_symlink():
        return
    src_root = src_artifacts.resolve()
    dest_root = (dest_item_dir / "artifacts").resolve()
    for candidate in src_root.rglob("*"):
        if candidate.is_symlink() or not candidate.is_file():
            continue
        with suppress(OSError):
            if candidate.stat().st_size > MAX_COPIED_ARTIFACT_BYTES:
                continue
            rel = candidate.resolve().relative_to(src_root)
            target = dest_root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(candidate, target)


def rewrite_reference_local_paths(
    raw: str,
    *,
    source_session_dir: Path | None = None,
    source_item_dir: Path,
    source_workspace: Path,
    dest_session_dir: Path | None = None,
    dest_item_dir: Path,
    dest_workspace: Path,
) -> str:
    """Rewrite reference item, workspace, and session paths in `raw` to destination paths."""
    pairs: list[tuple[str, str]] = [
        (str(source_item_dir.resolve()), str(dest_item_dir.resolve())),
        (str(source_workspace.resolve()), str(dest_workspace.resolve())),
    ]
    if source_session_dir is not None and dest_session_dir is not None:
        pairs.append((str(source_session_dir.resolve()), str(dest_session_dir.resolve())))
    ordered_pairs = sorted(
        ((old_p, new_p) for old_p, new_p in pairs if old_p and old_p != new_p),
        key=lambda entry: len(entry[0]),
        reverse=True,
    )
    if not ordered_pairs:
        return raw
    mapping = dict(ordered_pairs)
    pattern = re.compile(
        "(?:" + "|".join(re.escape(old_p) for old_p, _ in ordered_pairs) + r")(?=$|[/\\:;,)'\"\s`])"
    )
    return pattern.sub(lambda match: mapping[match.group(0)], raw)


def remap_measurements(
    measurements: list[ExperimentMetricResult],
    *,
    new_id_map: dict[str, str],
    source_item_dir: Path,
    source_workspace: Path,
    dest_item_dir: Path,
    dest_workspace: Path,
) -> list[ExperimentMetricResult]:
    """Remap `measurement.parents` IDs to `new_id_map` and rewrite copied local evidence paths."""
    remapped: list[ExperimentMetricResult] = []
    for m in measurements:
        seen_parent_ids: set[str] = set()
        new_parents: list[ParentMetricValue] = []
        for parent in m.parents:
            mapped_pid = new_id_map.get(parent.exploration_id)
            if mapped_pid is None or mapped_pid in seen_parent_ids:
                continue
            seen_parent_ids.add(mapped_pid)
            new_parents.append(
                ParentMetricValue(
                    exploration_id=mapped_pid,
                    value=parent.value,
                    evidence=rewrite_reference_local_paths(
                        parent.evidence,
                        source_item_dir=source_item_dir,
                        source_workspace=source_workspace,
                        dest_item_dir=dest_item_dir,
                        dest_workspace=dest_workspace,
                    ),
                )
            )
        remapped.append(
            m.model_copy(
                update={
                    "evidence": rewrite_reference_local_paths(
                        m.evidence,
                        source_item_dir=source_item_dir,
                        source_workspace=source_workspace,
                        dest_item_dir=dest_item_dir,
                        dest_workspace=dest_workspace,
                    ),
                    "parents": new_parents,
                }
            )
        )
    return remapped


def require_reference_session(
    ref_by_name: dict[str, ReferenceSession],
    session_name: str,
    field_name: str,
) -> ReferenceSession:
    """Resolve `session_name` inside `ref_by_name`, raising `ValueError` if unattached."""
    if (matched := ref_by_name.get(session_name)) is None:
        available = ", ".join(sorted(ref_by_name))
        raise ValueError(
            f"Unknown reference session {session_name!r} in {field_name} (available: {available})."
        )
    return matched


def is_uncalibrated_shell_target_profile(profile_path: Path) -> bool:
    """Return `True` when `profile_path` is absent, empty, or an uncalibrated `--reference` shell stub.

    Allows calibrated profiles that keep the adopted `#0` H1 title once the placeholder instruction
    line has been removed and real sections or substantive non-stub body lines have been written.
    """
    if not profile_path.is_file() or profile_path.is_symlink():
        return True
    try:
        text = profile_path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return True
    if not text:
        return True
    if "Refresh active bottleneck shares and ceiling bounds in place against `#0`" in text:
        return True
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    body_lines = [line for line in lines if not line.startswith("#")]
    if not body_lines:
        return True
    if ADOPTED_TARGET_PROFILE_STUB_MARKER in text:
        has_level2_section = any(line.startswith("## ") for line in lines)
        stub_bullet_prefixes = (
            "- Seeded baseline `#0`",
            "- Active `#0` checkout:",
            "- Archived prior profile",
            "- Prior reference archive directory",
        )
        has_substantive_body = any(not line.startswith(stub_bullet_prefixes) for line in body_lines)
        if not has_level2_section and not has_substantive_body:
            return True
    return False


def import_reference_session_knowledge(workflow: TaskDefaultWorkflow) -> int:
    """Pre-import valid 9-section `<reference>/knowledge/` cards idempotently at `t = 0` startup."""
    if not workflow.reference_sessions:
        return 0
    total_imported = 0
    dest_kb = workflow.knowledge_store.directory
    for ref in workflow.reference_sessions:
        total_imported += _import_reference_knowledge(ref.directory, dest_kb)
    if total_imported > 0:
        prune_shadowed_mounted_knowledge(workflow.session_directory)
        workflow.refresh_session_knowledge()
        workflow.on_session_knowledge_refreshed()
    return total_imported


def _import_reference_knowledge(reference_dir: Path, destination_root: Path) -> int:
    """Merge valid 9-section `<reference>/knowledge/<category>/<slug>.md` cards into `destination_root`."""
    src_kb = reference_dir / KNOWLEDGE_DIR_NAME
    if not src_kb.is_dir() or src_kb.is_symlink():
        return 0
    resolved_src = src_kb.resolve()
    resolved_dst = destination_root.expanduser().resolve()
    imported = 0

    def ignore_names(_directory: str, names: list[str]) -> set[str]:
        return {n for n in names if n in IGNORED_KNOWLEDGE_ASSET_NAMES or n.endswith(".pyc")}

    for cat_dir in sorted(resolved_src.iterdir(), key=lambda p: p.name):
        if (
            not cat_dir.is_dir()
            or cat_dir.is_symlink()
            or cat_dir.name.startswith(".")
            or cat_dir.name in IGNORED_KNOWLEDGE_ASSET_NAMES
        ):
            continue
        for md_file in sorted(cat_dir.glob("*.md"), key=lambda p: p.name):
            if md_file.is_symlink() or md_file.name == INDEX_FILENAME:
                continue
            target_md = resolved_dst / cat_dir.name / md_file.name
            if target_md.exists():
                continue
            with suppress(OSError, UnicodeError, ValueError):
                raw_text = md_file.read_text(encoding="utf-8")
                validate_knowledge_markdown(raw_text, source_label=str(md_file))
                target_md.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
                shutil.copy2(md_file, target_md)
                src_assets = md_file.with_suffix("")
                dst_assets = target_md.with_suffix("")
                if src_assets.is_dir() and not src_assets.is_symlink() and not dst_assets.exists():
                    shutil.copytree(src_assets, dst_assets, symlinks=False, ignore=ignore_names)
                imported += 1
    if imported > 0:
        rebuild_knowledge_index(resolved_dst)
    return imported


def copy_extra_knowledge_shared_docs(
    knowledge_sessions: tuple[ReferenceSession, ...],
    *,
    workflow: TaskDefaultWorkflow,
    exclude_dir: Path | None = None,
) -> None:
    """Archive `<reference>/shared/` trees from additional `knowledge_sessions` read-only."""
    for ref in knowledge_sessions:
        if ref.directory != exclude_dir:
            copy_reference_shared_docs(
                ref.directory,
                workflow.shared_directory,
                dest_session_dir=workflow.session_directory,
                reference_name=ref.name,
            )


def _seed_adopted_baseline_shared_stubs(
    workflow: TaskDefaultWorkflow,
    *,
    reference: ReferenceSession,
    source_id: str,
    adopted_root: ExplorationItem,
) -> None:
    """Create minimal active `shared/{target_profile,experiment_runbook}.md` stubs for settled `#0` adoption."""
    shared_dir = workflow.shared_directory.resolve()
    shared_dir.mkdir(mode=0o755, parents=True, exist_ok=True)
    ref_label = reference.name.strip() or reference.directory.resolve().name or "reference"
    archive_root = (
        workflow.session_directory.resolve() / "runtime" / "reference_shared_archive" / ref_label
    ).resolve()
    root_item_dir = workflow.exploration_pool.item_directory(BASELINE_ID, adopted_root.name)
    root_ws = adopted_root.code_workspace_path or str(
        workflow.workspaces_directory.resolve() / root_item_dir.name
    )

    profile_path = shared_dir / "target_profile.md"
    if not profile_path.exists():
        archived_profile = archive_root / "target_profile.md"
        archive_line = (
            f"- Archived prior profile (read-only reference, verify before trusting): `{archived_profile}`\n"
            if archived_profile.is_file()
            else f"- Prior reference archive directory (read-only): `{archive_root}`\n"
        )
        write_private_text(
            profile_path,
            "# Target Profile (Adopted Baseline `#0`)\n\n"
            f"- Seeded baseline `#0` (`{adopted_root.name}`) from `{reference.name} #{source_id}`.\n"
            f"- Active `#0` checkout: `{root_ws}` | `#0` artifacts: `{root_item_dir / 'artifacts'}`\n"
            f"{archive_line}"
            "- Refresh active bottleneck shares and ceiling bounds in place against `#0` on current hardware.\n",
        )

    runbook_path = shared_dir / "experiment_runbook.md"
    if not runbook_path.exists():
        archived_runbook = archive_root / "experiment_runbook.md"
        archive_line = (
            f"- Archived prior runbook (read-only reference, verify local paths & devices): `{archived_runbook}`\n"
            if archived_runbook.is_file()
            else f"- Prior reference archive directory (read-only): `{archive_root}`\n"
        )
        cmds_line = (
            f"- Adopted `#0` evaluation command(s): `{'; '.join(adopted_root.experiment_commands)}`\n"
            if adopted_root.experiment_commands
            else ""
        )
        write_private_text(
            runbook_path,
            "# Experiment Runbook (Adopted Baseline `#0`)\n\n"
            f"- Seeded baseline `#0` (`{adopted_root.name}`) from `{reference.name} #{source_id}`.\n"
            f"{cmds_line}"
            f"{archive_line}"
            "- Verify active device topology, warm-reuse hooks, and `$ARTIFACTS_DIR` commands in place before running `#1+`.\n",
        )


def archive_reference_shared_tree(src_root: Path, archive_root: Path) -> int:
    """Archive `<reference>/shared/` read-only (`0o555` dirs, `0o444`/`0o555` files) under `archive_root`."""
    archived_count = 0
    touched_dirs: set[Path] = set()
    if archive_root.exists():
        for existing_dir in (archive_root, *(p for p in archive_root.rglob("*") if p.is_dir())):
            with suppress(OSError):
                existing_dir.chmod(0o755)
    archive_root.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
    for candidate in sorted(src_root.rglob("*")):
        if candidate.is_symlink() or not candidate.is_file():
            continue
        resolved = candidate.resolve()
        if not resolved.is_relative_to(src_root):
            continue
        rel = resolved.relative_to(src_root)
        if any(part in (".git", "__pycache__") for part in rel.parts):
            continue
        target = (archive_root / rel).resolve()
        if not target.is_relative_to(archive_root):
            continue
        with suppress(OSError):
            if resolved.stat().st_size > MAX_COPIED_ARTIFACT_BYTES:
                continue
            target.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
            cur_dir = target.parent
            while cur_dir == archive_root or cur_dir.is_relative_to(archive_root):
                touched_dirs.add(cur_dir)
                if cur_dir == archive_root:
                    break
                cur_dir = cur_dir.parent
            if target.exists():
                target.chmod(0o644)
            shutil.copy2(resolved, target)
            is_exec = bool(resolved.stat().st_mode & 0o111)
            target.chmod(0o555 if is_exec else 0o444)
            archived_count += 1
    for directory in sorted(touched_dirs, key=lambda p: len(p.parts), reverse=True):
        with suppress(OSError):
            directory.chmod(0o555)
    return archived_count


def copy_reference_shared_docs(
    reference_dir: Path,
    dest_shared_dir: Path,
    *,
    dest_session_dir: Path | None = None,
    reference_name: str | None = None,
) -> int:
    """Archive `<reference>/shared/` read-only and import only landmarks, hooks, and referenced scripts/configs."""
    src_docs = SharedDocs(reference_dir)
    dest_root = dest_shared_dir.resolve()
    ref_session_str = str(reference_dir.resolve())
    dest_session_resolved = (
        dest_session_dir.resolve() if dest_session_dir is not None else dest_root.parent.resolve()
    )
    dest_session_str = str(dest_session_resolved)
    ref_label = (reference_name or reference_dir.resolve().name).strip() or "reference"
    archive_root = (
        dest_session_resolved / "runtime" / "reference_shared_archive" / ref_label
    ).resolve()
    copied = 0

    if not src_docs.directory.is_dir() or src_docs.directory.is_symlink():
        return 0

    src_root = src_docs.directory.resolve()
    archived_files = archive_reference_shared_tree(src_root, archive_root)

    seed_docs: dict[str, Path] = {}
    for doc_name in (*AUTHORITATIVE_SHARED_DOCS, "target_profile.md", "experiment_runbook.md"):
        doc_candidate = src_root / doc_name
        if doc_candidate.is_file() and not doc_candidate.is_symlink():
            seed_docs[doc_name] = doc_candidate.resolve()

    eligible_by_rel: dict[str, Path] = {}
    for candidate in sorted(src_root.rglob("*")):
        if candidate.is_symlink() or not candidate.is_file():
            continue
        resolved = candidate.resolve()
        if not resolved.is_relative_to(src_root):
            continue
        rel = resolved.relative_to(src_root)
        if any(
            part.startswith(".") or part == "__pycache__" or part.lower() in EPHEMERAL_SHARED_DIRS
            for part in rel.parts[:-1]
        ) or resolved.name.startswith("."):
            continue
        if rel.parts and rel.parts[0] in (MESSAGES_DIR_NAME, "workgroups", "direct"):
            continue
        if rel.name.lower() in WORKGROUP_CHAT_SHARED_FILENAMES:
            continue
        suffix_lower = resolved.suffix.lower()
        if suffix_lower not in TEXT_EXTENSIONS or suffix_lower in (".md", ".markdown"):
            continue

        rel_posix = rel.as_posix()
        is_authoritative_doc = rel_posix in AUTHORITATIVE_SHARED_DOCS
        if not is_authoritative_doc and PER_ITEM_WRAPPER_RE.search(resolved.stem):
            continue

        eligible_by_rel[rel_posix] = resolved

    selected_rel_paths = collect_referenced_shared_files(eligible_by_rel, seed_docs)
    if len(selected_rel_paths) > _MAX_IMPORTED_SHARED_HELPER_FILES:
        authoritative_only = {rel for rel in selected_rel_paths if rel in AUTHORITATIVE_SHARED_DOCS}
        non_auth = sorted(selected_rel_paths - authoritative_only)[
            :_MAX_IMPORTED_SHARED_HELPER_FILES
        ]
        selected_rel_paths = authoritative_only | set(non_auth)
    dest_name = dest_session_resolved.name
    sessions_pattern = (
        re.compile(rf"/sessions/{re.escape(ref_label)}(?=$|[/\\:;,)'\"\s`])")
        if ref_label and dest_name and ref_label != dest_name
        else None
    )

    for rel_posix in sorted(selected_rel_paths):
        resolved = eligible_by_rel[rel_posix]
        target = (dest_root / rel_posix).resolve()
        if not target.is_relative_to(dest_root) or target.exists():
            continue
        with suppress(OSError):
            size = resolved.stat().st_size
            if 0 < size <= MAX_SHARED_PREVIEW_BYTES:
                target.parent.mkdir(parents=True, exist_ok=True)
                raw_text = resolved.read_text(encoding="utf-8", errors="replace")
                updated_text = raw_text.replace(ref_session_str, dest_session_str)
                if sessions_pattern is not None:
                    updated_text = sessions_pattern.sub(f"/sessions/{dest_name}", updated_text)
                    for mutable_sub in ("candidates/", "runs/", "locks/", "scripts/"):
                        updated_text = updated_text.replace(
                            f"/{ref_label}/{mutable_sub}",
                            f"/{dest_name}/{mutable_sub}",
                        )
                write_private_text(target, updated_text)
                with suppress(OSError):
                    shutil.copymode(resolved, target)
                copied += 1

    if archived_files or copied:
        logger.info(
            "Archived {} file(s) from reference '{}' shared/ to '{}' and imported {} active shared file(s).",
            archived_files,
            ref_label,
            archive_root,
            copied,
        )
    return copied


def collect_referenced_shared_files(
    eligible_by_rel: dict[str, Path],
    seed_docs: dict[str, Path],
) -> set[str]:
    """Compute the transitive reference closure of `seed_docs` across `eligible_by_rel` (including subdirectories)."""
    selected: set[str] = {rel_posix for rel_posix in seed_docs if rel_posix in eligible_by_rel}
    queue: deque[tuple[str, Path]] = deque(sorted(seed_docs.items()))
    candidates_by_name: dict[str, list[str]] = {}
    py_modules_by_stem: dict[str, list[str]] = {}
    compiled_matchers: list[tuple[str, Path, Path, re.Pattern[str], re.Pattern[str]]] = []

    for rel_posix, path in eligible_by_rel.items():
        rel_obj = Path(rel_posix)
        candidates_by_name.setdefault(path.name, []).append(rel_posix)
        if path.suffix.lower() == ".py":
            if len(rel_obj.parts) == 1:
                py_modules_by_stem.setdefault(path.stem, []).append(rel_posix)
            elif len(rel_obj.parts) == 2 and path.name == "__init__.py":
                py_modules_by_stem.setdefault(rel_obj.parts[0], []).append(rel_posix)
        explicit_re = re.compile(
            rf"(?<![A-Za-z0-9_-])(?:shared/)?{re.escape(rel_posix)}(?![A-Za-z0-9_-]|\.[A-Za-z0-9_])"
        )
        bare_re = re.compile(
            rf"(?<![A-Za-z0-9_-]){re.escape(path.name)}(?![A-Za-z0-9_-]|\.[A-Za-z0-9_])"
        )
        compiled_matchers.append((rel_posix, path, rel_obj.parent, explicit_re, bare_re))

    while queue:
        cur_rel, cur_path = queue.popleft()
        text = ""
        with suppress(OSError, UnicodeDecodeError):
            text = cur_path.read_text(encoding="utf-8", errors="replace")
        if not text:
            continue

        cur_suffix = cur_path.suffix.lower()
        cur_parent = Path(cur_rel).parent
        can_cite_bare_names = cur_suffix in CODE_EXTENSIONS or cur_suffix in (".md", ".markdown")
        discovered: set[str] = set()

        for other_rel, other_path, other_parent, explicit_re, bare_re in compiled_matchers:
            if other_rel in selected:
                continue
            if explicit_re.search(text):
                discovered.add(other_rel)
                continue
            if (
                can_cite_bare_names
                and (other_parent == cur_parent or len(candidates_by_name[other_path.name]) == 1)
                and bare_re.search(text)
            ):
                discovered.add(other_rel)

        if cur_suffix == ".py":
            discovered.update(
                resolve_python_shared_imports(
                    text,
                    cur_parent=cur_parent,
                    eligible_by_rel=eligible_by_rel,
                    py_modules_by_stem=py_modules_by_stem,
                )
            )

        for found in sorted(discovered):
            if found not in selected and found in eligible_by_rel:
                selected.add(found)
                queue.append((found, eligible_by_rel[found]))
    return selected


def resolve_python_shared_imports(
    source_text: str,
    *,
    cur_parent: Path,
    eligible_by_rel: dict[str, Path],
    py_modules_by_stem: dict[str, list[str]],
) -> set[str]:
    """Resolve intra-`shared/` absolute and relative Python `import` / `from ... import` targets."""
    matched: set[str] = set()
    with suppress(SyntaxError, ValueError):
        tree = ast.parse(source_text)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_mod = alias.name.split(".", 1)[0]
                    matched.update(py_modules_by_stem.get(top_mod, ()))
                    dotted = alias.name.replace(".", "/")
                    for cand in (
                        f"{dotted}.py",
                        f"{dotted}/__init__.py",
                        (cur_parent / f"{top_mod}.py").as_posix(),
                    ):
                        if cand in eligible_by_rel:
                            matched.add(cand)
            elif isinstance(node, ast.ImportFrom):
                if node.level >= 1:
                    parent_parts = list(cur_parent.parts)
                    climb = node.level - 1
                    if climb <= len(parent_parts):
                        base_parts = parent_parts[: len(parent_parts) - climb]
                        mod_parts = node.module.split(".") if node.module else []
                        prefix = "/".join([*base_parts, *mod_parts])
                        if prefix:
                            for cand in (f"{prefix}.py", f"{prefix}/__init__.py"):
                                if cand in eligible_by_rel:
                                    matched.add(cand)
                        for alias in node.names:
                            if alias.name == "*":
                                continue
                            sub = "/".join([*base_parts, *mod_parts, alias.name])
                            for cand in (f"{sub}.py", f"{sub}/__init__.py"):
                                if cand in eligible_by_rel:
                                    matched.add(cand)
                elif node.module:
                    top_mod = node.module.split(".", 1)[0]
                    matched.update(py_modules_by_stem.get(top_mod, ()))
                    dotted = node.module.replace(".", "/")
                    for cand in (f"{dotted}.py", f"{dotted}/__init__.py"):
                        if cand in eligible_by_rel:
                            matched.add(cand)
                    for alias in node.names:
                        if alias.name == "*":
                            continue
                        sub = f"{dotted}/{alias.name}"
                        for cand in (f"{sub}.py", f"{sub}/__init__.py"):
                            if cand in eligible_by_rel:
                                matched.add(cand)
    return matched


def strip_adoption_provenance(markdown_text: str) -> str:
    """Remove stacked `Adopted from reference session ...` blocks so the node's own record leads."""
    cleaned = markdown_text.strip()
    while ADOPTION_HEADER_RE.match(cleaned):
        cleaned = ADOPTION_HEADER_RE.sub("", cleaned, count=1).strip()
    cleaned = ADOPTION_FOOTER_RE.sub("", cleaned).strip()
    cleaned = ADOPTION_SUPPLEMENT_BLOCK_RE.sub("", cleaned).strip()
    return cleaned


def resolve_reference_explorer_model(
    source_item: ExplorationItem,
    reference_dir: Path,
    *,
    reference_dirs: dict[str, Path],
) -> str | None:
    """Resolve the original Explorer model that produced `source_item` in `reference_dir`."""
    if source_item.explorer_model:
        return source_item.explorer_model
    target_dir = reference_dir
    agent_name = source_item.explorer_name
    workgroup_name = source_item.workgroup_name
    if source_item.reused_from:
        ref_session, _, ref_id = source_item.reused_from.rpartition(" #")
        upstream_dir = reference_dirs.get(ref_session.strip())
        if upstream_dir is None:
            return None
        with suppress(OSError, sqlite3.Error, ValueError, FileNotFoundError):
            upstream_item = ExplorationPool(upstream_dir, read_only=True).get(ref_id.strip())
            if upstream_item.explorer_model:
                return upstream_item.explorer_model
            if upstream_item.reused_from:
                return None
            target_dir = upstream_dir
            agent_name = upstream_item.explorer_name
            workgroup_name = upstream_item.workgroup_name
    if not agent_name:
        return None
    return lookup_saved_member_model(target_dir, workgroup_name, agent_name)


def lookup_saved_member_model(
    session_dir: Path, workgroup_name: str | None, agent_name: str
) -> str | None:
    """Read `(workgroup_name, agent_name)`'s primary model from saved `agent_states.json` or `usage.json`."""
    for filename, is_usage in (("agent_states.json", False), ("usage.json", True)):
        with suppress(OSError, ValueError):
            payload = json.loads((session_dir / "runtime" / filename).read_text(encoding="utf-8"))
            for entry in payload.get("members", ()):
                if (
                    not isinstance(entry, dict)
                    or entry.get("agent") != agent_name
                    or (workgroup_name and entry.get("workgroup") != workgroup_name)
                ):
                    continue
                if not is_usage and (model := str(entry.get("model") or "").strip()):
                    return model
                if is_usage and isinstance(by_model := entry.get("by_model"), dict) and by_model:
                    best = max(
                        by_model.items(),
                        key=lambda kv: (
                            int(kv[1].get("total_tokens", 0)) if isinstance(kv[1], dict) else 0
                        ),
                    )[0]
                    if best:
                        return str(best)
                if (
                    is_usage
                    and isinstance(models := entry.get("models"), list)
                    and models
                    and models[0]
                ):
                    return str(models[0])
    return None
