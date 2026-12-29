# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Workflow candidate overlay seeding, validation, review ledger, and L2 -> L3 graduation handoff.

Owns all outer candidate directory operations for `RsiDefaultWorkflow`:
  - Seeding `#0` zero-delta baseline overlays (`seed_baseline_workflow_candidate`)
  - Scaffolding minimal delta-only overlay packages (`scaffold_overlay_workflow_directory`)
  - Validating candidate hygiene, `workflow_check` contracts, and hot-switch safety
  - Persisting `shared/latest_rsi_review.md` and the structured L2 -> L3
    `shared/upstream_graduation.md` contract consumed by `forersi-maintain`
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import ValidationError

from forersi.reporting import BASELINE_ID
from forersi.utils.math_text import contains_cjk
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.evaluation.report import ExperimentMetricResult, MetricTarget
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationSubmission
from forersi.workflow_runtimes.monitoring.budget_pacing import find_managed_inner_directories
from forersi.workflow_runtimes.runtime.loader import (
    collect_workflow_files,
    copy_workflow_tree,
    discover_builtin_workflows,
    load_workflow_class_from_directory,
)
from forersi.workflow_runtimes.standards import PRINCIPLES_DIR, resolve_principle_paths
from forersi.workflow_runtimes.workflow_check import verify_workflow_contracts
from forersi.workflow_runtimes.workflow_check.hygiene import check_workflow_hygiene
from forersi.workflows.task.default.overlay import find_hot_switch_incompatible_overrides

from .inner_sessions import validate_non_recursive_inner_session

if TYPE_CHECKING:
    from .tools import EvidenceAndDynamicsReview
    from .workflow import RsiDefaultWorkflow

__all__ = [
    "scaffold_overlay_workflow_directory",
    "seed_baseline_workflow_candidate",
    "supervisor_principle_file_paths",
    "validate_candidate_workflow_directory",
    "write_latest_rsi_review_ledger",
    "write_upstream_graduation_handoff",
]


async def seed_baseline_workflow_candidate(
    workflow: RsiDefaultWorkflow,
    *,
    source_workflow: str,
    name: str | None = None,
    description: str | None = None,
    target_inner_session: str | None = None,
    target_metrics: list[MetricTarget] | None = None,
    measurements: list[ExperimentMetricResult] | None = None,
    workgroup_name: str = "supervisors",
    actor_name: str = "host-bootstrap",
    actor_model: str | None = None,
) -> dict[str, object]:
    """Seed `#0` (`status='mature'`) delta-only overlay for `source_workflow` without redundant LLM turns.

    Called by zero-token bootstrap (`bootstrap_managed_inner_session_zero_token`) and
    `SupervisorAgent.create_workflow_candidate`. Registers `#0` in `workflow.exploration_pool`,
    scaffolds or copies its overlay workspace directory, optionally binds `target_inner_session`,
    and raises `ToolError` if the pool is already populated or `source_workflow` is invalid.
    """
    rev = workflow.task.current_task
    if rev is None:
        raise ToolError("No active TaskRevision.")
    if not workflow.exploration_pool.is_empty():
        raise ToolError("`ExplorationPool` already contains `#0`; cannot re-seed baseline.")
    clean_source = source_workflow.strip()
    if not clean_source:
        raise ToolError("`source_workflow` cannot be empty when seeding `#0`.")
    if clean_source == workflow.workflow_name or clean_source.startswith("sidecar-"):
        raise ToolError(f"`source_workflow` must be a Task-layer workflow, not `{clean_source}`.")

    is_zh = contains_cjk(rev.task_submission.goal)
    resolved_name = (
        name.strip()
        if name and name.strip()
        else (
            f"初始工作流基线（{clean_source}）"
            if is_zh
            else f"Baseline workflow overlay ({clean_source})"
        )
    )
    resolved_desc = (
        description.strip()
        if description and description.strip()
        else (
            f"基于 `{clean_source}` 的零改动增量基线 `#0`，托管内层任务执行与按需 `.workflow-switch` 热演化。"
            if is_zh
            else (
                f"Zero-delta baseline `#0` derived from `{clean_source}` for managed inner "
                "execution and on-demand `.workflow-switch` live evolution."
            )
        )
    )
    try:
        sub = ExplorationSubmission(
            name=resolved_name,
            description=resolved_desc,
            parent_exploration_ids=[],
            target_metrics=target_metrics or [],
        )
    except (ValidationError, ValueError) as error:
        raise ToolError(str(error)) from error

    builtins = await asyncio.to_thread(discover_builtin_workflows)
    item = ExplorationItem(
        **sub.model_dump(),
        status="mature",
        experiment_result="succeeded",
        experiment_summary=(
            f"基线工作流快照（{clean_source}）。"
            if is_zh
            else f"Baseline workflow snapshot ({clean_source})."
        ),
        analysis_summary=(
            "已登记初始工作流基线 #0。" if is_zh else "Registered starting workflow baseline #0."
        ),
        measurements=list(measurements or ()),
        workgroup_name=workgroup_name,
        explorer_name=actor_name,
        explorer_model=actor_model,
        checker_name=actor_name,
        checker_model=actor_model,
        workflow_source=clean_source,
    )
    workflow.checkpoint.cold_start_baseline = False
    workflow.save_checkpoint()
    workflow.workspaces_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    cid = workflow.exploration_pool.add(
        item,
        task_revision_number=rev.revision_number,
        record_entry=f"# Candidate: {sub.name}\n\n{sub.description}\n",
        workspace_root=workflow.workspaces_directory,
    )
    created = workflow.exploration_pool.get(cid)
    assert created.code_workspace_path is not None
    ws_dir = Path(created.code_workspace_path).resolve()

    if clean_source in builtins:
        decl = builtins[clean_source]
        await asyncio.to_thread(
            scaffold_overlay_workflow_directory,
            ws_dir,
            builtin_name=clean_source,
            builtin_target=decl.target,
        )
    else:
        src_path = Path(clean_source).expanduser().resolve()
        if not src_path.is_dir():
            raise ToolError(f"`source_workflow` directory not found: {src_path}")
        await asyncio.to_thread(copy_workflow_tree, src_path, ws_dir)

    if target_inner_session and target_inner_session.strip():
        await validate_non_recursive_inner_session(
            workflow,
            target_inner_session.strip(),
            require_existing_record=False,
        )
        workflow.register_managed_inner_session(target_inner_session.strip(), make_active=True)
        workflow.record_candidate_inner_session(
            cid, target_inner_session.strip(), register_managed=True
        )
    workflow.checkpoint.cold_start_baseline = False
    workflow.save_checkpoint()
    rec_path = (
        workflow.exploration_pool.item_directory(cid, created.name)
        / created.exploration_record_path
    )
    return {
        "candidate_id": cid,
        "status": created.status,
        "workspace_path": str(ws_dir),
        "record_path": str(rec_path),
    }


def validate_candidate_workflow_directory(
    cand_dir: Path,
    *,
    label: str,
    require_hot_switch_compatible: bool = False,
) -> None:
    """Verify mechanical hygiene, zero-token `workflow_check` contracts, and hot-switch safety.

    Called before `switch_inner_workflow`, `promote_candidate`, and blind `Checker` Pass 1.
    Raises `ToolError` if any AST/Jinja/knowledge hygiene rule, contract check, or hot-switch
    override invariant fails.
    """
    hygiene = check_workflow_hygiene(cand_dir, knowledge_source="builtin")
    if hygiene.violations:
        raise ToolError(f"{label} failed mechanical hygiene: {list(hygiene.violations)}")
    try:
        loaded_cls = load_workflow_class_from_directory(cand_dir)
        contract_bundle = verify_workflow_contracts(cand_dir)
    except Exception as error:
        raise ToolError(f"{label} failed workflow contract verification: {error}") from error
    if contract_bundle.violations:
        raise ToolError(
            f"{label} failed workflow contract verification: {list(contract_bundle.violations)}"
        )
    if require_hot_switch_compatible and (
        incompatible := find_hot_switch_incompatible_overrides(loaded_cls)
    ):
        raise ToolError(
            f"{label} overrides {incompatible} incompatible with live `.workflow-switch`."
        )


def scaffold_overlay_workflow_directory(
    target_dir: Path,
    *,
    builtin_name: str,
    builtin_target: str,
) -> None:
    """Create a minimal delta-only overlay skeleton subclassing `builtin_target`."""
    module_path, _, cls_name = builtin_target.partition(":")
    derived_name = f"Evolved{cls_name}"
    target_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_private_text(
        target_dir / "README.md",
        f"# `{derived_name}`\n\nDelta-only workflow overlay derived from `{builtin_name}`.\n",
    )
    write_private_text(
        target_dir / "workflow.py",
        "# SPDX-License-Identifier: Apache-2.0\n"
        "# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project\n\n"
        f'"""Delta-only workflow overlay derived from `{builtin_name}`."""\n\n'
        "from pathlib import Path\n"
        "from typing import ClassVar\n\n"
        f"from {module_path} import {cls_name}\n\n"
        f'__all__ = ["{derived_name}"]\n\n'
        "WORKFLOW_DIR = Path(__file__).resolve().parent\n\n\n"
        f"class {derived_name}({cls_name}):\n"
        f'    """Delta-only `{builtin_name}` overlay."""\n\n'
        f'    workflow_name = "{builtin_name}"\n'
        "    prompts_dirs: ClassVar[tuple[Path, ...]] = (\n"
        '        WORKFLOW_DIR / "prompts",\n'
        f"        *{cls_name}.prompts_dirs,\n"
        "    )\n",
    )


def supervisor_principle_file_paths() -> tuple[Path, ...]:
    """Return deduplicated on-disk `workflow_runtimes/standards/` files (using repo `docs/code-style.md` when available)."""
    repo_root = next(
        (
            cand.resolve()
            for cand in (PRINCIPLES_DIR.parents[3], Path.cwd())
            if (cand / "docs" / "code-style.md").is_file()
        ),
        None,
    )
    return resolve_principle_paths(
        ("oversight", "eval", "code_style", "code_review", "ui_copy"),
        repository_root=repo_root,
    )


def write_latest_rsi_review_ledger(
    workflow: RsiDefaultWorkflow,
    review: EvidenceAndDynamicsReview,
) -> Path:
    """Persist `shared/latest_rsi_review.md` recording explicitly stated principles and raw evidence."""
    review_file = (workflow.shared_directory / "latest_rsi_review.md").resolve()
    review_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    lines = [
        "# Latest Outer Supervisor Primary-Evidence & Principle Review",
        "",
        f"- Active inner session: `{workflow.checkpoint.active_inner_session or 'none'}`",
        f"- Requires workflow change: `{review.requires_workflow_change}`",
        f"- Ready to settle candidate or finish: `{review.ready_to_settle_candidate_or_finish}`",
        f"- Next wave schedule: `next_check_after_seconds={review.next_check_after_seconds}`, `wake_after_inner_events={review.wake_after_inner_events}`",
        "",
        "## Re-Read Governing Principles & Verified Raw Evidence",
        review.reanchored_principles_and_raw_evidence
        or "See `dynamics_and_imbalance_diagnosis` and `inspected_files` below.",
        "",
        "## Self & Inner-Oversight Anti-Corruption Audit",
        review.corruption_self_and_inner_audit,
        "",
        "## Dynamics, Convergence & Oversight Diagnosis",
        review.dynamics_and_imbalance_diagnosis,
        "",
        "## Prior Workflow Effect",
        review.prior_workflow_effect,
        "",
        "## Inspected First-Hand Files",
        *([f"- `{path}`" for path in review.inspected_files] or ["- None listed."]),
    ]
    if review.target_bottleneck_summary:
        lines.extend(["", "## Target Workflow Bottleneck", review.target_bottleneck_summary])
    write_private_text(review_file, "\n".join(lines).rstrip() + "\n")
    return review_file


def write_upstream_graduation_handoff(workflow: RsiDefaultWorkflow) -> Path:
    """Publish the structured L2 -> L3 `<session>/shared/upstream_graduation.md` handoff contract.

    Called by `RsiDefaultWorkflow.write_upstream_graduation_handoff` after blind promotion, host-gap
    recording, and session closeout. Consumed directly by Layer-3 `forersi-maintain --reference <session>`
    to generalize verified delta-only workflow upgrades and host gaps back into core ForeRSI modules
    with anti-regression reconciliation.
    """
    handoff_path = (workflow.session_directory / "shared" / "upstream_graduation.md").resolve()
    handoff_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    pool_items = workflow.exploration_pool.list()
    mature = [
        it
        for it in pool_items
        if it.status == "mature"
        and (it.exploration_id != BASELINE_ID or workflow.checkpoint.cold_start_baseline)
    ]
    baseline_dir = workflow.baseline_workspace_path()
    baseline_files = (
        collect_workflow_files(baseline_dir)
        if baseline_dir is not None and baseline_dir.is_dir()
        else {}
    )
    changed_labels: list[str] = []
    blind_verified_changed_labels: list[str] = []
    promoted_summaries: list[str] = []
    for item in mature:
        parents_str = ", ".join(f"#{p}" for p in item.parent_exploration_ids) or "root"
        checker_tag = item.checker_name or "unrecorded"
        is_blind_verified_non_baseline = (
            item.exploration_id != BASELINE_ID
            and bool(item.checker_name)
            and item.checker_name != "host-bootstrap"
        )
        summary_txt = " ".join((item.analysis_summary or item.experiment_summary or "").split())
        promoted_summaries.append(
            f"- `#{item.exploration_id}` ({item.name}; parents: `{parents_str}`; "
            f"blind Checker: `{checker_tag}`): {summary_txt or 'See candidate directory and inner artifacts.'}"
        )
        if not item.code_workspace_path or not Path(item.code_workspace_path).is_dir():
            continue
        cand_dir = Path(item.code_workspace_path).resolve()
        cand_files = collect_workflow_files(cand_dir)
        for rel_path, content in sorted(cand_files.items()):
            if baseline_files.get(rel_path) != content:
                label = f"- `#{item.exploration_id}` `{rel_path}` (`{cand_dir / rel_path}`)"
                changed_labels.append(label)
                if is_blind_verified_non_baseline:
                    blind_verified_changed_labels.append(label)
        for rel_path in sorted(set(baseline_files) - set(cand_files)):
            label = f"- `#{item.exploration_id}` `{rel_path}` (deleted)"
            changed_labels.append(label)
            if is_blind_verified_non_baseline:
                blind_verified_changed_labels.append(label)

    if blind_verified_changed_labels:
        graduation_status = "ready_for_l3_graduation"
    elif workflow.checkpoint.upstream_host_gaps:
        graduation_status = "host_gaps_only_unverified"
    else:
        graduation_status = "baseline_only"
    spend = workflow.combined_spend_telemetry()
    latest_review_path = (workflow.session_directory / "shared" / "latest_rsi_review.md").resolve()
    inner_dir = workflow.resolve_active_inner_directory()
    inner_grad_paths = [
        str((d / "shared" / "upstream_graduation.md").resolve())
        for d in find_managed_inner_directories(workflow.session_directory)
        if (d / "shared" / "upstream_graduation.md").is_file()
    ]
    lines = [
        "# Upstream Graduation Handoff (Layer 2 `rsi-default` -> Layer 3 `forersi-maintain`)",
        "",
        f"- Graduation status: `{graduation_status}`",
        f"- Outer RSI session: `{workflow.session_directory.resolve()}`",
        f"- Latest principle & raw-evidence diagnosis: `{latest_review_path}`",
        f"- Active inner session: `{workflow.checkpoint.active_inner_session or 'none'}`"
        + (f" (`{inner_dir}`)" if inner_dir is not None else ""),
        *(
            [f"- Managed inner graduation notes: {', '.join(f'`{p}`' for p in inner_grad_paths)}"]
            if inner_grad_paths
            else []
        ),
        f"- Combined usage: {spend['combined_tokens']} tokens (${spend['combined_cost_usd']})",
        f"- Suggested L3 intake command: `forersi --workflow forersi-maintain --reference {workflow.session_directory.resolve()}`",
        "",
        "## L3 Intake & Anti-Regression Verification Contract",
        "- Question existence necessity from zero before porting any L2 overlay into core modules: keep only general, cross-domain workflow mechanisms and delete superseded rules or wrappers in the same cut.",
        "- Re-read `workflow_runtimes/standards/`, `docs/code-style.md`, and `docs/code-review.md` alongside complete workflow `.py` modules, upstream/downstream runtime call chains, full rendered `.j2` prompts outside `git diff`, inner `shared/target_profile.md`, `knowledge/`, complete candidate code, and raw inner `artifacts/`.",
        "- Never trust self-authored `0 fail / PASS` checks alone; verify macro-to-micro and reconcile stability, knowledge compounding, and real deliverable output against `origin/main` before promoting.",
        "",
        "## Blind-Verified Mature Workflow Candidates",
        *(promoted_summaries or ["- None promoted beyond baseline #0 yet."]),
        "",
        "## Verified Mature Delta Files",
        *(changed_labels or ["- None promoted beyond baseline #0 yet."]),
        "",
        "## Reported Host Read-Only Layer Gaps (Pending Independent L3 Verification)",
        *(
            [
                f"- `{g.get('host_file_line')}`: {g.get('summary')} (`{g.get('evidence_path')}`)"
                for g in workflow.checkpoint.upstream_host_gaps
            ]
            or ["- None recorded."]
        ),
    ]
    write_private_text(handoff_path, "\n".join(lines).rstrip() + "\n")
    return handoff_path
