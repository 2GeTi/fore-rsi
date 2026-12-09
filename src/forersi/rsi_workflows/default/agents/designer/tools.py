# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single unified candidate registration, preflight, and archival MCP tool for `DesignerAgent`."""

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import ValidationError

from forersi.reporting import BASELINE_ID
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.experiment_report import MetricTarget
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationSubmission,
)
from forersi.workflow_runtimes.types import RequiredText

from ...archival import (
    archive_candidate_snapshot,
    copy_workflow_tree,
    require_candidate_item,
)
from ...checkpoint import RsiSwitchMode
from ...preflight import preflight_workflow_directory

if TYPE_CHECKING:
    from .agent import DesignerAgent

__all__ = [
    "DesignerSubmission",
    "submit_workflow_candidate",
]


@dataclass(frozen=True, slots=True)
class DesignerSubmission:
    """Validated workflow revision submitted by `Designer` via `submit_workflow_candidate`."""

    candidate_id: str
    summary: str
    forward_deduction: str
    recommended_switch_tier: RsiSwitchMode
    preflight: dict[str, object]
    archive: dict[str, object]


async def submit_workflow_candidate(
    summary: RequiredText,
    forward_deduction: RequiredText,
    code_workspace_path: str | None = None,
    candidate_id: str | None = None,
    name: str | None = None,
    description: str | None = None,
    parent_exploration_ids: list[str] | None = None,
    record_markdown: str | None = None,
    recommended_switch_tier: RsiSwitchMode = "hot_switch",
    updated_profile_markdown: str | None = None,
    target_metrics: list[MetricTarget] | None = None,
    *,
    designer: "DesignerAgent",
) -> dict[str, object]:
    """Preflight, register or update, archive (`archive/rev-<k>/` + `workspace.patch`), and submit a workflow directory.

    Prepare or edit the candidate workflow directory directly via native file/Bash tools first:
    - New candidate (`order.candidate_id` is None): copy the parent workflow directory (or author
      cold-start `v1`) into an isolated directory under `<session>/workspaces/` and pass
      `code_workspace_path`, `name` (`<= 28` display cells), `description`, and
      `parent_exploration_ids` (`[]` for cold-start `#0`, else `['0', ...]`).
    - Rework on an existing candidate (`order.candidate_id` is set): edit its `code_workspace_path`
      in place and pass `candidate_id` (or omit to use the active order's candidate).

    Deterministically runs `<5s` `preflight_workflow_directory`, archives `archive/rev-<k>/` +
    `workspace.patch`, marks `#ID` `'pending_confirmation'`, and wakes `Supervisor` for review.
    """
    designer.require_tool_submission(submit_workflow_candidate.__name__)
    workflow = designer.workflow
    revision = workflow.task.current_task
    if revision is None:
        raise ToolError("Cannot submit a workflow candidate before a task revision is active.")

    if not workflow.profile_path.is_file() and not (
        updated_profile_markdown and updated_profile_markdown.strip()
    ):
        raise ToolError(
            "`shared/workflow_profile.md` does not exist yet (cold-start `#0`): pass a concise "
            "structural index and per-role expert benchmark in `updated_profile_markdown`."
        )

    effective_cid = (
        candidate_id.strip()
        if candidate_id and candidate_id.strip()
        else designer.active_candidate_id
    )

    if effective_cid is not None:
        if designer.active_candidate_id is not None and effective_cid != designer.active_candidate_id:
            raise ToolError(
                f"Active design order is bound to candidate #{designer.active_candidate_id}, "
                f"not #{effective_cid}."
            )
        item = require_candidate_item(workflow, effective_cid)
        if item.status in ("mature", "retired"):
            raise ToolError(f"Candidate #{effective_cid} is already finalized ({item.status}).")
        if not item.code_workspace_path or not Path(item.code_workspace_path).is_dir():
            raise ToolError(f"Candidate #{effective_cid} has no workflow directory on disk.")
        candidate_dir = Path(item.code_workspace_path).resolve()
        if code_workspace_path and code_workspace_path.strip():
            supplied_dir = resolve_designer_workspace(workflow.session_directory, code_workspace_path)
            if supplied_dir != candidate_dir:
                copy_workflow_tree(supplied_dir, candidate_dir)
        clean_cid = effective_cid
    else:
        if not code_workspace_path or not code_workspace_path.strip():
            raise ToolError(
                "Pass `code_workspace_path` pointing to your prepared workflow directory under "
                f"`{workflow.workspaces_directory}` when registering a new candidate."
            )
        if not name or not name.strip() or not description or not description.strip():
            raise ToolError("Pass `name` and `description` when registering a new workflow candidate.")

        staged_dir = resolve_designer_workspace(workflow.session_directory, code_workspace_path)
        if not staged_dir.is_dir() or not (staged_dir / "workflow.py").is_file():
            raise ToolError(
                f"Prepared workflow directory {staged_dir} must exist and contain `workflow.py`."
            )
        protected_dirs = {
            Path(existing.code_workspace_path).resolve()
            for existing in workflow.exploration_pool.list()
            if existing.code_workspace_path
        }
        if staged_dir in protected_dirs:
            raise ToolError(
                f"`code_workspace_path` {staged_dir} points to an existing registered node's "
                "directory; copy the parent into a fresh directory under `workspaces/` first."
            )

        is_cold_start = workflow.exploration_pool.is_empty()
        clean_parents = [p.strip() for p in (parent_exploration_ids or ()) if p and p.strip()]
        if is_cold_start:
            if clean_parents:
                raise ToolError(
                    "ExplorationPool is empty (cold-start `v1`): pass `parent_exploration_ids=[]` "
                    "to create initial workflow `#0`."
                )
        else:
            if not clean_parents:
                clean_parents = [BASELINE_ID]
            for pid in clean_parents:
                require_candidate_item(workflow, pid)

        try:
            submission = ExplorationSubmission(
                name=name.strip(),
                description=description.strip(),
                parent_exploration_ids=clean_parents,
                code_workspace_path=str(staged_dir),
                target_metrics=list(target_metrics or ()),
            )
        except ValidationError as error:
            raise ToolError(f"Invalid candidate metadata: {error}") from error

        # Run preflight on `staged_dir` BEFORE allocating a pool ID so failed preflights leave
        # `ExplorationPool` untouched and allow instant in-place fix & retry.
        baseline_dir = None if is_cold_start else workflow.baseline_workspace_path()
        pf = await preflight_workflow_directory(
            str(staged_dir),
            baseline_dir=str(baseline_dir) if baseline_dir is not None else None,
            replay_session_path=workflow.checkpoint.active_inner_session,
            caller=designer,
        )
        validate_preflight_and_tier(pf, recommended_switch_tier, label=str(staged_dir))

        cfg = designer.agent_runtime.agent_config
        new_item = ExplorationItem(
            **submission.model_dump(),
            status="exploring",
            workgroup_name=designer.workgroup.workgroup_name,
            explorer_name=designer.agent_name,
            explorer_model=cfg.model,
            workflow_source="cold_start" if is_cold_start else workflow.active_workflow_source(),
        )
        workflow.workspaces_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        initial_record = (
            record_markdown.strip()
            if record_markdown and record_markdown.strip()
            else f"# {submission.name}\n\n{submission.description}\n"
        )
        clean_cid = workflow.exploration_pool.add(
            new_item,
            task_revision_number=revision.revision_number,
            record_entry=initial_record,
        )
        ws_root = workflow.workspaces_directory.resolve()
        canonical_name = workflow.exploration_pool.item_directory(clean_cid, new_item.name).name
        candidate_dir = (ws_root / canonical_name).resolve()
        if staged_dir != candidate_dir:
            suffix = 2
            while candidate_dir.exists() and (
                not candidate_dir.is_dir() or any(candidate_dir.iterdir())
            ):
                candidate_dir = (ws_root / f"{canonical_name}--{suffix}").resolve()
                suffix += 1
            copy_workflow_tree(staged_dir, candidate_dir)
            if staged_dir.is_relative_to(ws_root) and staged_dir != ws_root:
                shutil.rmtree(staged_dir, ignore_errors=True)
            workflow.exploration_pool.update(
                clean_cid,
                code_workspace_path=str(candidate_dir),
            )
        item = workflow.exploration_pool.get(clean_cid)
        if designer.active_order_id is not None:
            workflow.bind_order_candidate(designer.active_order_id, clean_cid)
        record_markdown = None

    baseline_dir = workflow.baseline_workspace_path() if clean_cid != BASELINE_ID else None
    pf = await preflight_workflow_directory(
        str(candidate_dir),
        baseline_dir=str(baseline_dir) if baseline_dir is not None else None,
        replay_session_path=workflow.checkpoint.active_inner_session,
        caller=designer,
    )
    validate_preflight_and_tier(pf, recommended_switch_tier, label=f"Candidate #{clean_cid}")

    if updated_profile_markdown and updated_profile_markdown.strip():
        workflow.shared_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_private_text(workflow.profile_path, updated_profile_markdown.rstrip("\n") + "\n")

    archive_info = archive_candidate_snapshot(workflow, item, reason="designer_submission")

    entry_parts: list[str] = []
    if record_markdown and record_markdown.strip():
        entry_parts.append(record_markdown.strip())
    rev_num = archive_info.get("revision")
    archive_dir = archive_info.get("archive_dir")
    patch_file = archive_info.get("workspace_patch")
    entry_parts.append(
        f"## Designer Revision Submission (rev-{rev_num}, `{recommended_switch_tier}`)\n\n"
        f"- Summary: {summary.strip()}\n"
        f"- Forward causal & throughput deduction: {forward_deduction.strip()}\n"
        f"- Archived snapshot: `{archive_dir}`\n"
        f"- Unified diff: `{patch_file}`\n"
    )
    workflow.exploration_pool.update(
        clean_cid,
        status="pending_confirmation",
        record_entry="\n\n" + "\n\n".join(entry_parts) + "\n",
    )
    designer.active_candidate_id = clean_cid
    designer.last_submission = DesignerSubmission(
        candidate_id=clean_cid,
        summary=summary.strip(),
        forward_deduction=forward_deduction.strip(),
        recommended_switch_tier=recommended_switch_tier,
        preflight=pf,
        archive=archive_info,
    )
    workflow.publish_agent_states()
    workflow.save_checkpoint()
    return {
        "candidate_id": clean_cid,
        "workspace_path": str(candidate_dir),
        "status": "pending_confirmation",
        "revision": rev_num,
        "archive_dir": archive_dir,
        "workspace_patch": patch_file,
        "changed_files": archive_info.get("changed_files", []),
        "compatible_switch_tiers": pf.get("compatible_switch_tiers", []),
        "resident_prompt_delta_chars": pf.get("resident_prompt_delta_chars"),
    }


def resolve_designer_workspace(session_dir: Path, raw_path: str) -> Path:
    """Resolve `raw_path` relative to `session_dir` when relative, else expand and resolve."""
    candidate = Path(raw_path.strip()).expanduser()
    if not candidate.is_absolute():
        in_session = (session_dir / candidate).resolve()
        return in_session if in_session.exists() else candidate.resolve()
    return candidate.resolve()


def validate_preflight_and_tier(
    pf: dict[str, object],
    recommended_switch_tier: RsiSwitchMode,
    *,
    label: str,
) -> None:
    """Raise `ToolError` if `pf` failed or `recommended_switch_tier` is incompatible."""
    if not pf.get("ok"):
        issues = "; ".join(str(x) for x in pf.get("issues", ()))  # type: ignore[arg-type]
        raise ToolError(f"{label} failed deterministic preflight: {issues}")
    if recommended_switch_tier != "offline_only":
        compatible = pf.get("compatible_switch_tiers", ())
        if isinstance(compatible, list) and recommended_switch_tier not in compatible:
            raise ToolError(
                f"{label} is incompatible with recommended_switch_tier="
                f"{recommended_switch_tier!r} (compatible: {compatible})."
            )
