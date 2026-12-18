# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Independent blind `CheckerAgent` verifying high-impact `Auditor` interventions before commit."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.config import AgentConfig, WorkflowConfig
from forersi.utils.paths import prune_covered_directories
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.task import TaskRevision
from forersi.workflow_runtimes.workgroup import Workgroup

from ..auditor.baseline_store import resolve_watchdog_target_path
from ..auditor.tools import WatchdogAuditDecision, target_knowledge_was_modified
from .tools import InterventionCheckDecision, validate_intervention_check

if TYPE_CHECKING:
    from ...workflow import SidecarWatchdogWorkflow

__all__ = ["CheckerAgent"]


class CheckerAgent(BaseAgent):
    """Independent blind auditor gating high-impact `Auditor` interventions (`action='intervene'`).

    `Checker` resets its conversation before every intervention review (`reset_conversation`) so
    overstated `knowledge_base/` impossibility claims, false-positive measurement invalidations,
    premature experiment cancellations, or unbalanced quota changes are blocked before they touch
    the live target session.
    """

    role_name = "Checker"
    step_models = (InterventionCheckDecision,)

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: SidecarWatchdogWorkflow,
    ) -> None:
        """Pre-declare `InterventionCheckDecision` and render Checker instructions."""
        self.workflow = workflow
        self.review_extra_directories: tuple[Path, ...] = ()
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow)
        self.system_prompt = merge_prompts(
            [
                workflow.render_role_prompt("common/system.j2"),
                workflow.render_role_prompt(
                    "checker/system.j2",
                    {"role_name": self.role_name},
                ),
            ]
        )

    def extra_accessible_directories(self) -> tuple[Path, ...]:
        """Extend workflow accessible directories with external audit roots during active reviews."""
        if not self.review_extra_directories:
            return super().extra_accessible_directories()
        return prune_covered_directories(
            (*super().extra_accessible_directories(), *self.review_extra_directories)
        )

    async def review_intervention(
        self,
        *,
        revision: TaskRevision,
        target_session_dir: Path,
        draft_report_path: Path,
        decision: WatchdogAuditDecision,
        target_knowledge_base_dir: Path | None,
        target_context: dict[str, object],
    ) -> InterventionCheckDecision:
        """Run a fresh-context blind audit on `decision` (`action='intervene'`)."""
        self.review_extra_directories = collect_intervention_review_directories(
            decision.modified_paths,
            target_session_dir=target_session_dir,
        )
        self.sync_accessible_directories()
        try:
            await self.agent_runtime.reset_conversation()
            knowledge_base_modified = (
                target_knowledge_base_dir is not None
                and target_knowledge_base_dir.is_dir()
                and target_knowledge_was_modified(
                    decision.modified_paths, target_knowledge_base_dir
                )
            )
            context = {
                "revision": revision.revision_number,
                "task_file": self.workflow.resolve_target_task_file(target_session_dir, revision),
                "target_session_dir": target_session_dir.resolve(),
                "draft_report_path": draft_report_path.resolve(),
                "decision": decision.model_dump(mode="json", exclude_none=True),
                "modified_paths": list(decision.modified_paths),
                "target_knowledge_base_dir": (
                    target_knowledge_base_dir.resolve()
                    if target_knowledge_base_dir is not None
                    else None
                ),
                "target_context": target_context,
                "tool": InterventionCheckDecision.tool_name,
            }
            prompt = merge_prompts(
                [
                    self.workflow.render_role_prompt(
                        "common/user.j2",
                        {
                            "viewer_workgroup": self.workgroup.workgroup_name,
                            "viewer_member": self.get_full_name(),
                            "include_shared_messages": False,
                        },
                    ),
                    self.workflow.render_role_prompt("checker/check_intervention.j2", context),
                ]
            )
            has_primary_records = bool(
                decision.modified_paths
                or target_context.get("all_transcript_paths")
                or (target_session_dir / "explorations" / "lineage.sqlite3").is_file()
            )
            return await self.ask(
                prompt,
                InterventionCheckDecision,
                step="check_watchdog_intervention",
                validate=lambda item: validate_intervention_check(
                    target_knowledge_base_dir=(
                        target_knowledge_base_dir if knowledge_base_modified else None
                    ),
                    decision=item,
                    target_dir=target_session_dir,
                    require_primary_inspection=has_primary_records,
                ),
                retry_prompt=(
                    "Inspect underlying primary target and modified files directly (recording them in "
                    f"`inspected_primary_paths`) and submit `{InterventionCheckDecision.tool_name}`."
                ),
            )
        finally:
            self.review_extra_directories = ()
            self.sync_accessible_directories()


def collect_intervention_review_directories(
    modified_paths: Sequence[str],
    *,
    target_session_dir: Path,
) -> tuple[Path, ...]:
    """Collect existing directories for external `modified_paths` and `.workflow-switch` targets."""
    resolved_target = target_session_dir.expanduser().resolve()
    directories: list[Path] = []
    for raw_path in modified_paths:
        cleaned = raw_path.strip()
        if not cleaned:
            continue
        resolved = resolve_watchdog_target_path(cleaned, target_dir=resolved_target)
        review_dir = find_existing_review_directory(resolved)
        if review_dir is not None:
            directories.append(review_dir)

    switch_file = resolved_target / WorkflowConfig.RUNTIME_DIR_NAME / ".workflow-switch"
    if switch_file.is_file():
        raw_switch = ""
        with suppress(OSError):
            raw_switch = switch_file.read_text(encoding="utf-8", errors="replace").strip()
        if raw_switch:
            switch_target = strip_workflow_class_suffix(raw_switch)
            switch_candidate = Path(switch_target).expanduser()
            if not switch_candidate.is_absolute():
                switch_candidate = resolved_target / switch_candidate
            switch_review_dir = find_existing_review_directory(switch_candidate)
            if switch_review_dir is not None:
                directories.append(switch_review_dir)

    return prune_covered_directories(directories)


def find_existing_review_directory(candidate: Path) -> Path | None:
    """Return `candidate` or its nearest existing non-root ancestor directory for audit read access."""
    if candidate.is_dir():
        return candidate.resolve()
    current = candidate.parent
    while current != current.parent:
        if current.is_dir():
            return current.resolve()
        current = current.parent
    return None


def strip_workflow_class_suffix(raw_spec: str) -> str:
    """Strip an optional `:ClassName` suffix from a workflow path while preserving Windows drive letters."""
    colon_index = raw_spec.rfind(":")
    if colon_index <= 1:
        return raw_spec
    suffix = raw_spec[colon_index + 1 :]
    if "/" in suffix or "\\" in suffix or not suffix:
        return raw_spec
    return raw_spec[:colon_index]
