# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `sidecar-checker` workflow for fresh-context cross-family blind verification."""

from __future__ import annotations

import asyncio
import subprocess
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from jinja2 import TemplateError
from loguru import logger

from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.utils.paths import prune_covered_directories
from forersi.utils.prompt_renderer import render_prompt_from_dirs
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.exploration_pool import ExplorationPool
from forersi.workflow_runtimes.lead_checker_workflow import LeadCheckerPoolWorkflow
from forersi.workflow_runtimes.session_monitor import (
    collect_target_accessible_directories,
    resolve_monitored_session_target,
)
from forersi.workflow_runtimes.shared_docs import SharedDocs
from forersi.workflow_runtimes.subworkflows import (
    read_persisted_session_references,
    resolve_enclosing_parent_session_dir,
)
from forersi.workflow_runtimes.watchdog_reports import WatchdogReports
from forersi.workflow_runtimes.workspace_provisioning import remove_provisioned_workspace

from . import PROMPTS_DIR
from .checker import (
    CheckerAgent,
    CoordinatorAgent,
    PublicationCandidateSpec,
    provision_verification_workspace,
)
from .checkpoint import (
    CHECKERS_WORKGROUP_NAME,
    CHECKPOINT_FILENAME,
    SidecarCheckerCheckpoint,
)

if TYPE_CHECKING:
    from forersi.workflow_runtimes.task_pool_workflow import TaskPoolWorkflow

__all__ = [
    "CHECKERS_WORKGROUP_NAME",
    "CHECKPOINT_FILENAME",
    "SidecarCheckerCheckpoint",
    "SidecarCheckerWorkflow",
]


class SidecarCheckerWorkflow(
    LeadCheckerPoolWorkflow[SidecarCheckerCheckpoint, CheckerAgent, CheckerAgent]
):
    """Orchestrate fresh-context cross-family blind `Checker` verification (attached or standalone)."""

    workflow_name = "sidecar-checker"
    prompts_dirs: ClassVar[tuple[Path, ...]] = (PROMPTS_DIR,)
    agent_roles: ClassVar[Mapping[str, type[BaseAgent]]] = {
        CoordinatorAgent.role_name: CoordinatorAgent,
        CheckerAgent.role_name: CheckerAgent,
    }
    checkpoint_cls = SidecarCheckerCheckpoint
    coordinator_role_cls = CoordinatorAgent
    lead_role_cls = CheckerAgent
    checker_role_cls = CheckerAgent
    lead_workgroup_name = CHECKERS_WORKGROUP_NAME
    checker_workgroup_name = CHECKERS_WORKGROUP_NAME
    lead_checkpoint_field = "checker_name"
    session_concluded_reason = "Checker sidecar session concluded."
    owns_exploration_pool: ClassVar[bool] = False

    def __init__(
        self,
        config: WorkflowConfig,
        session_directory: Path,
        *,
        cache_directory: Path | None = None,
    ) -> None:
        super().__init__(config, session_directory, cache_directory=cache_directory)
        self.attached_parent: TaskPoolWorkflow | None = None
        self.parent_prompts_dirs: tuple[Path, ...] = ()
        self.active_workspace_id: str = ""
        self.attached_ready = asyncio.Event()
        self.attached_close_event = asyncio.Event()

    async def run_lead_subflow(self, workspace_id: str) -> None:
        """Serve resident attached parent reviews, or run one-shot standalone `--reference` verification."""
        self.active_workspace_id = workspace_id
        if self.attached_parent is not None:
            self.attached_ready.set()
            await self.wait_for_first_signal(
                self.attached_close_event.wait(),
                self.stop_requested.wait(),
                self.task.wait_for_stop(),
            )
            return

        target_dir = self.resolve_target_session_dir()
        db_path = target_dir / "explorations" / "lineage.sqlite3"
        if not db_path.is_file():
            return
        pool_items = await asyncio.to_thread(
            lambda td: ExplorationPool(td, read_only=True).list(),
            target_dir,
        )
        candidates = [
            it
            for it in pool_items
            if it.exploration_id and it.exploration_id != BASELINE_ID and it.status == "mature"
        ][-3:]
        if not candidates:
            candidates = [it for it in pool_items if it.exploration_id][-1:]
        if not candidates:
            return

        reports = WatchdogReports(self.session_directory)
        published_count = len(await asyncio.to_thread(reports.published_names))
        review_number = max(self.checkpoint.verification_number + 1, published_count + 1)

        provisioned_dirs: list[Path] = []
        specs: list[PublicationCandidateSpec] = []
        try:
            for idx, item in enumerate(candidates, start=1):
                assert item.exploration_id is not None
                verify_ws = (
                    await asyncio.to_thread(
                        provision_verification_workspace,
                        self.workspaces_directory,
                        Path(item.code_workspace_path),
                        sequence_number=review_number * 100 + idx,
                        exploration_id=item.exploration_id,
                    )
                    if item.code_workspace_path and Path(item.code_workspace_path).is_dir()
                    else None
                )
                if verify_ws is not None:
                    provisioned_dirs.append(verify_ws)
                specs.append(
                    PublicationCandidateSpec(
                        exploration_id=item.exploration_id,
                        is_baseline=(item.exploration_id == BASELINE_ID),
                        publish=True,
                        is_finish=False,
                        requested_adopted_conditions=tuple(item.adopted_conditions),
                        author_claim_headline=item.description,
                        verification_workspace=verify_ws,
                    )
                )
            checker, result = await self.run_resilient_checker_turn(
                workspace_id,
                lambda c: c.verify_publication_batch(specs),
            )
            lines = [
                f"# Standalone Blind Checker Verification #{review_number} (`{target_dir.name}`)",
                "",
            ]
            for v in result.verdicts:
                status = "APPROVED" if v.approved else f"REJECTED ({v.rejection_kind})"
                lines.append(f"## Node `#{v.exploration_item_id}` — {status}")
                lines.append(f"- Independent reconstruction: {v.independent_reconstruction}")
                lines.append(f"- Adversarial probe: {v.adversarial_probe_attempted}")
                lines.append(f"- Verdict reason: {v.reason}\n")
            report_text = "\n".join(lines)

            def _publish_standalone_report() -> None:
                draft = reports.start_review(checker.agent_name, review_number)
                draft.write_text(report_text, encoding="utf-8")
                reports.publish(draft, draft, is_intervention=False)

            await asyncio.to_thread(_publish_standalone_report)
            self.checkpoint.verification_number = review_number
            await asyncio.to_thread(self.save_checkpoint)
        finally:
            for verify_dir in provisioned_dirs:
                with suppress(OSError, subprocess.SubprocessError):
                    await asyncio.to_thread(remove_provisioned_workspace, verify_dir)

    # ------------------------------------------------------------------
    # Read-only target pool, directory access, and prompt context queries
    # ------------------------------------------------------------------

    def effective_target_pool(self) -> ExplorationPool | None:
        """Return attached parent's live `ExplorationPool` when mounted in-process."""
        if (
            self.attached_parent is not None
            and not self.storage_abandoned
            and not self.attached_parent.storage_abandoned
        ):
            return self.attached_parent.exploration_pool
        return None

    def active_work_pool(self) -> ExplorationPool | None:
        """Attribute active verification spans onto the attached parent pool when mounted."""
        return self.effective_target_pool()

    def workflow_accessible_directories(self) -> tuple[Path, ...]:
        """Grant read access to `<session>`, `<target_session>`, and external checkouts."""
        target_dirs = collect_target_accessible_directories(
            self.resolve_target_session_dir(),
            pool=self.effective_target_pool(),
        )
        return prune_covered_directories((*super().workflow_accessible_directories(), *target_dirs))

    def target_shared_docs(self) -> SharedDocs:
        """Return `SharedDocs` bound to the target session."""
        if self.attached_parent is not None:
            return self.attached_parent.shared_docs
        target_root = self.resolve_target_session_dir()
        return (
            SharedDocs(target_root)
            if target_root != self.session_directory.resolve()
            else self.shared_docs
        )

    def extra_prompt_context(self) -> dict[str, Any]:
        """Expose target-session paths and inherited parent overlay prompt variables."""
        parent = self.attached_parent
        inherited: dict[str, Any] = {}
        if parent is not None:
            hook = getattr(parent, "active_prompt_context", None)
            raw = hook() if callable(hook) else parent.extra_prompt_context()
            if isinstance(raw, Mapping):
                inherited.update(raw)
        target_root = self.resolve_target_session_dir()
        return {
            **inherited,
            "session_directory": self.session_directory,
            "workspaces_directory": self.workspaces_directory,
            "target_session_directory": target_root,
            "shared_directory": (target_root / "shared").resolve(),
            "shared_docs": self.target_shared_docs(),
            "target_profile_path": (target_root / "shared" / "target_profile.md").resolve(),
            "runbook_path": (target_root / "shared" / "experiment_runbook.md").resolve(),
            "frontier_brief_path": (target_root / "explorations" / "frontier_brief.md").resolve(),
        }

    # ------------------------------------------------------------------
    # Target-session binding and `<1ms` fault-rollback prompt rendering
    # ------------------------------------------------------------------

    def resolve_target_session_dir(self) -> Path:
        """Resolve attached parent, `--reference` target, enclosing parent, or `session_directory`."""
        if self.attached_parent is not None:
            return self.attached_parent.session_directory.resolve()
        enclosing = resolve_enclosing_parent_session_dir(self.session_directory)
        sibling_root = enclosing.parent if enclosing is not None else self.session_directory.parent
        persisted_refs = read_persisted_session_references(self.session_directory)
        if self.reference_sessions:
            _, _, resolved = resolve_monitored_session_target(
                sibling_root, str(self.reference_sessions[0].directory)
            )
            self.checkpoint.target_session = str(resolved)
            return resolved
        if enclosing is not None and not persisted_refs:
            self.checkpoint.target_session = str(enclosing)
            return enclosing
        raw_target = (self.checkpoint.target_session or "").strip()
        if raw_target:
            _, _, candidate = resolve_monitored_session_target(sibling_root, raw_target)
            if candidate.is_dir() or not persisted_refs:
                self.checkpoint.target_session = str(candidate)
                return candidate
        if persisted_refs:
            _, _, resolved = resolve_monitored_session_target(sibling_root, persisted_refs[0])
            self.checkpoint.target_session = str(resolved)
            return resolved
        return self.session_directory.resolve()

    def render_role_prompt(
        self,
        template: str,
        context: Mapping[str, Any] | None = None,
        *,
        exploration_id: str | None = None,
    ) -> str:
        """Render `template`, propagating parent/overlay `checker/system.j2` overrides with `<1ms` rollback."""
        if (self.attached_parent is not None or self.parent_prompts_dirs) and template.startswith(
            ("common/", "checker/")
        ):
            merged: dict[str, Any] = {
                "session_directory": self.session_directory,
                "workspaces_directory": self.workspaces_directory,
                "shared_directory": self.shared_directory,
                "shared_docs": self.target_shared_docs(),
                "shared_cache": self.shared_cache,
                "knowledge_base": self.knowledge_base,
                "overview_report_path": self.overview_report_path,
                "frontier_brief_path": self.frontier_brief_path,
                "reference_sessions": self.reference_sessions,
                **self.extra_prompt_context(),
            }
            parent = self.attached_parent
            if parent is not None and exploration_id is not None:
                hook = getattr(parent, "active_prompt_context", None)
                if callable(hook):
                    node_ctx = hook(exploration_id)
                    if isinstance(node_ctx, Mapping):
                        merged.update(node_ctx)
                        merged["session_directory"] = self.session_directory
                        merged["workspaces_directory"] = self.workspaces_directory
                        merged["shared_docs"] = self.target_shared_docs()
            if context:
                merged.update(context)
            target_overlay = None
            effective_parent_dirs = self.parent_prompts_dirs
            if parent is not None:
                overlay_hook = getattr(parent, "overlay_for_node", None)
                if callable(overlay_hook):
                    target_overlay = overlay_hook(exploration_id)
                    if target_overlay is not None and getattr(target_overlay, "prompts_dirs", None):
                        effective_parent_dirs = tuple(
                            Path(p).resolve() for p in target_overlay.prompts_dirs
                        )
                    else:
                        effective_parent_dirs = tuple(
                            Path(p).resolve() for p in parent.prompts_dirs
                        )
            search_dirs = tuple(dict.fromkeys((*effective_parent_dirs, *self.prompts_dirs)))
            try:
                return render_prompt_from_dirs(template, search_dirs, merged)
            except (TemplateError, TypeError, ValueError) as error:
                if parent is not None and target_overlay is not None:
                    rollback_hook = getattr(parent, "rollback_overlay", None)
                    if callable(rollback_hook):
                        rollback_hook(
                            target_overlay,
                            f"sidecar_checker.render_role_prompt({template})",
                            error,
                        )
                logger.warning(
                    "Falling back to built-in sidecar-checker template {}: {}", template, error
                )
                return render_prompt_from_dirs(template, self.prompts_dirs, merged)
        return super().render_role_prompt(template, context, exploration_id=exploration_id)
