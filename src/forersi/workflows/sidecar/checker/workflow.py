# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `sidecar-checker` workflow for fresh-context cross-family blind verification."""

from __future__ import annotations

import asyncio
import re
import subprocess
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from jinja2 import TemplateError
from loguru import logger

from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.utils.paths import prune_covered_directories
from forersi.utils.prompt_renderer import render_prompt_from_dirs
from forersi.workflow_runtimes.base_agent import AgentState, BaseAgent
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    ExplorationItem,
    ExplorationPool,
)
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
from forersi.workflow_runtimes.task_pool_workflow import (
    operator_intent_file_path,
    record_operator_intent,
)
from forersi.workflow_runtimes.watchdog_reports import WatchdogReports
from forersi.workflow_runtimes.workspace_provisioning import remove_provisioned_workspace

from . import PROMPTS_DIR
from .checker import (
    CheckerAgent,
    CoordinatorAgent,
    PublicationCandidateSpec,
    PublicationVerdict,
    provision_verification_workspace,
)
from .checkpoint import (
    CHECKERS_WORKGROUP_NAME,
    CHECKPOINT_FILENAME,
    SidecarCheckerCheckpoint,
)

if TYPE_CHECKING:
    from forersi.agent_runtimes.tool_mcp import AgentTool
    from forersi.workflow_runtimes.task_pool_workflow import TaskPoolWorkflow

__all__ = [
    "CHECKERS_WORKGROUP_NAME",
    "CHECKPOINT_FILENAME",
    "SidecarCheckerCheckpoint",
    "SidecarCheckerWorkflow",
]

_EXPLICIT_CANDIDATE_ID_RE = re.compile(r"(?<![A-Za-z0-9_/&])#([A-Za-z0-9][A-Za-z0-9._-]*)")
_STANDALONE_VERIFICATION_BATCH_SIZE = 4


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
        self._steering_lock = asyncio.Lock()
        self._cached_target_shared_docs: tuple[Path, SharedDocs] | None = None

    async def run_lead_subflow(self, workspace_id: str) -> None:
        """Serve resident attached parent reviews, or run standalone `--reference` blind verification."""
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
        directive_texts = await self._collect_standalone_directive_texts(target_dir)
        candidates = _select_standalone_verification_candidates(pool_items, directive_texts)
        if not candidates:
            return

        reports = WatchdogReports(self.session_directory)
        published_count = len(await asyncio.to_thread(reports.published_names))
        base_review_number = max(self.checkpoint.verification_number + 1, published_count + 1)

        all_verdicts: list[PublicationVerdict] = []
        last_checker: CheckerAgent | None = None
        for batch_start in range(0, len(candidates), _STANDALONE_VERIFICATION_BATCH_SIZE):
            if self.shutting_down or self.task.should_stop:
                return
            batch_items = candidates[
                batch_start : batch_start + _STANDALONE_VERIFICATION_BATCH_SIZE
            ]
            provisioned_dirs: list[Path] = []
            specs: list[PublicationCandidateSpec] = []
            try:
                for offset, item in enumerate(batch_items, start=1):
                    assert item.exploration_id is not None
                    seq_idx = batch_start + offset
                    verify_ws = (
                        await asyncio.to_thread(
                            provision_verification_workspace,
                            self.workspaces_directory,
                            Path(item.code_workspace_path),
                            sequence_number=base_review_number * 100 + seq_idx,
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
                    lambda c, batch_specs=specs: c.verify_publication_batch(batch_specs),
                )
                last_checker = checker
                all_verdicts.extend(result.verdicts)
            finally:
                for verify_dir in provisioned_dirs:
                    with suppress(OSError, subprocess.SubprocessError):
                        await asyncio.to_thread(remove_provisioned_workspace, verify_dir)

        if not all_verdicts or last_checker is None:
            return
        checker_name = last_checker.agent_name

        def _publish_standalone_report() -> int:
            review_num = reports.next_available_review_number(checker_name, base_review_number)
            lines = [
                f"# Standalone Blind Checker Verification #{review_num} (`{target_dir.name}`)",
                "",
            ]
            for v in all_verdicts:
                status = "APPROVED" if v.approved else f"REJECTED ({v.rejection_kind})"
                lines.append(f"## Node `#{v.exploration_item_id}` ({status})")
                lines.append(f"- Independent reconstruction: {v.independent_reconstruction}")
                lines.append(f"- Adversarial probe: {v.adversarial_probe_attempted}")
                lines.append(f"- Verdict reason: {v.reason}\n")
            draft = reports.start_review(checker_name, review_num)
            draft.write_text("\n".join(lines), encoding="utf-8")
            reports.publish(draft, draft, is_intervention=False)
            return review_num

        published_review_number = await asyncio.to_thread(_publish_standalone_report)
        async with self._steering_lock:
            self.checkpoint.verification_number = max(
                self.checkpoint.verification_number,
                published_review_number,
            )
            snapshot = self.snapshot_checkpoint_for_save()
            if snapshot is not None:
                await asyncio.to_thread(self.flush_checkpoint_snapshot, snapshot)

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

    def extra_role_tools(self, agent: BaseAgent) -> Sequence[AgentTool]:
        """Forward custom inspection tools from `attached_parent.extra_role_tools` onto `Checker`."""
        if self.attached_parent is not None and isinstance(agent, CheckerAgent):
            return self.attached_parent.extra_role_tools(agent)
        return super().extra_role_tools(agent)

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
        target_root = self.resolve_target_session_dir().resolve()
        if target_root == self.session_directory.resolve():
            return self.shared_docs
        if (
            self._cached_target_shared_docs is None
            or self._cached_target_shared_docs[0] != target_root
        ):
            self._cached_target_shared_docs = (target_root, SharedDocs(target_root))
        return self._cached_target_shared_docs[1]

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

    # ------------------------------------------------------------------
    # Event-loop steering & checkpoint synchronization
    # ------------------------------------------------------------------

    async def wake_lead_member(
        self,
        wake_reason: str,
        message: str | None = None,
        *,
        steer: bool = False,
    ) -> None:
        """Stage shared `Checker` notices under `_steering_lock` and steer all running `Checker` slots."""
        async with self._steering_lock:
            if message:
                cleaned_msg = message.strip()
                checker_group = self.workgroups.workgroups_by_name.get(self.checker_workgroup_name)
                checkers = (
                    checker_group.members_of_role(CheckerAgent) if checker_group is not None else []
                )
                preempted_in_place = False
                if steer:
                    for member in checkers:
                        if member.state == AgentState.RUNNING and await member.preempt_and_steer(
                            cleaned_msg,
                            sender=self.coordinator,
                        ):
                            preempted_in_place = True
                if not preempted_in_place and cleaned_msg:
                    existing = (self.checkpoint.pending_feedback or "").strip()
                    existing_blocks = {blk.strip() for blk in existing.split("\n\n") if blk.strip()}
                    if cleaned_msg not in existing_blocks:
                        self.checkpoint.pending_feedback = (
                            f"{existing}\n\n{cleaned_msg}" if existing else cleaned_msg
                        )
            if wake_reason not in self.checkpoint.pending_wake_reasons:
                self.checkpoint.pending_wake_reasons.append(wake_reason)
            snapshot = self.snapshot_checkpoint_for_save()
            if snapshot is not None:
                await asyncio.to_thread(self.flush_checkpoint_snapshot, snapshot)
        self.notify_operator_interrupt()

    async def deliver_lead_steering(
        self,
        note: str,
        *,
        interpreted_intent: str | None = None,
        expanded_checks: list[str] | None = None,
    ) -> None:
        """Persist `steer_checker` intent under `_steering_lock` and wake or steer `Checker` slots."""
        cleaned = note.strip()
        message_parts = [cleaned]
        if interpreted_intent and interpreted_intent.strip():
            message_parts.append(interpreted_intent.strip())
        if expanded_checks:
            clean_checks = [check.strip() for check in expanded_checks if check and check.strip()]
            if clean_checks:
                message_parts.append("Make sure we cover: " + "; ".join(clean_checks))
        async with self._steering_lock:
            self.checkpoint.steering_revision += 1
            self.checkpoint.pending_cycle_state.clear()
            await asyncio.to_thread(
                record_operator_intent,
                self.session_directory,
                source="User note (`Coordinator`)",
                note=cleaned,
                interpreted_intent=interpreted_intent,
                expanded_checks=expanded_checks,
            )
        await self.wake_lead_member(
            "operator_steering",
            "\n".join(message_parts),
            steer=True,
        )

    async def record_active_checker_name(
        self,
        agent_name: str,
        active_names: frozenset[str],
    ) -> None:
        """Persist `checkpoint.checker_name` under `_steering_lock` when attached slots spawn."""
        async with self._steering_lock:
            if (
                self.checkpoint.checker_name is not None
                and self.checkpoint.checker_name in active_names
            ):
                return
            self.checkpoint.checker_name = agent_name
            snapshot = self.snapshot_checkpoint_for_save()
            if snapshot is not None:
                await asyncio.to_thread(self.flush_checkpoint_snapshot, snapshot)

    async def acquire_steering_context(
        self,
        checker: CheckerAgent,
        target_dir: Path,
    ) -> tuple[Path | None, str | None]:
        """Stage `checker.inbox` into `checkpoint.pending_feedback` on the event loop under `_steering_lock`."""
        async with self._steering_lock:
            feedback_parts: list[str] = []
            if self.checkpoint.pending_feedback:
                cleaned_pending = self.checkpoint.pending_feedback.strip()
                if cleaned_pending:
                    feedback_parts.append(cleaned_pending)
            drained_inbox = False
            checker_group = self.workgroups.workgroups_by_name.get(self.checker_workgroup_name)
            inbox_owners = (
                checker_group.members_of_role(CheckerAgent)
                if checker_group is not None
                else [checker]
            )
            if checker not in inbox_owners:
                inbox_owners = [checker, *inbox_owners]
            for member in inbox_owners:
                for entry in member.pending_inbox():
                    msg = str(entry.get("message") or "").strip()
                    if msg and msg not in feedback_parts:
                        feedback_parts.append(msg)
                    drained_inbox = True
                if member.inbox:
                    member.inbox.clear()
                    drained_inbox = True
            merged_feedback = "\n\n".join(feedback_parts) if feedback_parts else None
            needs_save = drained_inbox
            if merged_feedback and self.checkpoint.pending_feedback != merged_feedback:
                self.checkpoint.pending_feedback = merged_feedback
                needs_save = True
            if needs_save:
                snapshot = self.snapshot_checkpoint_for_save()
                if snapshot is not None:
                    await asyncio.to_thread(self.flush_checkpoint_snapshot, snapshot)

        local_intent = operator_intent_file_path(self.session_directory)
        has_local_intent = (
            self.session_directory.resolve() != target_dir.resolve()
            and await asyncio.to_thread(local_intent.is_file)
        )
        return (local_intent if has_local_intent else None), merged_feedback

    async def commit_consumed_steering_feedback(self, consumed_feedback: str | None) -> None:
        """Clear `consumed_feedback` blocks under `_steering_lock` without clobbering newer steers."""
        if not consumed_feedback:
            return
        consumed_blocks = {part.strip() for part in consumed_feedback.split("\n\n") if part.strip()}
        if not consumed_blocks:
            return
        async with self._steering_lock:
            current = (self.checkpoint.pending_feedback or "").strip()
            if not current:
                return
            remaining_blocks = [
                part.strip()
                for part in current.split("\n\n")
                if part.strip() and part.strip() not in consumed_blocks
            ]
            next_feedback = "\n\n".join(remaining_blocks) or None
            if next_feedback == self.checkpoint.pending_feedback:
                return
            self.checkpoint.pending_feedback = next_feedback
            snapshot = self.snapshot_checkpoint_for_save()
            if snapshot is not None:
                await asyncio.to_thread(self.flush_checkpoint_snapshot, snapshot)

    async def _collect_standalone_directive_texts(self, target_dir: Path) -> tuple[str, ...]:
        """Gather standalone `--task`, local `operator_intent.md`, and `pending_feedback` texts."""
        texts: list[str] = []
        revision = self.task.current_task
        if revision is not None:
            sub = revision.task_submission
            if sub.goal:
                texts.append(sub.goal)
            if sub.task_comments:
                texts.extend(sub.task_comments)
        async with self._steering_lock:
            if self.checkpoint.pending_feedback:
                texts.append(self.checkpoint.pending_feedback)
        if self.session_directory.resolve() != target_dir.resolve():
            local_intent = operator_intent_file_path(self.session_directory)
            intent_text = await asyncio.to_thread(_read_optional_utf8, local_intent)
            if intent_text:
                texts.append(intent_text)
        return tuple(texts)


def _read_optional_utf8(path: Path) -> str:
    """Read UTF-8 text from `path` if it exists, returning `''` on missing or unreadable files."""
    if not path.is_file():
        return ""
    with suppress(OSError, UnicodeError):
        return path.read_text(encoding="utf-8")
    return ""


def _select_standalone_verification_candidates(
    pool_items: Sequence[ExplorationItem],
    directive_texts: Sequence[str],
) -> list[ExplorationItem]:
    """Resolve target candidates for standalone `--reference` blind verification.

    Honors explicit `#<id>` candidate targets in `--task` (`goal`, `task_comments`), local
    `shared/operator_intent.md`, or `steer_checker` feedback; otherwise covers all unsettled
    `pending_confirmation` candidates and `mature` candidates (falling back to active derived
    items or the latest recorded node). When `#0` is the sole matched `#<id>` in prose (such as
    `verify parity against #0`), includes `#0` alongside default derived candidates so promoted
    branches are never skipped.
    """
    valid_items = [it for it in pool_items if it.exploration_id]
    if not valid_items:
        return []
    items_by_id = {it.exploration_id: it for it in valid_items if it.exploration_id}

    default_candidates = [
        it
        for it in valid_items
        if it.exploration_id != BASELINE_ID and it.status in ("pending_confirmation", "mature")
    ]
    if not default_candidates:
        default_candidates = [
            it
            for it in valid_items
            if it.exploration_id != BASELINE_ID and it.status in ACTIVE_EXPLORATION_STATUSES
        ]
    if not default_candidates:
        default_candidates = valid_items[-1:]

    explicit_ids: list[str] = []
    for raw_text in directive_texts:
        if not raw_text:
            continue
        for match in _EXPLICIT_CANDIDATE_ID_RE.finditer(raw_text):
            cid = match.group(1)
            if cid in items_by_id and cid not in explicit_ids:
                explicit_ids.append(cid)

    if not explicit_ids:
        return default_candidates
    if explicit_ids == [BASELINE_ID] and any(
        it.exploration_id != BASELINE_ID for it in default_candidates
    ):
        return [items_by_id[BASELINE_ID], *default_candidates]
    return [items_by_id[cid] for cid in explicit_ids]
