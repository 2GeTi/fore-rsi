# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Shared `KnowledgeWorkflowBase` owning 5-tier output targets, cross-session mounts, prompts, and steering."""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, ClassVar

from loguru import logger

from forersi.config import WorkflowConfig
from forersi.utils.paths import prune_covered_directories, safe_expanduser
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import AgentState, BaseAgent, ExpectedToolCalls
from forersi.workflow_runtimes.base_workflow import ReferenceSession
from forersi.workflow_runtimes.exploration_pool.lead_checker_workflow import (
    LeadCheckerPoolWorkflow,
)
from forersi.workflow_runtimes.exploration_pool.operator_intent import (
    format_operator_steering_directive,
    operator_intent_file_path,
    record_operator_intent,
)
from forersi.workflow_runtimes.handoffs.register import append_working_register_reminder
from forersi.workflow_runtimes.handoffs.turn_errors import TURN_RUNTIME_EXCEPTIONS
from forersi.workflow_runtimes.knowledge.markdown import knowledge_template_path
from forersi.workflow_runtimes.knowledge.publication import prune_shadowed_mounted_knowledge
from forersi.workflow_runtimes.knowledge.resolver import (
    SnapshottedKnowledge,
    load_snapshotted_session_knowledge,
    resolve_knowledge_output_target,
)
from forersi.workflow_runtimes.knowledge.store import (
    INDEX_FILENAME,
    KNOWLEDGE_DIR_NAME,
    is_companion_overlay_only_dir,
    locate_public_knowledge_anchor,
    resolve_sibling_local_overlay_path,
)
from forersi.workflow_runtimes.monitoring.session_monitor import (
    collect_target_accessible_directories,
    resolve_monitored_session_target,
)
from forersi.workflow_runtimes.runtime.run_settlement import run_teardown_sequence
from forersi.workflow_runtimes.runtime.subworkflows import (
    read_persisted_session_references,
    resolve_enclosing_parent_session_dir,
    resolve_sidecar_target_session_dir,
)
from forersi.workflow_runtimes.standards import PrincipleTopic, resolve_principle_paths
from forersi.workflow_runtimes.state_graph import format_direct_speaker_note
from forersi.workflows.sidecar.checker.attach import AttachedCheckerSidecar
from forersi.workflows.sidecar.checker.checker import KnowledgeReviewMode

from .agents import (
    DEFAULT_META_KNOWLEDGE_PACKAGE,
    DEFAULT_META_KNOWLEDGE_SLICE,
    KNOWLEDGE_OUTPUT_ENV_VAR,
    KNOWLEDGE_WORKGROUP_NAME,
    KnowledgeAgent,
    KnowledgeCheckpointBase,
    KnowledgeCoordinatorAgent,
)
from .probe_env import (
    ResolvedProbeEnvironment,
    apply_probe_shell_environment,
    resolve_target_probe_environment,
)
from .staging import (
    KnowledgeStagingStore,
    KnowledgeTurnOutcome,
    StagedKnowledgeState,
    execute_staged_knowledge_turn,
    resume_staged_blind_review,
)

__all__ = ["KnowledgeWorkflowBase"]

_CONTEXT_RESET_PROMPT_RATIO = 0.30
_UNREAD_MAIL_WAKE_REASONS: frozenset[str] = frozenset(
    {"team_message_received", "watchdog_queued_steer"}
)


class KnowledgeWorkflowBase[
    CheckpointT: KnowledgeCheckpointBase,
    LeadT: KnowledgeAgent,
](LeadCheckerPoolWorkflow[CheckpointT, LeadT, LeadT]):
    """Shared base for `sidecar-knowledge-live`, `sidecar-knowledge-distill`, and `sidecar-knowledge-survey`.

    Zero-dirty-read private staging & atomic publication flow:
        seed private `staging_knowledge/` from published `target_dir` (`target_dir` untouched)
            --> `knowledge-1` edits `staging_knowledge/` via native CLI tools (task Python/PYTHONPATH/LD_LIBRARY_PATH injected)
            --> `submit_knowledge_turn` validates 9 sections/links/`<15s` probes & latches `staging_state.json` (`pending_review`)
            --> `diff_knowledge_snapshots(before_files, staged_files)`
                +-- [no changes] --> clear staging & return (0 Checker tokens)
                +-> [has changes] --> unified `sidecar-checker` blind review (whole-batch or per-card `approved_cards`)
                                        +-- [approved] --> `mirror_knowledge_tree()` atomic publish -> clear staging -> refresh
                                        +-- [partial]  --> `mirror_knowledge_tree()` approved subset -> 1 rework round on remaining
                                        +-> [rejected] --> at most 1 rework round in staging (shared with resume), else clear staging
    """

    coordinator_role_cls = KnowledgeCoordinatorAgent
    lead_role_cls: ClassVar[type[BaseAgent]] = KnowledgeAgent
    checker_role_cls: ClassVar[type[BaseAgent]] = KnowledgeAgent
    agent_roles: ClassVar[Mapping[str, type[BaseAgent]]] = {
        KnowledgeCoordinatorAgent.role_name: KnowledgeCoordinatorAgent,
        KnowledgeAgent.role_name: KnowledgeAgent,
    }
    lead_workgroup_name = KNOWLEDGE_WORKGROUP_NAME
    checker_workgroup_name = KNOWLEDGE_WORKGROUP_NAME
    lead_checkpoint_field = "knowledge_name"
    owns_exploration_pool: ClassVar[bool] = False
    companion_role_names: ClassVar[frozenset[str]] = frozenset({"Checker"})
    knowledge: ClassVar[tuple[str | Path, ...]] = (DEFAULT_META_KNOWLEDGE_SLICE,)
    knowledge_review_mode: ClassVar[KnowledgeReviewMode] = "live"

    def __init__(
        self,
        config: WorkflowConfig,
        session_directory: Path,
        *,
        cache_directory: Path | None = None,
    ) -> None:
        self.parent_checker_sidecar: AttachedCheckerSidecar | None = None
        self._owned_checker_sidecar: AttachedCheckerSidecar | None = None
        self._steering_lock = asyncio.Lock()
        super().__init__(config, session_directory, cache_directory=cache_directory)
        self.staging = KnowledgeStagingStore(self.workflow_runtime_directory)
        self.bind_reference_sessions(())
        self.on_session_knowledge_refreshed()

    # ------------------------------------------------------------------
    # Lifecycle, owned `sidecar-checker` coordination, and checkpoint lock
    # ------------------------------------------------------------------

    def bind_reference_sessions(self, reference_sessions: Sequence[ReferenceSession]) -> None:
        """Bind `--reference` sessions, defaulting to the enclosing parent session under `subworkflows/`."""
        effective_refs = reference_sessions
        if not effective_refs:
            enclosing_parent = resolve_enclosing_parent_session_dir(self.session_directory)
            if enclosing_parent is not None and not read_persisted_session_references(
                self.session_directory
            ):
                effective_refs = (
                    ReferenceSession(name=enclosing_parent.name, directory=enclosing_parent),
                )
        super().bind_reference_sessions(effective_refs)
        if hasattr(self, "knowledge_store"):
            self.knowledge_store.package_roots = (
                self.effective_knowledge_roots() or self.knowledge_dirs
            )

    async def after_lead_subflow(self) -> None:
        """Shut down standalone `AttachedCheckerSidecar` cleanly when owned by this session."""
        await self._close_owned_checker_sidecar()

    async def close_workflow(self) -> None:
        """Ensure any owned `AttachedCheckerSidecar` is drained before closing workflow stores."""
        await run_teardown_sequence(
            self._close_owned_checker_sidecar,
            super().close_workflow,
        )

    async def _close_owned_checker_sidecar(self) -> None:
        """Idempotently close `_owned_checker_sidecar` propagating this session's completion outcome."""
        owned_checker = self._owned_checker_sidecar
        self._owned_checker_sidecar = None
        if owned_checker is not None:
            await owned_checker.close(completed=self.is_concluding_as_completed())

    def active_checker_sidecar(self) -> AttachedCheckerSidecar:
        """Return parent's single `sidecar-checker` when attached, else lazy-mount one standalone."""
        if self.parent_checker_sidecar is not None:
            return self.parent_checker_sidecar
        parent_sidecar = getattr(self.attached_parent, "checker_sidecar", None)
        if isinstance(parent_sidecar, AttachedCheckerSidecar):
            return parent_sidecar
        if self._owned_checker_sidecar is None:
            self._owned_checker_sidecar = AttachedCheckerSidecar(self)
        return self._owned_checker_sidecar

    async def sync_owned_checker_sidecar(self) -> None:
        """Synchronize any standalone owned `AttachedCheckerSidecar` with this workflow's latest task."""
        if self._owned_checker_sidecar is not None:
            await self._owned_checker_sidecar.sync_with_parent(self.task.current_task)

    @asynccontextmanager
    async def mutate_checkpoint(self) -> AsyncGenerator[None]:
        """Serialize checkpoint updates under `_steering_lock` and persist atomically on clean exit."""
        async with self._steering_lock:
            yield
            self.save_checkpoint()

    # ------------------------------------------------------------------
    # Read-only target resolution, mounted knowledge, and prompt context
    # ------------------------------------------------------------------

    def repository_root_or_cwd(self) -> Path:
        """Return enclosing repository root when detectable, else `Path.cwd()`."""
        for anchor in (self.session_directory, Path.cwd()):
            cur = anchor.resolve()
            for candidate in (cur, *cur.parents):
                if (candidate / "pyproject.toml").is_file() or (candidate / ".git").exists():
                    return candidate
        return Path.cwd().resolve()

    def resolve_target_session_dir(self) -> Path:
        """Resolve attached parent, `--reference` session, enclosing parent, or own session without mutating state."""
        resolved = resolve_sidecar_target_session_dir(
            self,
            persist_checkpoint=False,
            fallback_own_session=True,
        )
        assert resolved is not None
        return resolved

    def resolve_all_reference_session_dirs(self) -> tuple[Path, ...]:
        """Return all bound `--reference` session directories (or `resolve_target_session_dir()`)."""
        if self.attached_parent is not None:
            return (self.attached_parent.session_directory.resolve(),)
        enclosing = resolve_enclosing_parent_session_dir(self.session_directory)
        sibling_root = enclosing.parent if enclosing is not None else self.session_directory.parent
        if self.reference_sessions:
            dirs: list[Path] = []
            for ref in self.reference_sessions:
                _, _, resolved = resolve_monitored_session_target(sibling_root, str(ref.directory))
                if resolved not in dirs:
                    dirs.append(resolved)
            if dirs:
                return tuple(dirs)
        fallback_refs = read_persisted_session_references(self.session_directory) or tuple(
            r.strip() for r in self.config.references if r and r.strip()
        )
        if fallback_refs:
            ref_dirs: list[Path] = []
            for raw_ref in fallback_refs:
                _, _, resolved = resolve_monitored_session_target(sibling_root, raw_ref)
                if resolved.is_dir() and resolved not in ref_dirs:
                    ref_dirs.append(resolved)
            if ref_dirs:
                return tuple(ref_dirs)
        target = self.resolve_target_session_dir()
        return (target,) if target.is_dir() else ()

    def resolve_target_knowledge_dir(self) -> Path:
        """Resolve the 5-tier target knowledge directory purely read-only without mutating checkpoint state."""
        if self.attached_parent is not None:
            return self.attached_parent.knowledge_store.directory.resolve()
        if (saved_out := (self.checkpoint.output_target_dir or "").strip()) and (
            expanded_out := safe_expanduser(saved_out)
        ) is not None:
            return expanded_out.resolve()

        rev = self.task.current_task
        env_out = (
            (rev.task_submission.environment_variables.get(KNOWLEDGE_OUTPUT_ENV_VAR) or "").strip()
            if rev is not None
            else ""
        ) or os.environ.get(KNOWLEDGE_OUTPUT_ENV_VAR, "").strip()
        if env_out:
            _, resolved = resolve_knowledge_output_target(
                env_out,
                working_directory=self.repository_root_or_cwd(),
                session_directory=self.session_directory,
            )
            return resolved

        return (self.session_directory / KNOWLEDGE_DIR_NAME).resolve()

    def resolve_paired_overlay_dir(self, target_dir: Path | None = None) -> Path | None:
        """Return the absolute `<base>/local/knowledge/[<group>/]<pkg>` companion overlay path for a public `target_dir`, or `None`."""
        effective_target = (
            target_dir.resolve() if target_dir is not None else self.resolve_target_knowledge_dir()
        )
        cand = resolve_sibling_local_overlay_path(effective_target)
        if cand is None:
            return None
        resolved_cand = Path(os.path.abspath(cand))
        if resolved_cand.exists() or resolved_cand.is_symlink():
            return resolved_cand.resolve() if is_companion_overlay_only_dir(resolved_cand) else None
        cur = resolved_cand.parent
        while True:
            if cur.is_symlink() or cur.is_file():
                return None
            if cur.is_dir() and (
                (cur / INDEX_FILENAME).exists() or (cur / INDEX_FILENAME).is_symlink()
            ):
                return None
            if cur.name == KNOWLEDGE_DIR_NAME and cur.parent.name == "local":
                break
            if cur.parent == cur:
                break
            cur = cur.parent
        return resolved_cand

    def explicitly_mounted_full_general_knowledge(self) -> bool:
        """Return `True` when CLI `--knowledge`, parent session, or `extra_knowledge` mounted full `general`."""
        raw_specs: list[str] = [*(str(s) for s in self.config.knowledge)]
        if self.task.current_task is not None:
            raw_specs.extend(self.task.current_task.task_submission.extra_knowledge)
        if self.attached_parent is not None:
            raw_specs.extend(str(s) for s in self.attached_parent.config.knowledge)
            if self.attached_parent.task.current_task is not None:
                raw_specs.extend(
                    self.attached_parent.task.current_task.task_submission.extra_knowledge
                )
        for raw in raw_specs:
            for token in raw.split(","):
                cleaned = token.strip().strip("/\\").lower()
                if cleaned == DEFAULT_META_KNOWLEDGE_PACKAGE or cleaned.endswith(
                    f"/{DEFAULT_META_KNOWLEDGE_PACKAGE}"
                ):
                    return True
        return False

    def inherited_domain_knowledge(self) -> tuple[SnapshottedKnowledge, ...]:
        """Return read-only domain knowledge packages snapshotted on `attached_parent` or `--reference` sessions."""
        seen_slugs = {kb.slug.lower() for kb in self.session_knowledge}
        inherited: list[SnapshottedKnowledge] = []
        if self.attached_parent is not None:
            for kb in self.attached_parent.session_knowledge:
                key = kb.slug.lower()
                if key not in seen_slugs and kb.directory.is_dir():
                    seen_slugs.add(key)
                    inherited.append(kb)
            return tuple(inherited)

        for ref_dir in self.resolve_all_reference_session_dirs():
            if ref_dir == self.session_directory.resolve() or not ref_dir.is_dir():
                continue
            for kb in load_snapshotted_session_knowledge(ref_dir):
                key = kb.slug.lower()
                if key not in seen_slugs and kb.directory.is_dir():
                    seen_slugs.add(key)
                    inherited.append(kb)
        return tuple(inherited)

    def effective_knowledge_roots(self) -> tuple[Path, ...]:
        """Include built-in meta-knowledge snapshot plus any `attached_parent` / `--reference` domain snapshots."""
        return tuple(
            dict.fromkeys(
                (
                    *super().effective_knowledge_roots(),
                    *(kb.directory for kb in self.inherited_domain_knowledge()),
                )
            )
        )

    def workflow_accessible_directories(self) -> tuple[Path, ...]:
        """Grant native tool access to `<session>`, `<target_knowledge_dir>`, `--reference`, and `cache/`."""
        dirs: list[Path] = [
            *super().workflow_accessible_directories(),
            *(kb.directory for kb in self.inherited_domain_knowledge()),
        ]
        if self.attached_parent is not None:
            dirs.extend(self.attached_parent.workflow_accessible_directories())
        for ref_dir in self.resolve_all_reference_session_dirs():
            if ref_dir.is_dir():
                dirs.extend(
                    collect_target_accessible_directories(
                        ref_dir,
                        pool=(
                            self.attached_parent.exploration_pool
                            if self.attached_parent is not None
                            else None
                        ),
                    )
                )
        target_kb = self.resolve_target_knowledge_dir()
        dirs.append(target_kb if target_kb.is_dir() else target_kb.parent)
        if anchor := locate_public_knowledge_anchor(target_kb):
            base_dir, _ = anchor
            paired_local_root = base_dir / "local"
            if (
                (base_dir / ".git").exists()
                or (base_dir / "pyproject.toml").is_file()
                or paired_local_root.is_dir()
            ):
                dirs.append(paired_local_root)
        return prune_covered_directories(dirs)

    def extra_prompt_context(self) -> dict[str, Any]:
        """Expose target knowledge path, paired local overlay path, reference sessions, and principle guides to `.j2` prompts."""
        parent = self.attached_parent
        inherited: dict[str, Any] = {}
        if parent is not None:
            hook = getattr(parent, "active_prompt_context", None)
            raw = hook() if callable(hook) else parent.extra_prompt_context()
            if isinstance(raw, Mapping):
                inherited.update(raw)
        local_session = self.session_directory.resolve()
        target_session = self.resolve_target_session_dir()
        target_kb = self.resolve_target_knowledge_dir()
        staging_kb = self.staging.knowledge_dir
        paired_overlay_dir = self.resolve_paired_overlay_dir(target_kb)
        staging_overlay_dir = self.staging.overlay_dir if paired_overlay_dir is not None else None
        local_intent_candidate = operator_intent_file_path(local_session)
        local_operator_intent_path = (
            local_intent_candidate
            if (target_session != local_session and local_intent_candidate.is_file())
            else None
        )
        standards = [
            str(p)
            for p in resolve_principle_paths(("ui_copy", "code_style", "eval", "code_review"))
        ]
        reanchor_paths = [
            *([str(local_operator_intent_path)] if local_operator_intent_path is not None else []),
            str(operator_intent_file_path(target_session)),
            *standards,
        ]
        return {
            **inherited,
            "session_directory": self.session_directory,
            "workspaces_directory": (target_session / "workspaces").resolve(),
            "target_session_directory": target_session,
            "target_knowledge_dir": staging_kb,
            "target_index_path": (staging_kb / "index.md").resolve(),
            "published_knowledge_dir": target_kb,
            "published_index_path": (target_kb / "index.md").resolve(),
            "paired_overlay_dir": staging_overlay_dir,
            "published_overlay_dir": paired_overlay_dir,
            "shared_directory": (target_session / "shared").resolve(),
            "shared_docs": self.target_shared_docs(),
            "target_profile_path": (target_session / "shared" / "target_profile.md").resolve(),
            "runbook_path": (target_session / "shared" / "experiment_runbook.md").resolve(),
            "frontier_brief_path": (
                target_session / "explorations" / "frontier_brief.md"
            ).resolve(),
            "operator_intent_path": operator_intent_file_path(target_session),
            "local_operator_intent_path": local_operator_intent_path,
            "article_template_path": knowledge_template_path(language="en"),
            "article_zh_template_path": knowledge_template_path(language="zh"),
            "principle_paths": standards,
            "principle_reanchor_paths": reanchor_paths,
        }

    def render_role_prompt(
        self,
        template: str,
        context: Mapping[str, Any] | None = None,
        *,
        exploration_id: str | None = None,
    ) -> str:
        """Render `template` across optional parent overlay roots and own `prompts_dirs` with `<1ms` fault rollback."""
        return self.render_attached_sidecar_prompt(
            template,
            context,
            allowed_prefixes=("common/", "knowledge/"),
            exploration_id=exploration_id,
            shared_docs=self.target_shared_docs(),
        )

    async def build_knowledge_step_prompt(
        self,
        agent: LeadT,
        *,
        template_name: str,
        tool_name: str,
        active_step: str,
        target_dir: Path,
        paired_overlay_dir: Path | None,
        prompt_context: Mapping[str, Any],
        section_title: str,
        section_lines: Sequence[str],
        published_dir: Path | None = None,
        published_overlay_dir: Path | None = None,
        probe_python_path: str | None = None,
        inline_sync_lines: Sequence[str] = (),
        default_topics: Sequence[PrincipleTopic] = ("ui_copy", "code_style", "eval"),
    ) -> tuple[str, str | None]:
        """Render a `Knowledge` step prompt with `common/user.j2` and working-register reminder."""
        agent.refresh_system_prompt()
        agent.sync_accessible_directories()
        register_reanchor_due = agent.reanchor_due
        compacted_now = agent.compaction_reanchor_due
        refresh_reason = agent.principles_refresh_reason(active_step)
        feedback = (self.checkpoint.pending_feedback or "").strip() or None
        effective_published = (
            published_dir.resolve()
            if published_dir is not None
            else self.resolve_target_knowledge_dir()
        )
        merged_ctx = {
            **prompt_context,
            "target_knowledge_dir": target_dir,
            "target_index_path": (target_dir / "index.md").resolve(),
            "published_knowledge_dir": effective_published,
            "published_index_path": (effective_published / "index.md").resolve(),
            "paired_overlay_dir": paired_overlay_dir,
            "published_overlay_dir": published_overlay_dir,
            "probe_python_path": probe_python_path or "$FORERSI_PROBE_PYTHON",
            "steering_feedback": feedback,
            "compaction_reanchor_due": compacted_now,
            "principles_refresh_due": refresh_reason is not None,
            "principles_refresh_reason": refresh_reason or "",
            "tool": tool_name,
        }
        rendered_body = self.render_role_prompt(template_name, merged_ctx)
        if inline_sync_lines:
            sync_block = "Disk & staging sync:\n" + "\n".join(inline_sync_lines)
            rendered_body = f"{sync_block}\n\n{rendered_body}"
        user_hdr = self.render_role_prompt(
            "common/user.j2",
            {
                "viewer_workgroup": agent.workgroup.workgroup_name,
                "viewer_member": agent.get_full_name(),
            },
        )
        outbound = await asyncio.to_thread(
            append_working_register_reminder,
            merge_prompts([user_hdr, rendered_body]),
            self.session_directory,
            target_session_directory=self.resolve_target_session_dir(),
            active_step=active_step,
            active_member=agent.get_full_name(),
            compaction_events=agent.observed_compaction_events,
            compaction_reanchor_due=register_reanchor_due,
            latest_steers=[feedback] if feedback else (),
            dynamic_sections=((section_title, list(section_lines)),),
            default_topics=default_topics,
        )
        return outbound, feedback

    # ------------------------------------------------------------------
    # Probe environment, private staging, blind review, and steering
    # ------------------------------------------------------------------

    def resolve_probe_environment(self) -> ResolvedProbeEnvironment:
        """Resolve single-source target-session task Python, `PYTHONPATH`, and `LD_LIBRARY_PATH`."""
        live_rev = (
            self.attached_parent.task.current_task
            if self.attached_parent is not None
            else self.task.current_task
        )
        live_env = (
            live_rev.task_submission.environment_variables
            if live_rev is not None and live_rev.task_submission.environment_variables
            else None
        )
        return resolve_target_probe_environment(
            self.resolve_target_session_dir(),
            live_env_vars=live_env,
            fallback_working_dir=self.repository_root_or_cwd(),
        )

    def apply_probe_shell_environment(self, agent: BaseAgent) -> ResolvedProbeEnvironment:
        """Inject single-source task probe environment variables into `agent`'s interactive shell."""
        return apply_probe_shell_environment(agent, self.resolve_probe_environment())

    async def resume_pending_blind_review(
        self,
        *,
        workspace_id: str | None = None,
        author: LeadT | None = None,
    ) -> tuple[StagedKnowledgeState, KnowledgeTurnOutcome] | None:
        """Resume any precheck-validated `pending_review` stage through the unified rework/publish loop."""
        return await resume_staged_blind_review(
            self,
            workspace_id=workspace_id,
            author=author,
        )

    async def execute_knowledge_turn_with_review(
        self,
        agent: LeadT,
        *,
        template_name: str,
        prompt_context: Mapping[str, Any],
        expected_tools: ExpectedToolCalls | None = None,
        dossier_path: Path | None = None,
        evidence_paths: Sequence[Path] = (),
        register_lines: Sequence[str] = (),
        batch_node_ids: Sequence[str] = (),
        scout_trigger_signatures: Sequence[str] = (),
        scout_explicit_focuses: Sequence[str] = (),
    ) -> KnowledgeTurnOutcome:
        """Run one zero-dirty-read `knowledge-1` turn inside `staging_knowledge/` with unified blind review and atomic publish."""
        return await execute_staged_knowledge_turn(
            self,
            agent,
            template_name=template_name,
            prompt_context=prompt_context,
            expected_tools=expected_tools,
            dossier_path=dossier_path,
            evidence_paths=evidence_paths,
            register_lines=register_lines,
            batch_node_ids=batch_node_ids,
            scout_trigger_signatures=scout_trigger_signatures,
            scout_explicit_focuses=scout_explicit_focuses,
            workspace_id=getattr(self, "active_workspace_id", None),
        )

    async def prune_shadowed_mounted_if_session_target(self, target_dir: Path) -> None:
        """Prune superseded mounted snapshots on disk whenever `target_dir` is `<session>/knowledge/`."""
        resolved_target = target_dir.resolve()
        candidate_sessions: list[Path] = []
        if self.attached_parent is not None:
            candidate_sessions.append(self.attached_parent.session_directory.resolve())
        candidate_sessions.append(self.resolve_target_session_dir().resolve())
        candidate_sessions.append(self.session_directory.resolve())
        seen: set[Path] = set()
        for sess_dir in candidate_sessions:
            if sess_dir in seen:
                continue
            seen.add(sess_dir)
            if (sess_dir / KNOWLEDGE_DIR_NAME).resolve() == resolved_target:
                await asyncio.to_thread(prune_shadowed_mounted_knowledge, sess_dir)

    def refresh_mounted_knowledge_stores(self) -> None:
        """Refresh session `KnowledgeStore` views and trigger `report.md` / `frontier_brief.md` republish."""
        self.refresh_session_knowledge()
        self.on_session_knowledge_refreshed()
        if self.attached_parent is not None:
            self.attached_parent.refresh_session_knowledge()
            self.attached_parent.on_session_knowledge_refreshed()
            if callable(
                refresh_hook := getattr(self.attached_parent, "request_report_refresh", None)
            ):
                refresh_hook()

    async def deliver_lead_steering(
        self,
        note: str,
        *,
        interpreted_intent: str | None = None,
        expanded_checks: list[str] | None = None,
        urgent: bool = False,
    ) -> None:
        """Persist `steer_knowledge` intent; queue for next boundary by default or steer in place when `urgent=True`."""
        cleaned = note.strip()
        merged_msg = format_operator_steering_directive(
            cleaned,
            interpreted_intent=interpreted_intent,
            expanded_checks=expanded_checks,
        )
        steered_in_place = False
        lead_group = self.workgroups.workgroups_by_name.get(self.lead_workgroup_name)
        leads = lead_group.members_of_role(self.lead_role_cls) if lead_group is not None else []
        if urgent and merged_msg and leads:
            lead = leads[0]
            if lead.state == AgentState.RUNNING:
                sender_label = BaseAgent.sender_label(self.coordinator)
                steered_msg = format_direct_speaker_note(
                    sender_label,
                    merged_msg,
                    multi_speaker=False,
                )
                try:
                    async with asyncio.timeout(5.0):
                        if await lead.send_message(
                            steered_msg,
                            mode="steer",
                            sender=self.coordinator,
                        ):
                            steered_in_place = True
                except (TimeoutError, *TURN_RUNTIME_EXCEPTIONS) as error:
                    logger.warning(
                        "Could not steer {} in place; buffering for next turn: {}",
                        lead.get_full_name(),
                        error,
                    )
        async with self.mutate_checkpoint():
            self.checkpoint.steering_revision += 1
            await asyncio.to_thread(
                record_operator_intent,
                self.session_directory,
                source="User note (`Coordinator`)",
                note=cleaned,
                interpreted_intent=interpreted_intent,
                expanded_checks=expanded_checks,
            )
            if merged_msg and not steered_in_place:
                existing = (self.checkpoint.pending_feedback or "").strip()
                existing_blocks = {blk.strip() for blk in existing.split("\n\n") if blk.strip()}
                if merged_msg not in existing_blocks:
                    self.checkpoint.pending_feedback = (
                        f"{existing}\n\n{merged_msg}".strip() if existing else merged_msg
                    )
            if "operator_steering" not in self.checkpoint.pending_wake_reasons:
                self.checkpoint.pending_wake_reasons.append("operator_steering")
        self.notify_operator_interrupt()

    def consume_pending_feedback_blocks(self, consumed_feedback: str | None) -> bool:
        """Subtract `consumed_feedback` paragraph blocks in place without clobbering mid-turn steers."""
        if not consumed_feedback or not self.checkpoint.pending_feedback:
            return False
        consumed_blocks = {blk.strip() for blk in consumed_feedback.split("\n\n") if blk.strip()}
        if not consumed_blocks:
            return False
        current = self.checkpoint.pending_feedback.strip()
        if not current:
            return False
        remaining = [
            blk.strip()
            for blk in current.split("\n\n")
            if blk.strip() and blk.strip() not in consumed_blocks
        ]
        next_feedback = "\n\n".join(remaining) or None
        if next_feedback == self.checkpoint.pending_feedback:
            return False
        self.checkpoint.pending_feedback = next_feedback
        return True

    async def consume_feedback_and_bump_turn(
        self,
        consumed_feedback: str | None,
        turn_num: int,
    ) -> None:
        """Advance `curation_turn_number` and clear consumed steering blocks atomically."""
        async with self.mutate_checkpoint():
            self.checkpoint.curation_turn_number = max(
                self.checkpoint.curation_turn_number,
                turn_num,
            )
            self.consume_pending_feedback_blocks(consumed_feedback)

    def has_unread_lead_mail(self, agent: BaseAgent | None = None) -> bool:
        """Return whether unread teammate mail or queued Watchdog steers await the lead seat."""
        if agent is not None and agent.pending_inbox():
            return True
        lead_group = self.workgroups.workgroups_by_name.get(self.lead_workgroup_name)
        if lead_group is None:
            return False
        if any(bool(msgs) for msgs in lead_group.saved_inboxes.values()):
            return True
        return any(
            bool(member.pending_inbox())
            for member in lead_group.members_of_role(self.lead_role_cls)
        )

    def has_pending_steering_or_mail(self, agent: BaseAgent | None = None) -> bool:
        """Return whether unconsumed steering feedback, unread lead mail, or mail/steer wakes remain."""
        return (
            bool((self.checkpoint.pending_feedback or "").strip())
            or any(
                reason in _UNREAD_MAIL_WAKE_REASONS
                for reason in self.checkpoint.pending_wake_reasons
            )
            or self.has_unread_lead_mail(agent)
        )

    def reconcile_settled_wake_reasons(self) -> None:
        """Clear served wake reasons while preserving unconsumed steering and unread mail wakes."""
        retained: list[str] = []
        if (self.checkpoint.pending_feedback or "").strip() and (
            "operator_steering" in self.checkpoint.pending_wake_reasons
        ):
            retained.append("operator_steering")
        if self.has_unread_lead_mail():
            for reason in self.checkpoint.pending_wake_reasons:
                if reason in _UNREAD_MAIL_WAKE_REASONS and reason not in retained:
                    retained.append(reason)
            if not any(reason in _UNREAD_MAIL_WAKE_REASONS for reason in retained):
                retained.append("team_message_received")
        self.checkpoint.pending_wake_reasons = retained

    def _context_reset_reason(
        self,
        agent: BaseAgent,
        *,
        max_turns: int | None,
    ) -> str | None:
        """Return the periodic reset reason for a disk-authoritative knowledge seat, or `None`."""
        if agent.observed_compaction_events >= 1:
            return f"compaction_observed(compactions={agent.observed_compaction_events})"
        auto_compact = agent.agent_runtime.effective_auto_compact_tokens()
        prompt_tokens = max(0, int(agent.last_observed_prompt_tokens))
        if auto_compact > 0 and prompt_tokens >= max(
            1, int(auto_compact * _CONTEXT_RESET_PROMPT_RATIO)
        ):
            return f"prompt_watermark(prompt_tokens={prompt_tokens}/{auto_compact})"
        if max_turns is not None and max_turns > 0:
            turns_since_reset = max(
                0,
                self.checkpoint.curation_turn_number - self.checkpoint.last_context_reset_turn,
            )
            if turns_since_reset >= max_turns:
                return f"turn_cadence(turns_since_reset={turns_since_reset},stride={max_turns})"
        return None

    async def reset_lead_context_if_due(
        self,
        agent: LeadT | None,
        *,
        max_turns: int | None = None,
    ) -> bool:
        """Reset `agent` in place via `reset_conversation(preserve_heritage=False)` at a clean settled boundary.

        Called by `SidecarKnowledgeLiveWorkflow` (before/after settled turns and resumed pending
        reviews) and `SidecarKnowledgeSurveyWorkflow` (between `SURVEY_AND_SCREEN` and
        `AUTHOR_KNOWLEDGE`). Keeps warm KV caches across short bursts while preventing unbounded
        multi-turn growth on disk-authoritative knowledge seats.

        Output and side effects:
            Archives the active native conversation losslessly, resets prompt observation and
            system-prompt delta state, updates `checkpoint.last_context_reset_turn`, and returns
            `True` when a reset occurred (otherwise `False`).
        Failure invariants:
            Never resets while `staging_state.json` is active (`drafting` / `pending_review` /
            rework), while `pending_feedback`, unread lead mail (`pending_inbox()` /
            `saved_inboxes`), or `team_message_received` / `watchdog_queued_steer` is pending, or
            while the workflow is stopping; transient runtime errors defer reset to the next clean
            boundary without failing an already-settled publication turn.
        """
        if (
            agent is None
            or self.shutting_down
            or self.stop_requested.is_set()
            or self.task.should_stop
            or agent.state in (AgentState.RETIRED, AgentState.FAILED)
            or agent.agent_runtime.closed
            or agent.foreground_turn_lock.locked()
            or agent.agent_runtime.turn_active
        ):
            return False

        rt = agent.agent_runtime
        if not rt.has_saved_conversation():
            await agent.apply_pending_seat_account_switch()
            if self.checkpoint.last_context_reset_turn < self.checkpoint.curation_turn_number:
                async with self.mutate_checkpoint():
                    self.checkpoint.last_context_reset_turn = self.checkpoint.curation_turn_number
            return False

        if self.has_pending_steering_or_mail(agent) or bool(self.checkpoint.pending_cycle_state):
            return False
        if await asyncio.to_thread(self.staging.read_state) is not None:
            return False

        if (
            agent.last_observed_prompt_tokens == 0
            and agent.observed_compaction_events == 0
            and agent.observed_call_count == 0
        ):
            self.hydrate_member_prompt_trace(agent)

        reason = self._context_reset_reason(agent, max_turns=max_turns)
        if reason is None:
            return False

        try:
            reset_ok = await agent.reset_conversation(preserve_heritage=False)
        except TURN_RUNTIME_EXCEPTIONS as error:
            logger.warning(
                "Deferred clean-boundary context reset for {} ({}): {}",
                agent.get_full_name(),
                reason,
                error,
            )
            return False
        if not reset_ok and rt.has_saved_conversation():
            return False

        async with self.mutate_checkpoint():
            self.checkpoint.last_context_reset_turn = self.checkpoint.curation_turn_number
        logger.info(
            "Reset {} conversation at clean disk-backed boundary ({}); next turn starts fresh "
            "from knowledge/index.md and the latest dossier.",
            agent.get_full_name(),
            reason,
        )
        return True
