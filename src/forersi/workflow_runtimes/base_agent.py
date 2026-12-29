# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Base agent role class managing step-scoped MCP submissions, turn lifecycles, and peer mail."""

import asyncio
import inspect
import random
import sqlite3
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator, Sequence
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager, suppress
from enum import StrEnum
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, overload

from loguru import logger
from pydantic import BaseModel

from forersi.agent_runtimes import AgentTool, canonical_harness_name, create_agent_runtime
from forersi.agent_runtimes.account_profiles import (
    ISOLATED_PROFILE_HARNESSES,
    SIGNED_OUT_PROFILE_ID,
    bind_member_session_oauth_lease,
    clear_profile_quota_exhaustion,
    failover_member_oauth_profile,
    has_pending_seat_assignment_switch,
    record_profile_quota_exhausted,
)
from forersi.agent_runtimes.base_runtime import (
    PRESERVED_PAUSE_MEMBER_STATES,
    MessageDeliveryMode,
    PromptStartTimeout,
)
from forersi.agent_runtimes.lifecycle.cache_lifecycle import (
    WindowLifecycleDecision,
    evaluate_window_lifecycle,
)
from forersi.agent_runtimes.tools.tool_mcp import register_agent_tool
from forersi.agent_runtimes.tools.tool_output_folding import fold_oversized_mcp_result
from forersi.agent_runtimes.usage.saved_transcript import (
    has_substantive_saved_member_work,
    list_saved_member_transcript_files,
)
from forersi.agent_runtimes.usage.turn_attribution import (
    init_turn_senders_ledger,
    record_dispatched_turn_sender,
)
from forersi.config import AgentConfig
from forersi.workflow_runtimes.exploration_pool.task_state import normalize_budget_harness_key
from forersi.workflow_runtimes.handoffs.briefing import (
    TURN1_DISK_VERIFICATION_CONTRACT,
    KickDirective,
    Turn1Briefing,
    VerifiedFact,
    build_agent_compaction_note,
    clear_pending_turn1_briefing,
    consume_pending_turn1_briefing,
    has_pending_turn1_briefing,
    observe_agent_prompt_tokens,
    write_pending_turn1_briefing,
)
from forersi.workflow_runtimes.handoffs.history import (
    live_heritage_path,
    persist_rotation_seat_heritage,
    refresh_seat_live_heritage,
)
from forersi.workflow_runtimes.handoffs.register import (
    append_working_register_reminder,
    archive_and_clear_seat_scratchpad,
    clear_operator_intent_delivery,
    format_operator_intent_compact_summary_block,
    format_operator_intent_context_block,
    format_operator_intent_delta_block,
    persist_operator_intent_delivery,
    read_active_operator_intent_lines,
    read_operator_intent_block_signatures,
    read_operator_intent_note_signatures,
    read_operator_intent_snapshot,
    restore_operator_intent_delivery,
    working_register_path,
)
from forersi.workflow_runtimes.handoffs.turn_errors import (
    INVALID_API_KEY_RE,
    SESSION_AUTH_EXPIRED_RE,
    TRANSIENT_CONTINUATION_PROMPT,
    TURN_RUNTIME_EXCEPTIONS,
    AgentContextOverflowError,
    AgentKickedTurnError,
    AgentNonRetryableTurnError,
    AgentQuotaExhaustedError,
    AgentStepSubmissionError,
    AgentTransientTurnError,
    archive_and_reset_git_workspace,
    classify_turn_error,
    is_closed_runtime_turn_race,
    is_conversation_local_turn_fault,
    is_missing_native_session_error,
    is_preempt_interruption_error,
    snapshot_git_workspace_patch,
)
from forersi.workflow_runtimes.monitoring.active_work import TurnActiveWorkTracker
from forersi.workflow_runtimes.runtime.subworkflows import delegate_subagent
from forersi.workflow_runtimes.state_graph import (
    MAX_PROGRESS_CONTINUATION_GRANTS,
    ExpectedToolCalls,
    InboxMessage,
    StepModelT,
    StepModelValidator,
    StepToolCalls,
    ToolSubmissionStatus,
    build_step_retry_prompt,
    build_step_submission_tool,
    coalesce_inbox_messages,
    format_bounded_inbox_notes,
    format_direct_speaker_note,
    send_team_message,
    step_model_tool_name,
)
from forersi.workflow_runtimes.types import RoleActivityKind

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow
    from forersi.workflow_runtimes.knowledge.resolver import SnapshottedKnowledge
    from forersi.workflow_runtimes.knowledge.skills import SnapshottedSkill
    from forersi.workflow_runtimes.knowledge.store import KnowledgeStore
    from forersi.workflow_runtimes.workgroup import Workgroup

__all__ = [
    "AgentState",
    "BaseAgent",
    "ExpectedToolCalls",
    "InboxMessage",
    "RoleActivityKind",
    "StepToolCalls",
    "TurnActiveWorkTracker",
]


class AgentState(StrEnum):
    """Execution states published by workflow agents to `AgentScheduler` and terminal panes."""

    READY = "ready"
    QUEUED = "queued"
    RUNNING = "running"
    WAITING = "waiting"
    SLEEPING = "sleeping"
    PAUSING = "pausing"
    PAUSED = "paused"
    QUOTA_EXHAUSTED = "quota_exhausted"
    RETIRED = "retired"
    FAILED = "failed"

    @property
    def is_terminal(self) -> bool:
        """Return whether this member is closed (`RETIRED`) or permanently faulted (`FAILED`)."""
        return self in (AgentState.RETIRED, AgentState.FAILED)

    @property
    def is_paused_like(self) -> bool:
        """Return whether this member is suspended in place (`PAUSED` or `QUOTA_EXHAUSTED`)."""
        return self in (AgentState.PAUSED, AgentState.QUOTA_EXHAUSTED)

    @property
    def is_dispatchable_idle(self) -> bool:
        """Return whether this member is resting idle and ready to lease (`READY`/`WAITING`/`SLEEPING`)."""
        return self in (AgentState.READY, AgentState.WAITING, AgentState.SLEEPING)

    @property
    def can_start_queued_turn(self) -> bool:
        """Return whether a queued workflow dispatch transitions this member into `RUNNING`."""
        return self in (
            AgentState.READY,
            AgentState.QUEUED,
            AgentState.WAITING,
            AgentState.SLEEPING,
            AgentState.PAUSED,
            AgentState.QUOTA_EXHAUSTED,
        )


class _TurnWallClockTimeoutError(TimeoutError):
    """Internal marker raised when a turn attempt exceeds its wall-clock `turn_timeout_seconds`."""


class BaseAgent:
    """Base class for workflow agent roles backed by a native CLI runtime (`AgentRuntime`).

    Subclasses set `role_name`, declare typed step schemas in `step_models` (consumed via `ask()`)
    or bind multi-call MCP tools with `register_agent_tool`, assign `self.system_prompt` in
    `__init__`, and drive turns natively through `AgentRuntime`.
    """

    role_name: ClassVar[str]
    activity_kind: ClassVar[RoleActivityKind] = "working"
    operator_chat_owned: ClassVar[bool] = False
    mounts_session_skills: ClassVar[bool] = True
    mounts_session_knowledge: ClassVar[bool] = True
    allows_team_messaging: ClassVar[bool] = True
    turn_timeout_seconds: ClassVar[float | None] = None
    turn_timeout_retry_limit: ClassVar[int] = 1
    turn_soft_wrapup_ratio: ClassVar[float | None] = None
    step_models: ClassVar[tuple[type[BaseModel], ...]] = ()
    TURN_WAIT_LOG_INTERVAL_SECONDS: ClassVar[float] = 300.0
    INFLIGHT_USAGE_REFRESH_SECONDS: ClassVar[float] = 2.0
    TRANSIENT_TURN_RETRY_LIMIT: ClassVar[int] = 4
    CREDENTIAL_RECOVERY_RETRY_LIMIT: ClassVar[int] = 8
    SAME_PROFILE_CREDENTIAL_RELOAD_LIMIT: ClassVar[int] = 2
    CREDENTIAL_RECOVERY_BACKOFF_BASE_SECONDS: ClassVar[float] = 1.0
    CREDENTIAL_RECOVERY_BACKOFF_MAX_SECONDS: ClassVar[float] = 30.0
    CONTEXT_OVERFLOW_RECOVERY_LIMIT: ClassVar[int] = 2
    MAX_TRANSIENT_BACKOFF_SECONDS: ClassVar[float] = 45.0
    MAX_INBOX_MESSAGES: ClassVar[int] = 16
    MAX_DRAINED_INBOX_BYTES: ClassVar[int] = 8192

    def __init__(
        self,
        agent_name: str,
        workgroup: "Workgroup",
        agent_config: AgentConfig,
        *,
        workflow: "BaseWorkflow",
        tools: Sequence[AgentTool] = (),
        step_models: Sequence[type[BaseModel]] = (),
    ) -> None:
        """Construct the agent and register its observed role MCP tools."""
        self.agent_name = agent_name
        self.workgroup = workgroup
        self.base_workflow = workflow
        self.agent_scheduler = workflow.agent_scheduler
        self.workflow_config = workflow.config
        self.specialty: str = agent_config.specialty.strip()
        self._allocated_skill_names: tuple[str, ...] = agent_config.skills
        self._allocated_knowledge_names: tuple[str, ...] = agent_config.knowledge
        self.system_prompt: str | None = None
        self.model_verified = False
        self.state = AgentState.READY
        self.active_step_name: str | None = None
        self.last_observed_prompt_tokens: int = 0
        self.peak_prompt_tokens: int = 0
        self.observed_compaction_events: int = 0
        self.last_reanchored_compaction_events: int = 0
        self.observed_call_count: int = 0
        self.dispatched_step_turns: int = 0
        self.observed_conversation_key: str = ""
        self._turns_settled_in_window: int = 0
        self._last_principles_refresh_step: str | None = None
        self._turns_since_principles_refresh: int = 0
        self.compaction_detected_since_last_step: bool = False
        self.last_dispatched_compaction_reanchor: bool = False
        self.last_dispatched_handoff: bool = False
        self.delivered_operator_intent_digest: str = ""
        self.last_dispatched_operator_intent_digest: str = ""
        self.delivered_operator_intent_blocks: tuple[str, ...] = ()
        self.last_dispatched_operator_intent_blocks: tuple[str, ...] = ()
        self.delivered_operator_intent_task_revision: int = 0
        self.last_dispatched_operator_intent_task_revision: int = 0
        self.delivered_operator_intent_seen_notes: tuple[str, ...] = ()
        self.last_dispatched_operator_intent_seen_notes: tuple[str, ...] = ()
        self.last_unexpected_tool_error: str | None = None
        self._turn_credential_recovery_attempts: int = 0
        self._turn_failed_profile_counts: dict[tuple[str, str], int] = {}
        self.inbox: list[InboxMessage] = workgroup.pop_saved_inbox(
            agent_name,
            role_prefix=self.role_name.lower(),
            extra_reserved_names=workflow.saved_workgroup_member_names(workgroup.workgroup_name),
        )
        self.last_dispatched_inbox: list[InboxMessage] = []
        self.step_tool_calls: StepToolCalls | None = None
        self.foreground_turn_lock = asyncio.Lock()
        self.preempt_lock = asyncio.Lock()
        self.turn_attempt_generation: int = 0
        self.pending_kick: tuple[int, KickDirective] | None = None
        self._pending_preempt_steer: tuple[int, str, str] | None = None
        self._last_attempt_dispatched: bool = False
        self.post_submission_quota_error: AgentQuotaExhaustedError | None = None
        self.registered_step_models: dict[type[BaseModel], str] = {}
        self.active_step_validators: dict[type[BaseModel], StepModelValidator[Any]] = {}
        self.active_step_result: BaseModel | None = None
        self.active_turn_work: TurnActiveWorkTracker | None = None
        self.turn_recorded_intervention: bool = False
        self.temporary_bound_node_ids: tuple[str, ...] = ()
        self.accumulated_turn_seconds: float = 0.0
        self.subagent_condition = asyncio.Condition()
        self.active_ephemeral_subagents = 0
        bound_tools = list(tools)
        for model_cls in dict.fromkeys((*self.step_models, *step_models)):
            t_name = step_model_tool_name(model_cls)
            self.registered_step_models[model_cls] = t_name
            if not any(existing.__name__ == t_name for existing in bound_tools):
                bound_tools.append(build_step_submission_tool(self, model_cls))
        if self.allows_team_messaging and not any(
            tool.__name__ == send_team_message.__name__ for tool in bound_tools
        ):
            bound_tools.append(register_agent_tool(send_team_message, caller=self))
        if not any(tool.__name__ == delegate_subagent.__name__ for tool in bound_tools):
            bound_tools.append(register_agent_tool(delegate_subagent, caller=self))
        self.core_tools: tuple[AgentTool, ...] = tuple(bound_tools)
        self.core_observed_tools: tuple[AgentTool, ...] = tuple(
            self.observe_tool_submission(tool) for tool in self.core_tools
        )
        self.extra_tool_names: frozenset[str] = frozenset()
        self.extra_tool_fingerprints: tuple[tuple[str, str, str], ...] = ()
        self.pending_tool_refresh = False
        self.agent_runtime = create_agent_runtime(
            agent_config,
            workflow_directory=workflow.session_directory,
            workgroup_name=workgroup.workgroup_name,
            agent_name=agent_name,
            tool_mcp_host=workflow.tool_mcp_host,
            tools=self.core_observed_tools,
            extra_directories=self.extra_accessible_directories(),
            agent_working_directory=workflow.agent_working_directory,
            context_scope_root=workflow.context_scope_root,
        )
        self.agent_runtime.operator_chat_owned = self.operator_chat_owned
        self.agent_runtime.desired_pane_tool_calls = max(
            0,
            workflow.member_tool_call_counts.get(self.get_full_name(), 0),
        )
        self.agent_runtime.skill_directories = self.mounted_skill_directories()
        self.agent_runtime.bind_cache_sample_pool(workflow.endpoint_cache_sample_pool)
        self.agent_runtime.bind_terminal_scope(
            terminal_session_name=workflow.terminal_session_name,
            inner_session_name=workflow.subworkflow_pane_prefix,
        )
        self.sync_extra_role_tools(workflow.extra_role_tools(self), initial=True)
        self.agent_runtime.on_model_selection_changed = workflow.publish_agent_states
        self.agent_runtime.on_auth_required_changed = lambda required: (
            workflow.set_harness_auth_required(self.agent_runtime.harness_name, required)
        )
        self.on_entry_activated: Callable[[], None] | None = None
        self._entry_handoff_in_flight = False
        self.agent_runtime.on_entry_pane_activated = self.promote_paused_entry_state
        self.agent_runtime.ephemeral_subagent_count = lambda: self.active_ephemeral_subagents
        if not workflow.storage_abandoned:
            init_turn_senders_ledger(
                workflow.session_directory,
                entry_member=(
                    (workgroup.workgroup_name, self.agent_name)
                    if self.agent_runtime.operator_chat_owned
                    else None
                ),
            )

    # ------------------------------------------------------------------
    # Read-only role queries, state properties, and inbox snapshots
    # ------------------------------------------------------------------

    @property
    def is_starting(self) -> bool:
        """Return whether this member is still completing Stage-2 `agent_runtime.start(...)`."""
        return self.agent_scheduler.is_agent_starting(self)

    def has_inflight_external_wait(self) -> bool:
        """Return whether this member is waiting at zero tokens on live external or downstream work."""
        return False

    @property
    def idle_state(self) -> AgentState:
        """Return post-turn resting state (`READY` for Coordinator/entry, `WAITING` on in-flight wait, else `SLEEPING`)."""
        if self.role_name == "Coordinator" or self.agent_runtime.is_entry_pane:
            return AgentState.READY
        if self.has_inflight_external_wait():
            return AgentState.WAITING
        return AgentState.SLEEPING

    @property
    def active_step_calls(self) -> StepToolCalls | None:
        """Return the unsettled `StepToolCalls` tracker for the current turn, or `None`."""
        calls = self.step_tool_calls
        return calls if calls is not None and calls.outcome is None else None

    def get_full_name(self) -> str:
        """Return the agent's workgroup-qualified address (`workgroup_name/agent_name`)."""
        return f"{self.workgroup.workgroup_name}/{self.agent_name}"

    @staticmethod
    def sender_label(sender: "BaseAgent | str | None") -> str:
        """Use the same address for immediately queued and deferred notices."""
        if isinstance(sender, BaseAgent):
            return sender.get_full_name()
        return sender if sender is not None else "workflow"

    def extra_accessible_directories(self) -> tuple[Path, ...]:
        """Return additional host directories this role may read/write outside `session_directory`."""
        return self.base_workflow.workflow_accessible_directories()

    def mounted_skills(self) -> tuple["SnapshottedSkill", ...]:
        """Return session skills mounted onto this member (empty when `mounts_session_skills` is `False` or `['none']`)."""
        if not self.mounts_session_skills:
            return ()
        all_skills = self.base_workflow.session_skills
        if not all_skills:
            return ()
        requested = (
            self.agent_runtime.agent_config.skills
            if hasattr(self, "agent_runtime")
            else self._allocated_skill_names
        )
        if not requested:
            return all_skills
        if any(tok.strip().lower() == "none" for tok in requested):
            return ()
        requested_set = set(requested)
        return tuple(
            skill
            for skill in all_skills
            if skill.slug in requested_set or skill.name in requested_set
        )

    def mounted_skill_directories(self) -> tuple[Path, ...]:
        """Return physical `<session>/runtime/skills/skills/<slug>` directories mounted onto this member."""
        return tuple(skill.directory for skill in self.mounted_skills())

    def mounted_knowledge_slices(
        self,
    ) -> tuple[tuple["SnapshottedKnowledge", str | None, Path], ...]:
        """Return `(snapshotted_pkg, subtopic, focus_directory)` slices mounted onto this member."""
        from forersi.workflow_runtimes.knowledge.resolver import parse_knowledge_slice_spec

        if not self.mounts_session_knowledge:
            return ()
        all_kbs = self.base_workflow.session_knowledge
        if not all_kbs:
            return ()
        requested = (
            self.agent_runtime.agent_config.knowledge
            if hasattr(self, "agent_runtime")
            else self._allocated_knowledge_names
        )
        if not requested:
            return tuple((kb, None, kb.directory) for kb in all_kbs)
        if any(tok.strip().lower() == "none" for tok in requested):
            return ()

        slices: list[tuple[SnapshottedKnowledge, str | None, Path]] = []
        seen: set[tuple[str, str | None]] = set()
        effective_specs = list(requested)
        # Preserve `general/research-and-learning` meta-knowledge automatically on narrowed seats
        # whenever `general` is snapshotted on the session (unless `['none']` was requested).
        if not any(
            spec.strip().lower() in ("general", "general/research-and-learning")
            for spec in effective_specs
        ):
            effective_specs.append("general/research-and-learning")
        for raw_spec in effective_specs:
            pkg_tok, subtopic = parse_knowledge_slice_spec(raw_spec)
            pkg_low = pkg_tok.lower()
            matched = next(
                (
                    kb
                    for kb in all_kbs
                    if kb.slug == pkg_tok
                    or kb.name == pkg_tok
                    or kb.slug.lower() == pkg_low
                    or kb.name.lower() == pkg_low
                ),
                None,
            )
            if matched is None:
                continue
            if (
                subtopic
                and raw_spec not in requested
                and not matched.resolve_focus_directory(subtopic).is_dir()
            ):
                continue
            key = (matched.slug, subtopic)
            if key in seen:
                continue
            seen.add(key)
            focus_dir = matched.resolve_focus_directory(subtopic) if subtopic else matched.directory
            slices.append((matched, subtopic, focus_dir))
        return tuple(slices)

    def mounted_knowledge(self) -> tuple["SnapshottedKnowledge", ...]:
        """Return unique session knowledge packages mounted onto this member."""
        ordered: list[SnapshottedKnowledge] = []
        seen_slugs: set[str] = set()
        for kb, _, _ in self.mounted_knowledge_slices():
            if kb.slug not in seen_slugs:
                seen_slugs.add(kb.slug)
                ordered.append(kb)
        return tuple(ordered)

    def mounted_knowledge_specs(self) -> tuple[str, ...]:
        """Return `<slug>` or `<slug>/<subtopic>` labels mounted onto this member."""
        return tuple(
            f"{kb.slug}/{sub}" if sub else kb.slug for kb, sub, _ in self.mounted_knowledge_slices()
        )

    def mounted_knowledge_directories(self) -> tuple[Path, ...]:
        """Return physical `<session>/runtime/knowledge/<slug>` directories mounted onto this member."""
        return tuple(kb.directory for kb in self.mounted_knowledge())

    def seat_knowledge_store(self, base_store: "KnowledgeStore") -> "KnowledgeStore":
        """Return a `KnowledgeStore` view scoped to this member's allocated `knowledge` plus `<session>/knowledge/`."""
        from forersi.workflow_runtimes.knowledge.store import KnowledgeStore

        if not self.mounts_session_knowledge:
            return KnowledgeStore(base_store.session_directory, package_roots=())
        requested = (
            self.agent_runtime.agent_config.knowledge
            if hasattr(self, "agent_runtime")
            else self._allocated_knowledge_names
        )
        if not requested:
            return base_store
        snap_root = self.base_workflow.session_knowledge_root.resolve()
        overlay_roots = tuple(
            root for root in base_store.package_roots if root.resolve().parent != snap_root
        )
        return KnowledgeStore(
            base_store.session_directory,
            package_roots=(*overlay_roots, *self.mounted_knowledge_directories()),
        )

    def seat_prompt_knowledge_context(self, base_store: "KnowledgeStore") -> dict[str, Any]:
        """Build per-seat `knowledge_store`, `mounted_knowledge`, and `mounted_knowledge_slices` variables."""
        from forersi.workflow_runtimes.knowledge.store import list_knowledge_companion_files

        slices = self.mounted_knowledge_slices()
        mounted_kbs = self.mounted_knowledge()
        scoped_store = self.seat_knowledge_store(base_store)
        slice_entries: list[dict[str, Any]] = []
        for kb, sub, focus_dir in slices:
            comp_files = list_knowledge_companion_files(kb.directory, category=sub)
            kb_root_resolved = kb.directory.resolve()
            rel_comp_files = tuple(
                (
                    comp_file.resolve().relative_to(kb_root_resolved).as_posix()
                    if comp_file.resolve().is_relative_to(kb_root_resolved)
                    else comp_file.resolve().as_posix()
                )
                for comp_file in comp_files[:12]
            )
            slice_entries.append(
                {
                    "slug": kb.slug,
                    "name": kb.name,
                    "subtopic": sub,
                    "spec": f"{kb.slug}/{sub}" if sub else kb.slug,
                    "directory": kb.directory,
                    "focus_directory": focus_dir,
                    "index_path": kb.index_path,
                    "companion_files": rel_comp_files,
                    "companion_total": len(comp_files),
                }
            )
        out: dict[str, Any] = {
            "knowledge_store": scoped_store,
            "mounted_knowledge": mounted_kbs,
            "mounted_knowledge_slices": tuple(slice_entries),
        }
        requested = (
            self.agent_runtime.agent_config.knowledge
            if hasattr(self, "agent_runtime")
            else self._allocated_knowledge_names
        )
        if not self.mounts_session_knowledge or requested:
            inf_dir = next(
                (
                    focus_dir
                    for kb, _, focus_dir in slices
                    if kb.slug == "inference" or kb.name == "inference"
                ),
                None,
            )
            out["inference_kb_dir"] = inf_dir
        return out

    def active_subagent_count(self) -> int:
        """Return total live ephemeral + native CLI subagents running under this member."""
        return self.active_ephemeral_subagents + self.agent_runtime.native_active_subagents()

    def effective_max_subagents(self) -> int:
        """Return this member's configured `max_subagents` ceiling (default `DEFAULT_MAX_SUBAGENTS`)."""
        limit = self.agent_runtime.agent_config.max_subagents
        return limit if limit is not None else AgentConfig.DEFAULT_MAX_SUBAGENTS

    def participates_in_node_active_work(self) -> bool:
        """Return whether turns on this role may bind or block exploration-node active work."""
        return True

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Return exploration ID(s) owning tokens consumed in the current turn, or `()` for session overhead."""
        return ()

    def active_work_node_ids(self) -> tuple[str, ...]:
        """Return exploration ID(s) actively worked on at this instant of the turn."""
        return self.active_usage_node_ids()

    def resolved_active_work_node_ids(self) -> Sequence[str]:
        """Return active work node IDs including any temporary companion-challenge binding."""
        return self.active_work_node_ids() or self.temporary_bound_node_ids

    @property
    def compaction_reanchor_due(self) -> bool:
        """Return `True` strictly after a real context compaction event on the active conversation."""
        if self.role_name == "Checker":
            return False
        return (
            self.observed_compaction_events > self.last_reanchored_compaction_events
            or self.compaction_detected_since_last_step
        )

    def principles_refresh_reason(
        self,
        step_name: str | None = None,
        *,
        periodic_turn_stride: int = 4,
    ) -> Literal["compaction", "stage_transition", "periodic_cadence"] | None:
        """Return why this non-blind seat should re-read on-disk principles before acting, or `None`.

        Fires on genuine context compaction, stage transitions after at least one settled turn,
        or every `periodic_turn_stride` settled turns in the same stage so long uncompacted runs
        never drift without re-reading disk principles. Never triggers for blind `Checker` seats.
        """
        if self.role_name == "Checker":
            return None
        if self.compaction_reanchor_due:
            return "compaction"
        if self._turns_settled_in_window <= 0:
            return None
        clean_step = (step_name or self.active_step_name or "").strip()
        if (
            clean_step
            and self._last_principles_refresh_step
            and clean_step != self._last_principles_refresh_step
        ):
            return "stage_transition"
        if self._turns_since_principles_refresh >= max(1, periodic_turn_stride):
            return "periodic_cadence"
        return None

    @property
    def reanchor_due(self) -> bool:
        """Return `True` when a full inline register re-anchor is due (real compaction or pending `Turn1Briefing`)."""
        if self.role_name == "Checker":
            return False
        return self.compaction_reanchor_due or has_pending_turn1_briefing(self)

    def persistent_register_path(self) -> Path | None:
        """Return the seat-persistent live working register path for any non-blind role."""
        if self.role_name == "Checker":
            return None
        session_dir = self.base_workflow.session_directory.expanduser().resolve()
        if self.role_name == "Coordinator" or self.agent_runtime.operator_chat_owned:
            coord_reg = self.base_workflow.workflow_runtime_directory / "coordinator_register.md"
            return coord_reg.resolve()
        return working_register_path(session_dir, self.get_full_name())

    def live_heritage_file_path(self) -> Path | None:
        """Return `<session>/runtime/workflow/heritage/<workgroup>--<seat_base>_live_heritage.md` for non-blind roles."""
        if self.role_name == "Checker":
            return None
        return live_heritage_path(
            self.base_workflow.session_directory,
            self.workgroup.workgroup_name,
            self.agent_name,
        ).resolve()

    def compaction_reanchor_paths(self) -> tuple[Path, ...]:
        """Return workflow reference files this role may re-read after compaction or rotation.

        Excludes `shared/operator_intent.md` only when full active task requirements are inlined
        into the prompt (or already delivered verbatim in the active conversation). Blind `Checker`
        roles always return `()` so derived briefs or author state cards never leak into fresh
        zero-poisoning verification passes.
        """
        if self.role_name == "Checker":
            return ()
        full_intent_inlined = bool(
            self.delivered_operator_intent_blocks
            or self.last_dispatched_operator_intent_blocks
            or self.compaction_reanchor_due
            or has_pending_turn1_briefing(self)
        )
        inlined_intent = (
            (self.resolve_operator_intent_session_dir() / "shared" / "operator_intent.md").resolve()
            if full_intent_inlined
            else None
        )
        ordered: list[Path] = []
        heritage_file = self.live_heritage_file_path()
        if heritage_file is not None and heritage_file.is_file():
            ordered.append(heritage_file)
        reg_path = self.persistent_register_path()
        if reg_path is not None and reg_path.is_file() and reg_path.resolve() not in ordered:
            ordered.append(reg_path.resolve())
        for path in self.base_workflow.compaction_reanchor_paths(self):
            if path.is_file():
                resolved = path.resolve()
                if resolved != inlined_intent and resolved not in ordered:
                    ordered.append(resolved)
        return tuple(ordered)

    def handoff_state_lines(self) -> tuple[str, ...]:
        """Return optional live role state bullets included in this agent's rotation handoff card."""
        return ()

    def resolve_operator_intent_session_dir(self) -> Path:
        """Resolve the authoritative session directory owning `shared/operator_intent.md` for this role."""
        target_fn = getattr(self.base_workflow, "resolve_target_session_dir", None)
        if callable(target_fn):
            with suppress(OSError, ValueError, RuntimeError):
                candidate = target_fn()
                if isinstance(candidate, Path) and candidate.is_dir():
                    return candidate.resolve()
        return self.base_workflow.session_directory.expanduser().resolve()

    def compose_operator_intent_and_reanchor(
        self,
        message: str,
        *,
        pending_handoff: str | None,
        reanchor_triggered: bool,
        intent_context_block: str,
        is_fresh_turn1: bool = False,
    ) -> str:
        """Assemble `message` with zero-truncation 4D anchor context (`operator_intent.md`, heritage, full register)."""
        composed = message
        if intent_context_block and intent_context_block not in composed:
            composed = f"{intent_context_block}\n\n{composed}"
        if pending_handoff:
            composed = f"{pending_handoff}\n\n{composed}"
        elif reanchor_triggered:
            reanchor_note = build_agent_compaction_note(self).strip()
            if reanchor_note:
                composed = f"{reanchor_note}\n\n{composed}"

        refresh_reason = self.principles_refresh_reason(self.active_step_name)
        if refresh_reason is not None and self.role_name != "Checker":
            from forersi.workflow_runtimes.standards import PRINCIPLES_DIR

            core_disk_path = (PRINCIPLES_DIR / "core_principles.j2").resolve()
            self._turns_since_principles_refresh = 0
            if self.active_step_name:
                self._last_principles_refresh_step = self.active_step_name
            if str(core_disk_path) not in composed:
                lead_clause = (
                    "Your conversation just compacted."
                    if refresh_reason == "compaction"
                    else (
                        "You just transitioned into a new workflow stage."
                        if refresh_reason == "stage_transition"
                        else "Periodic principle check-in after multiple turns in this conversation."
                    )
                )
                refresh_cue = (
                    f"{lead_clause} Re-read our core principles directly on disk at `{core_disk_path}`, "
                    "browse `shared/`, `<session>/knowledge/`, mounted `runtime/knowledge/`, and "
                    "`cache/{repos,literature}/` as needed, and state the user's source intent and "
                    "governing causal principles aloud in your own plain words in your visible reply "
                    "before editing or settling."
                )
                composed = f"{refresh_cue}\n\n{composed}"
        elif self.active_step_name and not self._last_principles_refresh_step:
            self._last_principles_refresh_step = self.active_step_name

        is_reanchor_or_handoff = bool(pending_handoff is not None or reanchor_triggered)
        is_anchor_turn = bool(is_fresh_turn1 or is_reanchor_or_handoff)
        if is_anchor_turn and self.role_name != "Checker":
            if self.agent_runtime.operator_chat_owned or self.role_name == "Coordinator":
                coord_reg = self.persistent_register_path()
                if coord_reg is not None and coord_reg.is_file():
                    with suppress(OSError, UnicodeDecodeError):
                        reg_text = coord_reg.read_text(encoding="utf-8", errors="replace").strip()
                        if reg_text and reg_text not in composed:
                            composed = f"{composed.rstrip()}\n\n{reg_text}"
            elif self.workflow_config.WORKING_REGISTER_HEADING not in composed:
                composed = append_working_register_reminder(
                    composed,
                    self.base_workflow.session_directory,
                    target_session_directory=self.resolve_operator_intent_session_dir(),
                    active_step=self.active_step_name,
                    active_member=self.get_full_name(),
                    compaction_events=self.observed_compaction_events,
                    compaction_reanchor_due=bool(reanchor_triggered),
                )
        return composed

    def pending_inbox(self) -> list[InboxMessage]:
        """Snapshot unread messages without taking ownership from an active dispatch."""
        pending = [] if self.agent_runtime.last_prompt_accepted else self.last_dispatched_inbox
        steers: list[InboxMessage] = [
            {"sender": str(entry["sender"]), "message": str(entry["message"])}
            for entry in self.agent_runtime.steers
        ]
        return coalesce_inbox_messages(
            [*pending, *steers, *self.inbox],
            max_messages=self.MAX_INBOX_MESSAGES,
        )

    def require_tool_submission(self, tool_name: str, *, allow_multiple: bool = False) -> None:
        """Guard a role MCP tool so it succeeds only during the step that requested it."""
        from mcp.server.mcpserver.exceptions import ToolError

        calls = self.active_step_calls
        if calls is None or tool_name not in calls.expected.tools:
            raise ToolError(f"The current step is not requesting {tool_name}.")
        if not allow_multiple and (tool_name in calls.successful_tools or calls.is_step_complete()):
            raise ToolError("The submission for this step has already been accepted.")

    # ------------------------------------------------------------------
    # Core workflow turn execution and step-tool submission loop
    # ------------------------------------------------------------------

    @overload
    async def ask(
        self,
        prompt: str,
        response_model: type[StepModelT],
        *,
        step: str | None = None,
        validate: StepModelValidator[StepModelT] | None = None,
        max_attempts: int | None = None,
        retry_prompt: str | None = None,
        turn_timeout_seconds: float | None = None,
        allow_incomplete: Literal[False] = False,
    ) -> StepModelT:
        """Overload returning a non-optional `StepModelT` when `allow_incomplete` is `False`."""

    @overload
    async def ask(
        self,
        prompt: str,
        response_model: type[StepModelT],
        *,
        step: str | None = None,
        validate: StepModelValidator[StepModelT] | None = None,
        max_attempts: int | None = None,
        retry_prompt: str | None = None,
        turn_timeout_seconds: float | None = None,
        allow_incomplete: Literal[True],
    ) -> StepModelT | None:
        """Overload returning `StepModelT | None` when `allow_incomplete` is `True`."""

    async def ask(
        self,
        prompt: str,
        response_model: type[StepModelT],
        *,
        step: str | None = None,
        validate: StepModelValidator[StepModelT] | None = None,
        max_attempts: int | None = None,
        retry_prompt: str | None = None,
        turn_timeout_seconds: float | None = None,
        allow_incomplete: bool = False,
    ) -> StepModelT | None:
        """Request and return a validated `response_model` instance submitted through its MCP tool."""
        tool_name = self.registered_step_models.get(response_model)
        if tool_name is None:
            raise ValueError(
                f"Declare `{response_model.__name__}` in `{type(self).__name__}.step_models` before calling `ask()`."
            )
        expected = ExpectedToolCalls(
            step=step or tool_name,
            tools=frozenset({tool_name}),
        )
        self.active_step_result = None
        if validate is not None:
            self.active_step_validators[response_model] = validate
        try:
            submitted = await self.request_submission(
                prompt,
                expected,
                max_attempts=max_attempts,
                retry_prompt=retry_prompt,
                turn_timeout_seconds=turn_timeout_seconds,
            )
            result = self.active_step_result
            if submitted and isinstance(result, response_model):
                return result
            if allow_incomplete:
                return None
            raise AgentStepSubmissionError(
                f"{self.get_full_name()} failed to complete `{tool_name}`.",
                agent=self,
                step=expected.step,
                expected_tools=(tool_name,),
            )
        finally:
            self.active_step_validators.pop(response_model, None)
            self.active_step_result = None

    async def request_submission(
        self,
        prompt: str,
        expected: ExpectedToolCalls,
        *,
        max_attempts: int | None = None,
        retry_prompt: str | Callable[[], str | None] | None = None,
        is_step_complete: Callable[[], bool] | None = None,
        post_turn_check: Callable[[], Awaitable[None]] | None = None,
        turn_timeout_seconds: float | None = None,
    ) -> bool:
        """Dispatch `prompt` and wait until `expected` MCP tool calls succeed or attempts run out.

        Called by role methods (`propose_direction`, `explore_item`, `run_experiments`, etc.).
        Pass `retry_prompt` when a missing report must be collected without repeating side effects.

        Step submission & fault-recovery loop:
            attempt = 1 .. min(workflow.max_attempts, max_attempts)
                --> send_message(prompt, expected_tool_calls=expected) --> wait_for_settle()
                    +-- quota / auth exhausted     --> mark `PAUSED`, raise `AgentQuotaExhaustedError`
                    +-- transient network / stream --> if tool already submitted, accept immediately;
                    |                                  else mark step `interrupted` (preserving `attempt_number`),
                    |                                  backoff + `reconnect()` up to `TRANSIENT_TURN_RETRY_LIMIT`
                    +-- settled normally           --> check `tool_submission_status()`
                        +-- "submitted"            --> return True
                        +-- "not_submitted"        --> switch to `retry_prompt` (if given) --> next attempt
                        +-- "exceed_limit_try"     --> return False
        """
        limit = self.workflow_config.max_attempts
        if max_attempts is not None:
            limit = min(limit, max_attempts)
        if limit <= 0:
            return False

        async with self.foreground_turn_lock:
            return await self.execute_locked_submission(
                prompt,
                expected,
                limit=limit,
                retry_prompt=retry_prompt,
                is_step_complete=is_step_complete,
                post_turn_check=post_turn_check,
                turn_timeout_seconds=turn_timeout_seconds,
            )

    async def execute_locked_submission(
        self,
        prompt: str,
        expected: ExpectedToolCalls | None = None,
        *,
        step: str | None = None,
        limit: int = 1,
        retry_prompt: str | Callable[[], str | None] | None = None,
        is_step_complete: Callable[[], bool] | None = None,
        post_turn_check: Callable[[], Awaitable[None]] | None = None,
        turn_timeout_seconds: float | None = None,
    ) -> bool:
        """Run one serialized foreground turn loop (`expected` tool submission or unstructured turn)."""
        if (
            expected is not None
            and self.step_tool_calls is not None
            and self.step_tool_calls.outcome is not None
        ):
            self.step_tool_calls = None

        step_label = expected.step if expected is not None else (step or "study")
        started = time.monotonic()
        effective_limit = limit
        active_prompt = prompt
        settled_prompt_after_turn = prompt
        prompt_accepted = False
        transient_failures = 0
        sent_this_attempt = False
        overflow_recoveries = 0
        missing_session_recoveries = 0
        local_self_heals = 0
        dispatched_inbox_for_overflow: list[InboxMessage] = []
        status: ToolSubmissionStatus = "not_submitted"
        self._turn_credential_recovery_attempts = 0
        self._turn_failed_profile_counts.clear()
        self.active_step_name = step_label
        self.turn_attempt_generation += 1
        active_generation = self.turn_attempt_generation
        self.base_workflow.publish_agent_states()
        try:
            with self.track_step_active_work():
                turn_started_epoch = time.time()
                turn_profile: str | None = None
                while status == "not_submitted":
                    await self.raise_if_turn_kicked(active_generation)
                    attempt_started = time.monotonic()
                    had_saved_conversation = self.agent_runtime.has_saved_conversation()
                    try:
                        (
                            sent_this_attempt,
                            turn_started_epoch,
                            turn_profile,
                        ) = await self.run_single_turn_attempt(
                            active_prompt,
                            active_generation=active_generation,
                            sent_this_attempt=sent_this_attempt,
                            turn_started_epoch=turn_started_epoch,
                            turn_profile=turn_profile,
                            dispatched_inbox_for_overflow=dispatched_inbox_for_overflow,
                            expected_tool_calls=expected,
                            completion_check=is_step_complete,
                            turn_timeout_seconds=turn_timeout_seconds,
                        )
                        prompt_accepted = True
                        if expected is None:
                            return True
                    except AgentKickedTurnError:
                        if self.state == AgentState.RUNNING:
                            await self.set_state(self.idle_state)
                        raise
                    except TURN_RUNTIME_EXCEPTIONS as error:
                        sent_this_attempt = sent_this_attempt or self._last_attempt_dispatched
                        await self.raise_if_turn_kicked(active_generation, cause=error)
                        if await self._try_rollback_first_lap_overlay_on_fault(
                            hook_name=f"first_lap_turn_fault:{step_label}",
                            error=error,
                            dispatched_inbox_for_overflow=dispatched_inbox_for_overflow,
                        ):
                            raise AgentTransientTurnError(
                                f"{self.get_full_name()} rolled back first-lap `.workflow-switch` "
                                f"overlay after `{step_label}` fault; re-rendering step prompt on "
                                "stable workflow."
                            ) from error
                        (
                            already_completed,
                            transient_failures,
                            overflow_recoveries,
                            missing_session_recoveries,
                            local_self_heals,
                            effective_limit,
                            sent_this_attempt,
                            prompt_accepted,
                            active_prompt,
                            settled_prompt_after_turn,
                        ) = await self.handle_submission_turn_error(
                            error,
                            initial_prompt=prompt,
                            active_prompt=active_prompt,
                            settled_prompt_after_turn=settled_prompt_after_turn,
                            expected=expected,
                            step_label=step_label,
                            is_step_complete=is_step_complete,
                            post_turn_check=post_turn_check,
                            sent_this_attempt=sent_this_attempt,
                            prompt_accepted=prompt_accepted,
                            had_saved_conversation=had_saved_conversation,
                            transient_failures=transient_failures,
                            overflow_recoveries=overflow_recoveries,
                            missing_session_recoveries=missing_session_recoveries,
                            local_self_heals=local_self_heals,
                            effective_limit=effective_limit,
                            dispatched_inbox_for_overflow=dispatched_inbox_for_overflow,
                            active_generation=active_generation,
                        )
                        await self.raise_if_turn_kicked(active_generation, cause=error)
                        if already_completed:
                            return True
                        continue

                    transient_failures = 0
                    self._turn_credential_recovery_attempts = 0
                    self._turn_failed_profile_counts.clear()
                    sent_this_attempt = False
                    with suppress(OSError, ValueError, sqlite3.Error):
                        self.base_workflow.record_member_turn_usage(
                            self,
                            node_ids=self.active_usage_node_ids() or self.temporary_bound_node_ids,
                        )
                    live_non_mcp_tools: int | None = None
                    if not self.base_workflow.storage_abandoned and not self.agent_runtime.closed:
                        from forersi.workflow_runtimes.monitoring.activity_pulse import (
                            count_member_tool_breakdown,
                        )

                        with suppress(OSError, ValueError):
                            live_steps, disk_non_mcp = await asyncio.to_thread(
                                count_member_tool_breakdown,
                                self.base_workflow.session_directory,
                                self.workgroup.workgroup_name,
                                self.agent_name,
                                active_files=self.agent_runtime.conversation_files(),
                            )
                            self.agent_runtime.desired_pane_tool_calls = live_steps
                            self.base_workflow.member_tool_call_counts[self.get_full_name()] = (
                                live_steps
                            )
                            if live_steps > 0:
                                live_non_mcp_tools = disk_non_mcp
                    current_ws_sig = await asyncio.to_thread(
                        self.active_workspace_progress_signature
                    )
                    if post_turn_check is not None:
                        await post_turn_check()
                    status = self.tool_submission_status(
                        max_attempts=effective_limit,
                        current_workspace_sig=current_ws_sig,
                        current_non_mcp_tools=live_non_mcp_tools,
                    )
                    self.log_step_attempt(
                        expected,
                        status=status,
                        limit=effective_limit,
                        attempt_elapsed=time.monotonic() - attempt_started,
                        total_elapsed=time.monotonic() - started,
                    )
                    if status == "not_submitted":
                        if retry_prompt is None:
                            resolved_retry: str | None = None
                        elif isinstance(retry_prompt, str):
                            resolved_retry = retry_prompt
                        else:
                            resolved_retry = retry_prompt()
                        if resolved_retry:
                            unrecovered = (
                                self.step_tool_calls.unrecovered_tool_error
                                if self.step_tool_calls is not None
                                else None
                            )
                            if unrecovered is not None:
                                last_tool, last_error = unrecovered
                                next_prompt = (
                                    f"Your previous `{last_tool}` call returned an error "
                                    f"({last_error}). {resolved_retry}"
                                    if last_error not in resolved_retry
                                    else resolved_retry
                                )
                            else:
                                next_prompt = resolved_retry
                        else:
                            next_prompt = build_step_retry_prompt(expected, self.step_tool_calls)
                        settled_prompt_after_turn = next_prompt
                        prompt_accepted = False
                        active_prompt = next_prompt
                    elif (
                        status == "exceed_limit_try"
                        and await self._try_rollback_first_lap_overlay_on_fault(
                            hook_name=f"first_lap_missing_submission:{expected.step}",
                            error=AgentStepSubmissionError(
                                f"{self.get_full_name()} failed first-lap submission in `{expected.step}`.",
                                agent=self,
                                step=expected.step,
                            ),
                            dispatched_inbox_for_overflow=dispatched_inbox_for_overflow,
                        )
                    ):
                        raise AgentTransientTurnError(
                            f"{self.get_full_name()} rolled back first-lap `.workflow-switch` "
                            f"overlay after `{expected.step}` missed submission; re-rendering step "
                            "prompt on stable workflow."
                        )
                    elif (
                        status == "exceed_limit_try"
                        and await self._try_self_heal_local_submission_fault(
                            reason=f"missing_step_submission:{expected.step}",
                            recoveries=local_self_heals,
                            step=expected.step,
                        )
                    ):
                        await self.raise_if_turn_kicked(active_generation)
                        local_self_heals += 1
                        effective_limit = limit
                        self.step_tool_calls = None
                        status = "not_submitted"
                        prompt_accepted = False
                        active_prompt = prompt
                        settled_prompt_after_turn = prompt
                    await self.raise_if_turn_kicked(active_generation)
                await self.raise_if_turn_kicked(active_generation)
                return status == "submitted"
        finally:
            self.finalize_foreground_turn(step_label, active_generation, expected=expected)

    async def handle_submission_turn_error(
        self,
        error: BaseException,
        *,
        initial_prompt: str,
        active_prompt: str,
        settled_prompt_after_turn: str,
        expected: ExpectedToolCalls | None,
        step_label: str = "",
        is_step_complete: Callable[[], bool] | None,
        post_turn_check: Callable[[], Awaitable[None]] | None,
        sent_this_attempt: bool,
        prompt_accepted: bool,
        had_saved_conversation: bool,
        transient_failures: int,
        overflow_recoveries: int,
        missing_session_recoveries: int,
        local_self_heals: int,
        effective_limit: int,
        dispatched_inbox_for_overflow: list[InboxMessage],
        active_generation: int = 0,
    ) -> tuple[bool, int, int, int, int, int, bool, bool, str, str]:
        """Recover from a runtime error during `execute_locked_submission` and return next loop state."""
        eff_step = expected.step if expected is not None else (step_label or "study")
        calls = self.step_tool_calls if expected is not None else None
        if (
            expected is not None
            and sent_this_attempt
            and calls is not None
            and calls.outcome is None
            and calls.expected is expected
            and post_turn_check is not None
        ):
            await post_turn_check()
        if (
            expected is not None
            and sent_this_attempt
            and calls is not None
            and calls.outcome is None
            and calls.expected is expected
            and (calls.is_step_complete() or (is_step_complete is not None and is_step_complete()))
        ):
            calls.outcome = "submitted"
            self.model_verified = True
            self._turns_settled_in_window += 1
            self._turns_since_principles_refresh += 1
            if self.active_step_name and not self._last_principles_refresh_step:
                self._last_principles_refresh_step = self.active_step_name
            self._commit_delivered_operator_intent()
            if self.pending_kick is None and self.last_dispatched_handoff:
                clear_pending_turn1_briefing(
                    self.base_workflow.workflow_runtime_directory,
                    self.get_full_name(),
                )
            self.last_dispatched_handoff = False
            detail = str(error).strip() or type(error).__name__
            label = (
                f"{self.get_full_name()} ({self.agent_runtime.agent_config.model})"
                if self.agent_runtime.agent_config.model
                else self.get_full_name()
            )
            rotated_expired_auth = False
            if SESSION_AUTH_EXPIRED_RE.search(detail) or INVALID_API_KEY_RE.search(detail):
                rotated_expired_auth = await self.try_rotate_expired_auth_profile(detail)
                if not rotated_expired_auth:
                    self.base_workflow.set_harness_auth_required(
                        self.agent_runtime.harness_name, True
                    )
            post_submit_quota_error: AgentQuotaExhaustedError | None = None
            if not rotated_expired_auth:
                typed_error, _ = classify_turn_error(
                    label,
                    error,
                    model_verified=self.ensure_model_verified_from_history(),
                    configured_model=self.agent_runtime.agent_config.model,
                    harness=self.agent_runtime.harness_name,
                )
                if isinstance(typed_error, AgentQuotaExhaustedError):
                    if await self.agent_runtime.try_reload_mid_turn_credentials() or (
                        await self.try_switch_quota_exhausted_account_in_place(str(typed_error))
                    ):
                        self.base_workflow.set_harness_auth_required(
                            self.agent_runtime.harness_name, False
                        )
                    else:
                        typed_error.agent = self
                        post_submit_quota_error = typed_error
                        self.post_submission_quota_error = typed_error
                        await self.agent_scheduler.report_quota_exhausted(
                            self, reason=str(typed_error)
                        )
            target_idle = self.idle_state
            if (
                post_submit_quota_error is None
                and not self.base_workflow.shutting_down
                and (
                    self.agent_runtime.has_pending_prompt
                    or not await self.agent_runtime.is_healthy()
                )
            ):
                with suppress(*TURN_RUNTIME_EXCEPTIONS):
                    if await self.agent_runtime.reconnect(initial_state=target_idle.value):
                        self.state = target_idle
            self.collect_undelivered_messages()
            if self.state == AgentState.RUNNING:
                await self.set_state(target_idle)
            return (
                True,
                transient_failures,
                overflow_recoveries,
                missing_session_recoveries,
                local_self_heals,
                effective_limit,
                False,
                prompt_accepted,
                active_prompt,
                settled_prompt_after_turn,
            )
        if (
            self._pending_preempt_steer is not None
            and self._pending_preempt_steer[0] == active_generation
            and not self.agent_runtime.closed
            and not is_closed_runtime_turn_race(
                error,
                self,
                workflow_stopping=self.base_workflow.shutting_down,
            )
            and not isinstance(error, _TurnWallClockTimeoutError)
            and not is_missing_native_session_error(error)
            and not SESSION_AUTH_EXPIRED_RE.search(str(error))
            and not self.base_workflow.shutting_down
        ):
            _, steer_sender, steer_text = self._pending_preempt_steer
            self._pending_preempt_steer = None
            typed_preempt, _ = classify_turn_error(
                self.get_full_name(),
                error,
                model_verified=self.ensure_model_verified_from_history(),
                configured_model=self.agent_runtime.agent_config.model,
                harness=self.agent_runtime.harness_name,
            )
            if is_preempt_interruption_error(typed_preempt):
                if (
                    sent_this_attempt
                    and calls is not None
                    and calls.expected is expected
                    and calls.outcome is None
                ):
                    calls.outcome = "interrupted"
                if not await self.agent_runtime.is_healthy():
                    with suppress(*TURN_RUNTIME_EXCEPTIONS):
                        await self.agent_runtime.reconnect(initial_state=AgentState.READY.value)
                if self.state in (AgentState.RUNNING, AgentState.FAILED):
                    await self.set_state(AgentState.READY)
                steer_continuation = format_direct_speaker_note(
                    steer_sender,
                    steer_text,
                    multi_speaker=False,
                )
                has_saved_after = self.agent_runtime.has_saved_conversation()
                accepted_before_preempt = has_saved_after and (
                    prompt_accepted
                    or (sent_this_attempt and self.agent_runtime.last_prompt_accepted)
                )
                if accepted_before_preempt:
                    dispatched_inbox_for_overflow.clear()
                    next_prompt = steer_continuation
                    next_prompt_accepted = True
                else:
                    self.restore_overflow_inbox(dispatched_inbox_for_overflow)
                    dispatched_inbox_for_overflow.clear()
                    base_prompt = active_prompt if has_saved_after else initial_prompt
                    next_prompt = (
                        base_prompt
                        if steer_continuation in base_prompt
                        else f"{base_prompt}\n\n{steer_continuation}"
                    )
                    next_prompt_accepted = False
                logger.info(
                    "{agent} turn interrupted during active preempt_and_steer ({step}); "
                    "continuing on existing conversation without reset: {error}",
                    agent=self.get_full_name(),
                    step=eff_step,
                    error=error,
                )
                return (
                    False,
                    transient_failures,
                    overflow_recoveries,
                    missing_session_recoveries,
                    local_self_heals,
                    effective_limit,
                    False,
                    next_prompt_accepted,
                    next_prompt,
                    settled_prompt_after_turn,
                )
        if await self.try_recover_missing_native_session(
            error,
            recoveries=missing_session_recoveries,
            had_saved_conversation=(
                had_saved_conversation or self.agent_runtime.has_saved_conversation()
            ),
            step=eff_step,
        ):
            if (
                sent_this_attempt
                and calls is not None
                and calls.expected is expected
                and calls.outcome is None
            ):
                calls.outcome = "interrupted"
            self.restore_overflow_inbox(dispatched_inbox_for_overflow)
            dispatched_inbox_for_overflow.clear()
            return (
                False,
                0,
                overflow_recoveries,
                missing_session_recoveries + 1,
                local_self_heals,
                effective_limit,
                False,
                False,
                initial_prompt,
                initial_prompt,
            )
        is_wall_clock_timeout = isinstance(error, _TurnWallClockTimeoutError)
        if is_wall_clock_timeout:
            self.restore_overflow_inbox(dispatched_inbox_for_overflow)
        retry_limit = (
            self.turn_timeout_retry_limit
            if is_wall_clock_timeout
            else self.TRANSIENT_TURN_RETRY_LIMIT
        )
        try:
            transient_failures, resume = await self.recover_after_turn_error(
                error,
                attempt=transient_failures + 1,
                limit=retry_limit,
                step=eff_step,
            )
        except AgentContextOverflowError as overflow_error:
            if (
                sent_this_attempt
                and calls is not None
                and calls.expected is expected
                and calls.outcome is None
            ):
                calls.outcome = "interrupted"
            self.restore_overflow_inbox(dispatched_inbox_for_overflow)
            if await self.try_recover_context_overflow(
                overflow_error,
                recoveries=overflow_recoveries,
                step=eff_step,
            ):
                return (
                    False,
                    0,
                    overflow_recoveries + 1,
                    missing_session_recoveries,
                    local_self_heals,
                    effective_limit,
                    False,
                    False,
                    initial_prompt,
                    initial_prompt,
                )
            raise
        except AgentNonRetryableTurnError as non_retryable_err:
            if is_conversation_local_turn_fault(
                non_retryable_err,
                model_verified=self.ensure_model_verified_from_history(),
            ):
                self.restore_overflow_inbox(dispatched_inbox_for_overflow)
                dispatched_inbox_for_overflow.clear()
                if await self._try_self_heal_local_submission_fault(
                    reason=f"local_turn_abort:{eff_step}",
                    recoveries=local_self_heals,
                    step=eff_step,
                    error=non_retryable_err,
                ):
                    if expected is not None:
                        self.step_tool_calls = None
                    return (
                        False,
                        0,
                        overflow_recoveries,
                        missing_session_recoveries,
                        local_self_heals + 1,
                        effective_limit,
                        False,
                        False,
                        initial_prompt,
                        initial_prompt,
                    )
            raise
        if sent_this_attempt and resume:
            return (
                False,
                transient_failures,
                overflow_recoveries,
                missing_session_recoveries,
                local_self_heals,
                effective_limit,
                True,
                prompt_accepted,
                active_prompt,
                settled_prompt_after_turn,
            )
        if (
            sent_this_attempt
            and calls is not None
            and calls.expected is expected
            and calls.outcome is None
        ):
            calls.outcome = "interrupted"
        if sent_this_attempt and self.agent_runtime.last_prompt_accepted:
            prompt_accepted = True
        has_saved_after = self.agent_runtime.has_saved_conversation()
        if not prompt_accepted or not has_saved_after:
            self.restore_overflow_inbox(dispatched_inbox_for_overflow)
        dispatched_inbox_for_overflow.clear()
        if not has_saved_after:
            prompt_accepted = False
            active_prompt = initial_prompt
            settled_prompt_after_turn = initial_prompt
        elif prompt_accepted and active_prompt == settled_prompt_after_turn:
            active_prompt = TRANSIENT_CONTINUATION_PROMPT
        return (
            False,
            transient_failures,
            overflow_recoveries,
            missing_session_recoveries,
            local_self_heals,
            effective_limit,
            False,
            prompt_accepted,
            active_prompt,
            settled_prompt_after_turn,
        )

    async def run_unstructured_turn(
        self,
        prompt: str,
        *,
        step: str = "study",
        turn_timeout_seconds: float | None = None,
    ) -> None:
        """Execute an unstructured turn without required tool submissions."""
        async with self.foreground_turn_lock:
            await self.execute_locked_submission(
                prompt,
                expected=None,
                step=step,
                turn_timeout_seconds=turn_timeout_seconds,
            )

    async def run_single_turn_attempt(
        self,
        active_prompt: str,
        *,
        active_generation: int,
        sent_this_attempt: bool,
        turn_started_epoch: float,
        turn_profile: str | None,
        dispatched_inbox_for_overflow: list[InboxMessage],
        expected_tool_calls: ExpectedToolCalls | None = None,
        completion_check: Callable[[], bool] | None = None,
        turn_timeout_seconds: float | None = None,
    ) -> tuple[bool, float, str | None]:
        """Dispatch `active_prompt` (unless resuming a late start), await settle, and mark quota healthy."""
        self._last_attempt_dispatched = sent_this_attempt
        with self.track_turn_active_work():
            if not sent_this_attempt:
                turn_started_epoch = time.time()
                prior_stamp = self.agent_runtime.launched_profile_stamp
                await self.send_message(
                    active_prompt,
                    expected_tool_calls=expected_tool_calls,
                    completion_check=completion_check,
                )
                dispatched_inbox_for_overflow[:] = self.last_dispatched_inbox
                sent_this_attempt = True
                self._last_attempt_dispatched = True
                stamp = self.agent_runtime.launched_profile_stamp
                turn_profile = stamp[0] if stamp is not None else None
                if stamp != prior_stamp:
                    turn_started_epoch = time.time()
            await self.wait_for_settle(timeout_seconds=turn_timeout_seconds)
        if (
            self._pending_preempt_steer is not None
            and self._pending_preempt_steer[0] == active_generation
        ):
            self._pending_preempt_steer = None
        await self.raise_if_turn_kicked(active_generation)
        dispatched_inbox_for_overflow.clear()
        self.model_verified = True
        self._turns_settled_in_window += 1
        self._turns_since_principles_refresh += 1
        if self.active_step_name and not self._last_principles_refresh_step:
            self._last_principles_refresh_step = self.active_step_name
        await self.agent_scheduler.record_turn_quota_healthy(
            self,
            turn_started_at=turn_started_epoch,
            profile_id=turn_profile,
        )
        await self.raise_if_turn_kicked(active_generation)
        self.base_workflow.set_harness_auth_required(self.agent_runtime.harness_name, False)
        return sent_this_attempt, turn_started_epoch, turn_profile

    async def send_message(
        self,
        message: str,
        mode: MessageDeliveryMode = "queue",
        *,
        sender: "BaseAgent | str | None" = None,
        expected_tool_calls: ExpectedToolCalls | None = None,
        completion_check: Callable[[], bool] | None = None,
    ) -> bool:
        """Prepend unread inbox messages, arm `expected_tool_calls`, and dispatch `message`.

        Delivery flow:
            steer --> completed step? return False so the caller can queue the original notice
            queue --> wait_for_operator_turn() --> arm StepToolCalls tracker --> drain inbox
                                     --> agent_runtime.send_message(mode="queue" | "steer")
                                         +-- send error --> restore drained inbox messages --> raise
                                         +-- queued     --> set_state(RUNNING)
        """
        if mode == "queue":
            if self.post_submission_quota_error is not None:
                pending_quota_error = self.post_submission_quota_error
                self.post_submission_quota_error = None
                if not await self.agent_runtime.try_reload_mid_turn_credentials() and not (
                    await self.try_switch_quota_exhausted_account_in_place(str(pending_quota_error))
                ):
                    await self.set_state(AgentState.QUOTA_EXHAUSTED)
                    raise pending_quota_error
                self.base_workflow.set_harness_auth_required(self.agent_runtime.harness_name, False)
            self.sync_accessible_directories()
            await self.refresh_tools_if_needed()
            await self.agent_runtime.wait_for_operator_turn()
            # The previous dispatch owns its notices until its delivery is resolved.
            if self.agent_runtime.has_pending_prompt:
                await self.agent_runtime.wait_for_settle()
        if self.state.is_terminal:
            raise RuntimeError(
                f"{self.agent_name} is {self.state.value} and cannot receive workflow prompts."
            )
        if mode == "steer" and self.agent_runtime.step_completed:
            return False
        if mode == "steer" and self.state != AgentState.RUNNING:
            raise RuntimeError(
                f"{self.agent_name} is not running a workflow turn (`{self.state.value}`)."
            )

        previous_step_tool_calls = self.step_tool_calls
        if mode == "queue":
            self.collect_undelivered_messages()
            self.agent_runtime.reset_step_completion()
        if expected_tool_calls is not None:
            attempt_number = 1
            idle_attempts = 1
            continuation_grants = 0
            preserved_tools: set[str] = set()
            if (
                previous_step_tool_calls is not None
                and previous_step_tool_calls.expected == expected_tool_calls
            ):
                if previous_step_tool_calls.outcome == "not_submitted":
                    attempt_number = previous_step_tool_calls.attempt_number + 1
                    idle_attempts = previous_step_tool_calls.idle_attempts + 1
                    continuation_grants = previous_step_tool_calls.continuation_grants
                    preserved_tools = set(previous_step_tool_calls.successful_tools)
                elif previous_step_tool_calls.outcome == "interrupted":
                    attempt_number = previous_step_tool_calls.attempt_number
                    idle_attempts = previous_step_tool_calls.idle_attempts
                    continuation_grants = previous_step_tool_calls.continuation_grants
                    preserved_tools = set(previous_step_tool_calls.successful_tools)
            baseline_non_mcp, baseline_ws_sig = await asyncio.to_thread(
                self._capture_tool_error_progress_snapshot
            )
            self.step_tool_calls = StepToolCalls(
                expected_tool_calls,
                attempt_number,
                completion_check=completion_check,
                successful_tools=preserved_tools,
                idle_attempts=idle_attempts,
                continuation_grants=continuation_grants,
                attempt_baseline_calls=self.observed_call_count,
                attempt_baseline_member_tools=max(
                    0,
                    self.base_workflow.member_tool_call_counts.get(self.get_full_name(), 0),
                ),
                attempt_baseline_non_mcp_tools=baseline_non_mcp,
                attempt_baseline_workspace_sig=baseline_ws_sig,
                attempt_baseline_conversation=self.observed_conversation_key,
                attempt_baseline_tools=len(preserved_tools),
            )
        elif (
            mode == "queue"
            and previous_step_tool_calls is not None
            and previous_step_tool_calls.outcome is not None
        ):
            self.step_tool_calls = None

        pending = self.take_inbox() if mode == "queue" else []
        previous_prompt_accepted = self.agent_runtime.last_prompt_accepted
        previous_dispatched_handoff = self.last_dispatched_handoff
        previous_dispatched_intent_digest = self.last_dispatched_operator_intent_digest
        previous_dispatched_intent_blocks = self.last_dispatched_operator_intent_blocks
        previous_dispatched_intent_task_rev = self.last_dispatched_operator_intent_task_revision
        previous_dispatched_intent_seen_notes = self.last_dispatched_operator_intent_seen_notes
        previous_reanchored_events = self.last_reanchored_compaction_events
        reanchor_triggered = False
        is_fresh_turn1 = False
        pending_handoff: str | None = None
        intent_context_block = ""
        if mode == "queue":
            if (
                proactive_rotation_reason
                := self.agent_runtime.consume_missing_session_briefing_reason()
            ) is not None:
                self.clear_prompt_observation_state()
                if self.role_name != "Checker":
                    write_pending_turn1_briefing(
                        self.base_workflow.workflow_runtime_directory,
                        self.get_full_name(),
                        kind="boundary",
                        reason=proactive_rotation_reason,
                        role=self.role_name,
                        planned=False,
                    )
            self.last_dispatched_inbox = pending
            self.agent_runtime.last_prompt_accepted = False
            has_saved_conversation = self.agent_runtime.has_saved_conversation()
            if (
                not self.delivered_operator_intent_digest
                and has_saved_conversation
                and not has_pending_turn1_briefing(self)
            ):
                if (
                    not self.model_verified
                    and self.last_observed_prompt_tokens == 0
                    and self.observed_compaction_events == 0
                    and self.observed_call_count == 0
                ):
                    self.base_workflow.hydrate_member_prompt_trace(self)
                self.hydrate_operator_intent_delivery_if_needed()
            handoff_already_in_transcript = (
                previous_prompt_accepted and previous_dispatched_handoff and has_saved_conversation
            )
            if not handoff_already_in_transcript:
                pending_handoff = consume_pending_turn1_briefing(
                    self,
                    include_core_principles=False,
                )
            reanchor_triggered = (
                self.consume_compaction_notice()
                or self.observed_compaction_events > self.last_reanchored_compaction_events
            )
            self.last_reanchored_compaction_events = self.observed_compaction_events
            intent_session_dir = self.resolve_operator_intent_session_dir()
            intent_path, current_digest, _, full_intent_text = read_operator_intent_snapshot(
                intent_session_dir
            )
            active_intent_lines = (
                read_active_operator_intent_lines(intent_path.parent) if current_digest else []
            )
            expected_intent_body = (
                "\n".join(active_intent_lines).strip() if active_intent_lines else full_intent_text
            )
            is_fresh_turn1 = (
                self._turns_settled_in_window == 0
                and not self.delivered_operator_intent_digest
                and self.last_observed_prompt_tokens == 0
                and self.observed_call_count == 0
                and not has_saved_conversation
            )
            revision_changed = bool(
                current_digest and current_digest != self.delivered_operator_intent_digest
            )
            intent_already_in_transcript = (
                previous_prompt_accepted
                and bool(current_digest)
                and previous_dispatched_intent_digest == current_digest
                and has_saved_conversation
            )
            payload_carries_full_intent = bool(expected_intent_body) and (
                expected_intent_body in message
                or (pending_handoff is not None and expected_intent_body in pending_handoff)
            )
            current_intent_blocks = (
                read_operator_intent_block_signatures(full_intent_text) if current_digest else ()
            )
            is_coordinator_seat = bool(
                self.agent_runtime.operator_chat_owned or self.role_name == "Coordinator"
            )
            needs_full_intent = is_fresh_turn1 or pending_handoff is not None or reanchor_triggered
            use_compact_summary = (
                not is_coordinator_seat
                and self.role_name != "Checker"
                and (is_fresh_turn1 or pending_handoff is not None)
                and not reanchor_triggered
            )
            current_task_rev = 0
            current_note_sigs: tuple[str, ...] = ()
            if current_digest:
                from forersi.workflow_runtimes.exploration_pool import task_state

                current_task_rev, _ = task_state.read_latest_task_revision_with_number(
                    intent_session_dir
                )
                current_note_sigs = read_operator_intent_note_signatures(full_intent_text)
            if (
                current_digest
                and not intent_already_in_transcript
                and not payload_carries_full_intent
                and (needs_full_intent or revision_changed)
            ):
                if not needs_full_intent and self.delivered_operator_intent_digest:
                    (
                        intent_context_block,
                        _,
                        current_intent_blocks,
                    ) = format_operator_intent_delta_block(
                        intent_session_dir,
                        delivered_blocks=self.delivered_operator_intent_blocks,
                        delivered_task_revision=self.delivered_operator_intent_task_revision,
                        seen_note_blocks=self.delivered_operator_intent_seen_notes,
                    )
                elif use_compact_summary:
                    (
                        intent_context_block,
                        _,
                        current_intent_blocks,
                    ) = format_operator_intent_compact_summary_block(intent_session_dir)
                else:
                    intent_context_block, _ = format_operator_intent_context_block(
                        intent_session_dir
                    )
                self.last_dispatched_operator_intent_digest = current_digest
                self.last_dispatched_operator_intent_blocks = current_intent_blocks
                self.last_dispatched_operator_intent_task_revision = current_task_rev
                self.last_dispatched_operator_intent_seen_notes = current_note_sigs
            elif current_digest and (intent_already_in_transcript or payload_carries_full_intent):
                self.last_dispatched_operator_intent_digest = current_digest
                self.last_dispatched_operator_intent_blocks = current_intent_blocks
                self.last_dispatched_operator_intent_task_revision = current_task_rev
                self.last_dispatched_operator_intent_seen_notes = current_note_sigs
            else:
                self.last_dispatched_operator_intent_digest = ""
                self.last_dispatched_operator_intent_blocks = ()
                self.last_dispatched_operator_intent_task_revision = 0
                self.last_dispatched_operator_intent_seen_notes = ()
            if reanchor_triggered and pending_handoff is None and self.role_name != "Checker":
                with suppress(OSError, sqlite3.Error, ValueError):
                    await asyncio.to_thread(refresh_seat_live_heritage, self)
            self.last_dispatched_compaction_reanchor = (
                reanchor_triggered and pending_handoff is None
            )
            self.last_dispatched_handoff = (
                handoff_already_in_transcript or pending_handoff is not None
            )
        try:
            composed = self.compose_operator_intent_and_reanchor(
                message,
                pending_handoff=pending_handoff,
                reanchor_triggered=reanchor_triggered,
                intent_context_block=intent_context_block,
                is_fresh_turn1=(is_fresh_turn1 and self.role_name != "Checker"),
            )
            resolved_sender = self.sender_label(sender)
            attribution_sender = resolved_sender
            if pending:
                inbox_notes = format_bounded_inbox_notes(
                    pending,
                    max_bytes=self.MAX_DRAINED_INBOX_BYTES,
                )
                if inbox_notes:
                    composed = f"{inbox_notes}\n\n{composed}"
                    first_inbox_sender = str(pending[0].get("sender") or "").strip()
                    if first_inbox_sender and attribution_sender == "workflow":
                        attribution_sender = first_inbox_sender
            if not self.base_workflow.storage_abandoned:
                record_dispatched_turn_sender(
                    self.base_workflow.session_directory,
                    self.workgroup.workgroup_name,
                    self.agent_name,
                    composed,
                    attribution_sender,
                    step_text=message,
                )
            await self.agent_runtime.send_message(composed, mode=mode, sender=resolved_sender)
        except BaseException:
            # Restore step tracking, compaction re-anchor flag, and unsent inbox items ahead of newer arrivals.
            self.step_tool_calls = previous_step_tool_calls
            if mode == "queue":
                self.last_dispatched_inbox = []
                self.agent_runtime.last_prompt_accepted = previous_prompt_accepted
                self.last_reanchored_compaction_events = previous_reanchored_events
                self.last_dispatched_compaction_reanchor = False
                self.last_dispatched_handoff = previous_dispatched_handoff
                self.last_dispatched_operator_intent_digest = previous_dispatched_intent_digest
                self.last_dispatched_operator_intent_blocks = previous_dispatched_intent_blocks
                self.last_dispatched_operator_intent_task_revision = (
                    previous_dispatched_intent_task_rev
                )
                self.last_dispatched_operator_intent_seen_notes = (
                    previous_dispatched_intent_seen_notes
                )
                if reanchor_triggered and pending_handoff is None:
                    self.compaction_detected_since_last_step = True
            self.inbox = coalesce_inbox_messages(
                [*pending, *self.inbox],
                max_messages=self.MAX_INBOX_MESSAGES,
            )
            raise

        if mode == "queue" and self.state.can_start_queued_turn:
            await self.set_state(AgentState.RUNNING)
        return True

    def build_soft_timeout_wrapup_message(
        self,
        *,
        step: str,
        elapsed_seconds: float,
        timeout_seconds: float,
    ) -> str | None:
        """Return an optional non-destructive wrap-up steer sent before wall-clock turn timeout."""
        _ = step, elapsed_seconds, timeout_seconds
        return None

    def record_turn_timeout_diagnostic(
        self,
        *,
        step: str,
        elapsed_seconds: float,
        timeout_seconds: float,
        soft_wrapup_sent: bool,
    ) -> Path | None:
        """Persist optional diagnostic context in a worker thread when a turn hits wall-clock timeout.

        Must remain thread-safe and avoid touching event-loop primitives directly; return the
        persisted diagnostic path (if any) so `on_turn_timeout_diagnostic_recorded` can run
        event-loop notifications safely back on the main loop thread.
        """
        _ = step, elapsed_seconds, timeout_seconds, soft_wrapup_sent
        return None

    def on_turn_timeout_diagnostic_recorded(
        self,
        *,
        step: str,
        elapsed_seconds: float,
        timeout_seconds: float,
        diagnostic_path: Path | None,
    ) -> None:
        """Event-loop callback invoked immediately after `record_turn_timeout_diagnostic` succeeds."""
        _ = step, elapsed_seconds, timeout_seconds, diagnostic_path

    async def wait_for_settle(self, *, timeout_seconds: float | None = None) -> None:
        """Wait for the active native turn to complete, enforcing any unattended wall-clock timeout."""
        started = time.monotonic()
        effective_timeout = (
            self.turn_timeout_seconds if timeout_seconds is None else timeout_seconds
        )
        soft_wrapup_sent = False
        sent_wrapup_text: str | None = None

        async def log_pending_turn() -> None:
            while True:
                await asyncio.sleep(self.TURN_WAIT_LOG_INTERVAL_SECONDS)
                calls = self.active_step_calls
                submitted = (
                    ", ".join(sorted(calls.successful_tools))
                    if calls and calls.successful_tools
                    else "none"
                )
                logger.warning(
                    "{agent} turn still pending (step={step}, attempt={attempt}, elapsed={elapsed:.1f}s, "
                    "submitted_tools={submitted})",
                    agent=self.get_full_name(),
                    step=calls.expected.step if calls else (self.active_step_name or "unscoped"),
                    attempt=calls.attempt_number if calls else "-",
                    elapsed=time.monotonic() - started,
                    submitted=submitted,
                )

        async def send_soft_timeout_wrapup(delay_seconds: float, limit_seconds: float) -> None:
            nonlocal soft_wrapup_sent, sent_wrapup_text
            await asyncio.sleep(delay_seconds)
            if (
                self.base_workflow.shutting_down
                or self.agent_runtime.closed
                or self.agent_runtime.step_completed
                or self.state != AgentState.RUNNING
            ):
                return
            calls = self.active_step_calls
            step_label = (
                calls.expected.step if calls is not None else (self.active_step_name or "unscoped")
            )
            wrapup_msg = self.build_soft_timeout_wrapup_message(
                step=step_label,
                elapsed_seconds=time.monotonic() - started,
                timeout_seconds=limit_seconds,
            )
            cleaned_wrapup = wrapup_msg.strip() if wrapup_msg else ""
            if not cleaned_wrapup:
                return
            sent_wrapup_text = cleaned_wrapup
            try:
                await self.agent_runtime.send_message(
                    cleaned_wrapup,
                    mode="steer",
                    sender="workflow",
                )
            except TURN_RUNTIME_EXCEPTIONS as error:
                logger.warning(
                    "Could not deliver soft timeout wrap-up steer to {} during `{}`: {}",
                    self.get_full_name(),
                    step_label,
                    error,
                )
                return
            soft_wrapup_sent = True
            logger.info(
                "Delivered soft timeout wrap-up nudge to {} at {:.0f}s/{:.0f}s during `{}`",
                self.get_full_name(),
                time.monotonic() - started,
                limit_seconds,
                step_label,
            )

        watcher = asyncio.create_task(log_pending_turn())
        linger_settler = asyncio.create_task(self.agent_runtime.settle_lingering_completed_turn())
        usage_refresher = asyncio.create_task(self.stream_inflight_turn_usage())
        soft_wrapup_task: asyncio.Task[None] | None = None
        if (
            effective_timeout is not None
            and effective_timeout > 0
            and self.turn_soft_wrapup_ratio is not None
            and 0.0 < self.turn_soft_wrapup_ratio < 1.0
        ):
            soft_wrapup_task = asyncio.create_task(
                send_soft_timeout_wrapup(
                    effective_timeout * self.turn_soft_wrapup_ratio,
                    effective_timeout,
                )
            )
        settled_cleanly = False
        timed_out = False
        try:
            if effective_timeout is not None and effective_timeout > 0:
                try:
                    async with asyncio.timeout(effective_timeout) as turn_deadline:
                        await self.agent_runtime.wait_for_settle()
                except TimeoutError as exc:
                    if turn_deadline.expired():
                        timed_out = True
                        calls = self.active_step_calls
                        step_label = (
                            calls.expected.step
                            if calls is not None
                            else (self.active_step_name or "unscoped")
                        )
                        elapsed_on_timeout = time.monotonic() - started
                        try:
                            diagnostic_path = await asyncio.to_thread(
                                self.record_turn_timeout_diagnostic,
                                step=step_label,
                                elapsed_seconds=elapsed_on_timeout,
                                timeout_seconds=effective_timeout,
                                soft_wrapup_sent=soft_wrapup_sent,
                            )
                        except Exception as diag_error:
                            logger.warning(
                                "Failed to persist timeout diagnostic for {} during `{}`: {}",
                                self.get_full_name(),
                                step_label,
                                diag_error,
                            )
                        else:
                            try:
                                self.on_turn_timeout_diagnostic_recorded(
                                    step=step_label,
                                    elapsed_seconds=elapsed_on_timeout,
                                    timeout_seconds=effective_timeout,
                                    diagnostic_path=diagnostic_path,
                                )
                            except Exception as notify_error:
                                logger.warning(
                                    "Failed to notify timeout diagnostic for {} during `{}`: {}",
                                    self.get_full_name(),
                                    step_label,
                                    notify_error,
                                )
                        raise _TurnWallClockTimeoutError(
                            f"{self.get_full_name()} exceeded unattended turn wall-clock timeout "
                            f"({effective_timeout:.0f}s) during `{step_label}`; terminated hung "
                            "runtime process tree."
                        ) from exc
                    raise
            else:
                await self.agent_runtime.wait_for_settle()
            settled_cleanly = self.pending_kick is None
        finally:
            helpers: list[asyncio.Task[Any]] = [watcher, linger_settler, usage_refresher]
            if soft_wrapup_task is not None:
                helpers.append(soft_wrapup_task)
            for helper in helpers:
                helper.cancel()
                with suppress(asyncio.CancelledError):
                    await helper
            if timed_out:
                await self._abort_timed_out_turn(timeout_seconds=effective_timeout or 0.0)
            if sent_wrapup_text is not None and self.agent_runtime.steers:
                remaining_steers = [
                    entry
                    for entry in self.agent_runtime.steers
                    if not (
                        str(entry.get("sender") or "") == "workflow"
                        and str(entry.get("message") or "") == sent_wrapup_text
                    )
                ]
                if len(remaining_steers) != len(self.agent_runtime.steers):
                    self.agent_runtime.steers.clear()
                    self.agent_runtime.steers.extend(remaining_steers)
            self.collect_undelivered_messages(turn_settled=settled_cleanly)
        if self.state == AgentState.RUNNING:
            await self.set_state(self.idle_state)

    async def _abort_timed_out_turn(self, *, timeout_seconds: float) -> None:
        """Terminate a hung runtime process tree out-of-band, archive usage, and restore idle state."""
        logger.warning(
            "{} exceeded unattended turn timeout ({:.0f}s); killing runtime process tree and archiving transcript",
            self.get_full_name(),
            timeout_seconds,
        )
        if not self.agent_runtime.closed:
            async with self.preempt_lock:
                try:
                    with suppress(*TURN_RUNTIME_EXCEPTIONS):
                        await self.agent_runtime.kick_and_archive_conversation()
                finally:
                    with suppress(OSError, ValueError, sqlite3.Error):
                        self.base_workflow.record_member_turn_usage(
                            self,
                            node_ids=self.active_usage_node_ids() or self.temporary_bound_node_ids,
                        )
                self.agent_runtime.failure = None
                self.clear_prompt_observation_state()
        if self.state == AgentState.RUNNING:
            with suppress(*TURN_RUNTIME_EXCEPTIONS):
                await self.set_state(self.idle_state)

    async def stream_inflight_turn_usage(self) -> None:
        """Refresh incremental token/USD billing, mid-turn compaction re-anchors, and 55% wrap-up steers."""
        last_activity = 0.0
        last_mtime = 0.0
        last_inflight_compaction_count = self.last_reanchored_compaction_events
        watermark_wrapup_steered = False
        while not self.base_workflow.shutting_down:
            await asyncio.sleep(self.INFLIGHT_USAGE_REFRESH_SECONDS)
            current_activity = self.agent_runtime.last_stream_activity_at
            current_mtime = 0.0
            with suppress(OSError):
                for path in self.agent_runtime.conversation_files():
                    current_mtime = max(current_mtime, path.stat().st_mtime)
            if current_activity <= last_activity and current_mtime <= last_mtime:
                continue
            last_activity = current_activity
            last_mtime = current_mtime
            with suppress(OSError, ValueError, sqlite3.Error):
                self.base_workflow.record_member_turn_usage(
                    self,
                    node_ids=self.active_usage_node_ids() or self.temporary_bound_node_ids,
                )
            if (
                self.observed_compaction_events > last_inflight_compaction_count
                and self.role_name != "Checker"
                and not self.agent_runtime.step_completed
            ):
                target_compactions = self.observed_compaction_events
                last_inflight_compaction_count = target_compactions
                with suppress(OSError, sqlite3.Error, ValueError):
                    await asyncio.to_thread(refresh_seat_live_heritage, self)
                if not self.agent_runtime.operator_chat_owned:
                    reanchor_notice = (
                        await asyncio.to_thread(build_agent_compaction_note, self)
                    ).strip()
                    if reanchor_notice:
                        steered_reanchor = False
                        with suppress(*TURN_RUNTIME_EXCEPTIONS):
                            await self.agent_runtime.send_message(
                                reanchor_notice,
                                mode="steer",
                                sender="workflow",
                            )
                            steered_reanchor = True
                        if steered_reanchor:
                            self.last_reanchored_compaction_events = max(
                                self.last_reanchored_compaction_events,
                                target_compactions,
                            )
                            self.compaction_detected_since_last_step = False
            if (
                not watermark_wrapup_steered
                and not self.agent_runtime.operator_chat_owned
                and not self.agent_runtime.step_completed
            ):
                lifecycle = evaluate_window_lifecycle(
                    compaction_events=self.observed_compaction_events,
                    latest_prompt_tokens=self.last_observed_prompt_tokens,
                    auto_compact_tokens=self.agent_runtime.effective_auto_compact_tokens(),
                )
                if lifecycle.should_recycle:
                    watermark_wrapup_steered = True
                    wrapup_msg = (
                        "Context window watermark reached after 2 compactions ("
                        f"{lifecycle.reason or 'post-2-compaction 55% watermark'}). "
                        "Finish your current verification check and submit the active review "
                        "tool now."
                        if self.role_name == "Checker"
                        else (
                            "Context window reached the post-2-compaction 55% watermark ("
                            f"{lifecycle.reason or '55% watermark'}). Finish stabilizing your "
                            "current probe or edit, flush your live working register on disk, "
                            "and submit/checkpoint the active step tool now so we can continue "
                            "losslessly in a fresh successor conversation window."
                        )
                    )
                    with suppress(*TURN_RUNTIME_EXCEPTIONS):
                        await self.agent_runtime.send_message(
                            wrapup_msg,
                            mode="steer",
                            sender="workflow",
                        )

    # ------------------------------------------------------------------
    # Out-of-band preemption, kick-and-respawn, and error recovery
    # ------------------------------------------------------------------

    async def preempt_and_steer(
        self,
        message: str,
        *,
        sender: "BaseAgent | str | None" = None,
        queue_if_idle: bool = True,
    ) -> bool:
        """Interrupt an active healthy turn out-of-band to inject an urgent factual update.

        Never acquires `self.foreground_turn_lock`. Preserves the active session/thread ID so the
        suspended `wait_for_settle()` continues seamlessly until the steered turn completes. If the
        agent is currently idle, already finished its step, or settles its turn in a race with
        preemption, buffers `message` in `self.inbox` (when `queue_if_idle=True`) and returns `False`.
        """
        cleaned = message.strip()
        if not cleaned:
            raise ValueError("preempt_and_steer requires a non-empty factual message.")
        async with self.preempt_lock:
            is_retired = (
                self.state == AgentState.RETIRED and self not in self.agent_scheduler.dormant_agents
            )
            if (
                self.base_workflow.shutting_down
                or self.agent_runtime.closed
                or self.state == AgentState.FAILED
                or is_retired
            ):
                return False
            sender_label = self.sender_label(sender)
            if (
                self.state != AgentState.RUNNING
                or self.agent_runtime.step_completed
                or not self.agent_runtime.turn_active
            ):
                if queue_if_idle:
                    self.add_to_inbox(cleaned, sender=sender_label)
                return False
            notice = format_direct_speaker_note(sender_label, cleaned, multi_speaker=False)
            if not self.base_workflow.storage_abandoned:
                record_dispatched_turn_sender(
                    self.base_workflow.session_directory,
                    self.workgroup.workgroup_name,
                    self.agent_name,
                    notice,
                    sender_label,
                    step_text=cleaned,
                )
            self._pending_preempt_steer = (self.turn_attempt_generation, sender_label, cleaned)
            steered = False
            steer_error: BaseException | None = None
            try:
                steered = await self.agent_runtime.preempt_and_steer(notice, sender=sender_label)
            except (TimeoutError, *TURN_RUNTIME_EXCEPTIONS) as error:
                steer_error = error
            with suppress(OSError, ValueError, sqlite3.Error):
                self.base_workflow.record_member_turn_usage(
                    self,
                    node_ids=self.active_usage_node_ids() or self.temporary_bound_node_ids,
                )
            if steered:
                return True
            if (
                self._pending_preempt_steer is not None
                and self._pending_preempt_steer[0] == self.turn_attempt_generation
            ):
                self._pending_preempt_steer = None
            if steer_error is not None:
                logger.warning(
                    "Could not preempt and steer {} immediately; queued notice for next turn: {}",
                    self.get_full_name(),
                    steer_error,
                )
            else:
                logger.warning(
                    "Could not preempt and steer {} immediately; queued notice for next turn.",
                    self.get_full_name(),
                )
            can_queue = (
                not self.base_workflow.shutting_down
                and self.state != AgentState.FAILED
                and not self.agent_runtime.closed
                and (
                    self.state != AgentState.RETIRED or self in self.agent_scheduler.dormant_agents
                )
            )
            if can_queue and queue_if_idle:
                self.add_to_inbox(cleaned, sender=sender_label)
            return False

    async def kick_and_respawn(self, directive: KickDirective) -> bool:
        """Kill a poisoned turn out-of-band, archive its transcript, reset dirty files, and arm Turn 1.

        Never waits on `self.foreground_turn_lock`. Flushes monotonic token/USD billing immediately
        after archiving the killed conversation, exports any uncommitted workspace diff to
        `directive.archive_patch_path` before hard-resetting `directive.reset_workspace_path`,
        clears poisoned inbox notices, persists the four-section `Turn1Briefing`, and unblocks any
        suspended `request_submission` / `run_unstructured_turn` with `AgentKickedTurnError`.
        """
        async with self.preempt_lock:
            if (
                self.base_workflow.shutting_down
                or self.agent_runtime.operator_chat_owned
                or self.agent_runtime.closed
                or self.state in (AgentState.RETIRED, AgentState.FAILED)
            ):
                return False
            self.pending_tool_refresh = False
            self._pending_preempt_steer = None
            if self.foreground_turn_lock.locked() or self.agent_runtime.turn_active:
                self.pending_kick = (self.turn_attempt_generation, directive)
            try:
                await self.agent_runtime.kick_and_archive_conversation()
            finally:
                self.base_workflow.record_member_turn_usage(
                    self,
                    node_ids=self.active_usage_node_ids() or self.temporary_bound_node_ids,
                )

            base_checkout = (
                Path(directive.base_workspace_path) if directive.base_workspace_path else None
            )
            if directive.reset_workspace_path:
                archive_target = (
                    Path(directive.archive_patch_path) if directive.archive_patch_path else None
                )
                await asyncio.to_thread(
                    archive_and_reset_git_workspace,
                    Path(directive.reset_workspace_path),
                    archive_target,
                    base_checkout=base_checkout,
                    base_git_commit=directive.base_git_commit,
                )
            elif directive.snapshot_workspace_path and directive.archive_patch_path:
                await asyncio.to_thread(
                    snapshot_git_workspace_patch,
                    Path(directive.snapshot_workspace_path),
                    Path(directive.archive_patch_path),
                    base_checkout=base_checkout,
                    base_git_commit=directive.base_git_commit,
                )

            self.clear_pending_inbox()
            self.clear_prompt_observation_state()
            if not self.base_workflow.storage_abandoned and self.role_name != "Checker":
                await asyncio.to_thread(
                    archive_and_clear_seat_scratchpad,
                    self.base_workflow.session_directory,
                    self.get_full_name(),
                    reason=directive.reason,
                )
            write_pending_turn1_briefing(
                self.base_workflow.workflow_runtime_directory,
                self.get_full_name(),
                kind="kick",
                reason=directive.reason,
                role=self.role_name,
                planned=True,
                briefing=directive.briefing,
            )
            if not self.foreground_turn_lock.locked() and self.state == AgentState.RUNNING:
                await self.set_state(self.idle_state)
            self.base_workflow.publish_agent_states()
            return True

    def consume_pending_kick(self, generation: int) -> KickDirective | None:
        """Pop and return the `KickDirective` targeting `generation`, or `None`."""
        if self.pending_kick is not None and self.pending_kick[0] == generation:
            directive = self.pending_kick[1]
            self.pending_kick = None
            return directive
        return None

    async def raise_if_turn_kicked(
        self,
        active_generation: int,
        *,
        cause: BaseException | None = None,
    ) -> None:
        """Raise `AgentKickedTurnError` if a mid-turn `kick_and_respawn` targeted `active_generation`."""
        if (kicked := self.consume_pending_kick(active_generation)) is not None:
            if self.state == AgentState.RUNNING:
                await self.set_state(self.idle_state)
            if cause is not None:
                raise AgentKickedTurnError(kicked, agent=self) from cause
            raise AgentKickedTurnError(kicked, agent=self)

    def _active_recovery_profile_key(self) -> tuple[str, str]:
        """Return `(profile_id, cred_tag)` used to track auth/quota recovery loops across OAuth and API-key pools."""
        stamp = self.agent_runtime.launched_profile_stamp
        if stamp is not None and stamp[0]:
            cred_tag = stamp[3] if len(stamp) >= 4 else ""
            return (stamp[0], cred_tag)
        return (self.agent_runtime.resolve_member_oauth_profile_id() or "default", "")

    @staticmethod
    def _format_recovery_profile_key(profile_key: tuple[str, str]) -> str:
        """Format `(profile_id, cred_tag)` cleanly for log messages."""
        profile_id, cred_tag = profile_key
        return f"{profile_id} ({cred_tag})" if cred_tag else profile_id

    async def _consume_credential_recovery_backoff(
        self,
        *,
        profile_before: tuple[str, str],
        profile_after: tuple[str, str],
        step: str,
        detail: str,
    ) -> bool:
        """Enforce bounded retries and exponential backoff on auth/quota credential recovery.

        Returns `False` when the retry cap is exhausted, the same failing `(profile_id, cred_tag)`
        has reloaded repeatedly (for example, an external daemon touching credential mtime on a
        banned account or key), or credential rotation cycled back onto a credential that already
        failed during this turn.
        """
        before_label = self._format_recovery_profile_key(profile_before)
        after_label = self._format_recovery_profile_key(profile_after)
        if self._turn_credential_recovery_attempts >= self.CREDENTIAL_RECOVERY_RETRY_LIMIT:
            logger.warning(
                "{} exhausted credential recovery retry limit ({}) during {}: {}",
                self.get_full_name(),
                self.CREDENTIAL_RECOVERY_RETRY_LIMIT,
                step,
                detail,
            )
            return False
        prior_before_count = self._turn_failed_profile_counts.get(profile_before, 0) + 1
        self._turn_failed_profile_counts[profile_before] = prior_before_count
        if (
            profile_after == profile_before
            and prior_before_count > self.SAME_PROFILE_CREDENTIAL_RELOAD_LIMIT
        ):
            logger.warning(
                "{} hit repeated credential reload failures on {} ({} times) during {}; "
                "breaking zero-progress loop.",
                self.get_full_name(),
                before_label,
                prior_before_count,
                step,
            )
            return False
        if (
            profile_after != profile_before
            and self._turn_failed_profile_counts.get(profile_after, 0) > 0
        ):
            logger.warning(
                "{} credential rotation cycled back to already-failed {} during {}; "
                "breaking loop.",
                self.get_full_name(),
                after_label,
                step,
            )
            return False
        self._turn_credential_recovery_attempts += 1
        delay = min(
            self.CREDENTIAL_RECOVERY_BACKOFF_MAX_SECONDS,
            self.CREDENTIAL_RECOVERY_BACKOFF_BASE_SECONDS
            * (2 ** (self._turn_credential_recovery_attempts - 1)),
        ) * random.uniform(0.80, 1.25)
        logger.info(
            "{} credential recovery attempt {}/{} during {} ({} -> {}); backing off {:.1f}s.",
            self.get_full_name(),
            self._turn_credential_recovery_attempts,
            self.CREDENTIAL_RECOVERY_RETRY_LIMIT,
            step,
            before_label,
            after_label,
            delay,
        )
        await asyncio.sleep(delay)
        return not self.base_workflow.shutting_down

    async def recover_after_turn_error(
        self,
        error: BaseException,
        *,
        attempt: int,
        limit: int,
        step: str,
    ) -> tuple[int, bool]:
        """Return the retry count and whether to resume waiting for the original dispatch.

        Called by `request_submission` and `run_unstructured_turn` using `TRANSIENT_TURN_RETRY_LIMIT`
        so network recovery stays independent of `--max-attempts`. Fails fast on quota/auth
        exhaustion, shutdown, closed runtimes, or when `reconnect()` cannot restore the member.
        """
        label = (
            f"{self.get_full_name()} ({self.agent_runtime.agent_config.model})"
            if self.agent_runtime.agent_config.model
            else self.get_full_name()
        )
        while True:
            if self.base_workflow.shutting_down or self.state in (
                AgentState.RETIRED,
                AgentState.FAILED,
            ):
                raise error
            detail = str(error).strip() or type(error).__name__
            if SESSION_AUTH_EXPIRED_RE.search(detail) or INVALID_API_KEY_RE.search(detail):
                profile_before = self._active_recovery_profile_key()
                rotated_auth = (
                    self._turn_credential_recovery_attempts < self.CREDENTIAL_RECOVERY_RETRY_LIMIT
                    and await self.try_rotate_expired_auth_profile(detail)
                )
                if rotated_auth:
                    profile_after = self._active_recovery_profile_key()
                    if await self._consume_credential_recovery_backoff(
                        profile_before=profile_before,
                        profile_after=profile_after,
                        step=step,
                        detail=detail,
                    ):
                        return max(0, attempt - 1), False
                    if self.base_workflow.shutting_down:
                        raise error
                    self.base_workflow.set_harness_auth_required(
                        self.agent_runtime.harness_name, True
                    )
                    # `try_rotate_expired_auth_profile` already switched this seat onto a backup
                    # profile; never fall through into `AgentQuotaExhaustedError` recovery and
                    # falsely mark that backup profile exhausted.
                    typed_auth_error, _ = classify_turn_error(
                        label,
                        error,
                        model_verified=self.ensure_model_verified_from_history(),
                        configured_model=self.agent_runtime.agent_config.model,
                        harness=self.agent_runtime.harness_name,
                    )
                    if isinstance(typed_auth_error, AgentQuotaExhaustedError):
                        typed_auth_error.agent = self
                        await self.set_state(AgentState.QUOTA_EXHAUSTED)
                        raise typed_auth_error from error
                else:
                    self.base_workflow.set_harness_auth_required(
                        self.agent_runtime.harness_name, True
                    )
            typed_error, base_delay = classify_turn_error(
                label,
                error,
                model_verified=self.ensure_model_verified_from_history(),
                configured_model=self.agent_runtime.agent_config.model,
                harness=self.agent_runtime.harness_name,
            )
            if isinstance(typed_error, AgentContextOverflowError):
                raise typed_error from error
            if isinstance(typed_error, AgentQuotaExhaustedError):
                typed_error.agent = self
                profile_before = self._active_recovery_profile_key()
                if self._turn_credential_recovery_attempts < self.CREDENTIAL_RECOVERY_RETRY_LIMIT:
                    current_stamp = self.agent_runtime.current_credential_stamp()
                    current_key = (
                        current_stamp[0] or "default",
                        current_stamp[3] if len(current_stamp) >= 4 else "",
                    )
                    same_profile_reload_exhausted = (
                        current_key == profile_before
                        and self._turn_failed_profile_counts.get(profile_before, 0)
                        >= self.SAME_PROFILE_CREDENTIAL_RELOAD_LIMIT
                    )
                    reloaded_ext = (
                        False
                        if same_profile_reload_exhausted
                        else await self.agent_runtime.try_reload_mid_turn_credentials()
                    )
                    if reloaded_ext and not await asyncio.to_thread(self.has_substantive_work_history):
                        try:
                            await self.agent_runtime.discard_unsettled_conversation(
                                rebind_entry_pane=True
                            )
                        except TURN_RUNTIME_EXCEPTIONS as exc:
                            logger.debug(
                                "Failed to discard unsettled Turn-1 conversation after mid-turn credential reload for {}: {}",
                                self.get_full_name(),
                                exc,
                            )
                        self.clear_prompt_observation_state()
                    switched_in_place = reloaded_ext or (
                        await self.try_switch_quota_exhausted_account_in_place(str(typed_error))
                    )
                    if switched_in_place:
                        profile_after = self._active_recovery_profile_key()
                        if await self._consume_credential_recovery_backoff(
                            profile_before=profile_before,
                            profile_after=profile_after,
                            step=step,
                            detail=str(typed_error),
                        ):
                            self.base_workflow.set_harness_auth_required(
                                self.agent_runtime.harness_name, False
                            )
                            if not self.agent_runtime.has_saved_conversation():
                                self.clear_prompt_observation_state()
                            if self.state != AgentState.RUNNING:
                                self.state = AgentState.READY
                            logger.info(
                                "Switched credentials in place on {}; continuing {} on the same conversation without retiring.",
                                self.agent_runtime.harness_name,
                                self.get_full_name(),
                            )
                            return max(0, attempt - 1), False
                        if self.base_workflow.shutting_down:
                            raise error
                await self.set_state(AgentState.QUOTA_EXHAUSTED)
                raise typed_error from error
            if isinstance(typed_error, AgentNonRetryableTurnError):
                await self.set_state(AgentState.FAILED)
                raise typed_error from error
            if attempt > limit:
                if self.state not in (AgentState.RETIRED, AgentState.FAILED):
                    await self.set_state(AgentState.READY)
                raise typed_error from error

            raw_delay = max(
                base_delay,
                min(self.MAX_TRANSIENT_BACKOFF_SECONDS, base_delay * (2 ** (attempt - 1))),
            )
            delay = raw_delay * random.uniform(0.80, 1.25)
            logger.warning(
                "{agent} transient error during {step} (retry {attempt}/{limit}), retrying in {delay:.1f}s: {error}",
                agent=self.get_full_name(),
                step=step,
                attempt=attempt,
                limit=limit,
                delay=delay,
                error=error,
            )
            await asyncio.sleep(delay)
            if self.base_workflow.shutting_down:
                raise typed_error from error
            is_healthy = await self.agent_runtime.is_healthy()
            if (
                isinstance(error, PromptStartTimeout)
                and is_healthy
                and (
                    self.agent_runtime.last_prompt_accepted
                    or self.agent_runtime.failure is not None
                )
            ):
                # A late start may have already accepted or settled during backoff; read its result once without purging.
                return attempt, True
            if (
                self.agent_runtime.has_saved_conversation()
                or bool(self.agent_runtime.conversation_files())
            ) and not await asyncio.to_thread(self.has_substantive_work_history):
                await self.discard_unsettled_conversation(rebind_entry_pane=True)
                is_healthy = await self.agent_runtime.is_healthy()
            if is_healthy:
                return attempt, False
            logger.info(
                "{} control channel disconnected; restarting member runtime",
                self.get_full_name(),
            )
            try:
                reconnected = await self.agent_runtime.reconnect(
                    initial_state=AgentState.READY.value
                )
            except TURN_RUNTIME_EXCEPTIONS as reconnect_error:
                if (
                    self.base_workflow.shutting_down
                    or self.state in (AgentState.RETIRED, AgentState.FAILED)
                    or self.agent_runtime.closed
                ):
                    raise reconnect_error from error
                logger.warning(
                    "{} reconnect attempt failed: {}", self.get_full_name(), reconnect_error
                )
                error = reconnect_error
                attempt += 1
                continue
            if not reconnected:
                await self.set_state(AgentState.FAILED)
                raise typed_error from error
            if not self.agent_runtime.has_saved_conversation():
                self.clear_prompt_observation_state()
            self.state = AgentState.READY
            return attempt, False

    def has_substantive_work_history(self) -> bool:
        """Return `True` when this member has executed tools, settled turns, or produced replies."""
        if self._turns_settled_in_window > 0 or self.observed_call_count > 0:
            return True
        if self.step_tool_calls is not None and (
            bool(self.step_tool_calls.successful_tools)
            or self.step_tool_calls.successful_mcp_calls_in_attempt > 0
        ):
            return True
        if self.base_workflow.member_tool_call_counts.get(self.get_full_name(), 0) > 0:
            return True
        return has_substantive_saved_member_work(
            self.base_workflow.session_directory,
            self.workgroup.workgroup_name,
            self.agent_name,
            extra_files=self.agent_runtime.conversation_files(),
        )

    def _capture_tool_error_progress_snapshot(self) -> tuple[int, str]:
        """Capture `(non_mcp_native_tool_count, workspace_signature)` at a step boundary or `ToolError`."""
        in_mem_tools = max(
            0,
            self.base_workflow.member_tool_call_counts.get(self.get_full_name(), 0),
        )
        non_mcp_tools = in_mem_tools
        if not self.base_workflow.storage_abandoned and not self.agent_runtime.closed:
            from forersi.workflow_runtimes.monitoring.activity_pulse import (
                count_member_tool_breakdown,
            )

            with suppress(OSError, ValueError):
                disk_total, disk_non_mcp = count_member_tool_breakdown(
                    self.base_workflow.session_directory,
                    self.workgroup.workgroup_name,
                    self.agent_name,
                    active_files=self.agent_runtime.conversation_files(),
                )
                if disk_total > 0:
                    if disk_total > in_mem_tools:
                        self.agent_runtime.desired_pane_tool_calls = disk_total
                        self.base_workflow.member_tool_call_counts[self.get_full_name()] = (
                            disk_total
                        )
                    non_mcp_tools = disk_non_mcp
        return non_mcp_tools, self.active_workspace_progress_signature()

    def active_workspace_progress_signature(self) -> str:
        """Return a fast fingerprint of the active bound candidate workspace, or `''` when unbound."""
        from forersi.workflow_runtimes.workspaces.provisioning import compute_workspace_fingerprint

        bound_ids = tuple(nid for nid in self.resolved_active_work_node_ids() if nid)
        if not bound_ids:
            return ""
        pool = getattr(self.base_workflow, "exploration_pool", None)
        if pool is None:
            return ""
        parts: list[str] = []
        for nid in bound_ids[:2]:
            with suppress(OSError, ValueError, FileNotFoundError, sqlite3.Error):
                item = pool.get(nid)
                if item.code_workspace_path and Path(item.code_workspace_path).is_dir():
                    fp = compute_workspace_fingerprint(Path(item.code_workspace_path))
                    if fp:
                        parts.append(f"{nid}:{fp}")
        return "|".join(parts)

    async def try_switch_quota_exhausted_account_in_place(self, reason: str) -> bool:
        """Cool the exhausted account bucket and switch `self` in place onto another healthy pool account.

        Preserves `self.agent_name` across all four CLI backends. Multi-turn conversations keep
        their native `conversation_id` / `session_id` / `thread_id` intact across shared storage,
        while zero-progress Turn-1 shells are purged cleanly so synthetic `429` error stubs never
        pollute the newly bound account's opening turn.
        """
        if (
            self.base_workflow.shutting_down
            or self.agent_runtime.closed
            or self.state in (AgentState.RETIRED, AgentState.FAILED)
        ):
            return False
        target_profile_id = await self.agent_scheduler.try_failover_member_account_in_place(
            self,
            reason=reason,
        )
        attached_parent = getattr(self.base_workflow, "attached_parent", None)
        if attached_parent is not None:
            await attached_parent.agent_scheduler.sync_exhaustion_from(self.agent_scheduler)
        if target_profile_id is None:
            return False
        had_substantive_work = await asyncio.to_thread(self.has_substantive_work_history)
        rt = self.agent_runtime
        if not had_substantive_work:
            try:
                await rt.discard_unsettled_conversation(rebind_entry_pane=True)
            except TURN_RUNTIME_EXCEPTIONS:
                return False
            if rt.dormant or rt.has_pending_credential_reload():
                rt.profile_reload_pending = True
                try:
                    reloaded = await rt.try_reload_mid_turn_credentials()
                except TURN_RUNTIME_EXCEPTIONS:
                    return False
                if not reloaded:
                    return False
            self.clear_prompt_observation_state()
        else:
            rt.profile_reload_pending = True
            try:
                reloaded = await rt.try_reload_mid_turn_credentials()
            except TURN_RUNTIME_EXCEPTIONS:
                return False
            if not reloaded:
                return False
        self.base_workflow.set_harness_auth_required(rt.harness_name, False)
        self.base_workflow.publish_agent_states()
        return True

    async def try_rotate_expired_auth_profile(self, detail: str) -> bool:
        """Fail over onto a healthy saved account profile when an isolated profile's login expires.

        Handles 7-day OAuth grant expirations (such as Pi `google-ai-ultra` reporting
        `Your Google AI Ultra plan sign-in is no longer valid. Run /login to sign in again.`)
        without wasting 75 seconds retrying the expired directory when healthy backup profiles
        exist in the pool. Records whole-account `"*"` expiration in `quota_state.json` (migrating
        all sibling seats sharing that account across every model family) strictly when a healthy
        backup profile takes over; re-authenticating the expired profile clears that marker
        automatically.
        """
        if (
            self.base_workflow.shutting_down
            or self.agent_runtime.closed
            or self.state in (AgentState.RETIRED, AgentState.FAILED)
        ):
            return False
        normalized = normalize_budget_harness_key(self.agent_runtime.harness_name)
        if (
            normalized not in ISOLATED_PROFILE_HARNESSES
            or self.agent_runtime.session_auth_mode() == "api_key"
        ):
            return False
        launched = self.agent_runtime.launched_profile_stamp
        current_id = (
            launched[0]
            if launched is not None and launched[0] and launched[0] != SIGNED_OUT_PROFILE_ID
            else self.agent_runtime.resolve_member_oauth_profile_id()
        )
        if current_id == SIGNED_OUT_PROFILE_ID:
            return False
        runtime_model = self.agent_runtime.model_selection()[0]
        target_model = runtime_model or self.agent_runtime.agent_config.model
        session_dir = (
            self.agent_scheduler.session_directory or self.agent_runtime.workflow_directory
        )
        now = time.time()
        await asyncio.to_thread(
            record_profile_quota_exhausted,
            normalized,
            current_id,
            model=None,
            runtime_model=None,
            reason=detail,
            resets_at=None,
            auth_expired=True,
            now=now,
        )
        backup = await asyncio.to_thread(
            failover_member_oauth_profile,
            normalized,
            session_dir,
            self.workgroup.workgroup_name,
            self.agent_name,
            exhausted_profile_id=current_id,
            model=target_model,
            now=now,
        )
        if backup is None:
            await asyncio.to_thread(
                clear_profile_quota_exhaustion,
                normalized,
                current_id,
                exact_key="*",
                max_exhausted_at=now,
                now=now,
            )
            return False
        target_profile_id = backup.profile_id

        for member in (
            *self.agent_scheduler.active_agents,
            *self.agent_scheduler.dormant_agents,
        ):
            if canonical_harness_name(member.agent_runtime.harness_name) == normalized:
                member.agent_runtime.sync_profile_reload_if_needed()
        had_substantive_work = await asyncio.to_thread(self.has_substantive_work_history)
        rt = self.agent_runtime
        if not had_substantive_work:
            try:
                await rt.discard_unsettled_conversation(rebind_entry_pane=True)
            except TURN_RUNTIME_EXCEPTIONS:
                return False
            if rt.dormant or rt.has_pending_credential_reload():
                rt.profile_reload_pending = True
                try:
                    reloaded = await rt.try_reload_mid_turn_credentials()
                except TURN_RUNTIME_EXCEPTIONS:
                    return False
                if not reloaded:
                    return False
        else:
            rt.profile_reload_pending = True
            try:
                reloaded = await rt.try_reload_mid_turn_credentials()
            except TURN_RUNTIME_EXCEPTIONS:
                return False
            if not reloaded:
                return False
        self.base_workflow.set_harness_auth_required(rt.harness_name, False)
        if not rt.has_saved_conversation() or not had_substantive_work:
            self.clear_prompt_observation_state()
        if self.state != AgentState.RUNNING:
            self.state = AgentState.READY
        self.base_workflow.publish_agent_states()
        logger.info(
            "Rotated {} account from {} to {} after session sign-in expired on {}",
            normalized,
            current_id,
            target_profile_id,
            self.get_full_name(),
        )
        return True

    async def _try_self_heal_local_submission_fault(
        self,
        *,
        reason: str,
        recoveries: int,
        step: str,
        error: BaseException | None = None,
    ) -> bool:
        """Archive or purge a degraded conversation once in place and retry `step` on a fresh Turn 1."""
        if (
            self.pending_kick is not None
            or recoveries >= 1
            or self.role_name == "Checker"
            or self.base_workflow.shutting_down
            or self.agent_runtime.closed
            or self.state == AgentState.RETIRED
        ):
            return False
        had_substantive_work = await asyncio.to_thread(self.has_substantive_work_history)
        if self.agent_runtime.operator_chat_owned and (
            had_substantive_work or self.active_step_name is None
        ):
            return False
        if self.state == AgentState.FAILED:
            await self.set_state(AgentState.READY)
        bound_nodes = self.active_usage_node_ids() or self.temporary_bound_node_ids
        if had_substantive_work:
            try:
                self.base_workflow.record_member_turn_usage(self, node_ids=bound_nodes)
            except (OSError, ValueError, sqlite3.Error) as exc:
                logger.debug(
                    "Failed to record member turn usage before local submission self-heal for {}: {}",
                    self.get_full_name(),
                    exc,
                )
        reset_ok = False
        try:
            if had_substantive_work:
                reset_ok = await self.reset_conversation()
            else:
                reset_ok = await self.agent_runtime.discard_unsettled_conversation(
                    rebind_entry_pane=True
                )
        except TURN_RUNTIME_EXCEPTIONS as exc:
            logger.debug(
                "Failed to reset or discard conversation during local submission self-heal for {}: {}",
                self.get_full_name(),
                exc,
            )
        if had_substantive_work:
            try:
                self.base_workflow.record_member_turn_usage(self, node_ids=bound_nodes)
            except (OSError, ValueError, sqlite3.Error) as exc:
                logger.debug(
                    "Failed to record member turn usage after local submission self-heal for {}: {}",
                    self.get_full_name(),
                    exc,
                )
        if self.pending_kick is not None:
            return False
        if not reset_ok and self.agent_runtime.has_saved_conversation() and had_substantive_work:
            await self.set_state(AgentState.FAILED)
            return False
        self.clear_prompt_observation_state()
        if had_substantive_work:
            write_pending_turn1_briefing(
                self.base_workflow.workflow_runtime_directory,
                self.get_full_name(),
                kind="boundary",
                reason=reason,
                role=self.role_name,
                planned=False,
            )
        if self.state == AgentState.RUNNING:
            await self.set_state(AgentState.READY)
        if self.pending_kick is not None:
            return False
        logger.warning(
            "{agent} hit conversation-local step fault during {step} ({reason}); "
            "retrying once in a fresh Turn-1 conversation{detail}.",
            agent=self.get_full_name(),
            step=step,
            reason=reason,
            detail=f": {error}" if error is not None else "",
        )
        return True

    async def try_recover_missing_native_session(
        self,
        error: BaseException,
        *,
        recoveries: int,
        had_saved_conversation: bool,
        step: str,
    ) -> bool:
        """Archive or purge a missing/cross-profile native session once and continue."""
        if (
            self.pending_kick is not None
            or recoveries >= 1
            or not had_saved_conversation
            or not is_missing_native_session_error(error)
            or self.base_workflow.shutting_down
            or self.state in (AgentState.RETIRED, AgentState.FAILED)
        ):
            return False
        had_substantive_work = await asyncio.to_thread(self.has_substantive_work_history)
        bound_nodes = self.active_usage_node_ids() or self.temporary_bound_node_ids
        if had_substantive_work:
            try:
                self.base_workflow.record_member_turn_usage(self, node_ids=bound_nodes)
            except (OSError, ValueError, sqlite3.Error) as exc:
                logger.debug(
                    "Failed to record member turn usage before missing-session self-heal for {}: {}",
                    self.get_full_name(),
                    exc,
                )
        reset_ok = False
        try:
            if had_substantive_work:
                reset_ok = await self.reset_conversation(allow_operator_chat_reset=True)
            else:
                reset_ok = await self.agent_runtime.discard_unsettled_conversation(
                    rebind_entry_pane=True
                )
        except TURN_RUNTIME_EXCEPTIONS as exc:
            logger.debug(
                "Failed to reset or discard conversation during missing-session self-heal for {}: {}",
                self.get_full_name(),
                exc,
            )
        if had_substantive_work:
            try:
                self.base_workflow.record_member_turn_usage(self, node_ids=bound_nodes)
            except (OSError, ValueError, sqlite3.Error) as exc:
                logger.debug(
                    "Failed to record member turn usage after missing-session self-heal for {}: {}",
                    self.get_full_name(),
                    exc,
                )
        if self.pending_kick is not None:
            return False
        if not reset_ok and self.agent_runtime.has_saved_conversation() and had_substantive_work:
            return False
        self.clear_prompt_observation_state()
        if had_substantive_work and self.role_name != "Checker":
            write_pending_turn1_briefing(
                self.base_workflow.workflow_runtime_directory,
                self.get_full_name(),
                kind="boundary",
                reason="missing_native_conversation_recovery",
                role=self.role_name,
                planned=False,
            )
        if self.state == AgentState.RUNNING:
            await self.set_state(AgentState.READY)
        logger.warning(
            "{agent} saved conversation is unavailable under the active profile during {step}; "
            "continuing on a fresh conversation: {error}",
            agent=self.get_full_name(),
            step=step,
            error=error,
        )
        return True

    async def try_recover_context_overflow(
        self,
        overflow_error: AgentContextOverflowError,
        *,
        recoveries: int,
        step: str,
    ) -> bool:
        """Rotate to a fresh conversation on context overflow up to `CONTEXT_OVERFLOW_RECOVERY_LIMIT`."""
        can_rotate = (
            self.pending_kick is None
            and recoveries < self.CONTEXT_OVERFLOW_RECOVERY_LIMIT
            and not self.base_workflow.shutting_down
            and (not self.agent_runtime.operator_chat_owned or self.active_step_name is not None)
            and self.state not in (AgentState.RETIRED, AgentState.FAILED)
        )
        if can_rotate:
            reset_ok = False
            with suppress(*TURN_RUNTIME_EXCEPTIONS):
                reset_ok = await self.reset_conversation(allow_operator_chat_reset=True)
            if self.pending_kick is not None:
                return False
            if reset_ok:
                write_pending_turn1_briefing(
                    self.base_workflow.workflow_runtime_directory,
                    self.get_full_name(),
                    kind="overflow",
                    reason="context_overflow",
                    role=self.role_name,
                    planned=False,
                )
                if self.state == AgentState.RUNNING:
                    await self.set_state(AgentState.READY)
                logger.warning(
                    "{agent} hit context window overflow during {step} (rotation {attempt}/{limit}); "
                    "reset conversation and retrying with on-disk handoff: {error}",
                    agent=self.get_full_name(),
                    step=step,
                    attempt=recoveries + 1,
                    limit=self.CONTEXT_OVERFLOW_RECOVERY_LIMIT,
                    error=overflow_error,
                )
                return True
        await self.set_state(AgentState.FAILED)
        return False

    def restore_overflow_inbox(self, dispatched_inbox_for_overflow: list[InboxMessage]) -> None:
        """Re-queue inbox notices consumed by an overflowed turn before rotating the conversation."""
        if dispatched_inbox_for_overflow or self.last_dispatched_inbox:
            self.inbox = coalesce_inbox_messages(
                [*dispatched_inbox_for_overflow, *self.last_dispatched_inbox, *self.inbox],
                max_messages=self.MAX_INBOX_MESSAGES,
            )
            dispatched_inbox_for_overflow.clear()
            self.last_dispatched_inbox.clear()
        self.last_dispatched_compaction_reanchor = False

    def finalize_foreground_turn(
        self,
        step: str,
        active_generation: int,
        *,
        expected: ExpectedToolCalls | None = None,
    ) -> None:
        """Disarm active step tools, flush member turn usage, and clear `active_step_name`."""
        self.consume_pending_kick(active_generation)
        if (
            expected is not None
            and (calls := self.active_step_calls) is not None
            and calls.expected is expected
        ):
            self.step_tool_calls = None
        self.base_workflow.record_member_turn_usage(
            self, node_ids=self.active_usage_node_ids() or self.temporary_bound_node_ids
        )
        if self.active_step_name == step:
            self.active_step_name = None
            self.base_workflow.publish_agent_states()

    # ------------------------------------------------------------------
    # Active-work spans, subagent slots, runtime tool sync, and lifecycle
    # ------------------------------------------------------------------

    def sync_extra_role_tools(
        self,
        extra_tools: Sequence[AgentTool],
        *,
        initial: bool = False,
    ) -> bool:
        """Install or hot-replace workflow `extra_role_tools` on this member's `MCPServer`."""
        core_names = {tool.__name__ for tool in self.core_tools}
        selected: dict[str, AgentTool] = {}
        for tool in extra_tools:
            if not callable(tool):
                continue
            name = getattr(tool, "__name__", "")
            if not name or name in core_names:
                logger.warning(
                    "Skipping extra role tool {!r} on {} (empty or shadows core role tool).",
                    name,
                    self.get_full_name(),
                )
                continue
            selected[name] = tool

        fingerprints = tuple(
            (
                name,
                str(inspect.signature(tool)),
                inspect.getdoc(tool) or "",
            )
            for name, tool in selected.items()
        )
        from mcp.server.mcpserver.exceptions import ToolError

        server = self.agent_runtime.tool_mcp
        for prior_name in self.extra_tool_names:
            with suppress(ToolError, KeyError, ValueError):
                server.remove_tool(prior_name)
        extra_observed: list[AgentTool] = []
        for tool in selected.values():
            observed = self.observe_tool_submission(tool)
            server.add_tool(observed, structured_output=True)
            extra_observed.append(observed)

        self.extra_tool_names = frozenset(selected)
        self.agent_runtime.tools = (*self.core_observed_tools, *extra_observed)
        changed = fingerprints != self.extra_tool_fingerprints
        self.extra_tool_fingerprints = fingerprints
        if not initial and changed:
            if not self.agent_runtime.dormant and not self.agent_runtime.is_entry_pane:
                self.pending_tool_refresh = True
            self.agent_runtime.refresh_agent_config()
            return True
        return False

    def sync_accessible_directories(self) -> None:
        """Refresh `self.agent_runtime` accessible directory roots when target workspaces change."""
        self.agent_runtime.set_extra_directories(self.extra_accessible_directories())

    def apply_allocation_update(
        self,
        *,
        specialty: str | None = None,
        skills: tuple[str, ...] | None = None,
        knowledge: tuple[str, ...] | None = None,
        max_subagents: int | None,
        auto_compact_tokens: int,
    ) -> bool:
        """Apply live scheduler allocation changes in order: mounts/skills -> prompt -> runtime config.

        Returns `True` when `max_subagents` changed so the scheduler can wake subagent waiters.
        """
        cfg = self.agent_runtime.agent_config
        cap_changed = cfg.max_subagents != max_subagents
        ctx_changed = cfg.auto_compact_tokens != auto_compact_tokens
        mount_changed = False
        if specialty is not None or skills is not None or knowledge is not None:
            new_specialty = specialty.strip() if specialty is not None else self.specialty
            new_skills = skills if skills is not None else cfg.skills
            new_knowledge = knowledge if knowledge is not None else cfg.knowledge
            if (
                self.specialty != new_specialty
                or cfg.specialty != new_specialty
                or cfg.skills != new_skills
                or cfg.knowledge != new_knowledge
                or self._allocated_skill_names != new_skills
                or self._allocated_knowledge_names != new_knowledge
            ):
                self.specialty = new_specialty
                cfg.specialty = new_specialty
                cfg.skills = new_skills
                cfg.knowledge = new_knowledge
                self._allocated_skill_names = new_skills
                self._allocated_knowledge_names = new_knowledge
                self.agent_runtime.skill_directories = self.mounted_skill_directories()
                mount_changed = True
        cfg.max_subagents = max_subagents
        cfg.auto_compact_tokens = auto_compact_tokens
        if mount_changed:
            self.refresh_system_prompt()
        if mount_changed or cap_changed or ctx_changed:
            self.agent_runtime.refresh_agent_config()
        return cap_changed

    def update_system_prompt(self, system_prompt: str) -> None:
        """Update `self.system_prompt` and refresh on-disk/runtime instructions when bytes change."""
        if (
            self.system_prompt == system_prompt
            and self.agent_runtime.system_prompt_text == system_prompt
        ):
            return
        self.system_prompt = system_prompt
        self.agent_runtime.system_prompt_text = system_prompt
        self.agent_runtime.refresh_agent_config()

    system_template_dir: ClassVar[str | None] = None

    def extra_system_prompt_context(self) -> dict[str, Any]:
        """Return role-specific template variables merged into `<role>/system.j2`."""
        return {}

    def refresh_system_prompt(self, *, exploration_id: str | None = None) -> None:
        """Render `common/system.j2` + `<role>/system.j2` across active workflow/overlay prompt roots."""
        from forersi.utils.prompt_renderer import merge_prompts

        workflow = self.base_workflow
        template_dir = self.system_template_dir or self.role_name.lower()
        base_ctx: dict[str, Any] = {"role_name": self.role_name}
        role_ctx: dict[str, Any] = dict(base_ctx)
        if self.role_name != "Checker":
            role_ctx["member_specialty"] = self.specialty
            if self.mounts_session_skills:
                role_ctx["mounted_skills"] = self.mounted_skills()
            if self.mounts_session_knowledge:
                kb_fn = getattr(workflow, "target_knowledge_store", None)
                kb_store = (
                    kb_fn() if callable(kb_fn) else getattr(workflow, "knowledge_store", None)
                )
                if kb_store is not None:
                    role_ctx.update(self.seat_prompt_knowledge_context(kb_store))
        role_ctx.update(self.extra_system_prompt_context())
        self.update_system_prompt(
            merge_prompts(
                [
                    workflow.render_role_prompt(
                        "common/system.j2",
                        base_ctx,
                        exploration_id=exploration_id,
                    ),
                    workflow.render_role_prompt(
                        f"{template_dir}/system.j2",
                        role_ctx,
                        exploration_id=exploration_id,
                    ),
                ]
            )
        )

    @asynccontextmanager
    async def acquire_subagent_slot(self) -> AsyncGenerator[None]:
        """Enforce `max_subagents` dynamically across concurrent `delegate_subagent` calls."""
        async with self.subagent_condition:
            while True:
                limit = self.agent_runtime.agent_config.max_subagents
                if limit is not None and limit <= 0:
                    from mcp.server.mcpserver.exceptions import ToolError

                    raise ToolError(
                        f"Subagents are disabled for {self.get_full_name()} (max_subagents=0)."
                    )
                effective_limit = self.effective_max_subagents()
                if (
                    self.active_ephemeral_subagents + self.agent_runtime.native_active_subagents()
                ) < effective_limit:
                    self.active_ephemeral_subagents += 1
                    break
                with suppress(TimeoutError):
                    await asyncio.wait_for(self.subagent_condition.wait(), timeout=0.5)
        self.base_workflow.publish_agent_states()
        try:
            yield
        finally:
            async with self.subagent_condition:
                self.active_ephemeral_subagents = max(0, self.active_ephemeral_subagents - 1)
                self.subagent_condition.notify_all()
            self.base_workflow.publish_agent_states()

    @contextmanager
    def track_cycle_active_work(self) -> Generator[None]:
        """Preserve unbound investigation and companion challenge segments across a multi-step cycle."""
        with self.track_step_active_work():
            yield

    @contextmanager
    def track_step_active_work(self) -> Generator[None]:
        """Open or reuse the active-work scope across validation retries or an enclosing cycle."""
        owns_scope = self.active_turn_work is None
        if owns_scope:
            self.active_turn_work = TurnActiveWorkTracker()
        tracker = self.active_turn_work
        assert tracker is not None
        try:
            yield
        finally:
            if owns_scope:
                unsynced = tracker.drain_unsynced_credits()
                self.active_turn_work = None
                if self.participates_in_node_active_work():
                    self.base_workflow.on_member_step_active_work_finished(
                        self,
                        unsynced_credited_by_node=unsynced,
                    )

    @contextmanager
    def track_turn_active_work(self) -> Generator[None]:
        """Bracket one active native turn attempt (excluding transient backoff sleeps)."""
        created_local = self.active_turn_work is None
        if created_local:
            self.active_turn_work = TurnActiveWorkTracker()
        local_tracker = self.active_turn_work
        assert local_tracker is not None
        self.begin_turn_active_work_attempt()
        try:
            yield
        finally:
            try:
                self.end_turn_active_work_attempt()
            finally:
                if created_local:
                    unsynced = local_tracker.drain_unsynced_credits()
                    self.active_turn_work = None
                    if self.participates_in_node_active_work():
                        self.base_workflow.on_member_step_active_work_finished(
                            self,
                            unsynced_credited_by_node=unsynced,
                        )

    def begin_turn_active_work_attempt(self) -> None:
        """Open live active-work tracking for the start of an active LLM turn attempt."""
        tracker = self.active_turn_work
        if tracker is None:
            return
        self.turn_recorded_intervention = False
        track_nodes = self.participates_in_node_active_work()
        if track_nodes:
            self.base_workflow.on_member_turn_attempt_started(self)
        tracker.begin_attempt(
            self.base_workflow,
            self.resolved_active_work_node_ids(),
            track_node_work=track_nodes,
        )
        self.base_workflow.publish_agent_states()

    def sync_turn_active_work_bindings(self) -> None:
        """Transition 1D pool active-work spans immediately when a tool changes node bindings mid-turn."""
        if self.active_turn_work is not None:
            track_nodes = self.participates_in_node_active_work()
            self.active_turn_work.sync_bindings(
                self.base_workflow,
                self.resolved_active_work_node_ids(),
                track_node_work=track_nodes,
            )
            self.base_workflow.publish_agent_states()

    def end_turn_active_work_attempt(self) -> None:
        """Close the active turn segment at attempt exit and notify workflow accounting hooks."""
        tracker = self.active_turn_work
        if tracker is None or not tracker.attempt_active:
            return
        track_nodes = self.participates_in_node_active_work()
        reported, started_clock, ended_clock = tracker.end_attempt(
            self.base_workflow,
            self.resolved_active_work_node_ids(),
            track_node_work=track_nodes,
        )
        slices = tracker.drain_activity_slices()
        pre_clock_total = sum(slice_pre_clock for _, _, _, slice_pre_clock in slices)
        self.accumulated_turn_seconds += (
            max(0.0, float(ended_clock) - float(started_clock)) + pre_clock_total
        )
        step_name = self.active_step_name or ""
        was_intervention = self.turn_recorded_intervention
        for slice_node_ids, slice_start, slice_end, slice_pre_clock in slices:
            self.base_workflow.record_member_activity_span(
                self,
                step=step_name,
                node_ids=slice_node_ids,
                started_clock=slice_start,
                ended_clock=slice_end,
                pre_clock_seconds=slice_pre_clock,
                is_intervention=was_intervention,
            )
        if track_nodes:
            self.base_workflow.on_member_turn_attempt_finished(
                self,
                credited_by_node=reported,
                started_clock=started_clock,
                ended_clock=ended_clock,
            )

    def observe_turn_prompt_tokens(
        self,
        current_prompt_tokens: int,
        *,
        compaction_events: int | None = None,
        call_count: int | None = None,
        conversation_key: str | None = None,
    ) -> bool:
        """Detect harness-agnostic context compaction across single calls and multi-tool steps."""
        return observe_agent_prompt_tokens(
            self,
            current_prompt_tokens,
            compaction_events=compaction_events,
            call_count=call_count,
            conversation_key=conversation_key,
        )

    def ensure_model_verified_from_history(self) -> bool:
        """Return `self.model_verified`, hydrating from saved on-disk member usage across resumes first."""
        if self.model_verified:
            return True
        if self.agent_runtime.has_saved_member(
            self.base_workflow.session_directory,
            self.workgroup.workgroup_name,
            self.agent_name,
        ):
            self.base_workflow.hydrate_member_prompt_trace(self)
        return self.model_verified

    def seed_active_prompt_trace(
        self,
        *,
        latest_prompt_tokens: int,
        peak_prompt_tokens: int,
        compaction_events: int,
        call_count: int = 0,
        conversation_key: str,
    ) -> None:
        """Hydrate active-conversation prompt metrics from disk after `forersi resume`."""
        if (
            self.last_observed_prompt_tokens > 0
            or self.observed_compaction_events > 0
            or self.observed_call_count > 0
        ):
            return
        self.observed_conversation_key = conversation_key
        self.last_observed_prompt_tokens = max(0, latest_prompt_tokens)
        self.peak_prompt_tokens = max(self.last_observed_prompt_tokens, peak_prompt_tokens)
        self.observed_compaction_events = max(0, compaction_events)
        self.last_reanchored_compaction_events = self.observed_compaction_events
        self.observed_call_count = max(0, call_count)
        if call_count > 0 or latest_prompt_tokens > 0 or compaction_events > 0:
            self._turns_settled_in_window = max(self._turns_settled_in_window, max(1, call_count))

    def consume_compaction_notice(self) -> bool:
        """Return whether context compaction occurred since the previous step and clear the flag."""
        was_compacted = self.compaction_detected_since_last_step
        self.compaction_detected_since_last_step = False
        return was_compacted

    def evaluate_window_lifecycle_decision(self) -> WindowLifecycleDecision:
        """Evaluate vendor-aware and empirically calibrated KV-cache retention vs. lean recycling."""
        rt = self.agent_runtime
        self.base_workflow.ensure_endpoint_cache_samples_hydrated()
        if (
            self.last_observed_prompt_tokens == 0
            and self.observed_compaction_events == 0
            and self.observed_call_count == 0
            and rt.has_saved_conversation()
        ):
            self.base_workflow.hydrate_member_prompt_trace(self)
        return evaluate_window_lifecycle(
            profile=rt.vendor_cache_profile(),
            samples=rt.cache_gap_samples(),
            latest_prompt_tokens=self.last_observed_prompt_tokens,
            compaction_events=self.observed_compaction_events,
            auto_compact_tokens=rt.effective_auto_compact_tokens(),
        )

    def can_retire_if_over_quota(self) -> bool:
        """Return whether this agent is idle, non-entry, and over its current scheduler quota."""
        if (
            self.base_workflow.shutting_down
            or self.is_starting
            or self.agent_runtime.operator_chat_owned
            or self.agent_runtime.is_entry_pane
            or self.foreground_turn_lock.locked()
            or self.agent_runtime.turn_active
            or self.state == AgentState.RUNNING
            or self.state.is_paused_like
            or self.state.is_terminal
        ):
            return False
        return self.agent_scheduler.is_agent_over_quota(self)

    async def retire_if_over_quota(self) -> bool:
        """Retire and discard this agent at an idle turn boundary when its scheduler slot is over quota.

        Never interrupts an active foreground turn (`foreground_turn_lock` or `turn_active`) and
        never retires the user-facing entry `Coordinator`. Returns `True` when this member was
        retired and removed from its `Workgroup` so the caller can spawn a replacement on the
        updated backend or model.
        """
        if not self.can_retire_if_over_quota():
            return False
        logger.info(
            "Retiring idle over-quota agent {} ({}/{}) after live role allocation update.",
            self.get_full_name(),
            self.agent_runtime.harness_name,
            self.agent_runtime.agent_config.model or "default",
        )
        await self.workgroup.discard_member(self, forget_saved_name=True)
        return True

    async def set_state(self, state: AgentState) -> None:
        """Transition `self.state` and update the agent's status and step badges in the terminal sidebar."""
        if self.state != state:
            self.state = state
            if not self.base_workflow.storage_abandoned and not self.agent_runtime.closed:
                from forersi.workflow_runtimes.monitoring.activity_pulse import (
                    count_member_tool_calls,
                )

                with suppress(OSError, ValueError):
                    steps = await asyncio.to_thread(
                        count_member_tool_calls,
                        self.base_workflow.session_directory,
                        self.workgroup.workgroup_name,
                        self.agent_name,
                        active_files=self.agent_runtime.conversation_files(),
                    )
                    self.agent_runtime.desired_pane_tool_calls = steps
                    self.base_workflow.member_tool_call_counts[self.get_full_name()] = steps
            self.base_workflow.publish_agent_states()
            eff_state = self.base_workflow.effective_sidebar_state(self)
            await self.agent_runtime.publish_agent_state_to_pane(
                eff_state,
                wait_target=self.base_workflow.effective_sidebar_wait_target(self, eff_state),
            )

    def promote_paused_entry_state(self) -> None:
        """Promote a dormant standby entry agent (`PAUSED`/`QUOTA_EXHAUSTED`/`FAILED`/`RETIRED`/`auth_required`) to `READY` when woken."""
        state_changed = self.state in (
            AgentState.PAUSED,
            AgentState.QUOTA_EXHAUSTED,
            AgentState.FAILED,
            AgentState.RETIRED,
        )
        prior_auth = set(self.base_workflow.auth_required_harnesses)
        if state_changed:
            self.state = AgentState.READY
        self.base_workflow.set_harness_auth_required(
            self.agent_runtime.harness_name,
            False,
        )
        auth_changed = self.base_workflow.auth_required_harnesses != prior_auth
        if state_changed and not auth_changed:
            self.base_workflow.publish_agent_states()
        if (state_changed or auth_changed) and self.on_entry_activated is not None:
            self.on_entry_activated()

    async def reset_conversation(
        self,
        *,
        allow_operator_chat_reset: bool = False,
        preserve_heritage: bool = True,
    ) -> bool:
        """Archive and reset this member's native conversation, flushing 4D heritage on non-kick resets."""
        self.pending_tool_refresh = False
        if (
            self.state in (AgentState.RETIRED, AgentState.FAILED)
            or (self.agent_runtime.operator_chat_owned and not allow_operator_chat_reset)
            or self.agent_runtime.closed
        ):
            return False
        pre_reset_files = self.agent_runtime.conversation_files()
        reset = await self.agent_runtime.reset_conversation()
        if (
            (reset or pre_reset_files)
            and preserve_heritage
            and self.pending_kick is None
            and self.role_name != "Checker"
            and not self.base_workflow.storage_abandoned
        ):
            try:
                await asyncio.to_thread(
                    persist_rotation_seat_heritage,
                    self,
                    extra_transcript_files=pre_reset_files,
                )
            except (OSError, sqlite3.Error, ValueError) as exc:
                logger.debug(
                    "Failed to persist pre-reset seat heritage for {}: {}",
                    self.get_full_name(),
                    exc,
                )
        self.collect_undelivered_messages()
        if reset:
            if self.pending_kick is None:
                clear_pending_turn1_briefing(
                    self.base_workflow.workflow_runtime_directory,
                    self.get_full_name(),
                )
            self.clear_prompt_observation_state()
            self.agent_runtime.live_model_selection = None
        if reset or not self.agent_runtime.has_saved_conversation():
            switched = await self.apply_pending_seat_account_switch()
            if reset and not switched:
                self.base_workflow.publish_agent_states()
        return reset

    async def discard_unsettled_conversation(self, *, rebind_entry_pane: bool = True) -> bool:
        """Purge a zero-step Turn-1 synthetic API error conversation without recording history."""
        discarded = False
        try:
            discarded = await self.agent_runtime.discard_unsettled_conversation(
                rebind_entry_pane=rebind_entry_pane
            )
        except TURN_RUNTIME_EXCEPTIONS as exc:
            logger.debug(
                "Failed to discard unsettled conversation for {}: {}",
                self.get_full_name(),
                exc,
            )
        self.clear_prompt_observation_state()
        self.agent_runtime.live_model_selection = None
        return discarded

    def _commit_delivered_operator_intent(self) -> None:
        """Latch and persist accepted `operator_intent.md` digest and block signatures on disk."""
        updated = False
        if self.last_dispatched_operator_intent_digest:
            self.delivered_operator_intent_digest = self.last_dispatched_operator_intent_digest
            self.last_dispatched_operator_intent_digest = ""
            self.delivered_operator_intent_blocks = self.last_dispatched_operator_intent_blocks
            self.last_dispatched_operator_intent_blocks = ()
            if self.last_dispatched_operator_intent_task_revision > 0:
                self.delivered_operator_intent_task_revision = (
                    self.last_dispatched_operator_intent_task_revision
                )
            self.last_dispatched_operator_intent_task_revision = 0
            self.delivered_operator_intent_seen_notes = (
                self.last_dispatched_operator_intent_seen_notes
            )
            self.last_dispatched_operator_intent_seen_notes = ()
            updated = True
        elif self.last_dispatched_operator_intent_blocks:
            self.delivered_operator_intent_blocks = self.last_dispatched_operator_intent_blocks
            self.last_dispatched_operator_intent_blocks = ()
            updated = True
        if (
            updated
            and self.delivered_operator_intent_digest
            and not self.base_workflow.storage_abandoned
        ):
            persist_operator_intent_delivery(
                self.base_workflow.session_directory,
                self.workgroup.workgroup_name,
                self.agent_name,
                delivered_digest=self.delivered_operator_intent_digest,
                delivered_blocks=self.delivered_operator_intent_blocks,
                delivered_task_revision=self.delivered_operator_intent_task_revision,
                seen_note_blocks=self.delivered_operator_intent_seen_notes,
                conversation_key=self.observed_conversation_key,
                transcript_files=self.agent_runtime.conversation_files(),
            )

    def hydrate_operator_intent_delivery_if_needed(self) -> None:
        """Restore the exact pre-pause delivered `operator_intent.md` watermark for a saved conversation."""
        if (
            self.delivered_operator_intent_digest
            or has_pending_turn1_briefing(self)
            or not self.agent_runtime.has_saved_conversation()
        ):
            return
        restored = restore_operator_intent_delivery(
            self.base_workflow.session_directory,
            self.workgroup.workgroup_name,
            self.agent_name,
            intent_session_dir=self.resolve_operator_intent_session_dir(),
            conversation_key=self.observed_conversation_key,
            transcript_files=self.agent_runtime.conversation_files(),
        )
        if restored.digest:
            self.delivered_operator_intent_digest = restored.digest
            self.delivered_operator_intent_blocks = restored.delivered_blocks
            self.delivered_operator_intent_task_revision = restored.delivered_task_revision
            self.delivered_operator_intent_seen_notes = restored.seen_note_blocks

    def clear_prompt_observation_state(self) -> None:
        """Reset per-conversation prompt token, compaction, intent-delivery, and handoff watermarks."""
        self.last_observed_prompt_tokens = 0
        self.peak_prompt_tokens = 0
        self.observed_compaction_events = 0
        self.last_reanchored_compaction_events = 0
        self.observed_call_count = 0
        self.dispatched_step_turns = 0
        self.observed_conversation_key = ""
        self._turns_settled_in_window = 0
        self._last_principles_refresh_step = None
        self._turns_since_principles_refresh = 0
        self.compaction_detected_since_last_step = False
        self.last_dispatched_compaction_reanchor = False
        self.last_dispatched_handoff = False
        self.delivered_operator_intent_digest = ""
        self.last_dispatched_operator_intent_digest = ""
        self.delivered_operator_intent_blocks = ()
        self.last_dispatched_operator_intent_blocks = ()
        self.delivered_operator_intent_task_revision = 0
        self.last_dispatched_operator_intent_task_revision = 0
        self.delivered_operator_intent_seen_notes = ()
        self.last_dispatched_operator_intent_seen_notes = ()
        if not self.base_workflow.storage_abandoned:
            clear_operator_intent_delivery(
                self.base_workflow.session_directory,
                self.workgroup.workgroup_name,
                self.agent_name,
            )

    async def _try_rollback_first_lap_overlay_on_fault(
        self,
        *,
        hook_name: str,
        error: BaseException,
        dispatched_inbox_for_overflow: list[InboxMessage] | None = None,
    ) -> bool:
        """Roll back a freshly hot-switched `.workflow-switch` overlay in `<1ms` on a first-lap fault.

        Verifies the faulting node belongs to `active_overlay`, rolls back the overlay, restores
        any unconsumed inbox messages, refreshes the seat's system prompt, isolates a potentially
        contaminated conversation, and ensures the runtime is healthy so the outer driver re-renders
        the step cleanly against the rolled-back workflow templates.
        """
        if self.role_name in ("Coordinator", "Checker"):
            return False
        if self.base_workflow.shutting_down:
            return False
        if isinstance(
            error, (AgentQuotaExhaustedError, AgentKickedTurnError, AgentContextOverflowError)
        ):
            return False
        if is_closed_runtime_turn_race(
            error,
            self,
            workflow_stopping=self.base_workflow.shutting_down,
        ):
            return False
        if (
            self._pending_preempt_steer is not None
            and self._pending_preempt_steer[0] == self.turn_attempt_generation
        ):
            return False
        if not isinstance(error, (AgentStepSubmissionError, AgentNonRetryableTurnError)):
            typed_err, _ = classify_turn_error(
                self.get_full_name(),
                error,
                model_verified=self.ensure_model_verified_from_history(),
                configured_model=self.agent_runtime.agent_config.model,
                harness=self.agent_runtime.harness_name,
            )
            if isinstance(
                typed_err,
                (AgentQuotaExhaustedError, AgentKickedTurnError, AgentContextOverflowError),
            ) or is_preempt_interruption_error(typed_err):
                return False
            if not isinstance(typed_err, (AgentNonRetryableTurnError, AgentStepSubmissionError)):
                return False
        fault_nodes = tuple(self.resolved_active_work_node_ids())
        rolled_back = await self.base_workflow.try_rollback_active_overlay_on_first_lap_fault(
            hook_name=hook_name,
            error=error,
            fault_node_ids=fault_nodes,
        )
        if not rolled_back:
            return False
        if dispatched_inbox_for_overflow:
            self.restore_overflow_inbox(dispatched_inbox_for_overflow)
            dispatched_inbox_for_overflow.clear()
        self.step_tool_calls = None
        with suppress(OSError, ValueError, RuntimeError):
            self.refresh_system_prompt()
        had_substantive_work = await asyncio.to_thread(self.has_substantive_work_history)
        if had_substantive_work:
            with suppress(*TURN_RUNTIME_EXCEPTIONS):
                await self.reset_conversation()
            write_pending_turn1_briefing(
                self.base_workflow.workflow_runtime_directory,
                self.get_full_name(),
                kind="boundary",
                reason=hook_name,
                role=self.role_name,
                planned=False,
            )
        else:
            with suppress(*TURN_RUNTIME_EXCEPTIONS):
                await self.agent_runtime.discard_unsettled_conversation(rebind_entry_pane=True)
        self.clear_prompt_observation_state()
        if not self.agent_runtime.closed and not await self.agent_runtime.is_healthy():
            with suppress(*TURN_RUNTIME_EXCEPTIONS):
                await self.agent_runtime.reconnect(initial_state=AgentState.READY.value)
        if self.state in (AgentState.RUNNING, AgentState.FAILED):
            await self.set_state(AgentState.READY)
        return True

    async def refresh_tools_if_needed(self) -> bool:
        """Reconnect the live CLI in place when MCP tools, runtime config, or account profile changed."""
        self.agent_runtime.sync_profile_reload_if_needed()
        profile_reload_pending = self.agent_runtime.profile_reload_pending
        config_restart_pending = self.agent_runtime.config_restart_pending
        if (
            not self.pending_tool_refresh
            and not config_restart_pending
            and not profile_reload_pending
        ):
            return False
        if (
            self.state in (AgentState.RETIRED, AgentState.FAILED)
            or self.agent_runtime.closed
            or self.agent_runtime.dormant
        ):
            self.pending_tool_refresh = False
            if self.agent_runtime.dormant or self.agent_runtime.closed:
                self.agent_runtime.acknowledge_profile_reload()
            return False
        if self.agent_runtime.is_entry_pane:
            if not profile_reload_pending:
                self.pending_tool_refresh = False
                self.agent_runtime.config_restart_pending = False
                return False
            if self.agent_runtime.turn_active:
                return False
        if (
            config_restart_pending
            and not self.pending_tool_refresh
            and await self.agent_runtime.is_healthy()
        ):
            # Respect each runtime's own idle-boundary guard (`is_healthy()` checks no in-flight turn).
            return False
        self.pending_tool_refresh = False
        allow_fresh_idle = profile_reload_pending and not self.agent_runtime.turn_active
        if (
            not allow_fresh_idle
            and not self.agent_runtime.has_saved_conversation()
            and self.agent_runtime.last_prompt_accepted
        ):
            if profile_reload_pending:
                self.agent_runtime.acknowledge_profile_reload()
            return False
        with suppress(*TURN_RUNTIME_EXCEPTIONS):
            reconnected = await self.agent_runtime.reconnect(initial_state=self.state.value)
            if reconnected:
                self.agent_runtime.acknowledge_profile_reload()
                logger.info(
                    "{} reconnected in place to apply updated tools or runtime config while preserving conversation",
                    self.get_full_name(),
                )
            return reconnected
        return False

    def _holds_substantive_saved_conversation_fast(self) -> bool:
        """Return `True` in O(1) when this member already holds an active multi-turn conversation."""
        if not self.agent_runtime.has_saved_conversation():
            return False
        if self._turns_settled_in_window > 0 or self.observed_call_count > 0:
            return True
        if self.step_tool_calls is not None and (
            bool(self.step_tool_calls.successful_tools)
            or self.step_tool_calls.successful_mcp_calls_in_attempt > 0
        ):
            return True
        return self.base_workflow.member_tool_call_counts.get(self.get_full_name(), 0) > 0

    def needs_boundary_seat_account_switch(self) -> bool:
        """Return `True` when a deferred explicit UI/CLI seat assignment awaits a clean/new conversation."""
        runtime = self.agent_runtime
        if (
            runtime.closed
            or self.base_workflow.shutting_down
            or self.state in (AgentState.RETIRED, AgentState.FAILED)
        ):
            return False
        if self._holds_substantive_saved_conversation_fast():
            return False
        normalized = normalize_budget_harness_key(runtime.harness_name)
        if normalized not in ISOLATED_PROFILE_HARNESSES or runtime.session_auth_mode() == "api_key":
            return False
        model = runtime.model_selection()[0] or runtime.agent_config.model
        return has_pending_seat_assignment_switch(
            normalized,
            runtime.workflow_directory,
            self.workgroup.workgroup_name,
            self.agent_name,
            default_model=model,
        )

    async def apply_pending_seat_account_switch(self) -> bool:
        """Apply a deferred explicit seat-account switch only at a clean/new conversation boundary.

        Switching accounts mid-conversation while carrying a substantive `conversation_id` forces
        uncached full-prefix replay (`cr=0`), wiping KV cache and thought continuity. Explicit
        manual seat-pin switches therefore wait until the conversation resets or rotates cleanly,
        whereas live credential/token reloads (`has_pending_credential_reload()`) still apply
        immediately without being blocked.
        """
        runtime = self.agent_runtime
        if (
            runtime.closed
            or self.base_workflow.shutting_down
            or self.state in (AgentState.RETIRED, AgentState.FAILED)
        ):
            return False
        model = runtime.model_selection()[0] or runtime.agent_config.model
        pending_pin = has_pending_seat_assignment_switch(
            runtime.harness_name,
            runtime.workflow_directory,
            self.workgroup.workgroup_name,
            self.agent_name,
            default_model=model,
        )
        pending_cred_reload = runtime.has_pending_credential_reload()
        if not pending_pin and not pending_cred_reload:
            return False
        had_substantive_work = await asyncio.to_thread(self.has_substantive_work_history)
        can_apply_pin_switch = not (runtime.has_saved_conversation() and had_substantive_work)
        applied_pin = False
        if pending_pin and can_apply_pin_switch:
            await asyncio.to_thread(
                bind_member_session_oauth_lease,
                runtime.harness_name,
                runtime.workflow_directory,
                self.workgroup.workgroup_name,
                self.agent_name,
                default_model=model,
                allow_idle_ignition=True,
            )
            applied_pin = True
        elif not pending_cred_reload:
            return False
        purged_stub = False
        if not had_substantive_work:
            runtime.consume_missing_session_briefing_reason()
            clear_pending_turn1_briefing(
                self.base_workflow.workflow_runtime_directory,
                self.get_full_name(),
            )
            self.clear_prompt_observation_state()
            if runtime.has_saved_conversation() or bool(runtime.conversation_files()):
                await runtime.discard_unsettled_conversation(rebind_entry_pane=True)
                purged_stub = True
        changed = runtime.sync_profile_reload_if_needed() or applied_pin or purged_stub
        if runtime.profile_reload_pending:
            await self.refresh_tools_if_needed()
        if changed:
            self.base_workflow.publish_agent_states()
        return changed

    def build_store_recovery_handoff_briefing(self) -> Turn1Briefing:
        """Build a Class-1 four-dimensional `Turn1Briefing` when a relocated store lacks its `.db`."""
        verified: list[VerifiedFact] = []
        intent_file = self.base_workflow.shared_directory / "operator_intent.md"
        if intent_file.is_file():
            verified.append(
                VerifiedFact(
                    source=str(intent_file),
                    fact="Live task requirements and active user notes.",
                )
            )
        return Turn1Briefing(
            kind="boundary",
            clarified_stage_goal=(
                "Seamless Coordinator continuation after missing local store recovery. Use the "
                "verbatim chronological user prompts, recent visible dialogue window, and live "
                "session ledgers below as your authoritative state anchor."
            ),
            applicable_principles=(
                "Preserve exact user preferences and active conversation continuity without "
                "repeating already-answered setup questions.",
            ),
            verified_code_and_env_facts=tuple(verified),
            invariants_and_acceptance=(
                TURN1_DISK_VERIFICATION_CONTRACT,
                "Post one short natural sentence confirming the recovered window is ready.",
            ),
        )

    async def dispatch_pending_entry_handoff_if_needed(self) -> bool:
        """Anchor a freshly rebound live entry pane with its armed four-dimensional `Turn1Briefing`."""
        runtime = self.agent_runtime
        if (
            self._entry_handoff_in_flight
            or runtime.closed
            or self.base_workflow.shutting_down
            or self.state in (AgentState.RETIRED, AgentState.FAILED)
        ):
            return False
        if (
            missing_reason := runtime.consume_missing_session_briefing_reason()
        ) is not None and await asyncio.to_thread(self.has_substantive_work_history):
            self.clear_prompt_observation_state()
            write_pending_turn1_briefing(
                self.base_workflow.workflow_runtime_directory,
                self.get_full_name(),
                kind="boundary",
                reason=missing_reason,
                role=self.role_name,
                planned=True,
                briefing=self.build_store_recovery_handoff_briefing(),
            )
        if not has_pending_turn1_briefing(self):
            return False
        self._entry_handoff_in_flight = True
        try:
            await self.run_unstructured_turn(
                "Your Coordinator seat opened a fresh conversation window after local session "
                "store recovery. Read the Dimension-1 immediate shift heritage file (and "
                "Dimension-2 cumulative seat lineage file when multi-shift) listed at the top of "
                "your Turn-1 briefing in full via `read_file`, verify `shared/operator_intent.md` "
                "and any Coordinator register on disk, and post one short natural sentence "
                "letting the user know the window is ready.",
                step="coordinator_handoff",
            )
            self.base_workflow.publish_agent_states()
            return True
        finally:
            self._entry_handoff_in_flight = False

    async def close(self, *, retire: bool = True) -> None:
        """Retire, yield, or pause the agent, close its native runtime, and release its scheduler slot."""
        self.step_tool_calls = None
        fast = self.base_workflow.shutting_down
        pausing = fast and (
            self.base_workflow.pausing_on_shutdown or bool(self.base_workflow.stop_reason)
        )
        can_preserve_pane = (
            retire
            and not fast
            and not pausing
            and not self.agent_runtime.is_entry_pane
            and bool(self.agent_runtime.workspace_id)
        )
        preserve_retired_pane = can_preserve_pane and (
            bool(self.agent_runtime.conversation_files())
            or self.agent_runtime.has_saved_conversation()
            or bool(
                await asyncio.to_thread(
                    list_saved_member_transcript_files,
                    self.base_workflow.session_directory,
                    self.workgroup.workgroup_name,
                    self.agent_name,
                )
            )
        )
        async with AsyncExitStack() as cleanup:
            cleanup.push_async_callback(self.agent_scheduler.release, self)
            cleanup.callback(self.collect_undelivered_messages)
            cleanup.push_async_callback(
                self.agent_runtime.close,
                fast=fast,
                preserve_retired_pane=preserve_retired_pane,
            )
            if pausing:
                if self.state.value not in PRESERVED_PAUSE_MEMBER_STATES:
                    await self.set_state(AgentState.PAUSED)
            elif retire:
                self.state = AgentState.RETIRED
                self.base_workflow.publish_agent_states()
            else:
                self.state = self.idle_state

    # ------------------------------------------------------------------
    # Inbox mutations and step tool-call observation
    # ------------------------------------------------------------------

    def add_to_inbox(
        self,
        message: str,
        *,
        sender: "BaseAgent | str | None" = None,
        coalesce_key: str | None = None,
        recipient: str | None = None,
    ) -> None:
        """Append or coalesce a workflow/teammate notice without interrupting an active turn."""
        sender_label = self.sender_label(sender)
        clean_key = (
            coalesce_key.strip() if isinstance(coalesce_key, str) and coalesce_key.strip() else None
        )
        clean_recipient = (
            recipient.strip() if isinstance(recipient, str) and recipient.strip() else None
        )
        entry: InboxMessage
        if clean_key is not None:
            self.inbox = [
                existing for existing in self.inbox if existing.get("coalesce_key") != clean_key
            ]
            entry = {
                "sender": sender_label,
                "message": message,
                "coalesce_key": clean_key,
            }
        else:
            self.inbox = [
                existing
                for existing in self.inbox
                if not (
                    existing.get("sender") == sender_label
                    and existing.get("message") == message
                    and not existing.get("coalesce_key")
                )
            ]
            entry = {
                "sender": sender_label,
                "message": message,
            }
        if clean_recipient is not None:
            entry["recipient"] = clean_recipient
        self.inbox.append(entry)
        if len(self.inbox) > self.MAX_INBOX_MESSAGES:
            del self.inbox[: -self.MAX_INBOX_MESSAGES]
        self.on_inbox_message(sender=sender if isinstance(sender, BaseAgent) else None)

    def on_inbox_message(self, *, sender: "BaseAgent | None") -> None:
        """Hook invoked whenever a workflow or escalation notice is queued in `self.inbox`."""

    def clear_pending_inbox(self) -> None:
        """Discard the same unread notices that a checkpoint would save."""
        self.last_dispatched_inbox.clear()
        self.agent_runtime.clear_steers()
        self.inbox.clear()

    def collect_undelivered_messages(self, *, turn_settled: bool = False) -> None:
        """Move unresolved notices back to the inbox and clear pending handoff on clean settlement."""
        if self.agent_runtime.has_pending_prompt:
            return
        accepted = self.agent_runtime.last_prompt_accepted
        if not accepted and self.last_dispatched_compaction_reanchor:
            self.compaction_detected_since_last_step = True
        if turn_settled:
            if accepted:
                self._commit_delivered_operator_intent()
            self.last_dispatched_operator_intent_digest = ""
            self.last_dispatched_operator_intent_blocks = ()
            self.last_dispatched_operator_intent_task_revision = 0
            self.last_dispatched_operator_intent_seen_notes = ()
            if accepted and self.last_dispatched_handoff and self.pending_kick is None:
                clear_pending_turn1_briefing(
                    self.base_workflow.workflow_runtime_directory,
                    self.get_full_name(),
                )
            self.last_dispatched_handoff = False
        elif not accepted:
            self.last_dispatched_operator_intent_digest = ""
            self.last_dispatched_operator_intent_blocks = ()
            self.last_dispatched_operator_intent_task_revision = 0
            self.last_dispatched_operator_intent_seen_notes = ()
        self.last_dispatched_compaction_reanchor = False
        pending = self.pending_inbox()
        self.clear_pending_inbox()
        self.inbox = pending

    def take_inbox(self) -> list[InboxMessage]:
        """Atomically drain and return all currently queued inbox notices."""
        pending, self.inbox = self.inbox, []
        return pending

    def tool_submission_status(
        self,
        *,
        max_attempts: int,
        current_workspace_sig: str = "",
        current_non_mcp_tools: int | None = None,
    ) -> ToolSubmissionStatus:
        """Evaluate and latch the tool-submission outcome after a native turn settles.

        Resets `calls.idle_attempts` (up to `MAX_PROGRESS_CONTINUATION_GRANTS`) whenever an
        attempt executed real native/MCP tool work or modified active workspace files relative to
        its baseline without leaving an unrecovered trailing `ToolError`. An `unrecovered_tool_error`
        clears only when a subsequent MCP call succeeds or when native tool calls or workspace
        files advance strictly past the snapshot captured at the moment that error occurred.
        """
        calls = self.step_tool_calls
        if calls is None:
            raise RuntimeError("The settled step did not declare its expected tool calls.")
        if calls.outcome is None or calls.outcome == "interrupted":
            if calls.is_step_complete():
                calls.outcome = "submitted"
            else:
                same_or_fresh_conv = (
                    not calls.attempt_baseline_conversation
                    or not self.observed_conversation_key
                    or self.observed_conversation_key == calls.attempt_baseline_conversation
                )
                baseline_calls = calls.attempt_baseline_calls if same_or_fresh_conv else 0
                call_delta = max(0, self.observed_call_count - baseline_calls)
                current_member_tools = max(
                    0,
                    self.base_workflow.member_tool_call_counts.get(self.get_full_name(), 0),
                )
                member_tool_delta = max(
                    0,
                    current_member_tools - calls.attempt_baseline_member_tools,
                )
                resolved_non_mcp = (
                    current_member_tools
                    if current_non_mcp_tools is None
                    else max(0, current_non_mcp_tools)
                )
                mcp_progress = (
                    calls.successful_mcp_calls_in_attempt > 0
                    or len(calls.successful_tools) > calls.attempt_baseline_tools
                )
                workspace_changed = bool(
                    calls.attempt_baseline_workspace_sig
                    and current_workspace_sig
                    and current_workspace_sig != calls.attempt_baseline_workspace_sig
                )
                if calls.unrecovered_tool_error is not None:
                    post_error_native_tools = resolved_non_mcp > calls.error_snapshot_non_mcp_tools
                    post_error_workspace_changed = bool(
                        calls.error_snapshot_workspace_sig
                        and current_workspace_sig
                        and current_workspace_sig != calls.error_snapshot_workspace_sig
                    )
                    if post_error_native_tools or post_error_workspace_changed:
                        calls.unrecovered_tool_error = None
                made_tool_progress = (
                    max_attempts >= 2
                    and calls.unrecovered_tool_error is None
                    and (
                        call_delta >= 2
                        or member_tool_delta >= 1
                        or mcp_progress
                        or workspace_changed
                    )
                )
                if (
                    made_tool_progress
                    and calls.continuation_grants < MAX_PROGRESS_CONTINUATION_GRANTS
                ):
                    calls.continuation_grants += 1
                    calls.idle_attempts = 0
                    calls.outcome = "not_submitted"
                elif calls.idle_attempts >= max_attempts:
                    calls.outcome = "exceed_limit_try"
                else:
                    calls.outcome = "not_submitted"
        return calls.outcome

    def _build_interactive_compaction_reanchor_payload(self) -> str:
        """Assemble uncapped 4D re-anchor context (`operator_intent.md`, heritage, register) for interactive `Coordinator`."""
        intent_session_dir = self.resolve_operator_intent_session_dir()
        _, current_digest, _, full_intent_text = read_operator_intent_snapshot(intent_session_dir)
        intent_block = ""
        if current_digest:
            from forersi.workflow_runtimes.exploration_pool import task_state

            intent_block, _ = format_operator_intent_context_block(intent_session_dir)
            current_task_rev, _ = task_state.read_latest_task_revision_with_number(
                intent_session_dir
            )
            self.last_dispatched_operator_intent_digest = current_digest
            self.last_dispatched_operator_intent_blocks = read_operator_intent_block_signatures(
                full_intent_text
            )
            self.last_dispatched_operator_intent_task_revision = current_task_rev
            self.last_dispatched_operator_intent_seen_notes = (
                read_operator_intent_note_signatures(full_intent_text)
            )
            self._commit_delivered_operator_intent()
        compaction_note = build_agent_compaction_note(self).strip()
        reg_text = ""
        reg_path = self.persistent_register_path()
        if reg_path is not None and reg_path.is_file():
            with suppress(OSError, UnicodeDecodeError):
                reg_text = reg_path.read_text(encoding="utf-8", errors="replace").strip()
        return "\n\n".join(part for part in (intent_block, compaction_note, reg_text) if part)

    def observe_tool_submission(self, tool: AgentTool) -> AgentTool:
        """Wrap `tool` to record accepted submissions and `ToolError` rejections per step attempt."""
        from mcp.server.mcpserver.exceptions import ToolError

        @wraps(tool)
        async def observed(*args: object, **kwargs: object) -> dict[str, object]:
            # Bind to the step active when the call began so late completions never leak across steps.
            step_tool_calls = self.active_step_calls
            self.base_workflow.set_harness_auth_required(self.agent_runtime.harness_name, False)
            try:
                result = await tool(*args, **kwargs)
            except ToolError as error:
                logger.warning(
                    "{agent} tool {tool} rejected (step={step}, attempt={attempt}): {error}",
                    agent=self.get_full_name(),
                    tool=tool.__name__,
                    step=step_tool_calls.expected.step if step_tool_calls else "unscoped",
                    attempt=step_tool_calls.attempt_number if step_tool_calls else "-",
                    error=error,
                )
                if step_tool_calls is not None and step_tool_calls.outcome is None:
                    err_non_mcp, err_ws_sig = await asyncio.to_thread(
                        self._capture_tool_error_progress_snapshot
                    )
                    err_pair = (tool.__name__, str(error))
                    step_tool_calls.tool_errors.append(err_pair)
                    step_tool_calls.unrecovered_tool_error = err_pair
                    step_tool_calls.error_snapshot_non_mcp_tools = err_non_mcp
                    step_tool_calls.error_snapshot_workspace_sig = err_ws_sig
                raise
            except Exception as error:
                detail = f"{tool.__name__}: {type(error).__name__}: {error}"
                self.last_unexpected_tool_error = detail
                if step_tool_calls is not None and step_tool_calls.outcome is None:
                    err_non_mcp, err_ws_sig = await asyncio.to_thread(
                        self._capture_tool_error_progress_snapshot
                    )
                    err_pair = (tool.__name__, detail)
                    step_tool_calls.tool_errors.append(err_pair)
                    step_tool_calls.unrecovered_tool_error = err_pair
                    step_tool_calls.error_snapshot_non_mcp_tools = err_non_mcp
                    step_tool_calls.error_snapshot_workspace_sig = err_ws_sig
                raise
            finally:
                self.sync_turn_active_work_bindings()
            if step_tool_calls is not None and step_tool_calls.outcome is None:
                step_tool_calls.successful_mcp_calls_in_attempt += 1
                step_tool_calls.unrecovered_tool_error = None
            if (
                step_tool_calls is not None
                and step_tool_calls.outcome is None
                and tool.__name__ in step_tool_calls.expected.tools
            ):
                step_tool_calls.successful_tools.add(tool.__name__)
                if step_tool_calls.is_step_complete():
                    self.agent_runtime.notify_step_completed()
                logger.info(
                    "{agent} submitted tool {tool} (step={step}, attempt={attempt})",
                    agent=self.get_full_name(),
                    tool=tool.__name__,
                    step=step_tool_calls.expected.step,
                    attempt=step_tool_calls.attempt_number,
                )
            folded_result = fold_oversized_mcp_result(
                result,
                log_directory=self.agent_runtime.tool_output_spill_directory(),
                tool_name=tool.__name__,
            )
            if (
                self.agent_runtime.operator_chat_owned
                and isinstance(folded_result, dict)
                and tool.__name__ != "rotate_coordinator_session"
            ):
                with suppress(OSError, ValueError, sqlite3.Error):
                    self.base_workflow.record_member_turn_usage(self)
                if (
                    self.consume_compaction_notice()
                    or self.observed_compaction_events > self.last_reanchored_compaction_events
                ):
                    self.last_reanchored_compaction_events = self.observed_compaction_events
                    with suppress(OSError, sqlite3.Error, ValueError):
                        await asyncio.to_thread(refresh_seat_live_heritage, self)
                    reanchor_payload = await asyncio.to_thread(
                        self._build_interactive_compaction_reanchor_payload
                    )
                    if reanchor_payload:
                        folded_result = {
                            **folded_result,
                            "context_reanchor_notice": reanchor_payload,
                        }
                rotation_reason = self.evaluate_window_lifecycle_decision().reason
                if rotation_reason is not None and not getattr(
                    self, "operator_rotation_requested", False
                ):
                    folded_result = {
                        **folded_result,
                        "context_rotation_notice": (
                            f"Heads-up ({rotation_reason}): your Coordinator conversation has "
                            "reached the post-2-compaction 55% context watermark. After answering "
                            "the user's current request, ask naturally in one plain sentence "
                            "whether they would like to refresh the Coordinator conversation now "
                            "(preserving all verbatim user prompts, recent visible dialogue, and "
                            "live ledgers), and call `rotate_coordinator_session` once they agree."
                        ),
                    }
            return folded_result

        return observed

    def log_step_attempt(
        self,
        expected: ExpectedToolCalls,
        *,
        status: ToolSubmissionStatus,
        limit: int,
        attempt_elapsed: float,
        total_elapsed: float,
    ) -> None:
        """Emit structured completion or retry diagnostics after a step turn settles."""
        calls = self.step_tool_calls
        assert calls is not None
        if status == "submitted":
            logger.info(
                "{agent} completed step {step} in {attempts}/{limit} attempt(s) ({elapsed:.1f}s)",
                agent=self.get_full_name(),
                step=expected.step,
                attempts=calls.attempt_number,
                limit=limit,
                elapsed=total_elapsed,
            )
            return
        submitted = ", ".join(sorted(calls.successful_tools)) or "none"
        errors = "; ".join(f"{name}: {msg}" for name, msg in calls.tool_errors) or "none"
        logger.warning(
            "{agent} step {step} {status} (attempt {attempt}, idle {idle}/{limit}, expected={expected}, "
            "submitted={submitted}, attempt_elapsed={attempt_elapsed:.1f}s, total_elapsed={total_elapsed:.1f}s, "
            "tool_errors={errors})",
            agent=self.get_full_name(),
            step=expected.step,
            status=status,
            attempt=calls.attempt_number,
            idle=calls.idle_attempts,
            limit=limit,
            expected=", ".join(sorted(expected.tools)),
            submitted=submitted,
            attempt_elapsed=attempt_elapsed,
            total_elapsed=total_elapsed,
            errors=errors,
        )
