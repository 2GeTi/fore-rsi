# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Base agent role state machine managing step-scoped MCP submissions, turn lifecycles, and peer mail.

Owns `AgentState` and `BaseAgent`'s foreground turn loop, step-tool observation, active-work
spans, inbox queueing, and out-of-band `preempt_and_steer` / `kick_and_respawn` control plane.
Delegates 4D prompt anchoring, intent deduplication, compaction re-anchors, and skill/knowledge
slice projection to `handoffs/turn_anchoring.py`, and turn fault recovery / in-place OAuth
failover to `handoffs/turn_recovery.py`.

Lock and turn control-plane invariants:
    foreground_turn_lock : serializes `request_submission` / `run_unstructured_turn`
    preempt_lock         : strictly independent of `foreground_turn_lock` so out-of-band
                           `preempt_and_steer`, `kick_and_respawn`, and timeout abort never deadlock
    turn_attempt_generation : monotonically incremented per locked turn; stale preempt/kick
                              targets are ignored before touching a newer turn
"""

from __future__ import annotations

import asyncio
import difflib
import hashlib
import inspect
import sqlite3
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator, Sequence
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager, suppress
from dataclasses import replace
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, overload

from loguru import logger
from pydantic import BaseModel

from forersi.agent_runtimes import AgentTool, create_agent_runtime
from forersi.agent_runtimes.account_profiles import (
    ISOLATED_PROFILE_HARNESSES,
    bind_member_session_oauth_lease,
    has_pending_seat_assignment_switch,
    release_session_seat_lease,
    touch_session_seat_lease,
)
from forersi.agent_runtimes.lifecycle.cache_lifecycle import (
    WindowLifecycleDecision,
    evaluate_window_lifecycle,
)
from forersi.agent_runtimes.pane_state import (
    PRESERVED_PAUSE_MEMBER_STATES,
    MessageDeliveryMode,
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
from forersi.config import AgentConfig, WorkspacePermission
from forersi.workflow_runtimes.exploration_pool.task_state import normalize_budget_harness_key
from forersi.workflow_runtimes.handoffs.briefing import (
    TURN1_DISK_VERIFICATION_CONTRACT,
    KickDirective,
    Turn1Briefing,
    VerifiedFact,
    clear_pending_turn1_briefing,
    has_pending_turn1_briefing,
    observe_agent_prompt_tokens,
    write_pending_turn1_briefing,
)
from forersi.workflow_runtimes.handoffs.history import persist_rotation_seat_heritage
from forersi.workflow_runtimes.handoffs.register import (
    archive_and_clear_seat_scratchpad,
    clear_operator_intent_delivery,
    restore_operator_intent_delivery,
    working_register_path,
)
from forersi.workflow_runtimes.handoffs.turn_anchoring import (
    TurnDispatchAnchorSnapshot,
    apply_interactive_tool_result_anchors,
    build_seat_prompt_knowledge_context,
    commit_delivered_operator_intent,
    compose_anchored_turn_prompt,
    maybe_steer_inflight_compaction_or_watermark,
    prepare_queued_turn_dispatch,
    resolve_mounted_knowledge_slices,
    resolve_mounted_skills,
    rollback_queued_turn_dispatch,
)
from forersi.workflow_runtimes.handoffs.turn_errors import (
    TURN_RUNTIME_EXCEPTIONS,
    AgentKickedTurnError,
    AgentStepSubmissionError,
    AgentTransientTurnError,
    archive_and_reset_git_workspace,
    snapshot_git_workspace_patch,
)
from forersi.workflow_runtimes.handoffs.turn_recovery import (
    TurnAttemptLoopState,
    TurnWallClockTimeoutError,
    handle_submission_turn_error,
    try_rollback_first_lap_overlay_on_fault,
    try_self_heal_local_submission_fault,
    try_switch_quota_exhausted_account_in_place,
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
    format_direct_speaker_note,
    send_team_message,
    step_model_tool_name,
)
from forersi.workflow_runtimes.types import AgentState, RoleActivityKind

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow
    from forersi.workflow_runtimes.handoffs.turn_errors import AgentQuotaExhaustedError
    from forersi.workflow_runtimes.knowledge.resolver import SnapshottedKnowledge
    from forersi.workflow_runtimes.knowledge.skills import SnapshottedSkill
    from forersi.workflow_runtimes.knowledge.store import KnowledgeStore
    from forersi.workflow_runtimes.workgroup import Workgroup

__all__ = [
    "AgentState",
    "BaseAgent",
    "ExpectedToolCalls",
]


class BaseAgent:
    """Base class for workflow agent roles backed by a native CLI runtime (`AgentRuntime`).

    Subclasses set `role_name`, declare typed step schemas in `step_models` (consumed via `ask()`)
    or bind multi-call MCP tools with `register_agent_tool`, assign `self.system_prompt` in
    `__init__`, and drive turns natively through `AgentRuntime`.
    """

    role_name: ClassVar[str]
    activity_kind: ClassVar[RoleActivityKind] = "working"
    workspace_permission: ClassVar[WorkspacePermission] = "read_write"
    operator_chat_owned: ClassVar[bool] = False
    mounts_session_skills: ClassVar[bool] = True
    mounts_session_knowledge: ClassVar[bool] = True
    allows_team_messaging: ClassVar[bool] = True
    turn_timeout_seconds: ClassVar[float | None] = None
    turn_timeout_retry_limit: ClassVar[int] = 1
    turn_soft_wrapup_ratio: ClassVar[float | None] = None
    step_models: ClassVar[tuple[type[BaseModel], ...]] = ()
    system_template_dir: ClassVar[str | None] = None
    TURN_WAIT_LOG_INTERVAL_SECONDS: ClassVar[float] = 300.0
    INFLIGHT_USAGE_REFRESH_SECONDS: ClassVar[float] = 2.0
    INFLIGHT_LEASE_HEARTBEAT_SECONDS: ClassVar[float] = 300.0
    TRANSIENT_TURN_RETRY_LIMIT: ClassVar[int] = 4
    CREDENTIAL_RECOVERY_RETRY_LIMIT: ClassVar[int] = 8
    SAME_PROFILE_CREDENTIAL_RELOAD_LIMIT: ClassVar[int] = 2
    CREDENTIAL_RECOVERY_BACKOFF_BASE_SECONDS: ClassVar[float] = 1.0
    CREDENTIAL_RECOVERY_BACKOFF_MAX_SECONDS: ClassVar[float] = 30.0
    CONTEXT_OVERFLOW_RECOVERY_LIMIT: ClassVar[int] = 2
    MAX_TRANSIENT_BACKOFF_SECONDS: ClassVar[float] = 45.0
    MAX_INBOX_MESSAGES: ClassVar[int] = 16
    MAX_DRAINED_INBOX_BYTES: ClassVar[int] = 8192
    POST_COMPLETION_SETTLE_GRACE_SECONDS: ClassVar[float] = 60.0

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: BaseWorkflow,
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
        self._frozen_system_prompt_baseline: str | None = None
        self._pending_system_prompt_delta: str | None = None
        self._pending_system_prompt_digest: str = ""
        self.last_dispatched_system_prompt_digest: str = ""
        self._delivered_system_prompt_digest: str = ""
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
        self.turns_settled_in_window: int = 0
        self.last_principles_refresh_step: str | None = None
        self.turns_since_principles_refresh: int = 0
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
        self.pending_preempt_steer: tuple[int, str, str] | None = None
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
        effective_agent_config = (
            replace(agent_config, workspace_permission=self.workspace_permission)
            if agent_config.workspace_permission != self.workspace_permission
            else agent_config
        )
        self.agent_runtime = create_agent_runtime(
            effective_agent_config,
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
    # Read-only role queries, state properties, and seat projections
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
    def sender_label(sender: BaseAgent | str | None) -> str:
        """Use the same address for immediately queued and deferred notices."""
        if isinstance(sender, BaseAgent):
            return sender.get_full_name()
        return sender if sender is not None else "workflow"

    def extra_accessible_directories(self) -> tuple[Path, ...]:
        """Return additional host directories this role may read/write outside `session_directory`."""
        return self.base_workflow.workflow_accessible_directories()

    def mounted_skills(self) -> tuple[SnapshottedSkill, ...]:
        """Return session skills mounted onto this member (empty when disabled or `['none']`)."""
        requested = (
            self.agent_runtime.agent_config.skills
            if hasattr(self, "agent_runtime")
            else self._allocated_skill_names
        )
        return resolve_mounted_skills(self, requested_names=requested)

    def mounted_skill_directories(self) -> tuple[Path, ...]:
        """Return physical `<session>/runtime/skills/skills/<slug>` directories mounted onto this member."""
        return tuple(skill.directory for skill in self.mounted_skills())

    def mounted_knowledge_slices(
        self,
    ) -> tuple[tuple[SnapshottedKnowledge, str | None, Path], ...]:
        """Return `(snapshotted_pkg, subtopic, focus_directory)` slices mounted onto this member."""
        requested = (
            self.agent_runtime.agent_config.knowledge
            if hasattr(self, "agent_runtime")
            else self._allocated_knowledge_names
        )
        return resolve_mounted_knowledge_slices(self, requested_specs=requested)

    def mounted_knowledge(self) -> tuple[SnapshottedKnowledge, ...]:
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

    def seat_prompt_knowledge_context(self, base_store: KnowledgeStore) -> dict[str, Any]:
        """Build per-seat `knowledge_store`, `mounted_knowledge`, and `mounted_knowledge_slices` variables."""
        requested = (
            self.agent_runtime.agent_config.knowledge
            if hasattr(self, "agent_runtime")
            else self._allocated_knowledge_names
        )
        return build_seat_prompt_knowledge_context(self, base_store, requested_specs=requested)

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

    def is_knowledge_review_usage(self) -> bool:
        """Return `True` when tokens consumed in the active turn belong to knowledge blind review."""
        return False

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
        """Return why this non-blind seat should re-read on-disk principles before acting, or `None`."""
        if self.role_name == "Checker":
            return None
        if self.compaction_reanchor_due:
            return "compaction"
        if self.turns_settled_in_window <= 0:
            return None
        clean_step = (step_name or self.active_step_name or "").strip()
        if (
            clean_step
            and self.last_principles_refresh_step
            and clean_step != self.last_principles_refresh_step
        ):
            return "stage_transition"
        if self.turns_since_principles_refresh >= max(1, periodic_turn_stride):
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

    def has_substantive_work_history(self) -> bool:
        """Return `True` when this member has executed tools, settled turns, or produced replies."""
        if self.turns_settled_in_window > 0 or self.observed_call_count > 0:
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

    def evaluate_window_lifecycle_decision(self) -> WindowLifecycleDecision:
        """Evaluate vendor-aware and empirically calibrated KV-cache retention vs. lean recycling."""
        rt = self.agent_runtime
        self.base_workflow.usage_ledger.ensure_endpoint_cache_samples_hydrated()
        if (
            self.last_observed_prompt_tokens == 0
            and self.observed_compaction_events == 0
            and self.observed_call_count == 0
            and rt.has_saved_conversation()
        ):
            self.base_workflow.hydrate_member_prompt_trace(self)
        profile = rt.vendor_cache_profile()
        return evaluate_window_lifecycle(
            profile=profile,
            samples=rt.cache_gap_samples(profile=profile),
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

    def _holds_substantive_saved_conversation_fast(self) -> bool:
        """Return `True` in O(1) when this member already holds an active multi-turn conversation."""
        if not self.agent_runtime.has_saved_conversation():
            return False
        if self.turns_settled_in_window > 0 or self.observed_call_count > 0:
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
                    +-- quota / auth exhausted     --> in-place failover or `AgentQuotaExhaustedError`
                    +-- transient network / stream --> accept if already submitted; else recover via
                    |                                  `handoffs.turn_recovery.handle_submission_turn_error`
                    +-- settled normally           --> check `tool_submission_status()`
                        +-- "submitted"            --> return True
                        +-- "not_submitted"        --> switch to `retry_prompt` (if given) --> next attempt
                        +-- "exceed_limit_try"     --> first-lap overlay rollback or local self-heal, else False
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
        loop_state = TurnAttemptLoopState(
            effective_limit=limit,
            active_prompt=prompt,
            settled_prompt_after_turn=prompt,
        )
        status: ToolSubmissionStatus = "not_submitted"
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
                    self.active_step_name = step_label
                    attempt_started = time.monotonic()
                    had_saved_conversation = self.agent_runtime.has_saved_conversation()
                    try:
                        (
                            loop_state.sent_this_attempt,
                            turn_started_epoch,
                            turn_profile,
                        ) = await self.run_single_turn_attempt(
                            loop_state.active_prompt,
                            active_generation=active_generation,
                            sent_this_attempt=loop_state.sent_this_attempt,
                            turn_started_epoch=turn_started_epoch,
                            turn_profile=turn_profile,
                            dispatched_inbox_for_overflow=loop_state.dispatched_inbox_for_overflow,
                            expected_tool_calls=expected,
                            completion_check=is_step_complete,
                            turn_timeout_seconds=turn_timeout_seconds,
                        )
                        loop_state.prompt_accepted = True
                        if expected is None:
                            return True
                    except AgentKickedTurnError:
                        if self.state == AgentState.RUNNING:
                            await self.set_state(self.idle_state)
                        raise
                    except TURN_RUNTIME_EXCEPTIONS as error:
                        loop_state.sent_this_attempt = (
                            loop_state.sent_this_attempt or self._last_attempt_dispatched
                        )
                        await self.raise_if_turn_kicked(active_generation, cause=error)
                        if await try_rollback_first_lap_overlay_on_fault(
                            self,
                            hook_name=f"first_lap_turn_fault:{step_label}",
                            error=error,
                            dispatched_inbox_for_overflow=loop_state.dispatched_inbox_for_overflow,
                        ):
                            raise AgentTransientTurnError(
                                f"{self.get_full_name()} rolled back first-lap `.workflow-switch` "
                                f"overlay after `{step_label}` fault; re-rendering step prompt on "
                                "stable workflow."
                            ) from error
                        already_completed = await handle_submission_turn_error(
                            self,
                            error,
                            initial_prompt=prompt,
                            loop_state=loop_state,
                            expected=expected,
                            step_label=step_label,
                            is_step_complete=is_step_complete,
                            post_turn_check=post_turn_check,
                            had_saved_conversation=had_saved_conversation,
                            active_generation=active_generation,
                        )
                        await self.raise_if_turn_kicked(active_generation, cause=error)
                        if already_completed:
                            loop_state.reset_turn_recovery_counters()
                            if expected is not None:
                                self.log_step_attempt(
                                    expected,
                                    status="submitted",
                                    limit=loop_state.effective_limit,
                                    attempt_elapsed=time.monotonic() - attempt_started,
                                    total_elapsed=time.monotonic() - started,
                                )
                            return True
                        continue

                    loop_state.reset_turn_recovery_counters()
                    loop_state.sent_this_attempt = False
                    live_non_mcp_tools = await self.refresh_turn_usage_and_tool_counts()
                    current_ws_sig = await asyncio.to_thread(
                        self.active_workspace_progress_signature
                    )
                    if post_turn_check is not None:
                        await post_turn_check()
                    status = self.tool_submission_status(
                        max_attempts=loop_state.effective_limit,
                        current_workspace_sig=current_ws_sig,
                        current_non_mcp_tools=live_non_mcp_tools,
                    )
                    self.log_step_attempt(
                        expected,
                        status=status,
                        limit=loop_state.effective_limit,
                        attempt_elapsed=time.monotonic() - attempt_started,
                        total_elapsed=time.monotonic() - started,
                    )
                    if status == "not_submitted":
                        next_prompt = self._resolve_next_retry_prompt(expected, retry_prompt)
                        loop_state.settled_prompt_after_turn = next_prompt
                        loop_state.prompt_accepted = False
                        loop_state.active_prompt = next_prompt
                    elif (
                        status == "exceed_limit_try"
                        and await try_rollback_first_lap_overlay_on_fault(
                            self,
                            hook_name=f"first_lap_missing_submission:{expected.step}",
                            error=AgentStepSubmissionError(
                                f"{self.get_full_name()} failed first-lap submission in `{expected.step}`.",
                                agent=self,
                                step=expected.step,
                            ),
                            dispatched_inbox_for_overflow=loop_state.dispatched_inbox_for_overflow,
                        )
                    ):
                        raise AgentTransientTurnError(
                            f"{self.get_full_name()} rolled back first-lap `.workflow-switch` "
                            f"overlay after `{expected.step}` missed submission; re-rendering step "
                            "prompt on stable workflow."
                        )
                    elif (
                        status == "exceed_limit_try"
                        and await try_self_heal_local_submission_fault(
                            self,
                            reason=f"missing_step_submission:{expected.step}",
                            recoveries=loop_state.local_self_heals,
                            step=expected.step,
                        )
                    ):
                        await self.raise_if_turn_kicked(active_generation)
                        loop_state.local_self_heals += 1
                        loop_state.effective_limit = limit
                        self.step_tool_calls = None
                        status = "not_submitted"
                        loop_state.prompt_accepted = False
                        loop_state.active_prompt = prompt
                        loop_state.settled_prompt_after_turn = prompt
                    await self.raise_if_turn_kicked(active_generation)
                await self.raise_if_turn_kicked(active_generation)
                return status == "submitted"
        finally:
            await self.finalize_foreground_turn(step_label, active_generation, expected=expected)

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
            self.pending_preempt_steer is not None
            and self.pending_preempt_steer[0] == active_generation
        ):
            self.pending_preempt_steer = None
        await self.raise_if_turn_kicked(active_generation)
        dispatched_inbox_for_overflow.clear()
        self.model_verified = True
        self.turns_settled_in_window += 1
        self.turns_since_principles_refresh += 1
        if self.active_step_name and not self.last_principles_refresh_step:
            self.last_principles_refresh_step = self.active_step_name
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
        sender: BaseAgent | str | None = None,
        expected_tool_calls: ExpectedToolCalls | None = None,
        completion_check: Callable[[], bool] | None = None,
    ) -> bool:
        """Anchor `message`, arm `expected_tool_calls`, and dispatch with atomic `BaseException` rollback.

        Delivery flow:
            steer --> completed step? return False so caller can queue the original notice
            queue --> resolve deferred post-submission quota --> wait_for_operator_turn()
                  --> arm `StepToolCalls` --> drain inbox --> `prepare_queued_turn_dispatch(...)`
                  --> `agent_runtime.send_message(mode="queue" | "steer")`
                      +-- BaseException --> rollback `step_tool_calls`, anchor snapshot, and inbox --> raise
                      +-- accepted      --> `set_state(RUNNING)`
        """
        if mode == "queue":
            if self.post_submission_quota_error is not None:
                pending_quota_error = self.post_submission_quota_error
                self.post_submission_quota_error = None
                if not await self.agent_runtime.try_reload_mid_turn_credentials() and not (
                    await try_switch_quota_exhausted_account_in_place(
                        self, str(pending_quota_error)
                    )
                ):
                    await self.set_state(AgentState.QUOTA_EXHAUSTED)
                    raise pending_quota_error
                self.base_workflow.set_harness_auth_required(self.agent_runtime.harness_name, False)
            self.sync_accessible_directories()
            if not self.agent_runtime.has_saved_conversation():
                self.sync_fresh_conversation_system_prompt()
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
        await self._arm_step_tool_calls(
            mode=mode,
            previous_step_tool_calls=previous_step_tool_calls,
            expected_tool_calls=expected_tool_calls,
            completion_check=completion_check,
        )

        pending = self.take_inbox() if mode == "queue" else []
        resolved_sender = self.sender_label(sender)
        previous_turns_since_principles_refresh = self.turns_since_principles_refresh
        previous_last_principles_refresh_step = self.last_principles_refresh_step
        anchor_snapshot: TurnDispatchAnchorSnapshot | None = None
        try:
            if mode == "queue":
                prepared = await prepare_queued_turn_dispatch(
                    self,
                    message,
                    pending_inbox=pending,
                    resolved_sender=resolved_sender,
                )
                composed = prepared.composed_message
                attribution_sender = prepared.attribution_sender
                anchor_snapshot = prepared.snapshot
            else:
                composed = compose_anchored_turn_prompt(self, message)
                attribution_sender = resolved_sender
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
            # Restore step tracking, anchor watermarks, and unsent inbox items ahead of newer arrivals.
            self.step_tool_calls = previous_step_tool_calls
            if mode == "queue":
                if anchor_snapshot is not None:
                    rollback_queued_turn_dispatch(self, anchor_snapshot)
            else:
                self.turns_since_principles_refresh = previous_turns_since_principles_refresh
                self.last_principles_refresh_step = previous_last_principles_refresh_step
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
        """Persist a per-event diagnostic file in a worker thread when a turn hits wall-clock timeout.

        Must remain thread-safe and avoid updating shared latest pointers or touching event-loop
        primitives directly; return the persisted diagnostic path (if any) so
        `on_turn_timeout_diagnostic_recorded` publishes shared pointers and runs event-loop
        notifications only after confirming the step did not commit at the boundary.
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
        """Event-loop callback invoked after `record_turn_timeout_diagnostic` confirms a real timeout."""
        _ = step, elapsed_seconds, timeout_seconds, diagnostic_path

    async def wait_for_settle(self, *, timeout_seconds: float | None = None) -> None:
        """Wait for the active native turn to complete, cancelling all companion tasks in `finally`.

        Companion task lifecycle:
            spawn watcher + linger_settler + usage_refresher (+ optional soft_wrapup_task)
              --> await agent_runtime.wait_for_settle() (inside asyncio.timeout when configured)
                  +-- expired --> persist diagnostic in thread --> raise TurnWallClockTimeoutError
            finally:
              --> cancel & await every companion task (suppressing CancelledError)
              --> if timed_out: _abort_timed_out_turn() under `preempt_lock`
              --> strip unsent soft-wrapup steer & `collect_undelivered_messages(turn_settled=...)`
        """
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
            calls = self.active_step_calls
            if (
                self.base_workflow.shutting_down
                or self.agent_runtime.closed
                or self.agent_runtime.step_completed
                or (calls is not None and calls.is_step_complete())
                or self.state != AgentState.RUNNING
            ):
                return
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
        async def extend_deadline_on_step_completion(turn_deadline: asyncio.Timeout) -> None:
            await self.agent_runtime.step_completed_event.wait()
            if not self.agent_runtime.step_completed:
                return
            with suppress(RuntimeError):
                current_when = turn_deadline.when()
                grace_when = (
                    asyncio.get_running_loop().time() + self.POST_COMPLETION_SETTLE_GRACE_SECONDS
                )
                if current_when is not None and grace_when > current_when:
                    turn_deadline.reschedule(grace_when)

        def is_step_committed() -> bool:
            calls = self.active_step_calls
            return self.agent_runtime.step_completed or (
                calls is not None and calls.is_step_complete()
            )

        settled_cleanly = False
        timed_out = False
        completed_after_deadline = False
        deadline_step_label = ""
        deadline_elapsed = 0.0
        try:
            if effective_timeout is not None and effective_timeout > 0:
                try:
                    async with asyncio.timeout(effective_timeout) as turn_deadline:
                        deadline_extender = asyncio.create_task(
                            extend_deadline_on_step_completion(turn_deadline)
                        )
                        try:
                            await self.agent_runtime.wait_for_settle()
                        finally:
                            deadline_extender.cancel()
                            with suppress(asyncio.CancelledError):
                                await deadline_extender
                except TimeoutError as exc:
                    if turn_deadline.expired():
                        calls = self.active_step_calls
                        step_label = (
                            calls.expected.step
                            if calls is not None
                            else (self.active_step_name or "unscoped")
                        )
                        elapsed_on_timeout = time.monotonic() - started
                        if is_step_committed():
                            # Exit MCP deliverable already committed to workflow state; never
                            # emit a false timeout diagnostic or raise `TurnWallClockTimeoutError`.
                            completed_after_deadline = True
                            deadline_step_label = step_label
                            deadline_elapsed = elapsed_on_timeout
                        else:
                            diagnostic_path: Path | None = None
                            diag_ok = False
                            try:
                                diagnostic_path = await asyncio.to_thread(
                                    self.record_turn_timeout_diagnostic,
                                    step=step_label,
                                    elapsed_seconds=elapsed_on_timeout,
                                    timeout_seconds=effective_timeout,
                                    soft_wrapup_sent=soft_wrapup_sent,
                                )
                                diag_ok = True
                            except Exception as diag_error:
                                logger.warning(
                                    "Failed to persist timeout diagnostic for {} during `{}`: {}",
                                    self.get_full_name(),
                                    step_label,
                                    diag_error,
                                )
                            if is_step_committed():
                                # Exit MCP tool finished while persisting diagnostic off-thread:
                                # drop the spurious timeout file, skip urgent alerts, and settle cleanly.
                                if diagnostic_path is not None:
                                    with suppress(OSError):
                                        diagnostic_path.unlink(missing_ok=True)
                                completed_after_deadline = True
                                deadline_step_label = step_label
                                deadline_elapsed = elapsed_on_timeout
                            else:
                                timed_out = True
                                if diag_ok:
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
                                raise TurnWallClockTimeoutError(
                                    f"{self.get_full_name()} exceeded unattended turn wall-clock timeout "
                                    f"({effective_timeout:.0f}s) during `{step_label}`; terminated hung "
                                    "runtime process tree."
                                ) from exc
                    else:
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
            if completed_after_deadline:
                await self._settle_completed_turn_after_deadline(
                    step=deadline_step_label,
                    elapsed_seconds=deadline_elapsed,
                    timeout_seconds=effective_timeout or 0.0,
                )
            elif timed_out:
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

    async def stream_inflight_turn_usage(self) -> None:
        """Refresh incremental token/USD billing, active seat lease heartbeats, and compaction steers."""
        last_activity = 0.0
        last_mtime = 0.0
        last_inflight_compaction_count = self.last_reanchored_compaction_events
        watermark_wrapup_steered = False
        last_lease_heartbeat = time.monotonic()

        def _latest_conversation_mtime() -> float:
            latest = 0.0
            with suppress(OSError):
                for path in self.agent_runtime.conversation_files():
                    latest = max(latest, path.stat().st_mtime)
            return latest
        while not self.base_workflow.shutting_down:
            await asyncio.sleep(self.INFLIGHT_USAGE_REFRESH_SECONDS)
            now_mono = time.monotonic()
            if (now_mono - last_lease_heartbeat) >= self.INFLIGHT_LEASE_HEARTBEAT_SECONDS:
                last_lease_heartbeat = now_mono
                await self._touch_inflight_oauth_seat_lease()
            current_activity = self.agent_runtime.last_stream_activity_at
            current_mtime = await asyncio.to_thread(_latest_conversation_mtime)
            if current_activity <= last_activity and current_mtime <= last_mtime:
                continue
            last_activity = current_activity
            last_mtime = current_mtime
            with suppress(OSError, ValueError, sqlite3.Error):
                await self.base_workflow.record_member_turn_usage_async(
                    self,
                    node_ids=self.active_usage_node_ids() or self.temporary_bound_node_ids,
                )
            (
                last_inflight_compaction_count,
                watermark_wrapup_steered,
            ) = await maybe_steer_inflight_compaction_or_watermark(
                self,
                last_inflight_compaction_count=last_inflight_compaction_count,
                watermark_wrapup_steered=watermark_wrapup_steered,
            )

    # ------------------------------------------------------------------
    # Out-of-band preemption and kick-and-respawn control plane
    # ------------------------------------------------------------------

    async def preempt_and_steer(
        self,
        message: str,
        *,
        sender: BaseAgent | str | None = None,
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
            if (
                self.base_workflow.shutting_down
                or self.agent_runtime.closed
                or self.state == AgentState.FAILED
                or self.state == AgentState.RETIRED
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
            self.pending_preempt_steer = (self.turn_attempt_generation, sender_label, cleaned)
            steered = False
            steer_error: BaseException | None = None
            try:
                steered = await self.agent_runtime.preempt_and_steer(notice, sender=sender_label)
            except (TimeoutError, *TURN_RUNTIME_EXCEPTIONS) as error:
                steer_error = error
            with suppress(OSError, ValueError, sqlite3.Error):
                await self.base_workflow.record_member_turn_usage_async(
                    self,
                    node_ids=self.active_usage_node_ids() or self.temporary_bound_node_ids,
                )
            if steered:
                return True
            if (
                self.pending_preempt_steer is not None
                and self.pending_preempt_steer[0] == self.turn_attempt_generation
            ):
                self.pending_preempt_steer = None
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
                and self.state != AgentState.RETIRED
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
            self.pending_preempt_steer = None
            if self.foreground_turn_lock.locked() or self.agent_runtime.turn_active:
                self.pending_kick = (self.turn_attempt_generation, directive)
            try:
                async with self.sync_runtime_system_prompt_across_reset():
                    await self.agent_runtime.kick_and_archive_conversation()
            finally:
                await self.base_workflow.record_member_turn_usage_async(
                    self,
                    node_ids=self.active_usage_node_ids() or self.temporary_bound_node_ids,
                    uncancelled=True,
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

    async def finalize_foreground_turn(
        self,
        step: str,
        active_generation: int,
        *,
        expected: ExpectedToolCalls | None = None,
    ) -> None:
        """Disarm active step tools, flush member turn usage off-loop, and clear `active_step_name`."""
        self.consume_pending_kick(active_generation)
        if (
            expected is not None
            and (calls := self.active_step_calls) is not None
            and calls.expected is expected
        ):
            self.step_tool_calls = None
        try:
            await self.base_workflow.record_member_turn_usage_async(
                self,
                node_ids=self.active_usage_node_ids() or self.temporary_bound_node_ids,
                uncancelled=True,
            )
        finally:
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

    def _system_prompt_delta_digest_path(self) -> Path:
        """Return per-member sidecar file recording the latest delivered system-prompt delta digest."""
        return self.agent_runtime.get_agent_file_path(".sysprompt-delta-digest")

    def _updated_role_guidance_path(self) -> Path:
        """Return non-autoloaded file outside `.agents/rules/` storing oversized updated guidance."""
        return self.agent_runtime.get_agent_file_path(".updated-role.md")

    def _read_delivered_system_prompt_digest(self) -> str:
        """Return the latest delivered system-prompt digest for the active conversation."""
        if self._delivered_system_prompt_digest:
            return self._delivered_system_prompt_digest
        digest_file = self._system_prompt_delta_digest_path()
        if digest_file.is_file():
            with suppress(OSError, UnicodeDecodeError):
                loaded = digest_file.read_text(encoding="utf-8", errors="replace").strip()
                if loaded:
                    self._delivered_system_prompt_digest = loaded
                    return loaded
        return ""

    def clear_system_prompt_delta_state(self) -> None:
        """Clear cached frozen-prefix baseline and delivered/pending delta markers for a fresh conversation."""
        self._frozen_system_prompt_baseline = None
        self._pending_system_prompt_delta = None
        self._pending_system_prompt_digest = ""
        self.last_dispatched_system_prompt_digest = ""
        self._delivered_system_prompt_digest = ""
        with suppress(OSError):
            self._system_prompt_delta_digest_path().unlink(missing_ok=True)
        with suppress(OSError):
            self._updated_role_guidance_path().unlink(missing_ok=True)

    def sync_fresh_conversation_system_prompt(self, *, refresh_runtime: bool = True) -> None:
        """Sync latest `self.system_prompt` into runtime and clear delta state when no saved conversation exists."""
        if self.agent_runtime.has_saved_conversation():
            return
        self.clear_system_prompt_delta_state()
        if self.system_prompt is None:
            return
        self.agent_runtime.system_prompt_text = self.system_prompt
        if refresh_runtime:
            self.agent_runtime.refresh_agent_config()

    @asynccontextmanager
    async def sync_runtime_system_prompt_across_reset(self) -> AsyncGenerator[None]:
        """Stage latest `self.system_prompt` for fresh pane rebinds, rolling back if conversation stays live."""
        prior_rt_prompt = self.agent_runtime.system_prompt_text
        if self.system_prompt is not None:
            self.agent_runtime.system_prompt_text = self.system_prompt
        try:
            yield
        finally:
            if self.agent_runtime.has_saved_conversation():
                self.agent_runtime.system_prompt_text = prior_rt_prompt
            else:
                self.sync_fresh_conversation_system_prompt()

    def pending_system_prompt_delta_for_queued_turn(self) -> str | None:
        """Return any pending live-conversation guidance delta for a queued turn and latch its digest."""
        if not self._pending_system_prompt_delta:
            return None
        if not self.agent_runtime.has_saved_conversation():
            self.sync_fresh_conversation_system_prompt()
            return None
        self.last_dispatched_system_prompt_digest = self._pending_system_prompt_digest
        return self._pending_system_prompt_delta

    def commit_delivered_system_prompt_delta(self) -> None:
        """Persist the latest accepted system-prompt delta digest so resumes never re-inject it."""
        if not self.last_dispatched_system_prompt_digest:
            return
        self._delivered_system_prompt_digest = self.last_dispatched_system_prompt_digest
        self.last_dispatched_system_prompt_digest = ""
        if self._pending_system_prompt_digest == self._delivered_system_prompt_digest:
            self._pending_system_prompt_delta = None
            self._pending_system_prompt_digest = ""
        if not self.base_workflow.storage_abandoned:
            with suppress(OSError):
                from forersi.utils.paths import write_private_text

                write_private_text(
                    self._system_prompt_delta_digest_path(),
                    f"{self._delivered_system_prompt_digest}\n",
                )

    def _build_system_prompt_delta_note(
        self,
        baseline_prompt: str,
        updated_prompt: str,
    ) -> str | None:
        """Compute a compact user-turn note summarizing paragraphs added, revised, or removed vs `baseline_prompt`."""
        old_blocks = [b.strip() for b in baseline_prompt.strip().split("\n\n") if b.strip()]
        new_blocks = [b.strip() for b in updated_prompt.strip().split("\n\n") if b.strip()]
        if old_blocks == new_blocks:
            return None
        matcher = difflib.SequenceMatcher(None, old_blocks, new_blocks, autojunk=False)
        changed_blocks: list[str] = []
        removed_blocks: list[str] = []
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag in ("insert", "replace"):
                changed_blocks.extend(new_blocks[j1:j2])
            elif tag == "delete":
                removed_blocks.extend(old_blocks[i1:i2])
        if not changed_blocks and not removed_blocks:
            return None
        sections: list[str] = []
        if changed_blocks:
            sections.append("\n\n".join(changed_blocks))
        if removed_blocks:
            removed_lines = [
                f"- {block[:240].rstrip()}{'...' if len(block) > 240 else ''}"
                for block in removed_blocks
            ]
            sections.append(
                "Removed guidance (no longer applies):\n" + "\n".join(removed_lines)
            )
        joined = "\n\n".join(sections)
        max_inline_chars = 3600
        if len(joined) > max_inline_chars:
            guidance_path = self._updated_role_guidance_path()
            with suppress(OSError):
                from forersi.utils.paths import write_private_text

                write_private_text(guidance_path, updated_prompt.strip() + "\n")
            excerpt = joined[:max_inline_chars].rstrip()
            return (
                "Role guidance was updated while this conversation was already active "
                "(your system prefix stays frozen to preserve KV cache; full updated text is "
                f"saved at `{guidance_path}`):\n\n{excerpt}\n\n[truncated; see `{guidance_path}`]"
            )
        return (
            "Role guidance was updated while this conversation was already active "
            "(your system prefix stays frozen to preserve KV cache):\n\n"
            f"{joined}"
        )

    def update_system_prompt(self, system_prompt: str) -> None:
        """Update `self.system_prompt`, freezing on-disk prefixes on established conversations.

        For brand-new conversations (`not has_saved_conversation()`), updates the runtime's
        on-disk system prompt file directly. For established live or resumed conversations, leaves
        the existing on-disk system prefix untouched so KV cache stays warm and queues any newly
        added, revised, removed, or rolled-back guidance to be delivered once in the next user message.
        """
        has_live_conv = self.agent_runtime.has_saved_conversation()
        if not has_live_conv:
            self.clear_system_prompt_delta_state()
            if (
                self.system_prompt == system_prompt
                and self.agent_runtime.system_prompt_text == system_prompt
            ):
                return
            self.system_prompt = system_prompt
            self.agent_runtime.system_prompt_text = system_prompt
            self.agent_runtime.refresh_agent_config()
            return

        effective_new = (
            self.agent_runtime.effective_system_prompt(system_prompt) or system_prompt
        ).strip()
        baseline = self._frozen_system_prompt_baseline
        if baseline is None:
            frozen_reader = getattr(self.agent_runtime, "frozen_system_prompt_on_disk", None)
            if callable(frozen_reader):
                raw_frozen = frozen_reader()
                if isinstance(raw_frozen, str) and raw_frozen.strip():
                    baseline = raw_frozen.strip()
            if baseline is None and self.system_prompt:
                baseline = (
                    self.agent_runtime.effective_system_prompt(self.system_prompt)
                    or self.system_prompt
                ).strip()
            if baseline is None and self.agent_runtime.system_prompt_text:
                baseline = (
                    self.agent_runtime.effective_system_prompt(
                        self.agent_runtime.system_prompt_text
                    )
                    or self.agent_runtime.system_prompt_text
                ).strip()
            if baseline is None:
                self.system_prompt = system_prompt
                self.agent_runtime.system_prompt_text = system_prompt
                self.agent_runtime.refresh_agent_config()
                self._frozen_system_prompt_baseline = effective_new
                return
            self._frozen_system_prompt_baseline = baseline

        self.system_prompt = system_prompt
        new_digest = hashlib.sha256(effective_new.encode("utf-8")).hexdigest()[:16]
        baseline_digest = hashlib.sha256(baseline.encode("utf-8")).hexdigest()[:16]
        delivered_digest = self._read_delivered_system_prompt_digest()
        if new_digest == delivered_digest:
            self._pending_system_prompt_delta = None
            self._pending_system_prompt_digest = ""
            return
        if new_digest == baseline_digest:
            if not delivered_digest:
                self._pending_system_prompt_delta = None
                self._pending_system_prompt_digest = ""
                return
            self._pending_system_prompt_delta = (
                "Role guidance was rolled back to the original frozen system prefix; "
                "disregard earlier mid-conversation guidance updates and follow your frozen "
                "system prefix."
            )
            self._pending_system_prompt_digest = baseline_digest
            return
        delta_note = self._build_system_prompt_delta_note(baseline, effective_new)
        self._pending_system_prompt_delta = delta_note
        self._pending_system_prompt_digest = new_digest if delta_note else ""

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
        compaction_pending: bool = False,
    ) -> bool:
        """Detect harness-agnostic context compaction across single calls and multi-tool steps."""
        return observe_agent_prompt_tokens(
            self,
            current_prompt_tokens,
            compaction_events=compaction_events,
            call_count=call_count,
            conversation_key=conversation_key,
            compaction_pending=compaction_pending,
        )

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
            self.turns_settled_in_window = max(self.turns_settled_in_window, max(1, call_count))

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
        self.turns_settled_in_window = 0
        self.last_principles_refresh_step = None
        self.turns_since_principles_refresh = 0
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
        self.clear_system_prompt_delta_state()
        if not self.base_workflow.storage_abandoned:
            clear_operator_intent_delivery(
                self.base_workflow.session_directory,
                self.workgroup.workgroup_name,
                self.agent_name,
            )

    async def retire_if_over_quota(self) -> bool:
        """Retire and discard this agent at an idle turn boundary when its scheduler slot is over quota."""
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
                from forersi.workflow_runtimes.monitoring.member_tool_counts import (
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
        """Promote a dormant standby entry agent (`PAUSED`/`QUOTA_EXHAUSTED`/`FAILED`/`RETIRED`/`auth_required`) to `READY`."""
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
        async with self.sync_runtime_system_prompt_across_reset():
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
            async with self.sync_runtime_system_prompt_across_reset():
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
                async with self.sync_runtime_system_prompt_across_reset():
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

    async def close(
        self,
        *,
        retire: bool = True,
        release_oauth_lease: bool = True,
    ) -> None:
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
            if retire and release_oauth_lease and not pausing:
                cleanup.push_async_callback(self._release_retired_oauth_seat_lease)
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

    async def _touch_inflight_oauth_seat_lease(self) -> None:
        """Keep this active member's OAuth seat lease fresh across long-running silent turns."""
        if self.base_workflow.storage_abandoned or self.agent_runtime.closed:
            return
        harness = normalize_budget_harness_key(self.agent_runtime.harness_name)
        if harness not in ISOLATED_PROFILE_HARNESSES:
            return
        stamp = self.agent_runtime.launched_profile_stamp
        profile_id = stamp[0] if stamp is not None and stamp[0] else None
        model = self.agent_runtime.model_selection()[0] or self.agent_runtime.agent_config.model
        with suppress(OSError, TimeoutError, ValueError):
            await asyncio.to_thread(
                touch_session_seat_lease,
                harness,
                self.agent_runtime.workflow_directory,
                self.workgroup.workgroup_name,
                self.agent_name,
                profile_id=profile_id,
                model=model,
            )

    async def _release_retired_oauth_seat_lease(self) -> None:
        """Release this retired member's OAuth seat lease when no live same-seat peer shares it."""
        if self.base_workflow.storage_abandoned:
            return
        harness = normalize_budget_harness_key(self.agent_runtime.harness_name)
        if harness not in ISOLATED_PROFILE_HARNESSES:
            return
        live_harnesses, _ = self.workgroup.same_seat_peer_state(self.agent_name, exclude=self)
        if harness in live_harnesses:
            return
        with suppress(OSError, TimeoutError, ValueError):
            await asyncio.to_thread(
                release_session_seat_lease,
                harness,
                self.agent_runtime.workflow_directory,
                self.workgroup.workgroup_name,
                self.agent_name,
            )

    # ------------------------------------------------------------------
    # Inbox mutations and step tool-call observation
    # ------------------------------------------------------------------

    def add_to_inbox(
        self,
        message: str,
        *,
        sender: BaseAgent | str | None = None,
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
        entry: InboxMessage = {
            "sender": sender_label,
            "message": message,
        }
        if clean_key is not None:
            entry["coalesce_key"] = clean_key
        if clean_recipient is not None:
            entry["recipient"] = clean_recipient
        self.inbox = coalesce_inbox_messages(
            [*self.inbox, entry],
            max_messages=self.MAX_INBOX_MESSAGES,
        )
        self.on_inbox_message(sender=sender if isinstance(sender, BaseAgent) else None)

    def on_inbox_message(self, *, sender: BaseAgent | None) -> None:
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
                commit_delivered_operator_intent(self)
            self.last_dispatched_system_prompt_digest = ""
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
            self.last_dispatched_system_prompt_digest = ""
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
            if isinstance(folded_result, dict):
                folded_result = await apply_interactive_tool_result_anchors(
                    self,
                    tool_name=tool.__name__,
                    folded_result=folded_result,
                )
            return folded_result

        return observed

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

    # ------------------------------------------------------------------
    # Internal step-arming, timeout-abort, and progress-snapshot helpers
    # ------------------------------------------------------------------

    async def _arm_step_tool_calls(
        self,
        *,
        mode: MessageDeliveryMode,
        previous_step_tool_calls: StepToolCalls | None,
        expected_tool_calls: ExpectedToolCalls | None,
        completion_check: Callable[[], bool] | None,
    ) -> None:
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

    async def _settle_completed_turn_after_deadline(
        self,
        *,
        step: str,
        elapsed_seconds: float,
        timeout_seconds: float,
    ) -> None:
        """Settle a lingering native CLI after its exit MCP tool already committed before timeout."""
        logger.warning(
            "{} already committed required submission(s) for `{}` before the {:.0f}s turn "
            "deadline ({:.1f}s elapsed); settling lingering native CLI without timeout failure",
            self.get_full_name(),
            step,
            timeout_seconds,
            elapsed_seconds,
        )
        if not self.agent_runtime.closed:
            settled_in_place = False
            try:
                await self.agent_runtime.interrupt_completed_turn()
                async with asyncio.timeout(5.0):
                    await self.agent_runtime.wait_for_settle()
                settled_in_place = True
            except TimeoutError:
                settled_in_place = False
            except TURN_RUNTIME_EXCEPTIONS:
                # `interrupt_completed_turn()` already caused the lingering native turn to exit.
                settled_in_place = await self.agent_runtime.is_healthy()
            if not settled_in_place:
                async with self.preempt_lock:
                    try:
                        with suppress(*TURN_RUNTIME_EXCEPTIONS):
                            await self.agent_runtime.kick_and_archive_conversation()
                    finally:
                        with suppress(OSError, ValueError, sqlite3.Error):
                            await self.base_workflow.record_member_turn_usage_async(
                                self,
                                node_ids=self.active_usage_node_ids()
                                or self.temporary_bound_node_ids,
                                uncancelled=True,
                            )
                    self.agent_runtime.failure = None
                    self.clear_prompt_observation_state()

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
                        await self.base_workflow.record_member_turn_usage_async(
                            self,
                            node_ids=self.active_usage_node_ids() or self.temporary_bound_node_ids,
                            uncancelled=True,
                        )
                self.agent_runtime.failure = None
                self.clear_prompt_observation_state()
        self.active_step_name = None
        if self.state == AgentState.RUNNING:
            with suppress(*TURN_RUNTIME_EXCEPTIONS):
                await self.set_state(self.idle_state)
        else:
            self.base_workflow.publish_agent_states()

    async def refresh_turn_usage_and_tool_counts(self) -> int | None:
        """Record settled turn usage and refresh live sidebar tool-call counters off-loop."""
        with suppress(OSError, ValueError, sqlite3.Error):
            await self.base_workflow.record_member_turn_usage_async(
                self,
                node_ids=self.active_usage_node_ids() or self.temporary_bound_node_ids,
            )
        return await self._refresh_live_non_mcp_tool_count()

    async def _refresh_live_non_mcp_tool_count(self) -> int | None:
        if self.base_workflow.storage_abandoned or self.agent_runtime.closed:
            return None
        from forersi.workflow_runtimes.monitoring.member_tool_counts import (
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
            self.base_workflow.member_tool_call_counts[self.get_full_name()] = live_steps
            if live_steps > 0:
                return disk_non_mcp
        return None

    def _resolve_next_retry_prompt(
        self,
        expected: ExpectedToolCalls,
        retry_prompt: str | Callable[[], str | None] | None,
    ) -> str:
        if retry_prompt is None:
            resolved_retry: str | None = None
        elif isinstance(retry_prompt, str):
            resolved_retry = retry_prompt
        else:
            resolved_retry = retry_prompt()
        if not resolved_retry:
            return build_step_retry_prompt(expected, self.step_tool_calls)
        unrecovered = (
            self.step_tool_calls.unrecovered_tool_error
            if self.step_tool_calls is not None
            else None
        )
        if unrecovered is not None:
            last_tool, last_error = unrecovered
            if last_error not in resolved_retry:
                return (
                    f"Your previous `{last_tool}` call returned an error "
                    f"({last_error}). {resolved_retry}"
                )
        return resolved_retry

    def _capture_tool_error_progress_snapshot(self) -> tuple[int, str]:
        """Capture `(non_mcp_native_tool_count, workspace_signature)` at a step boundary or `ToolError`."""
        in_mem_tools = max(
            0,
            self.base_workflow.member_tool_call_counts.get(self.get_full_name(), 0),
        )
        non_mcp_tools = in_mem_tools
        if not self.base_workflow.storage_abandoned and not self.agent_runtime.closed:
            from forersi.workflow_runtimes.monitoring.member_tool_counts import (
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
