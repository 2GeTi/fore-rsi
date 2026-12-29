# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner session usage ledger, watermark guard, cache-sample pool, and coalesced persistence.

Composed onto `BaseWorkflow.usage_ledger` so all mutable usage, watermark, prompt-trace,
vendor cache-sample, singleflight off-loop `runtime/usage.json` writes, and dirty-only portable
harness snapshots live under one transactional owner instead of scattered attributes mutated
across workflows:

    turn / ephemeral / report / subworkflow update
      --> ensure_node_usage_loaded[_async] (locks resume watermarks before Turn 1)
      --> O(1) member delta or pure-memory subworkflow fold into by_node & member_watermarks
      --> mark dirty (harness, member_stem) or dirty subworkflow for throttled portable snapshot
      --> persist_usage_coalesced (150ms burst debounce -> singleflight off-loop writer)
      --> notify_usage_listeners(summary) (immediate budget & pause_at_cost enforcement)
      --> shutdown: drain_pending_usage_writes() -> drain_and_snapshot_portable_storage() (full)
"""

from __future__ import annotations

import asyncio
import os
import sqlite3
import time
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from forersi.agent_runtimes import canonical_harness_name
from forersi.agent_runtimes.account_profiles import (
    ISOLATED_PROFILE_HARNESSES,
    resolve_member_session_oauth_profile_id,
    resolve_profile_config_dir,
    select_member_session_api_key,
)
from forersi.agent_runtimes.base_runtime import AgentRuntime
from forersi.agent_runtimes.lifecycle.cache_lifecycle import (
    EndpointCacheSamplePool,
    resolve_vendor_cache_profile,
)
from forersi.agent_runtimes.usage.store import encode_member_stem
from forersi.agent_runtimes.usage.summary import (
    SUBWORKFLOW_KB_REVIEW_WATERMARK_PREFIX,
    MemberUsage,
    SessionUsageSummary,
    TokenUsage,
    build_session_usage_summary,
    collect_session_usage,
    collect_single_member_usage,
    latest_member_prompt_tokens,
    monotonic_max_token_usage,
    normalize_short_harness,
    read_saved_session_usage,
    resolve_subworkflow_knowledge_review_usage,
    save_session_usage,
)
from forersi.config import WorkflowConfig
from forersi.workflow_runtimes.runtime.run_settlement import drain_tasks_uncancelled

if TYPE_CHECKING:
    from forersi.agent_runtimes.usage.store import PromptTokenTrace
    from forersi.workflow_runtimes.base_agent import BaseAgent
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow
    from forersi.workflow_runtimes.exploration_pool import ExplorationItem

__all__ = [
    "ReportUsageSnapshotInputs",
    "SessionUsageLedger",
]


@dataclass(frozen=True, slots=True)
class ReportUsageSnapshotInputs:
    """Immutable snapshot of ledger inputs passed off-loop into background report generation."""

    by_node: dict[str, TokenUsage]
    member_watermarks: dict[str, TokenUsage]
    ephemeral_members: tuple[MemberUsage, ...]
    knowledge_review_usage: TokenUsage = field(default_factory=TokenUsage)
    post_close_shutdown: bool = False


class SessionUsageLedger:
    """Single-owner usage, watermark, cache-sample, and coalesced persistence state for one workflow.

    Owned exclusively by `BaseWorkflow.usage_ledger`. External consumers read
    `cached_usage_summary`, `cached_member_usages`, and `endpoint_cache_sample_pool` without
    mutating internal watermarks, debounce timers, or portable snapshot handles directly.
    """

    def __init__(self, workflow: BaseWorkflow) -> None:
        """Initialize empty usage caches, watermarks, root cache-sample pool, and async flush state."""
        self._workflow = workflow
        self._node_usage_loaded: bool = False
        self._node_usage_load_lock: asyncio.Lock | None = None
        self._node_usage_load_task: asyncio.Task[None] | None = None
        self._deferred_subworkflow_folds: list[tuple[str, SessionUsageSummary, str | None]] = []
        self._by_node_usage: dict[str, TokenUsage] = {}
        self._member_usage_watermarks: dict[str, TokenUsage] = {}
        self._knowledge_review_usage: TokenUsage = TokenUsage()
        self.cached_member_usages: dict[tuple[str, str, str], MemberUsage] = {}
        self.cached_usage_summary: SessionUsageSummary | None = None
        self.endpoint_cache_sample_pool: EndpointCacheSamplePool = EndpointCacheSamplePool()
        self._endpoint_cache_samples_hydrated: bool = False
        self._pending_usage_summary: SessionUsageSummary | None = None
        self._pending_usage_handle: asyncio.TimerHandle | None = None
        self._usage_write_task: asyncio.Task[None] | None = None
        self._last_usage_written_at: float = 0.0
        self._last_portable_snapshot_at: float | None = None
        self._portable_snapshot_task: asyncio.Task[None] | None = None
        self._post_close_shutdown_active: bool = False
        self._shutdown_portable_snapshot_done: bool = False
        self._shutdown_usage_flushed: bool = False
        self._dirty_snapshot_members: set[tuple[str, str]] = set()
        self._dirty_snapshot_subworkflows: set[str] = set()
        self._full_portable_snapshot_pending: bool = True

    def reset_shutdown_state(self) -> None:
        """Clear run-scoped shutdown snapshot and usage flush latches at the start of a run."""
        self._post_close_shutdown_active = False
        self._shutdown_portable_snapshot_done = False
        self._shutdown_usage_flushed = False

    def begin_post_close_shutdown(self) -> None:
        """Enable post-member-close snapshot and usage deduplication latches after `close_members()`."""
        self._post_close_shutdown_active = True
        self._shutdown_portable_snapshot_done = False
        self._shutdown_usage_flushed = False

    @property
    def has_completed_shutdown_snapshot(self) -> bool:
        """Return `True` once post-member-close portable harness snapshotting succeeded this shutdown."""
        return self._post_close_shutdown_active and self._shutdown_portable_snapshot_done

    # ── Read-only queries ─────────────────────────────────────────────────────

    def resolved_live_active_seconds(self) -> float | None:
        """Return active `Task` elapsed seconds when positive, else cached `active_seconds`."""
        task_store = getattr(self._workflow, "task", None)
        live_active = int(task_store.elapsed_seconds) if task_store is not None else 0
        if live_active > 0:
            return live_active
        return (
            self.cached_usage_summary.active_seconds
            if self.cached_usage_summary is not None
            else None
        )

    def build_cached_usage_summary(self) -> SessionUsageSummary:
        """Assemble a `SessionUsageSummary` from in-memory cached members, nodes, and watermarks."""
        return build_session_usage_summary(
            tuple(self.cached_member_usages.values()),
            by_node=self._by_node_usage,
            member_watermarks=self._member_usage_watermarks,
            knowledge_review_usage=self._knowledge_review_usage,
            active_seconds=self.resolved_live_active_seconds(),
            experiment_seconds=(
                self.cached_usage_summary.experiment_seconds
                if self.cached_usage_summary is not None
                else 0
            ),
            experiment_unit_seconds=(
                self.cached_usage_summary.experiment_unit_seconds
                if self.cached_usage_summary is not None
                else 0
            ),
        )

    # ── Collection, hydration, and turn attribution ───────────────────────────

    def collect_usage(
        self,
        *,
        active_seconds: float | None = None,
        items: Sequence[ExplorationItem] | None = None,
    ) -> SessionUsageSummary:
        """Collect deduplicated LLM token usage, USD cost, and runtime metrics for this session.

        Called by `BaseWorkflow.collect_usage`, report publishing, and resume watermark locking.
        Updates in-memory cached member usages, per-node allocations, watermarks, and root
        `endpoint_cache_sample_pool` observations.
        """
        workflow = self._workflow
        summary = collect_session_usage(
            workflow.session_directory,
            role_names=workflow.agent_roles.keys(),
            active_seconds=active_seconds,
            items=items,
            by_node=self._by_node_usage if self._node_usage_loaded else None,
            member_watermarks=self._member_usage_watermarks if self._node_usage_loaded else None,
            knowledge_review_usage=(
                self._knowledge_review_usage if self._node_usage_loaded else None
            ),
        )
        self.cached_member_usages = {(m.workgroup, m.agent, m.harness): m for m in summary.members}
        if self._node_usage_loaded:
            self._by_node_usage = dict(summary.by_node)
            self._member_usage_watermarks = dict(summary.member_watermarks)
            self._knowledge_review_usage = self._knowledge_review_usage.merge_max(
                summary.knowledge_review_usage
            )
        self.cached_usage_summary = summary
        if not workflow.shutting_down:
            self._ingest_member_cache_samples(summary.members)
        return summary

    def ensure_node_usage_loaded(self) -> None:
        """Seed in-memory per-node usage and member watermarks from saved `runtime/usage.json` once.

        On resumed sessions, scans existing member transcripts before Turn 1 executes and locks
        `_member_usage_watermarks` monotonically so pre-crash spend never bleeds onto new nodes.
        """
        if self._node_usage_loaded:
            return
        workflow = self._workflow
        saved, live_baseline = self._read_initial_usage_baseline(
            workflow.session_directory,
            role_names=tuple(workflow.agent_roles.keys()),
            is_resume=workflow.resume,
        )
        self._apply_initial_usage_baseline_on_loop(saved, live_baseline)

    async def ensure_node_usage_loaded_async(self) -> None:
        """Load initial usage watermarks off the `asyncio` event loop once per workflow instance."""
        if self._node_usage_loaded:
            return
        if self._node_usage_load_lock is None:
            self._node_usage_load_lock = asyncio.Lock()
        async with self._node_usage_load_lock:
            if self._node_usage_loaded:
                return
            workflow = self._workflow
            saved, live_baseline = await asyncio.to_thread(
                self._read_initial_usage_baseline,
                workflow.session_directory,
                role_names=tuple(workflow.agent_roles.keys()),
                is_resume=workflow.resume,
            )
            self._apply_initial_usage_baseline_on_loop(saved, live_baseline)

    @staticmethod
    def _read_initial_usage_baseline(
        session_directory: Path,
        *,
        role_names: Sequence[str],
        is_resume: bool,
    ) -> tuple[SessionUsageSummary | None, SessionUsageSummary | None]:
        """Read persisted `runtime/usage.json` and, on resume, scan pre-existing member transcripts."""
        saved = read_saved_session_usage(session_directory)
        live_baseline: SessionUsageSummary | None = None
        if is_resume:
            live_baseline = collect_session_usage(
                session_directory,
                role_names=role_names,
                by_node=dict(saved.by_node) if saved is not None else None,
                member_watermarks=dict(saved.member_watermarks) if saved is not None else None,
                knowledge_review_usage=(
                    saved.knowledge_review_usage if saved is not None else None
                ),
            )
        return saved, live_baseline

    def _apply_initial_usage_baseline_on_loop(
        self,
        saved: SessionUsageSummary | None,
        live_baseline: SessionUsageSummary | None,
    ) -> None:
        """Seed in-memory watermarks and member caches monotonically on the event-loop thread."""
        if self._node_usage_loaded:
            return
        self._node_usage_loaded = True
        if saved is not None:
            self._by_node_usage = dict(saved.by_node)
            self._member_usage_watermarks = dict(saved.member_watermarks)
            self._knowledge_review_usage = saved.knowledge_review_usage
            self.cached_member_usages = {
                (m.workgroup, m.agent, m.harness): m for m in saved.members
            }
            self.cached_usage_summary = saved
        if live_baseline is not None:
            self.cached_member_usages = {
                (m.workgroup, m.agent, m.harness): m for m in live_baseline.members
            }
            self._by_node_usage = dict(live_baseline.by_node)
            self._member_usage_watermarks = dict(live_baseline.member_watermarks)
            self._knowledge_review_usage = self._knowledge_review_usage.merge_max(
                live_baseline.knowledge_review_usage
            )
            for member in live_baseline.members:
                wm_key = f"{member.workgroup}/{member.agent}/{member.harness}"
                existing_wm = self._member_usage_watermarks.get(wm_key)
                if (
                    existing_wm is None
                    or member.usage.total_tokens > existing_wm.total_tokens
                    or member.usage.cost_usd > existing_wm.cost_usd
                ):
                    self._member_usage_watermarks[wm_key] = (
                        member.usage
                        if existing_wm is None
                        else monotonic_max_token_usage(existing_wm, member.usage)
                    )
            self.cached_usage_summary = replace(
                live_baseline,
                member_watermarks=dict(self._member_usage_watermarks),
            )
            self._ingest_member_cache_samples(live_baseline.members)

        if self._deferred_subworkflow_folds:
            deferred = list(self._deferred_subworkflow_folds)
            self._deferred_subworkflow_folds.clear()
            for sub_name, sub_summary, sub_node_id in deferred:
                self.fold_subworkflow_usage(sub_name, sub_summary, node_id=sub_node_id)

    def _schedule_initial_usage_hydration(self) -> None:
        """Schedule off-loop resume hydration when a child update arrives before baseline load."""
        if self._node_usage_loaded or self._workflow.storage_abandoned:
            return
        if self._node_usage_load_task is not None and not self._node_usage_load_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(self.ensure_node_usage_loaded_async(), name="usage-hydration")
        self._node_usage_load_task = task

        def _clear_ref(done_task: asyncio.Task[None]) -> None:
            if self._node_usage_load_task is done_task:
                self._node_usage_load_task = None
            if not done_task.cancelled():
                exc = done_task.exception()
                if exc is not None:
                    logger.warning("Background usage ledger hydration failed: {}", exc)

        task.add_done_callback(_clear_ref)

    def ensure_endpoint_cache_samples_hydrated(self) -> None:
        """Hydrate session-wide `CacheGapSample` observations once on the root workflow owner.

        Called lazily before seat prompt hydration or cache-lifecycle scheduling. Traverses
        `root.iter_team_workflows()` once and feeds historical transcripts into the root
        workflow's single-owner `endpoint_cache_sample_pool`.
        """
        root = self._workflow.team_root_workflow()
        root_ledger = root.usage_ledger
        if root_ledger._endpoint_cache_samples_hydrated:
            return
        root_ledger._endpoint_cache_samples_hydrated = True
        if root.storage_abandoned:
            return
        for wf in root.iter_team_workflows():
            harnesses_dir = wf.runtime_directory / WorkflowConfig.HARNESSES_DIR_NAME
            if harnesses_dir.is_dir():
                with suppress(OSError, ValueError):
                    wf.collect_usage()

    async def record_member_turn_usage_async(
        self,
        agent: BaseAgent,
        *,
        node_ids: Sequence[str] = (),
        uncancelled: bool = False,
    ) -> None:
        """Read one member's transcript delta off-loop and fold usage/watermarks atomically on-loop.

        Called by `BaseAgent` (in-flight refresh, turn settlement, preemption, kick-and-respawn,
        timeout abort) and interactive/recovery hooks so the asyncio event loop never performs
        synchronous transcript reads or `usage.json` writes.
        """
        workflow = self._workflow
        if workflow.storage_abandoned:
            return
        is_knowledge_review = agent.is_knowledge_review_usage()

        async def _run() -> None:
            with suppress(OSError, ValueError):
                await self.ensure_node_usage_loaded_async()
                short_harness = normalize_short_harness(agent.agent_runtime.harness_name)
                workgroup_name = agent.workgroup.workgroup_name
                agent_name = agent.agent_name
                live_member, fallback_prompt_tokens = await asyncio.to_thread(
                    self._read_single_member_usage_sync,
                    workflow.session_directory,
                    workgroup_name=workgroup_name,
                    agent_name=agent_name,
                    short_harness=short_harness,
                    role_names=tuple(workflow.agent_roles.keys()),
                )
                self._apply_member_turn_usage_on_loop(
                    agent,
                    workgroup_name=workgroup_name,
                    agent_name=agent_name,
                    short_harness=short_harness,
                    live_member=live_member,
                    fallback_prompt_tokens=fallback_prompt_tokens,
                    node_ids=node_ids,
                    is_knowledge_review=is_knowledge_review,
                )

        if not uncancelled:
            await _run()
            return
        task = asyncio.create_task(_run())
        if await drain_tasks_uncancelled((task,), cancel=False):
            raise asyncio.CancelledError()

    @staticmethod
    def _read_single_member_usage_sync(
        session_directory: Path,
        *,
        workgroup_name: str,
        agent_name: str,
        short_harness: str,
        role_names: Sequence[str],
    ) -> tuple[MemberUsage | None, int]:
        """Read one member's incremental transcript usage and fallback prompt tokens off-loop."""
        live_member = collect_single_member_usage(
            session_directory,
            workgroup=workgroup_name,
            agent=agent_name,
            harness=short_harness,
            role_names=role_names,
        )
        fallback_prompt = 0
        if live_member is not None and live_member.active_prompt_trace is None:
            fallback_prompt = latest_member_prompt_tokens(
                session_directory,
                workgroup_name,
                agent_name,
                short_harness,
            )
        return live_member, fallback_prompt

    def _apply_member_turn_usage_on_loop(
        self,
        agent: BaseAgent,
        *,
        workgroup_name: str,
        agent_name: str,
        short_harness: str,
        live_member: MemberUsage | None,
        fallback_prompt_tokens: int,
        node_ids: Sequence[str] = (),
        is_knowledge_review: bool = False,
    ) -> None:
        """Apply one member's off-loop reading into memory, mark dirty, schedule write, and enforce caps."""
        workflow = self._workflow
        member_key = (workgroup_name, agent_name, short_harness)
        prior_member = self.cached_member_usages.get(member_key)
        matched = (
            live_member
            if live_member is not None
            and (
                prior_member is None
                or (
                    live_member.usage.total_tokens,
                    live_member.usage.turns,
                    live_member.usage.cost_usd,
                )
                >= (
                    prior_member.usage.total_tokens,
                    prior_member.usage.turns,
                    prior_member.usage.cost_usd,
                )
            )
            else prior_member
        )
        if matched is None:
            if self.cached_usage_summary is not None:
                workflow.notify_usage_listeners(self.cached_usage_summary)
            return

        self.cached_member_usages[member_key] = matched
        _seed_runtime_model_from_usage(agent, matched.active_prompt_trace)
        trace = matched.active_prompt_trace
        for root_trace in matched.root_prompt_traces or ((trace,) if trace is not None else ()):
            if root_trace is not None and root_trace.cache_gap_samples:
                agent.agent_runtime.record_cache_gap_samples(
                    root_trace.conversation_key,
                    root_trace.cache_gap_samples,
                    model_override=root_trace.root_model,
                )
        observe_prompt = getattr(agent, "observe_turn_prompt_tokens", None)
        if callable(observe_prompt):
            if trace is not None and (
                trace.latest_prompt_tokens > 0
                or trace.compaction_events > 0
                or trace.call_count > 0
            ):
                observe_prompt(
                    trace.latest_prompt_tokens,
                    compaction_events=trace.compaction_events,
                    call_count=trace.call_count,
                    conversation_key=trace.conversation_key,
                    compaction_pending=trace.compaction_pending,
                )
            elif trace is None and fallback_prompt_tokens > 0:
                observe_prompt(fallback_prompt_tokens)

        wm_key = f"{matched.workgroup}/{matched.agent}/{matched.harness}"
        previous = self._member_usage_watermarks.get(wm_key, TokenUsage())
        delta = matched.usage.subtract(previous)
        if delta.total_tokens <= 0 and delta.cost_usd <= 0.0:
            if wm_key not in self._member_usage_watermarks:
                self._member_usage_watermarks[wm_key] = matched.usage
            updated_idle = self.build_cached_usage_summary()
            self.cached_usage_summary = updated_idle
            workflow.notify_usage_listeners(updated_idle)
            return

        self._member_usage_watermarks[wm_key] = matched.usage
        self._mark_member_portable_dirty(short_harness, workgroup_name, agent_name)
        if is_knowledge_review:
            self._knowledge_review_usage = self._knowledge_review_usage.add(delta)
        clean_ids = tuple(dict.fromkeys(nid for nid in node_ids if nid))
        if clean_ids:
            for node_id, share in zip(clean_ids, delta.split(len(clean_ids)), strict=True):
                self._by_node_usage[node_id] = self._by_node_usage.get(
                    node_id, TokenUsage()
                ).add(share)
        updated = self.build_cached_usage_summary()
        self.cached_usage_summary = updated
        if not updated.is_empty:
            self.persist_usage_coalesced(updated)
        workflow.notify_usage_listeners(updated)

    def hydrate_member_prompt_trace(self, agent: BaseAgent) -> None:
        """Seed `agent`'s active conversation prompt metrics and model verification from disk on resume."""
        workflow = self._workflow
        if workflow.storage_abandoned:
            return
        self.ensure_endpoint_cache_samples_hydrated()
        with suppress(OSError, ValueError):
            matched = collect_single_member_usage(
                workflow.session_directory,
                workgroup=agent.workgroup.workgroup_name,
                agent=agent.agent_name,
                harness=normalize_short_harness(agent.agent_runtime.harness_name),
                role_names=workflow.agent_roles.keys(),
            )
            trace = matched.active_prompt_trace if matched is not None else None
            _seed_runtime_model_from_usage(agent, trace)
            if matched is not None:
                for root_trace in matched.root_prompt_traces or (
                    (trace,) if trace is not None else ()
                ):
                    if root_trace is not None and root_trace.cache_gap_samples:
                        agent.agent_runtime.record_cache_gap_samples(
                            root_trace.conversation_key,
                            root_trace.cache_gap_samples,
                            model_override=root_trace.root_model,
                        )
            if (
                matched is not None
                and matched.usage.total_tokens > 0
                and _configured_model_verified_in_history(
                    agent.agent_runtime.agent_config.model,
                    matched.models,
                )
            ):
                agent.model_verified = True
            if trace is not None and (
                trace.latest_prompt_tokens > 0
                or trace.compaction_events > 0
                or trace.call_count > 0
            ):
                agent.seed_active_prompt_trace(
                    latest_prompt_tokens=trace.latest_prompt_tokens,
                    peak_prompt_tokens=trace.peak_prompt_tokens,
                    compaction_events=trace.compaction_events,
                    call_count=trace.call_count,
                    conversation_key=trace.conversation_key,
                )
            agent.hydrate_operator_intent_delivery_if_needed()

    def record_ephemeral_member_usage(
        self,
        agent: BaseAgent,
        *,
        harness: str,
        model_label: str,
        call_usage: TokenUsage,
        node_ids: Sequence[str] = (),
    ) -> None:
        """Fold one headless `delegate_subagent` call into cached and persisted session usage."""
        workflow = self._workflow
        if workflow.storage_abandoned:
            return
        with suppress(OSError, ValueError):
            self.ensure_node_usage_loaded()
            if self.cached_usage_summary is None and not self.cached_member_usages:
                self.collect_usage()
            if agent.is_knowledge_review_usage():
                self._knowledge_review_usage = self._knowledge_review_usage.add(call_usage)
            clean_ids = tuple(dict.fromkeys(nid for nid in node_ids if nid))
            if clean_ids:
                for node_id, share in zip(clean_ids, call_usage.split(len(clean_ids)), strict=True):
                    self._by_node_usage[node_id] = self._by_node_usage.get(
                        node_id, TokenUsage()
                    ).add(share)

            eph_harness = f"ephemeral:{harness}"
            workgroup_name = agent.workgroup.workgroup_name
            agent_name = agent.agent_name
            member_key = (workgroup_name, agent_name, eph_harness)
            prior = self.cached_member_usages.get(member_key)
            if prior is None:
                self.cached_member_usages[member_key] = MemberUsage(
                    workgroup=workgroup_name,
                    agent=agent_name,
                    role=agent.role_name,
                    harness=eph_harness,
                    models=(model_label,),
                    usage=call_usage,
                    by_model={model_label: call_usage},
                )
            else:
                merged_by_model = dict(prior.by_model)
                merged_by_model[model_label] = merged_by_model.get(model_label, TokenUsage()).add(
                    call_usage
                )
                merged_models = (
                    prior.models if model_label in prior.models else (*prior.models, model_label)
                )
                self.cached_member_usages[member_key] = replace(
                    prior,
                    role=agent.role_name,
                    models=merged_models,
                    usage=prior.usage.add(call_usage),
                    by_model=merged_by_model,
                )

            updated = self.build_cached_usage_summary()
            self.cached_usage_summary = updated
            self._persist_usage_respecting_shutdown(updated)
            workflow.notify_usage_listeners(updated)

    # ── Coalesced disk persistence, portable snapshots, and report merges ────

    def persist_usage_coalesced(self, summary: SessionUsageSummary) -> None:
        """Schedule off-loop singleflight `runtime/usage.json` persistence with 150ms burst coalescing."""
        if self._workflow.storage_abandoned or summary.is_empty or not self._node_usage_loaded:
            return
        self._stage_pending_usage_summary(summary)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is None:
            self.flush_pending_usage()
            return
        if (time.monotonic() - self._last_usage_written_at) < 0.15:
            if self._pending_usage_handle is None:
                self._pending_usage_handle = loop.call_later(0.15, self._kick_usage_writer)
            return
        self._kick_usage_writer()

    def flush_pending_usage(self) -> None:
        """Write any pending coalesced `SessionUsageSummary` snapshot synchronously (offline/no-loop)."""
        summary = self._pending_usage_summary
        self._cancel_pending_usage_timer()
        if (
            summary is None
            or self._workflow.storage_abandoned
            or summary.is_empty
            or not self._node_usage_loaded
        ):
            return
        with suppress(OSError):
            save_session_usage(self._workflow.session_directory, summary)
            self._last_usage_written_at = time.monotonic()
        self.schedule_portable_harness_snapshot()

    async def drain_pending_usage_writes(self) -> None:
        """Drain any pending coalesced `runtime/usage.json` write to completion without cancellation loss."""
        caught_cancel = False
        load_task = self._node_usage_load_task
        if (
            load_task is not None
            and not load_task.done()
            and await drain_tasks_uncancelled((load_task,), cancel=False)
        ):
            caught_cancel = True
        for _ in range(3):
            if self._pending_usage_handle is not None:
                self._pending_usage_handle.cancel()
                self._pending_usage_handle = None
            if (
                self._pending_usage_summary is not None
                and not self._workflow.storage_abandoned
                and self._node_usage_loaded
            ):
                self._kick_usage_writer()
            writer = self._usage_write_task
            if writer is None or writer.done():
                break
            if await drain_tasks_uncancelled((writer,), cancel=False):
                caught_cancel = True
            if self._pending_usage_summary is None:
                break
        if caught_cancel:
            raise asyncio.CancelledError()

    def schedule_portable_harness_snapshot(
        self, *, force: bool = False
    ) -> asyncio.Task[None] | None:
        """Offload throttled dirty-only portable harness transcript mirroring to a background thread.

        Runs at most one background worker at a time. Routine periodic snapshots (`force=False`)
        obey `PORTABLE_SNAPSHOT_MIN_INTERVAL_SECONDS` (180s) and mirror only members and
        subworkflows mutated since the previous snapshot; initial cold snapshots and shutdown
        drains (`drain_and_snapshot_portable_storage`) run a full consistency pass.
        """
        workflow = self._workflow
        if workflow.storage_abandoned or workflow.standby or workflow.shutting_down:
            return None
        existing = self._portable_snapshot_task
        if existing is not None and not existing.done():
            return existing
        if not force and not self._has_dirty_portable_targets():
            return None
        now = time.monotonic()
        if (
            not force
            and self._last_portable_snapshot_at is not None
            and (now - self._last_portable_snapshot_at)
            < workflow.PORTABLE_SNAPSHOT_MIN_INTERVAL_SECONDS
        ):
            return None
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return None

        full_pass = force or self._full_portable_snapshot_pending
        batch_members: set[tuple[str, str]] = set(self._dirty_snapshot_members)
        batch_subworkflows: set[str] = set(self._dirty_snapshot_subworkflows)
        self._dirty_snapshot_members.clear()
        self._dirty_snapshot_subworkflows.clear()
        self._full_portable_snapshot_pending = False
        self._last_portable_snapshot_at = now

        dirty_members_arg: dict[str, set[str]] | None = None
        dirty_subworkflows_arg: set[str] | None = None
        if not full_pass:
            dirty_members_arg = {}
            for harness_key, stem in batch_members:
                dirty_members_arg.setdefault(harness_key, set()).add(stem)
            dirty_subworkflows_arg = batch_subworkflows

        async def run_snapshot() -> None:
            succeeded = False
            try:
                # Break import cycle with session_snapshots -> agent_runtimes.
                from forersi.sessions.snapshots import (
                    snapshot_portable_harness_storage,
                )

                ok = await asyncio.to_thread(
                    snapshot_portable_harness_storage,
                    workflow.session_directory,
                    dirty_members=dirty_members_arg,
                    dirty_subworkflows=dirty_subworkflows_arg,
                )
                if ok:
                    self._last_portable_snapshot_at = time.monotonic()
                    succeeded = True
            except (OSError, sqlite3.Error):
                pass
            finally:
                if not succeeded:
                    if full_pass:
                        self._full_portable_snapshot_pending = True
                    self._dirty_snapshot_members.update(batch_members)
                    self._dirty_snapshot_subworkflows.update(batch_subworkflows)
                if self._portable_snapshot_task is task:
                    self._portable_snapshot_task = None

        task = loop.create_task(run_snapshot())
        self._portable_snapshot_task = task
        return task

    async def drain_and_snapshot_portable_storage(self) -> None:
        """Drain pending `usage.json` writes, await any in-flight snapshot, and run a final full snapshot.

        Called by `runtime.run_settlement.execute_workflow_run` during uncancelled teardown after
        member runtimes have closed so relocated or resumed sessions retain complete transcripts.
        """
        workflow = self._workflow
        caught_cancel = False
        try:
            await self.drain_pending_usage_writes()
        except asyncio.CancelledError:
            caught_cancel = True
        if (
            self._post_close_shutdown_active
            and self._shutdown_portable_snapshot_done
            and not self._has_dirty_portable_targets()
        ):
            if caught_cancel:
                raise asyncio.CancelledError()
            return
        in_flight = self._portable_snapshot_task
        if in_flight is not None and not in_flight.done():
            if await drain_tasks_uncancelled((in_flight,), cancel=False):
                caught_cancel = True
            if in_flight.done() and not in_flight.cancelled():
                in_flight_exc = in_flight.exception()
                if in_flight_exc is not None and not isinstance(
                    in_flight_exc, asyncio.CancelledError
                ):
                    logger.warning(
                        "In-flight portable harness snapshot failed during shutdown: {}",
                        in_flight_exc,
                    )
        from forersi.sessions.snapshots import snapshot_portable_harness_storage

        # Capture and clear pending dirty targets before yielding so concurrent updates arriving
        # during the off-loop snapshot are never wiped on completion; restore on failure.
        batch_members: set[tuple[str, str]] = set(self._dirty_snapshot_members)
        batch_subworkflows: set[str] = set(self._dirty_snapshot_subworkflows)
        self._dirty_snapshot_members.clear()
        self._dirty_snapshot_subworkflows.clear()
        self._full_portable_snapshot_pending = False

        snapshot_call = asyncio.create_task(
            asyncio.to_thread(
                snapshot_portable_harness_storage,
                workflow.session_directory,
            )
        )
        if await drain_tasks_uncancelled((snapshot_call,), cancel=False):
            caught_cancel = True
        snapshot_exc = (
            snapshot_call.exception()
            if snapshot_call.done() and not snapshot_call.cancelled()
            else None
        )
        snapshot_ok = (
            bool(snapshot_call.result())
            if snapshot_exc is None and snapshot_call.done() and not snapshot_call.cancelled()
            else False
        )
        if snapshot_exc is not None:
            self._full_portable_snapshot_pending = True
            self._dirty_snapshot_members.update(batch_members)
            self._dirty_snapshot_subworkflows.update(batch_subworkflows)
            logger.warning(
                "Final portable harness snapshot failed for {}: {}",
                workflow.session_directory,
                snapshot_exc,
            )
        elif not snapshot_ok:
            self._full_portable_snapshot_pending = True
            self._dirty_snapshot_members.update(batch_members)
            self._dirty_snapshot_subworkflows.update(batch_subworkflows)
            logger.warning(
                "Final portable harness snapshot reported partial failure for {}; keeping dirty state.",
                workflow.session_directory,
            )
        else:
            self._last_portable_snapshot_at = time.monotonic()
            if self._post_close_shutdown_active and not self._has_dirty_portable_targets():
                self._shutdown_portable_snapshot_done = True
        if caught_cancel:
            raise asyncio.CancelledError()

    async def flush_usage_async(
        self,
        *,
        active_seconds: float | None = None,
        items: Sequence[ExplorationItem] | None = None,
        force: bool = False,
    ) -> SessionUsageSummary:
        """Persist session usage off-loop via the singleflight writer and throttled snapshots."""
        workflow = self._workflow
        if workflow.storage_abandoned:
            self._cancel_pending_usage_timer()
            return SessionUsageSummary()
        if (
            self._post_close_shutdown_active
            and self._shutdown_usage_flushed
            and self.has_completed_shutdown_snapshot
            and active_seconds is None
            and items is None
            and self.cached_usage_summary is not None
            and not self._has_dirty_portable_targets()
        ):
            await self.drain_pending_usage_writes()
            return self.cached_usage_summary
        force_flush = force or workflow.shutting_down
        if not force_flush:
            self.schedule_portable_harness_snapshot()
            if items is None and self.cached_usage_summary is not None:
                cached = self.cached_usage_summary
                if active_seconds is not None and cached.active_seconds != active_seconds:
                    cached = replace(cached, active_seconds=active_seconds)
                    self.cached_usage_summary = cached
                if not cached.is_empty and (time.monotonic() - self._last_usage_written_at) >= 1.5:
                    self.persist_usage_coalesced(cached)
                return cached

        await self.ensure_node_usage_loaded_async()
        await self.drain_pending_usage_writes()
        if force_flush and (
            not self.has_completed_shutdown_snapshot or self._has_dirty_portable_targets()
        ):
            await self.drain_and_snapshot_portable_storage()

        by_node_snap = dict(self._by_node_usage) if self._node_usage_loaded else None
        watermarks_snap = dict(self._member_usage_watermarks) if self._node_usage_loaded else None
        role_names = tuple(workflow.agent_roles.keys())
        collected = await asyncio.to_thread(
            collect_session_usage,
            workflow.session_directory,
            role_names=role_names,
            active_seconds=active_seconds,
            items=items,
            by_node=by_node_snap,
            member_watermarks=watermarks_snap,
            knowledge_review_usage=(
                self._knowledge_review_usage if self._node_usage_loaded else None
            ),
        )
        merged = self._merge_collected_usage_on_loop(collected)
        if not merged.is_empty and not workflow.storage_abandoned and self._node_usage_loaded:
            self._stage_pending_usage_summary(merged)
            await self.drain_pending_usage_writes()
        if self._post_close_shutdown_active and not workflow.storage_abandoned:
            self._shutdown_usage_flushed = True
        return merged

    def fold_subworkflow_usage(
        self,
        subworkflow_name: str,
        sub_summary: SessionUsageSummary,
        *,
        node_id: str | None = None,
    ) -> None:
        """Fold one child subworkflow's in-memory `SessionUsageSummary` into this parent in O(sub_members).

        Invoked from `subworkflows.py` on every child usage notification and child settlement so
        the parent host enforces real-time budgets and `pause_at_cost_usd` with zero disk scanning.
        """
        workflow = self._workflow
        if workflow.storage_abandoned:
            return
        with suppress(OSError, ValueError):
            clean_sub = subworkflow_name.strip()
            if not clean_sub:
                return
            clean_nid = node_id.strip() if node_id and node_id.strip() else None
            if not self._node_usage_loaded:
                if not workflow.resume:
                    saved = read_saved_session_usage(workflow.session_directory)
                    self._apply_initial_usage_baseline_on_loop(saved, None)
                else:
                    # Never overwrite persisted parent history before resume hydration completes;
                    # queue the child summary so it folds against real saved watermarks once loaded.
                    self._deferred_subworkflow_folds = [
                        item
                        for item in self._deferred_subworkflow_folds
                        if not (item[0] == clean_sub and item[2] == clean_nid)
                    ]
                    self._deferred_subworkflow_folds.append((clean_sub, sub_summary, clean_nid))
                    self._dirty_snapshot_subworkflows.add(clean_sub)
                    self._schedule_initial_usage_hydration()
                    return
            changed = False
            for sub_member in sub_summary.members:
                prefixed_wg = f"{clean_sub}/{sub_member.workgroup}"
                norm_h = (
                    sub_member.harness
                    if sub_member.harness.startswith("ephemeral:")
                    else normalize_short_harness(sub_member.harness)
                )
                prefixed_member = replace(
                    sub_member,
                    workgroup=prefixed_wg,
                    harness=norm_h,
                )
                key = (prefixed_wg, prefixed_member.agent, norm_h)
                prior = self.cached_member_usages.get(key)
                if prior is None or (
                    prefixed_member.usage.total_tokens,
                    prefixed_member.usage.turns,
                    prefixed_member.usage.cost_usd,
                ) > (
                    prior.usage.total_tokens,
                    prior.usage.turns,
                    prior.usage.cost_usd,
                ):
                    self.cached_member_usages[key] = prefixed_member
                    changed = True

                wm_key = f"{prefixed_wg}/{prefixed_member.agent}/{norm_h}"
                existing_wm = self._member_usage_watermarks.get(wm_key)
                next_wm = (
                    prefixed_member.usage
                    if existing_wm is None
                    else monotonic_max_token_usage(existing_wm, prefixed_member.usage)
                )
                if existing_wm is None or next_wm != existing_wm:
                    self._member_usage_watermarks[wm_key] = next_wm
                    changed = True

            sub_kb = resolve_subworkflow_knowledge_review_usage(clean_sub, sub_summary)
            if sub_kb.total_tokens > 0 or sub_kb.cost_usd > 0.0:
                sub_kb_wm_key = f"{SUBWORKFLOW_KB_REVIEW_WATERMARK_PREFIX}{clean_sub}"
                prior_kb_wm = self._member_usage_watermarks.get(sub_kb_wm_key, TokenUsage())
                kb_delta = sub_kb.subtract(prior_kb_wm)
                if kb_delta.total_tokens > 0 or kb_delta.cost_usd > 0.0:
                    self._knowledge_review_usage = self._knowledge_review_usage.add(kb_delta)
                    self._member_usage_watermarks[sub_kb_wm_key] = monotonic_max_token_usage(
                        prior_kb_wm, sub_kb
                    )
                    changed = True

            if clean_nid and (
                sub_summary.total.total_tokens > 0 or sub_summary.total.cost_usd > 0.0
            ):
                sub_wm_key = f"subworkflow/{clean_sub}"
                prior_wm = self._member_usage_watermarks.get(sub_wm_key, TokenUsage())
                delta = sub_summary.total.subtract(prior_wm)
                if delta.total_tokens > 0 or delta.cost_usd > 0.0:
                    self._by_node_usage[clean_nid] = self._by_node_usage.get(
                        clean_nid, TokenUsage()
                    ).add(delta)
                    self._member_usage_watermarks[sub_wm_key] = monotonic_max_token_usage(
                        prior_wm, sub_summary.total
                    )
                    changed = True

            if changed:
                self._dirty_snapshot_subworkflows.add(clean_sub)
            updated = self.build_cached_usage_summary()
            self.cached_usage_summary = updated
            self._persist_usage_respecting_shutdown(updated)
            workflow.notify_usage_listeners(updated)

    def prepare_report_usage_inputs(self) -> ReportUsageSnapshotInputs:
        """Ensure watermarks are loaded and snapshot immutable ledger inputs for report rendering.

        Called by `TaskReportPublisher.publish_task_report` inside `_report_lock` before offloading
        `render_snapshot` to a worker thread so background report builds read a consistent ledger.
        Portable harness snapshots remain exclusively owned by `SessionUsageLedger`.
        """
        self.ensure_node_usage_loaded()
        ephemeral_members = tuple(
            member
            for key, member in self.cached_member_usages.items()
            if key[2].startswith("ephemeral:")
        )
        return ReportUsageSnapshotInputs(
            by_node=dict(self._by_node_usage),
            member_watermarks=dict(self._member_usage_watermarks),
            ephemeral_members=ephemeral_members,
            knowledge_review_usage=self._knowledge_review_usage,
            post_close_shutdown=self._post_close_shutdown_active,
        )

    def merge_report_usage_snapshot(
        self,
        usage_snapshot: SessionUsageSummary,
        *,
        active_seconds: int,
        post_close_shutdown: bool = False,
    ) -> SessionUsageSummary:
        """Monotonically fold an off-loop report `SessionUsageSummary` back into the live ledger.

        Called by `TaskReportPublisher.publish_task_report` after `asyncio.to_thread` finishes so
        concurrent turn updates that landed while rendering are never overwritten.
        """
        merged_summary = self._merge_collected_usage_on_loop(
            usage_snapshot,
            active_seconds=active_seconds,
        )
        self._persist_usage_respecting_shutdown(merged_summary)
        if post_close_shutdown and self._post_close_shutdown_active and not self._workflow.storage_abandoned:
            self._shutdown_usage_flushed = True
        return merged_summary

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _has_dirty_portable_targets(self) -> bool:
        return bool(
            self._full_portable_snapshot_pending
            or self._dirty_snapshot_members
            or self._dirty_snapshot_subworkflows
        )

    def _mark_member_portable_dirty(
        self,
        short_harness: str,
        workgroup_name: str,
        agent_name: str,
    ) -> None:
        if not short_harness or short_harness.startswith("ephemeral:"):
            return
        self._dirty_snapshot_members.add(
            (short_harness, encode_member_stem(workgroup_name, agent_name))
        )

    def _persist_usage_respecting_shutdown(self, summary: SessionUsageSummary) -> None:
        """Persist `summary` through the singleflight off-loop writer (never clobbering pre-hydration disk state)."""
        workflow = self._workflow
        if workflow.storage_abandoned or summary.is_empty or not self._node_usage_loaded:
            return
        if workflow.shutting_down:
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                self._cancel_pending_usage_timer()
                try:
                    save_session_usage(workflow.session_directory, summary)
                    self._last_usage_written_at = time.monotonic()
                except OSError as error:
                    logger.warning(
                        "Could not persist session usage summary for {}: {}",
                        workflow.session_directory,
                        error,
                    )
                return
            self._stage_pending_usage_summary(summary)
            self._kick_usage_writer()
            return
        self.persist_usage_coalesced(summary)

    def _stage_pending_usage_summary(self, summary: SessionUsageSummary) -> None:
        prior = self._pending_usage_summary
        if prior is None or (
            summary.total.total_tokens,
            summary.total.turns,
            summary.total.cost_usd,
            summary.active_seconds or 0.0,
            summary.experiment_seconds,
            summary.experiment_unit_seconds,
        ) >= (
            prior.total.total_tokens,
            prior.total.turns,
            prior.total.cost_usd,
            prior.active_seconds or 0.0,
            prior.experiment_seconds,
            prior.experiment_unit_seconds,
        ):
            self._pending_usage_summary = summary

    def _kick_usage_writer(self) -> None:
        if self._pending_usage_handle is not None:
            self._pending_usage_handle.cancel()
            self._pending_usage_handle = None
        if self._workflow.storage_abandoned or self._pending_usage_summary is None:
            return
        if self._usage_write_task is not None and not self._usage_write_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self.flush_pending_usage()
            return
        task = loop.create_task(self._run_usage_writer(), name="usage-json-writer")
        self._usage_write_task = task

    async def _run_usage_writer(self) -> None:
        workflow = self._workflow
        current_task = asyncio.current_task()
        wrote_any = False
        try:
            while not workflow.storage_abandoned:
                summary = self._pending_usage_summary
                self._pending_usage_summary = None
                if summary is None or summary.is_empty:
                    break
                try:
                    await asyncio.to_thread(
                        save_session_usage,
                        workflow.session_directory,
                        summary,
                    )
                    self._last_usage_written_at = time.monotonic()
                    wrote_any = True
                except OSError as error:
                    logger.warning(
                        "Could not persist session usage summary for {}: {}",
                        workflow.session_directory,
                        error,
                    )
                    break
        finally:
            if self._usage_write_task is current_task:
                self._usage_write_task = None
            if wrote_any and not workflow.shutting_down:
                self.schedule_portable_harness_snapshot()

    def _merge_collected_usage_on_loop(
        self,
        usage_snapshot: SessionUsageSummary,
        *,
        active_seconds: int | None = None,
    ) -> SessionUsageSummary:
        """Monotonically fold a freshly collected `SessionUsageSummary` into live in-memory state."""
        merged_members: dict[tuple[str, str, str], MemberUsage] = dict(self.cached_member_usages)
        for member in usage_snapshot.members:
            member_key = (member.workgroup, member.agent, member.harness)
            existing_member = merged_members.get(member_key)
            if existing_member is None or (
                member.usage.total_tokens,
                member.usage.turns,
                member.usage.cost_usd,
            ) >= (
                existing_member.usage.total_tokens,
                existing_member.usage.turns,
                existing_member.usage.cost_usd,
            ):
                merged_members[member_key] = member
        self.cached_member_usages = merged_members

        for nid, nusage in usage_snapshot.by_node.items():
            prev_n = self._by_node_usage.get(nid)
            self._by_node_usage[nid] = (
                nusage if prev_n is None else monotonic_max_token_usage(prev_n, nusage)
            )
        for wkey, wusage in usage_snapshot.member_watermarks.items():
            prev_w = self._member_usage_watermarks.get(wkey)
            if wkey.startswith(SUBWORKFLOW_KB_REVIEW_WATERMARK_PREFIX):
                unfolded_kb = wusage.subtract(prev_w if prev_w is not None else TokenUsage())
                if unfolded_kb.total_tokens > 0 or unfolded_kb.cost_usd > 0.0:
                    self._knowledge_review_usage = self._knowledge_review_usage.add(unfolded_kb)
            self._member_usage_watermarks[wkey] = (
                wusage if prev_w is None else monotonic_max_token_usage(prev_w, wusage)
            )
        resolved_active = (
            max(active_seconds, usage_snapshot.active_seconds or 0) or usage_snapshot.active_seconds
            if active_seconds is not None
            else usage_snapshot.active_seconds
        )
        self._knowledge_review_usage = self._knowledge_review_usage.merge_max(
            usage_snapshot.knowledge_review_usage
        )
        merged_summary = build_session_usage_summary(
            tuple(self.cached_member_usages.values()),
            by_node=self._by_node_usage,
            member_watermarks=self._member_usage_watermarks,
            knowledge_review_usage=self._knowledge_review_usage,
            active_seconds=resolved_active,
            experiment_seconds=usage_snapshot.experiment_seconds,
            experiment_unit_seconds=usage_snapshot.experiment_unit_seconds,
        )
        self.cached_usage_summary = merged_summary
        return merged_summary

    def _cancel_pending_usage_timer(self) -> None:
        if self._pending_usage_handle is not None:
            self._pending_usage_handle.cancel()
            self._pending_usage_handle = None
        self._pending_usage_summary = None

    def _ingest_member_cache_samples(self, members: Sequence[MemberUsage]) -> None:
        """Merge historical & active root-conversation `CacheGapSample` traces into the root pool."""
        workflow = self._workflow
        if not members or workflow.storage_abandoned:
            return
        pool = workflow.endpoint_cache_sample_pool
        base_env: dict[str, str] = dict(os.environ)
        task_store = getattr(workflow, "task", None)
        cur_rev = getattr(task_store, "current_task", None) if task_store is not None else None
        if cur_rev is not None:
            for k, v in cur_rev.task_submission.environment_variables.items():
                if isinstance(k, str) and isinstance(v, str):
                    base_env[k] = v
        live_profiles_by_pair: dict[tuple[str, str], str] = {}
        for wg in workflow.workgroups.values():
            for live_agent in wg.agents.values():
                with suppress(OSError, ValueError, RuntimeError):
                    live_profiles_by_pair[(wg.workgroup_name, live_agent.agent_name)] = (
                        live_agent.agent_runtime.vendor_cache_profile().vendor_family
                    )

        for member in members:
            if member.harness.startswith("ephemeral:"):
                continue
            traces = member.root_prompt_traces or (
                (member.active_prompt_trace,) if member.active_prompt_trace is not None else ()
            )
            if not traces:
                continue
            fallback_model = member.models[-1] if member.models else None
            live_vendor = live_profiles_by_pair.get((member.workgroup, member.agent))
            seat_profile_dir: Path | None = None
            seat_key_entry = None
            if live_vendor is None:
                with suppress(OSError, ValueError):
                    norm_h = canonical_harness_name(member.harness)
                    norm_key = "antigravity" if norm_h == "agy" else norm_h
                    seat_key_entry = select_member_session_api_key(
                        norm_key,
                        workflow.session_directory,
                        member.workgroup,
                        member.agent,
                        default_model=fallback_model,
                    )
                    if seat_key_entry is None and norm_key in ISOLATED_PROFILE_HARNESSES:
                        seat_pid = resolve_member_session_oauth_profile_id(
                            norm_key,
                            workflow.session_directory,
                            member.workgroup,
                            member.agent,
                            default_model=fallback_model,
                        )
                        seat_profile_dir = resolve_profile_config_dir(norm_key, seat_pid)
            for trace in traces:
                if not trace.cache_gap_samples:
                    continue
                trace_model = trace.root_model or fallback_model
                vendor_family = (
                    live_vendor
                    if live_vendor is not None
                    else resolve_vendor_cache_profile(
                        member.harness,
                        trace_model,
                        session_directory=workflow.session_directory,
                        profile_dir=seat_profile_dir,
                        member_key_entry=seat_key_entry,
                        env=base_env,
                    ).vendor_family
                )
                pool.record_samples(
                    harness=member.harness,
                    vendor_family=vendor_family,
                    model=trace_model,
                    conversation_key=trace.conversation_key,
                    samples=trace.cache_gap_samples,
                )


def _seed_runtime_model_from_usage(agent: BaseAgent, trace: PromptTokenTrace | None) -> None:
    """Seed `live_model_selection` from the root transcript model while preserving `--effort`."""
    runtime = agent.agent_runtime
    if (
        trace is None
        or not trace.root_model
        or not isinstance(runtime, AgentRuntime)
        or runtime.live_model_selection is not None
    ):
        return
    runtime.record_model_selection(trace.root_model, runtime.agent_config.effort)


def _configured_model_verified_in_history(
    configured_model: str | None,
    recorded_models: Sequence[str],
) -> bool:
    """Return whether `configured_model` already completed historical calls in `recorded_models`."""
    if not recorded_models:
        return False
    if not configured_model or not configured_model.strip():
        return True
    from forersi.agent_runtimes.account_profiles import models_match_quota_key
    from forersi.agent_runtimes.usage.pricing import pricing_slug_candidates

    configured_slugs = set(pricing_slug_candidates(configured_model))
    for recorded in recorded_models:
        if not recorded:
            continue
        if models_match_quota_key(configured_model, recorded):
            return True
        if configured_slugs and not configured_slugs.isdisjoint(pricing_slug_candidates(recorded)):
            return True
    return False
