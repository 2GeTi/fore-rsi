# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner session usage ledger, watermark guard, cache-sample pool, and coalesced persistence.

Composed onto `BaseWorkflow.usage_ledger` so all twelve mutable usage, watermark, prompt-trace,
vendor cache-sample, debounced `runtime/usage.json` write, and portable harness snapshot states
live under one transactional owner instead of scattered attributes mutated across workflows:

    turn / ephemeral / report / subworkflow update
      --> ensure_node_usage_loaded (locks resume watermarks before Turn 1)
      --> O(1) member delta or monotonic merge into by_node_usage & member_usage_watermarks
      --> ingest root-conversation CacheGapSample traces into root endpoint_cache_sample_pool
      --> persist_usage_coalesced (150ms burst debounce) + throttled portable harness snapshot
      --> notify_usage_listeners(summary)
"""

from __future__ import annotations

import asyncio
import os
import sqlite3
import time
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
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
from forersi.agent_runtimes.usage.summary import (
    MemberUsage,
    SessionUsageSummary,
    TokenUsage,
    build_session_usage_summary,
    collect_session_usage,
    collect_single_member_usage,
    latest_member_prompt_tokens,
    normalize_short_harness,
    read_saved_session_usage,
    save_session_usage,
)
from forersi.config import WorkflowConfig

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
    should_snapshot_harnesses: bool
    post_close_shutdown: bool = False


class SessionUsageLedger:
    """Single-owner usage, watermark, cache-sample, and coalesced persistence state for one workflow.

    Owned exclusively by `BaseWorkflow.usage_ledger`. External consumers read
    `cached_usage_summary`, `cached_member_usages`, and `endpoint_cache_sample_pool` without
    mutating internal watermarks, debounce timers, or portable snapshot handles directly.
    """

    def __init__(self, workflow: BaseWorkflow) -> None:
        """Initialize empty usage caches, watermarks, root cache-sample pool, and flush timers."""
        self._workflow = workflow
        self._node_usage_loaded: bool = False
        self._by_node_usage: dict[str, TokenUsage] = {}
        self._member_usage_watermarks: dict[str, TokenUsage] = {}
        self.cached_member_usages: dict[tuple[str, str, str], MemberUsage] = {}
        self.cached_usage_summary: SessionUsageSummary | None = None
        self.endpoint_cache_sample_pool: EndpointCacheSamplePool = EndpointCacheSamplePool()
        self._endpoint_cache_samples_hydrated: bool = False
        self._pending_usage_summary: SessionUsageSummary | None = None
        self._pending_usage_handle: asyncio.TimerHandle | None = None
        self._last_usage_written_at: float = 0.0
        self._last_portable_snapshot_at: float | None = None
        self._portable_snapshot_task: asyncio.Task[None] | None = None
        self._post_close_shutdown_active: bool = False
        self._shutdown_portable_snapshot_done: bool = False
        self._shutdown_usage_flushed: bool = False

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
        )
        self.cached_member_usages = {(m.workgroup, m.agent, m.harness): m for m in summary.members}
        if self._node_usage_loaded:
            self._by_node_usage = dict(summary.by_node)
            self._member_usage_watermarks = dict(summary.member_watermarks)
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
        self._node_usage_loaded = True
        workflow = self._workflow
        saved = read_saved_session_usage(workflow.session_directory)
        if saved is not None:
            self._by_node_usage = dict(saved.by_node)
            self._member_usage_watermarks = dict(saved.member_watermarks)
            self.cached_member_usages = {
                (m.workgroup, m.agent, m.harness): m for m in saved.members
            }
            self.cached_usage_summary = saved
        if workflow.resume:
            # Snapshot any pre-existing member transcripts lacking or exceeding a saved watermark
            # before the first resumed turn executes, preventing pre-crash spend from bleeding onto new nodes.
            live_baseline = self.collect_usage()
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
                        else _monotonic_max_token_usage(existing_wm, member.usage)
                    )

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

    def record_member_turn_usage(
        self,
        agent: BaseAgent,
        *,
        node_ids: Sequence[str] = (),
    ) -> None:
        """Attribute a member's newly consumed tokens/cost since its last turn watermark to `node_ids`.

        Called from `BaseAgent` at the end of every settled or interrupted workflow turn. Reads
        only the finishing member's transcript(s) in O(1) (`collect_single_member_usage`) and
        coalesces burst `runtime/usage.json` writes so large agent fleets avoid O(N^2) disk scans.
        """
        workflow = self._workflow
        with suppress(OSError, ValueError):
            self.ensure_node_usage_loaded()
            if self.cached_usage_summary is None and not self.cached_member_usages:
                self.collect_usage()
            short_harness = normalize_short_harness(agent.agent_runtime.harness_name)
            workgroup_name = agent.workgroup.workgroup_name
            agent_name = agent.agent_name
            member_key = (workgroup_name, agent_name, short_harness)

            live_member = collect_single_member_usage(
                workflow.session_directory,
                workgroup=workgroup_name,
                agent=agent_name,
                harness=short_harness,
                role_names=workflow.agent_roles.keys(),
            )
            prior_member = self.cached_member_usages.get(member_key)
            matched = (
                live_member
                if live_member is not None
                and (
                    prior_member is None
                    or live_member.usage.total_tokens >= prior_member.usage.total_tokens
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
                elif trace is None:
                    latest_prompt = latest_member_prompt_tokens(
                        workflow.session_directory,
                        workgroup_name,
                        agent_name,
                        short_harness,
                    )
                    if latest_prompt > 0:
                        observe_prompt(latest_prompt)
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
            self._cancel_pending_usage_timer()
            if not updated.is_empty:
                save_session_usage(workflow.session_directory, updated)
                self._last_usage_written_at = time.monotonic()
            workflow.notify_usage_listeners(updated)

    # ── Coalesced disk persistence, portable snapshots, and report merges ────

    def persist_usage_coalesced(self, summary: SessionUsageSummary) -> None:
        """Write `runtime/usage.json` immediately on idle or coalesce rapid multi-agent bursts."""
        if self._workflow.storage_abandoned or summary.is_empty:
            return
        self._pending_usage_summary = summary
        now = time.monotonic()
        if (now - self._last_usage_written_at) < 0.15:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop is not None:
                if self._pending_usage_handle is None:
                    self._pending_usage_handle = loop.call_later(0.15, self.flush_pending_usage)
                return
        self.flush_pending_usage()

    def flush_pending_usage(self) -> None:
        """Write any pending coalesced `SessionUsageSummary` snapshot to `runtime/usage.json`."""
        summary = self._pending_usage_summary
        self._cancel_pending_usage_timer()
        if summary is None or self._workflow.storage_abandoned or summary.is_empty:
            return
        with suppress(OSError):
            save_session_usage(self._workflow.session_directory, summary)
            self._last_usage_written_at = time.monotonic()
        self.schedule_portable_harness_snapshot()

    def schedule_portable_harness_snapshot(
        self, *, force: bool = False
    ) -> asyncio.Task[None] | None:
        """Offload throttled portable harness transcript mirroring to a background worker thread."""
        workflow = self._workflow
        if workflow.storage_abandoned or workflow.standby or workflow.shutting_down:
            return None
        existing = self._portable_snapshot_task
        if existing is not None and not existing.done():
            return existing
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
        self._last_portable_snapshot_at = now

        async def run_snapshot() -> None:
            try:
                # Break import cycle with session_snapshots -> agent_runtimes.
                from forersi.sessions.snapshots import (
                    snapshot_portable_harness_storage,
                )

                snapshotted = await asyncio.to_thread(
                    snapshot_portable_harness_storage,
                    workflow.session_directory,
                )
                if snapshotted:
                    self._last_portable_snapshot_at = time.monotonic()
            except (OSError, sqlite3.Error):
                pass
            finally:
                if self._portable_snapshot_task is task:
                    self._portable_snapshot_task = None

        task = loop.create_task(run_snapshot())
        self._portable_snapshot_task = task
        return task

    async def drain_and_snapshot_portable_storage(self) -> None:
        """Await any in-flight background harness snapshot and perform a final shutdown snapshot.

        Called by `runtime.run_settlement.execute_workflow_run` during uncancelled teardown after
        member runtimes have closed so relocated or resumed sessions retain complete transcripts.
        """
        workflow = self._workflow
        if self._post_close_shutdown_active and self._shutdown_portable_snapshot_done:
            return
        in_flight = self._portable_snapshot_task
        if in_flight is not None and not in_flight.done():
            try:
                await in_flight
            except asyncio.CancelledError:
                pass
            except (OSError, sqlite3.Error) as exc:
                logger.warning(
                    "In-flight portable harness snapshot failed during shutdown: {}", exc
                )
        try:
            from forersi.sessions.snapshots import snapshot_portable_harness_storage

            snapshotted = await asyncio.to_thread(
                snapshot_portable_harness_storage,
                workflow.session_directory,
            )
            if snapshotted:
                self._last_portable_snapshot_at = time.monotonic()
                if self._post_close_shutdown_active:
                    self._shutdown_portable_snapshot_done = True
        except (OSError, sqlite3.Error) as exc:
            logger.warning(
                "Final portable harness snapshot failed for {}: {}",
                workflow.session_directory,
                exc,
            )

    def flush_usage(
        self,
        *,
        active_seconds: float | None = None,
        items: Sequence[ExplorationItem] | None = None,
        force: bool = False,
    ) -> SessionUsageSummary:
        """Collect session usage and persist `<session>/runtime/usage.json` when non-empty."""
        self._cancel_pending_usage_timer()
        workflow = self._workflow
        if workflow.storage_abandoned:
            return SessionUsageSummary()
        if (
            self._post_close_shutdown_active
            and self._shutdown_usage_flushed
            and active_seconds is None
            and items is None
            and self.cached_usage_summary is not None
        ):
            return self.cached_usage_summary
        force_flush = force or workflow.shutting_down
        now = time.monotonic()
        if (
            not (self._post_close_shutdown_active and self._shutdown_portable_snapshot_done)
            and (
                force_flush
                or self._last_portable_snapshot_at is None
                or (now - self._last_portable_snapshot_at) >= 5.0
            )
        ):
            with suppress(OSError):
                # Break import cycle with session_snapshots -> agent_runtimes.
                from forersi.sessions.snapshots import (
                    snapshot_portable_harness_storage,
                )

                if snapshot_portable_harness_storage(workflow.session_directory):
                    self._last_portable_snapshot_at = time.monotonic()
                    if self._post_close_shutdown_active:
                        self._shutdown_portable_snapshot_done = True
        if (
            not force_flush
            and active_seconds is None
            and items is None
            and self.cached_usage_summary is not None
            and (time.monotonic() - self._last_usage_written_at) < 1.5
        ):
            return self.cached_usage_summary
        summary = self.collect_usage(active_seconds=active_seconds, items=items)
        if not summary.is_empty:
            save_session_usage(workflow.session_directory, summary)
            self._last_usage_written_at = time.monotonic()
        if self._post_close_shutdown_active:
            self._shutdown_usage_flushed = True
        return summary

    def refresh_from_subworkflow_usage(self) -> None:
        """Fold live nested subworkflow usage deltas into this parent session's summary and budgets."""
        workflow = self._workflow
        if workflow.storage_abandoned:
            return
        with suppress(OSError, ValueError):
            self.ensure_node_usage_loaded()
            updated = self.collect_usage(active_seconds=self.resolved_live_active_seconds())
            sidecar_watermarks_advanced = False
            for member in updated.members:
                # Advance watermarks strictly for nested sidecar members (`<sidecar>/<wg>`),
                # never disturbing root-member watermarks used for per-node attribution.
                if "/" not in member.workgroup:
                    continue
                wm_key = f"{member.workgroup}/{member.agent}/{member.harness}"
                existing_wm = self._member_usage_watermarks.get(wm_key)
                next_wm = (
                    member.usage
                    if existing_wm is None
                    else _monotonic_max_token_usage(existing_wm, member.usage)
                )
                if existing_wm is None or next_wm != existing_wm:
                    self._member_usage_watermarks[wm_key] = next_wm
                    sidecar_watermarks_advanced = True
            if sidecar_watermarks_advanced:
                updated = replace(updated, member_watermarks=dict(self._member_usage_watermarks))
                self.cached_usage_summary = updated
            if not updated.is_empty:
                if workflow.shutting_down:
                    save_session_usage(workflow.session_directory, updated)
                    self._last_usage_written_at = time.monotonic()
                else:
                    self.persist_usage_coalesced(updated)
            workflow.notify_usage_listeners(updated)

    def prepare_report_usage_inputs(self, *, has_final_outcome: bool) -> ReportUsageSnapshotInputs:
        """Cancel pending debounce writes, ensure watermarks loaded, and snapshot report inputs.

        Called by `TaskReportPublisher.publish_task_report` inside `_report_lock` before offloading
        `render_snapshot` to a worker thread so background report builds read a consistent ledger.
        """
        workflow = self._workflow
        self._cancel_pending_usage_timer()
        self.ensure_node_usage_loaded()

        now_mono = time.monotonic()
        recently_snapshotted = (
            (self._post_close_shutdown_active and self._shutdown_portable_snapshot_done)
            or (
                not workflow.shutting_down
                and self._last_portable_snapshot_at is not None
                and (now_mono - self._last_portable_snapshot_at) < 5.0
            )
        )
        should_snapshot_harnesses = not recently_snapshotted and (
            has_final_outcome
            or workflow.shutting_down
            or self._last_portable_snapshot_at is None
            or (now_mono - self._last_portable_snapshot_at)
            >= workflow.PORTABLE_SNAPSHOT_MIN_INTERVAL_SECONDS
        )
        ephemeral_members = tuple(
            member
            for key, member in self.cached_member_usages.items()
            if key[2].startswith("ephemeral:")
        )
        return ReportUsageSnapshotInputs(
            by_node=dict(self._by_node_usage),
            member_watermarks=dict(self._member_usage_watermarks),
            ephemeral_members=ephemeral_members,
            should_snapshot_harnesses=should_snapshot_harnesses,
            post_close_shutdown=self._post_close_shutdown_active,
        )

    def merge_report_usage_snapshot(
        self,
        usage_snapshot: SessionUsageSummary,
        *,
        active_seconds: int,
        snapshotted_harnesses: bool,
        post_close_shutdown: bool = False,
    ) -> SessionUsageSummary:
        """Monotonically fold an off-loop report `SessionUsageSummary` back into the live ledger.

        Called by `TaskReportPublisher.publish_task_report` after `asyncio.to_thread` finishes so
        concurrent turn updates that landed while rendering are never overwritten.
        """
        workflow = self._workflow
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
                nusage if prev_n is None else _monotonic_max_token_usage(prev_n, nusage)
            )
        for wkey, wusage in usage_snapshot.member_watermarks.items():
            prev_w = self._member_usage_watermarks.get(wkey)
            self._member_usage_watermarks[wkey] = (
                wusage if prev_w is None else _monotonic_max_token_usage(prev_w, wusage)
            )
        merged_summary = build_session_usage_summary(
            tuple(self.cached_member_usages.values()),
            by_node=self._by_node_usage,
            member_watermarks=self._member_usage_watermarks,
            active_seconds=max(active_seconds, usage_snapshot.active_seconds or 0)
            or usage_snapshot.active_seconds,
            experiment_seconds=usage_snapshot.experiment_seconds,
            experiment_unit_seconds=usage_snapshot.experiment_unit_seconds,
        )
        self.cached_usage_summary = merged_summary
        is_authoritative_post_close = post_close_shutdown and self._post_close_shutdown_active
        if snapshotted_harnesses:
            self._last_portable_snapshot_at = time.monotonic()
            if is_authoritative_post_close:
                self._shutdown_portable_snapshot_done = True
        if not workflow.storage_abandoned and not merged_summary.is_empty:
            try:
                save_session_usage(workflow.session_directory, merged_summary)
                self._last_usage_written_at = time.monotonic()
                if is_authoritative_post_close:
                    self._shutdown_usage_flushed = True
            except OSError as error:
                logger.warning(
                    "Could not persist session usage summary for {}: {}",
                    workflow.session_directory,
                    error,
                )
        elif is_authoritative_post_close and not workflow.storage_abandoned:
            self._shutdown_usage_flushed = True
        return merged_summary

    # ── Internal helpers ──────────────────────────────────────────────────────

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


def _monotonic_max_token_usage(left: TokenUsage, right: TokenUsage) -> TokenUsage:
    """Return element-wise monotonic maximum across two `TokenUsage` snapshots."""
    return TokenUsage(
        turns=max(left.turns, right.turns),
        input_tokens=max(left.input_tokens, right.input_tokens),
        cache_read_tokens=max(left.cache_read_tokens, right.cache_read_tokens),
        cache_write_tokens=max(left.cache_write_tokens, right.cache_write_tokens),
        output_tokens=max(left.output_tokens, right.output_tokens),
        cost_usd=round(max(left.cost_usd, right.cost_usd), 6),
        priced_tokens=max(left.priced_tokens, right.priced_tokens),
        unpriced_tokens=max(left.unpriced_tokens, right.unpriced_tokens),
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
