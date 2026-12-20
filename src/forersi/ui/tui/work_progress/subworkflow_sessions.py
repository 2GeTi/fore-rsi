# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Subworkflow and subordinate task-session discovery, caching, and node attribution for `Work progress`.

Resolves child subworkflows (`<session>/subworkflows/<name>/` and `runtime/subworkflows.json`) and
Workflow-layer managed inner sessions (`checkpoint.json`, sibling `workflow.json`, and `workflow_archive/`)
onto their owning exploration `#ID`s (`NodeInnerSession`) and session-wide `Overview` / sidebar
summaries (`InnerSessionSummary`) while caching SQLite and `knowledge_base/` counts by `mtime_ns`.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger

from forersi.agent_runtimes.base_runtime import AGENT_STATE_METADATA_KEY, member_pane_key
from forersi.agent_runtimes.saved_transcript import (
    discover_saved_members,
    format_dormant_member_transcript,
    list_saved_member_transcript_files,
    resolve_external_session_member_roster,
    workgroup_order,
)
from forersi.config import UiLanguage, WorkflowConfig
from forersi.sessions.manager import resolve_session_storage
from forersi.ui.tui.coordinator_attach import (
    build_coordinator_attach_command,
    query_outer_pane_views,
)
from forersi.ui.tui.tui_runner import inside_forersi_pane
from forersi.utils.terminal import (
    call_terminal_rpc,
    can_subscribe_terminal_events,
    ensure_terminal_pane,
    list_terminal_panes,
    run_terminal,
    subscribe_terminal_events,
)
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationPool
from forersi.workflow_runtimes.knowledge_base import (
    KNOWLEDGE_KIND,
    META_KNOWLEDGE_KIND,
    KnowledgeBase,
)
from forersi.workflow_runtimes.session_location import match_session_workspace_node_id
from forersi.workflow_runtimes.subworkflows import (
    SubworkflowBinding,
    discover_session_subworkflows,
)
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

__all__ = [
    "ChildSessionStatsCache",
    "InnerSessionPaneRegistry",
    "InnerSessionSummary",
    "NodeInnerSession",
    "file_stat_signature",
    "format_inner_session_catalog_token",
    "resolve_node_inner_sessions",
    "summarize_inner_sessions",
]

RSI_CHECKPOINT_KEYS = (
    "candidate_inner_sessions",
    "managed_inner_sessions",
    "active_inner_session",
    "observing_candidate_id",
)


@dataclass(frozen=True, slots=True)
class NodeInnerSession:
    """Subordinate subworkflow or inner task session associated with an exploration node."""

    name: str
    live: bool = False
    workflow_name: str = ""
    state: str = ""
    summary: str = ""
    directory: Path | None = None
    node_count: int = 0
    mature_count: int = 0
    knowledge_count: int = 0


@dataclass(frozen=True, slots=True)
class InnerSessionSummary:
    """Session-wide summary of one subordinate subworkflow or inner task session."""

    name: str
    directory: Path
    live: bool
    state: str
    node_ids: tuple[str, ...]
    primary_node_id: str | None
    primary_node_name: str
    inner_node_count: int
    inner_mature_count: int
    workflow_name: str = ""
    knowledge_count: int = 0
    summary: str = ""
    managed: bool = False
    actionable: bool = True


type ChildSessionStatsCache = dict[Path, CachedChildStats]


class InnerSessionPaneRegistry:
    """Synchronize zero-PTY dormant member panes and on-focus native Coordinator attach panes.

    Synchronization flow:
        `sync(root_session_directory, inner_sessions, language, entry_archive_path)`
          --> evict removed inner sessions (`pane.remove` + drop `MountedInnerSessionPanes`)
          --> query outer `viewed_pane_ids` + `panes_by_key` (`session.snapshot`)
          --> for each active inner session:
                +-- in-process live subworkflow (same host PID) --> track native `AgentRuntime` panes
                +-- external live `global/coordinator` (viewed) --> promote `coordinator_attach` PTY pane
                +-----------------------------------------------> mount/suspend zero-PTY `dormant` pane
    """

    def __init__(self) -> None:
        """Initialize an empty per-session terminal-pane mount map."""
        self.sessions: dict[str, MountedInnerSessionPanes] = {}
        self.reconciled_server_panes = False
        self.focus_listener_task: asyncio.Task[None] | None = None
        self.sync_lock = asyncio.Lock()
        self.closed = False

    @property
    def has_mounted_panes(self) -> bool:
        """Return `True` when any subordinate inner session currently owns terminal panes."""
        return bool(self.sessions)

    async def close(self) -> None:
        """Cancel any active focus-event listener when `WorkProgressApp` unmounts."""
        self.closed = True
        listener, self.focus_listener_task = self.focus_listener_task, None
        if listener is not None:
            if not listener.done():
                listener.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await listener

    def ensure_focus_listener(
        self,
        terminal_session: str,
        on_focus_change: Any,
    ) -> None:
        """Subscribe to `pane.focused` / `pane.closed` so clicking an inner Coordinator wakes in `<10 ms`."""
        if self.closed or not callable(on_focus_change):
            return
        if self.focus_listener_task is not None and not self.focus_listener_task.done():
            return
        if not can_subscribe_terminal_events(terminal_session):
            return
        self.focus_listener_task = asyncio.create_task(
            self.watch_focus_events(terminal_session, on_focus_change)
        )

    async def watch_focus_events(self, terminal_session: str, on_focus_change: Any) -> None:
        """Invoke `on_focus_change` whenever a pane gains focus or closes in `terminal_session`."""
        while not self.closed:
            try:
                async for envelope in subscribe_terminal_events(
                    terminal_session,
                    [{"type": "pane.focused"}, {"type": "pane.closed"}],
                ):
                    if self.closed:
                        return
                    if envelope.get("event") in ("pane_focused", "pane_closed"):
                        await on_focus_change()
            except asyncio.CancelledError:
                raise
            except Exception as error:
                logger.debug(
                    "Inner-session focus listener for {} disconnected: {}",
                    terminal_session,
                    error,
                )
            if not self.closed:
                await asyncio.sleep(1.0)

    async def sync(
        self,
        *,
        root_session_directory: Path,
        inner_sessions: Sequence[InnerSessionSummary],
        language: UiLanguage,
        entry_archive_path: Path | None,
    ) -> None:
        """Mount, refresh, or tear down sidebar member panes for `inner_sessions`."""
        async with self.sync_lock:
            await self.sync_locked(
                root_session_directory=root_session_directory,
                inner_sessions=inner_sessions,
                language=language,
                entry_archive_path=entry_archive_path,
            )

    async def sync_locked(
        self,
        *,
        root_session_directory: Path,
        inner_sessions: Sequence[InnerSessionSummary],
        language: UiLanguage,
        entry_archive_path: Path | None,
    ) -> None:
        """Execute one serialized sidebar pane synchronization pass while holding `sync_lock`."""
        if not inside_forersi_pane():
            self.reconciled_server_panes = True
            return
        terminal_session = os.environ.get("HERDR_SESSION") or root_session_directory.name
        workspace_id = os.environ.get("HERDR_WORKSPACE_ID")
        if not workspace_id:
            self.reconciled_server_panes = True
            return
        working_directory = Path(tempfile.gettempdir())
        active_session_names = {
            session.name for session in inner_sessions if session.directory.is_dir()
        }
        if not self.reconciled_server_panes:
            self.reconciled_server_panes = await self.evict_orphaned_server_inner_panes(
                terminal_session=terminal_session,
                active_session_names=active_session_names,
            )
        for stale_name in tuple(self.sessions):
            if stale_name not in active_session_names:
                stale_state = self.sessions.pop(stale_name)
                for pane_key, terminal_id in stale_state.pane_terminals.items():
                    with suppress(OSError, subprocess.CalledProcessError):
                        removed = await call_terminal_rpc(
                            terminal_session,
                            "pane.remove",
                            {"key": pane_key, "terminal_id": terminal_id},
                        )
                        if removed is None:
                            await run_terminal(
                                ["pane", "remove", "--key", pane_key, "--terminal-id", terminal_id],
                                terminal_session,
                                capture_output=True,
                            )

        viewed_pane_ids, panes_by_key = await query_outer_pane_views(terminal_session)
        console_environment = (
            {"PYTHONPATH": str(entry_archive_path)} if entry_archive_path is not None else None
        )
        raw_root_record = read_raw_workflow_record(root_session_directory) or {}
        raw_root_pid = raw_root_record.get("pid")
        root_host_pid = (
            raw_root_pid
            if isinstance(raw_root_pid, int) and not isinstance(raw_root_pid, bool)
            else 0
        )
        for inner_session in inner_sessions:
            session_directory = inner_session.directory
            if not session_directory.is_dir():
                continue
            states_file = session_directory / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json"
            harnesses_directory = (
                session_directory
                / WorkflowConfig.RUNTIME_DIR_NAME
                / WorkflowConfig.HARNESSES_DIR_NAME
            )
            raw_inner_record = read_raw_workflow_record(session_directory) or {}
            is_ssh_mirror = bool(str(raw_inner_record.get("remote_ssh_target") or "").strip())
            raw_inner_pid = raw_inner_record.get("pid")
            inner_host_pid = (
                raw_inner_pid
                if isinstance(raw_inner_pid, int) and not isinstance(raw_inner_pid, bool)
                else 0
            )
            if (
                inner_session.live
                and not is_ssh_mirror
                and root_host_pid > 0
                and inner_host_pid == root_host_pid
            ):
                mounted_state = self.sessions.setdefault(
                    inner_session.name,
                    MountedInnerSessionPanes(),
                )
                prefix = f"forersi.inner.{inner_session.name}."
                for managed_key, (_, terminal_id, _) in panes_by_key.items():
                    if managed_key.startswith(prefix):
                        mounted_state.pane_terminals[managed_key] = terminal_id
                mounted_state.member_signatures.clear()
                mounted_state.session_signature = ("in_process_live", inner_host_pid)
                continue
            states_signature = file_stat_signature(states_file)
            harnesses_signature = harnesses_tree_signature(harnesses_directory)
            raw_states: Mapping[str, Any] | None = None
            transcript_signatures: list[tuple[str, tuple[int, int] | None]] = []
            if states_signature is not None and not is_ssh_mirror:
                try:
                    loaded = json.loads(states_file.read_text(encoding="utf-8"))
                    raw_states = loaded if isinstance(loaded, Mapping) else None
                except (OSError, UnicodeError, json.JSONDecodeError):
                    raw_states = None
                if raw_states is not None:
                    for entry in raw_states.get("members", ()) or ():
                        if isinstance(entry, Mapping):
                            transcript_path = str(entry.get("transcript_path") or "").strip()
                            if transcript_path:
                                transcript_signatures.append(
                                    (transcript_path, file_stat_signature(Path(transcript_path)))
                                )
            coord_pane_key = (
                f"forersi.inner.{inner_session.name}.{member_pane_key('global', 'coordinator')}"
            )
            existing_coord = panes_by_key.get(coord_pane_key)
            coord_attach_live = bool(
                inner_session.live
                and existing_coord is not None
                and existing_coord[0]
                and existing_coord[0] in viewed_pane_ids
            )
            combined_signature = (
                inner_session.live,
                inner_session.state,
                coord_attach_live,
                states_signature,
                harnesses_signature,
                tuple(transcript_signatures),
            )
            mounted_state = self.sessions.setdefault(
                inner_session.name,
                MountedInnerSessionPanes(),
            )
            mounted_panes_intact = all(
                panes_by_key.get(pane_key, ("", "", True))[1] == terminal_id
                for pane_key, terminal_id in mounted_state.pane_terminals.items()
            ) and (existing_coord is None or existing_coord[2] == (not coord_attach_live))
            if mounted_panes_intact and mounted_state.session_signature == combined_signature:
                continue

            saved_pairs = await asyncio.to_thread(discover_saved_members, session_directory)
            roster = resolve_external_session_member_roster(
                session_directory,
                workflow_state=inner_session.state,
                session_live=inner_session.live,
                saved_pairs=saved_pairs,
            )
            all_mounted = True
            active_pane_keys: set[str] = set()
            for (
                workgroup_name,
                agent_name,
                member_state,
                model_badge,
                transcript_path,
            ) in roster:
                pane_key = (
                    f"forersi.inner.{inner_session.name}."
                    f"{member_pane_key(workgroup_name, agent_name)}"
                )
                active_pane_keys.add(pane_key)
                existing_pane = panes_by_key.get(pane_key)
                existing_pane_id = existing_pane[0] if existing_pane is not None else ""
                existing_dormant = existing_pane[2] if existing_pane is not None else True
                is_live_coordinator = (
                    inner_session.live
                    and workgroup_name == "global"
                    and agent_name == "coordinator"
                )
                attach_live_now = bool(
                    is_live_coordinator and existing_pane_id and existing_pane_id in viewed_pane_ids
                )
                transcript_signature: object = (
                    file_stat_signature(Path(transcript_path))
                    if (transcript_path and not is_ssh_mirror)
                    else None
                )
                if transcript_signature is None and not attach_live_now:
                    saved_files = await asyncio.to_thread(
                        list_saved_member_transcript_files,
                        session_directory,
                        workgroup_name,
                        agent_name,
                    )
                    transcript_signature = (
                        len(saved_files),
                        *(file_stat_signature(path) for path in saved_files[-4:]),
                    )
                member_signature = (
                    inner_session.live,
                    is_live_coordinator,
                    attach_live_now,
                    member_state,
                    model_badge,
                    language,
                    transcript_signature,
                )
                server_matches_mode = existing_pane is not None and (
                    existing_dormant == (not attach_live_now)
                )
                if (
                    server_matches_mode
                    and mounted_state.member_signatures.get((workgroup_name, agent_name))
                    == member_signature
                ):
                    continue
                pane_tokens = {
                    "forersi_inner_session": inner_session.name,
                    "forersi_group": workgroup_name,
                    "forersi_group_order": workgroup_order(workgroup_name),
                    "forersi_member": agent_name,
                    AGENT_STATE_METADATA_KEY: member_state,
                }
                try:
                    if attach_live_now:
                        pane_location = await ensure_terminal_pane(
                            terminal_session,
                            key=pane_key,
                            working_directory=working_directory,
                            workspace_id=workspace_id,
                            label=f"{inner_session.name}:{workgroup_name}/{agent_name}",
                            command=build_coordinator_attach_command(
                                session_directory,
                                fallback_session_name=inner_session.name,
                            ),
                            environment=console_environment,
                            tokens=pane_tokens,
                            dormant=False,
                        )
                        mounted_state.pane_terminals[pane_key] = pane_location["terminal_id"]
                        mounted_state.member_signatures[workgroup_name, agent_name] = (
                            member_signature
                        )
                        continue

                    live_headless = inner_session.live and (
                        member_state == "running" or is_live_coordinator
                    )
                    rendered_transcript = await asyncio.to_thread(
                        format_dormant_member_transcript,
                        session_directory,
                        workgroup_name,
                        agent_name,
                        model_label=model_badge,
                        live_headless=live_headless,
                    )
                    pane_location = await ensure_terminal_pane(
                        terminal_session,
                        key=pane_key,
                        working_directory=working_directory,
                        workspace_id=workspace_id,
                        label=f"{inner_session.name}:{workgroup_name}/{agent_name}",
                        tokens=pane_tokens,
                        dormant=True,
                        dormant_text=rendered_transcript,
                    )
                    mounted_state.pane_terminals[pane_key] = pane_location["terminal_id"]
                    mounted_state.member_signatures[workgroup_name, agent_name] = member_signature
                except (OSError, subprocess.CalledProcessError) as error:
                    all_mounted = False
                    logger.debug(
                        "Skipping inner pane mount for {}/{}/{}: {}",
                        inner_session.name,
                        workgroup_name,
                        agent_name,
                        error,
                    )
            for stale_key in set(mounted_state.pane_terminals) - active_pane_keys:
                mounted_state.pane_terminals.pop(stale_key, None)
            if all_mounted:
                mounted_state.session_signature = combined_signature

    async def evict_orphaned_server_inner_panes(
        self,
        *,
        terminal_session: str,
        active_session_names: set[str],
    ) -> bool:
        """Remove `forersi.inner.<name>.*` panes left in `terminal_session` across viewer reloads."""
        raw_panes = await list_terminal_panes(terminal_session)
        if raw_panes is None:
            return False
        for entry in raw_panes:
            managed_key = str(entry.get("managed_key") or entry.get("key") or "")
            terminal_id = str(entry.get("terminal_id") or "")
            if not managed_key.startswith("forersi.inner.") or not terminal_id:
                continue
            tokens = entry.get("tokens")
            inner_name = (
                str(tokens.get("forersi_inner_session") or "").strip()
                if isinstance(tokens, Mapping)
                else ""
            )
            if not inner_name:
                remainder = managed_key.removeprefix("forersi.inner.")
                inner_name = remainder.split(".forersi.agent/", 1)[0].strip()
            if not inner_name or inner_name in active_session_names:
                continue
            with suppress(OSError, subprocess.CalledProcessError):
                removed = await call_terminal_rpc(
                    terminal_session,
                    "pane.remove",
                    {"key": managed_key, "terminal_id": terminal_id},
                )
                if removed is None:
                    await run_terminal(
                        ["pane", "remove", "--key", managed_key, "--terminal-id", terminal_id],
                        terminal_session,
                        capture_output=True,
                    )
        return True


def resolve_node_inner_sessions(
    session_directory: Path,
    items: Sequence[ExplorationItem],
    raw_checkpoint: Mapping[str, Any] | None,
    *,
    stats_cache: ChildSessionStatsCache | None = None,
    discovered_subworkflows: Sequence[SubworkflowBinding] | None = None,
) -> dict[str, tuple[NodeInnerSession, ...]]:
    """Map exploration `#ID`s to their subordinate subworkflows and inner task sessions (`live` first).

    Resolution flow:
        index node workspaces + discover `subworkflows/` & `runtime/subworkflows.json`
            --> [no subworkflows, no RSI checkpoint keys, & no workflow workspaces] --> return `{}`
            --> collect explicit per-node bindings (`subworkflows`, `checkpoint.json`, `#0` references)
            --> match live vs historical sibling/child `workflow_spec`, `active_workflow.json`, & archive
            --> enrich each unique child directory once via `mtime_ns`-cached `inspect_child_stats`
    """
    if not items:
        return {}
    session_root = session_directory.resolve()
    output_root = session_root.parent.resolve()
    workspaces_root = (session_root / WorkflowConfig.WORKSPACES_DIR_NAME).resolve()

    node_ids, ws_path_to_id = index_node_workspaces(items)
    subworkflows = (
        tuple(discovered_subworkflows)
        if discovered_subworkflows is not None
        else discover_session_subworkflows(session_root)
    )
    has_rsi_ckpt = isinstance(raw_checkpoint, Mapping) and any(
        key in raw_checkpoint for key in RSI_CHECKPOINT_KEYS
    )
    has_workflow_workspace = any((ws / "workflow.py").is_file() for ws in ws_path_to_id)
    if not has_rsi_ckpt and not has_workflow_workspace and not subworkflows:
        return {}

    candidate_dirs: dict[str, Path] = {sub.name: sub.directory for sub in subworkflows}
    subworkflow_by_name = {sub.name: sub for sub in subworkflows}
    explicit_by_node: dict[str, list[str]] = {}
    for sub in subworkflows:
        if sub.node_id and sub.node_id in node_ids:
            explicit_by_node.setdefault(sub.node_id, []).append(sub.name)

    excluded_refs = excluded_reference_session_names(
        session_root,
        raw_checkpoint,
        output_root=output_root,
    )
    collect_checkpoint_bindings(
        raw_checkpoint,
        session_root=session_root,
        output_root=output_root,
        node_ids=node_ids,
        candidate_dirs=candidate_dirs,
        explicit_by_node=explicit_by_node,
        excluded_names=excluded_refs,
    )
    if has_rsi_ckpt or has_workflow_workspace:
        with suppress(OSError):
            for sibling_dir in sorted(output_root.iterdir()):
                if (
                    sibling_dir != session_root
                    and sibling_dir.name not in excluded_refs
                    and (sibling_dir / "runtime" / "workflow.json").is_file()
                ):
                    candidate_dirs.setdefault(sibling_dir.name, sibling_dir.resolve())

    live_by_node, historical_by_node = classify_candidate_directories(
        session_root=session_root,
        candidate_dirs=candidate_dirs,
        subworkflow_by_name=subworkflow_by_name,
        node_ids=node_ids,
        ws_path_to_id=ws_path_to_id,
        workspaces_root=workspaces_root,
    )

    local_meta: dict[str, tuple[str, str, str, int, int, int]] = {}
    resolved_map: dict[str, tuple[NodeInnerSession, ...]] = {}
    for candidate_id in node_ids:
        seen: set[str] = set()
        ordered: list[NodeInnerSession] = []
        for is_live_bucket, bucket in (
            (True, live_by_node.get(candidate_id, ())),
            (False, historical_by_node.get(candidate_id, ())),
            (False, explicit_by_node.get(candidate_id, ())),
        ):
            for child_name in bucket:
                if child_name in seen:
                    continue
                seen.add(child_name)
                (
                    workflow_name,
                    state_value,
                    summary_value,
                    total_nodes,
                    mature_nodes,
                    knowledge_count,
                ) = resolve_child_metadata(
                    child_name,
                    candidate_dirs=candidate_dirs,
                    subworkflow_by_name=subworkflow_by_name,
                    local_meta=local_meta,
                    stats_cache=stats_cache,
                )
                live_flag = True if is_live_bucket else (state_value == "running")
                ordered.append(
                    NodeInnerSession(
                        name=child_name,
                        live=live_flag,
                        workflow_name=workflow_name,
                        state="running" if live_flag else state_value,
                        summary=summary_value,
                        directory=candidate_dirs.get(child_name),
                        node_count=total_nodes,
                        mature_count=mature_nodes,
                        knowledge_count=knowledge_count,
                    )
                )
        if ordered:
            resolved_map[candidate_id] = tuple(ordered)
    return resolved_map


def summarize_inner_sessions(
    session_directory: Path,
    items: Sequence[ExplorationItem],
    raw_checkpoint: Mapping[str, Any] | None,
    node_inner_sessions: Mapping[str, Sequence[NodeInnerSession]],
    *,
    stats_cache: ChildSessionStatsCache | None = None,
    discovered_subworkflows: Sequence[SubworkflowBinding] | None = None,
) -> tuple[InnerSessionSummary, ...]:
    """Summarize unique subordinate subworkflows and task sessions for `Overview` and the sidebar."""
    session_root = session_directory.resolve()
    subworkflows = (
        tuple(discovered_subworkflows)
        if discovered_subworkflows is not None
        else discover_session_subworkflows(session_root)
    )
    has_managed = isinstance(raw_checkpoint, Mapping) and bool(
        raw_checkpoint.get("active_inner_session") or raw_checkpoint.get("managed_inner_sessions")
    )
    if not node_inner_sessions and not has_managed and not subworkflows:
        return ()

    output_root = session_root.parent.resolve()
    sub_root = (session_root / WorkflowConfig.SUBWORKFLOWS_DIR_NAME).resolve()
    items_by_id = {item.exploration_id: item for item in items if item.exploration_id}
    ordered_item_ids = [item.exploration_id for item in items if item.exploration_id]
    sub_by_name = {sub.name: sub for sub in subworkflows}
    target_dirs: dict[str, Path] = {}

    def register(raw_ref: str | None, explicit_dir: Path | None = None) -> str | None:
        if explicit_dir is not None and explicit_dir.is_dir() and explicit_dir != session_root:
            key = (raw_ref or explicit_dir.name).strip() or explicit_dir.name
            target_dirs.setdefault(key, explicit_dir.resolve())
            return key
        child_directory = resolve_session_ref_dir(
            raw_ref,
            session_root=session_root,
            output_root=output_root,
            sub_root=sub_root,
        )
        if child_directory is None or not child_directory.is_dir():
            return None
        target_dirs.setdefault(child_directory.name, child_directory)
        return child_directory.name

    for sub in subworkflows:
        register(sub.name, sub.directory)
    existing_node_meta: dict[str, NodeInnerSession] = {}
    for inner_list in node_inner_sessions.values():
        for inner_entry in inner_list:
            existing_node_meta.setdefault(inner_entry.name, inner_entry)
            register(inner_entry.name, inner_entry.directory)

    has_rsi_checkpoint = isinstance(raw_checkpoint, Mapping) and any(
        key in raw_checkpoint for key in RSI_CHECKPOINT_KEYS
    )
    active_name: str | None = None
    managed_order: list[str] = []
    managed_names: set[str] = set()
    if isinstance(raw_checkpoint, Mapping):
        raw_managed = raw_checkpoint.get("managed_inner_sessions")
        if isinstance(raw_managed, list):
            for entry in raw_managed:
                if (
                    isinstance(entry, str)
                    and (registered := register(entry)) is not None
                    and registered not in managed_names
                ):
                    managed_names.add(registered)
                    managed_order.append(registered)
        raw_active = raw_checkpoint.get("active_inner_session")
        if isinstance(raw_active, str):
            active_name = register(raw_active)
            if active_name is not None and active_name not in managed_names:
                managed_names.add(active_name)
                managed_order.append(active_name)
    actionable_managed_name = active_name or (managed_order[-1] if managed_order else None)

    if not target_dirs:
        return ()

    staged_entries: list[
        tuple[str, Path, bool, str, tuple[str, ...], str | None, str, int, int, str, int, str]
    ] = []
    for child_name, child_directory in target_dirs.items():
        bound_nodes: list[str] = []
        live_node_id: str | None = None
        for candidate_id in ordered_item_ids:
            for inner_entry in node_inner_sessions.get(candidate_id, ()):
                if inner_entry.name == child_name:
                    if candidate_id not in bound_nodes:
                        bound_nodes.append(candidate_id)
                    if inner_entry.live:
                        live_node_id = candidate_id

        bound_sub = sub_by_name.get(child_name)
        if (
            bound_sub is not None
            and bound_sub.node_id
            and bound_sub.node_id not in bound_nodes
            and bound_sub.node_id in items_by_id
        ):
            bound_nodes.append(bound_sub.node_id)

        known = existing_node_meta.get(child_name)
        if known is not None and known.directory == child_directory:
            raw_state = known.state
            workflow_name = known.workflow_name
            total_nodes = known.node_count
            mature_nodes = known.mature_count
            knowledge_count = known.knowledge_count
            cached_summary = known.summary
        else:
            wf_info = read_observed_workflow_session(child_directory)
            raw_wf = read_raw_workflow_record(child_directory) or {}
            raw_state = (
                str((wf_info or {}).get("state") or raw_wf.get("state") or "").strip().lower()
            )
            workflow_name = str(
                (wf_info or {}).get("workflow_name")
                or raw_wf.get("workflow_name")
                or (bound_sub.workflow_name if bound_sub else "")
                or ""
            ).strip()
            stats = inspect_child_stats(child_directory, stats_cache=stats_cache)
            total_nodes = stats.total_nodes
            mature_nodes = stats.mature_nodes
            knowledge_count = stats.knowledge_count
            cached_summary = stats.outcome_summary

        is_live = raw_state == "running" or live_node_id is not None
        state = "running" if is_live else (raw_state or "completed")
        primary_id = live_node_id or (bound_nodes[-1] if bound_nodes else None)
        primary_name = (
            items_by_id[primary_id].name if primary_id and primary_id in items_by_id else ""
        )
        summary_text = (bound_sub.summary if (bound_sub and bound_sub.summary) else "") or (
            cached_summary if not is_live else ""
        )
        staged_entries.append(
            (
                child_name,
                child_directory,
                is_live,
                state,
                tuple(bound_nodes),
                primary_id,
                primary_name,
                total_nodes,
                mature_nodes,
                workflow_name,
                knowledge_count,
                summary_text,
            )
        )

    any_live_detached = any(
        is_live and child_directory.resolve().parent != sub_root
        for _, child_directory, is_live, *_ in staged_entries
    )
    summaries: list[InnerSessionSummary] = []
    for (
        child_name,
        child_directory,
        is_live,
        state,
        bound_nodes_tuple,
        primary_id,
        primary_name,
        total_nodes,
        mature_nodes,
        workflow_name,
        knowledge_count,
        summary_text,
    ) in staged_entries:
        is_subworkflow = child_directory.resolve().parent == sub_root
        is_managed = child_name in managed_names
        if is_subworkflow:
            is_actionable = False
        elif has_rsi_checkpoint or actionable_managed_name is not None:
            is_actionable = (
                actionable_managed_name is not None
                and child_name == actionable_managed_name
                and (is_live or not any_live_detached)
            )
        else:
            is_actionable = is_live or not any_live_detached
        summaries.append(
            InnerSessionSummary(
                name=child_name,
                directory=child_directory,
                live=is_live,
                state=state,
                node_ids=bound_nodes_tuple,
                primary_node_id=primary_id,
                primary_node_name=primary_name,
                inner_node_count=total_nodes,
                inner_mature_count=mature_nodes,
                workflow_name=workflow_name,
                knowledge_count=knowledge_count,
                summary=summary_text,
                managed=is_managed,
                actionable=is_actionable,
            )
        )

    summaries.sort(
        key=lambda entry: (
            0 if entry.live else 1,
            0 if entry.name == active_name else 1,
            -(
                int(entry.primary_node_id)
                if entry.primary_node_id is not None and entry.primary_node_id.isdigit()
                else -1
            ),
            entry.name,
        )
    )
    return tuple(summaries)


def format_inner_session_catalog_token(summaries: Sequence[InnerSessionSummary]) -> str:
    """Serialize `summaries` as `<name>|<#node>|<live>;...` for the left terminal sidebar."""
    parts: list[str] = []
    for entry in summaries:
        clean_name = entry.name.replace("|", "-").replace(";", "-")
        badge = f"#{entry.primary_node_id}" if entry.primary_node_id is not None else ""
        live_flag = "1" if entry.live else "0"
        parts.append(f"{clean_name}|{badge}|{live_flag}")
    return ";".join(parts)


def file_stat_signature(path: Path | None) -> tuple[int, int] | None:
    """Return `(st_mtime_ns, st_size)` for `path`, or `None` when absent."""
    if path is None:
        return None
    try:
        stat_result = path.stat()
    except OSError:
        return None
    return (stat_result.st_mtime_ns, stat_result.st_size)


# ----------------------------------------------------------------------
# Child-directory inspection, mtime_ns caching, and lineage matching
# ----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CachedChildStats:
    """Cached SQLite pool counts, session knowledge count, and 1-line outcome for a child directory."""

    db_sig: tuple[int, int] | None
    kb_sig: tuple[tuple[str, int, int], ...] | None
    total_nodes: int
    mature_nodes: int
    knowledge_count: int
    outcome_summary: str


@dataclass(slots=True)
class MountedInnerSessionPanes:
    """Incremental terminal-pane mount state owned for one subordinate inner session."""

    session_signature: object = None
    pane_terminals: dict[str, str] = field(default_factory=dict)
    member_signatures: dict[tuple[str, str], object] = field(default_factory=dict)


def index_node_workspaces(
    items: Sequence[ExplorationItem],
) -> tuple[set[str], dict[Path, str]]:
    """Build `(node_ids, resolved_workspace_to_id)` from `items`."""
    node_ids: set[str] = set()
    ws_path_to_id: dict[Path, str] = {}
    for item in items:
        if not item.exploration_id:
            continue
        node_ids.add(item.exploration_id)
        if item.code_workspace_path:
            with suppress(OSError):
                ws_path_to_id[Path(item.code_workspace_path).resolve()] = item.exploration_id
    return node_ids, ws_path_to_id


def resolve_session_ref_dir(
    raw_ref: str | None,
    *,
    session_root: Path,
    output_root: Path,
    sub_root: Path | None = None,
) -> Path | None:
    """Resolve `raw_ref` against explicit paths, `<session>/subworkflows/`, or `<output_root>/`."""
    if not raw_ref or not raw_ref.strip():
        return None
    cleaned = raw_ref.strip()
    normalized = cleaned.replace("\\", "/").rstrip("/")
    leaf_name = normalized.rsplit("/", 1)[-1]
    candidate = Path(cleaned).expanduser()
    target_dir: Path | None = None
    if candidate.is_absolute() or len(candidate.parts) > 1 or "/" in normalized:
        resolved_candidate = candidate.resolve()
        if resolved_candidate.is_dir():
            target_dir = resolved_candidate
    if target_dir is None and leaf_name:
        if sub_root is not None and (sub_candidate := (sub_root / leaf_name).resolve()).is_dir():
            target_dir = sub_candidate
        elif (sibling_candidate := (output_root / leaf_name).resolve()).is_dir():
            target_dir = sibling_candidate
        else:
            raw_outer = read_raw_workflow_record(session_root) or {}
            remote_name = str(raw_outer.get("remote_session_name") or "").strip()
            if (
                remote_name
                and session_root.name.endswith(f"-{remote_name}")
                and (
                    mirror_sibling := (
                        output_root / f"{session_root.name[: -len(remote_name)]}{leaf_name}"
                    ).resolve()
                ).is_dir()
            ):
                target_dir = mirror_sibling
            else:
                bound_candidate: Path | None = None
                with suppress(OSError):
                    bound_root = resolve_session_storage(leaf_name, output_root).resolve()
                    if (candidate_bound := (bound_root / leaf_name).resolve()).is_dir():
                        bound_candidate = candidate_bound
                target_dir = (
                    bound_candidate
                    if bound_candidate is not None
                    else (output_root / leaf_name).resolve()
                )
    if target_dir is None or target_dir == session_root or not target_dir.name:
        return None
    return target_dir


def excluded_reference_session_names(
    session_root: Path,
    raw_checkpoint: Mapping[str, Any] | None,
    *,
    output_root: Path | None = None,
) -> set[str]:
    """Return CLI `--reference` archive names that are not managed child sessions of `session_root`."""
    resolved_output_root = (output_root or session_root.parent).resolve()
    sub_root = (session_root / WorkflowConfig.SUBWORKFLOWS_DIR_NAME).resolve()
    managed: set[str] = set()
    managed_dirs: list[Path] = []
    if isinstance(raw_checkpoint, Mapping):
        raw_refs: list[str] = []
        active_session = raw_checkpoint.get("active_inner_session")
        if isinstance(active_session, str) and active_session.strip():
            raw_refs.append(active_session.strip())
        managed_sessions = raw_checkpoint.get("managed_inner_sessions")
        if isinstance(managed_sessions, list):
            for item in managed_sessions:
                if isinstance(item, str) and item.strip():
                    raw_refs.append(item.strip())
        for raw_ref in raw_refs:
            managed.add(Path(raw_ref).name)
            resolved_dir = resolve_session_ref_dir(
                raw_ref,
                session_root=session_root,
                output_root=resolved_output_root,
                sub_root=sub_root,
            )
            if resolved_dir is not None and resolved_dir.is_dir():
                managed.add(resolved_dir.name)
                managed_dirs.append(resolved_dir)

    ref_names: set[str] = set()
    for owner_dir in (session_root, *managed_dirs):
        raw_wf = read_raw_workflow_record(owner_dir)
        if not isinstance(raw_wf, Mapping):
            continue
        for key in ("references", "reference_sessions"):
            raw_refs_field = raw_wf.get(key)
            if not isinstance(raw_refs_field, list):
                continue
            for entry in raw_refs_field:
                if isinstance(entry, Mapping):
                    ref_name = str(entry.get("name") or "").strip()
                    if ref_name:
                        ref_names.add(ref_name)
                    raw_dir = str(entry.get("directory") or "").strip()
                    if raw_dir:
                        ref_names.add(Path(raw_dir).name)
                elif isinstance(entry, str) and entry.strip():
                    ref_names.add(Path(entry.strip()).name)
    return ref_names - managed


def collect_checkpoint_bindings(
    raw_checkpoint: Mapping[str, Any] | None,
    *,
    session_root: Path,
    output_root: Path,
    node_ids: set[str],
    candidate_dirs: dict[str, Path],
    explicit_by_node: dict[str, list[str]],
    excluded_names: set[str] | None = None,
) -> None:
    """Populate `candidate_dirs` and `explicit_by_node` from `RsiCheckpoint` fields when present."""
    if not isinstance(raw_checkpoint, Mapping):
        return
    sub_root = (session_root / WorkflowConfig.SUBWORKFLOWS_DIR_NAME).resolve()
    skip_names = excluded_names or set()

    def register_ref(raw_ref: str | None, *, allow_excluded: bool = False) -> str | None:
        target_dir = resolve_session_ref_dir(
            raw_ref,
            session_root=session_root,
            output_root=output_root,
            sub_root=sub_root,
        )
        if target_dir is None:
            return None
        if not allow_excluded and target_dir.name in skip_names:
            return None
        candidate_dirs.setdefault(target_dir.name, target_dir)
        return target_dir.name

    raw_map = raw_checkpoint.get("candidate_inner_sessions")
    if isinstance(raw_map, Mapping):
        for raw_cid, raw_list in raw_map.items():
            candidate_id = str(raw_cid).strip()
            if candidate_id in node_ids and isinstance(raw_list, list):
                for entry in raw_list:
                    if isinstance(entry, str) and (child_name := register_ref(entry)):
                        explicit_by_node.setdefault(candidate_id, []).append(child_name)
    active_ref = raw_checkpoint.get("active_inner_session")
    active_name = (
        register_ref(active_ref, allow_excluded=True) if isinstance(active_ref, str) else None
    )
    managed_list = raw_checkpoint.get("managed_inner_sessions")
    if isinstance(managed_list, list):
        for entry in managed_list:
            if isinstance(entry, str):
                register_ref(entry, allow_excluded=True)
    observing_candidate_id = str(raw_checkpoint.get("observing_candidate_id") or "").strip()
    if observing_candidate_id in node_ids and active_name:
        explicit_by_node.setdefault(observing_candidate_id, []).append(active_name)


def classify_candidate_directories(
    *,
    session_root: Path,
    candidate_dirs: Mapping[str, Path],
    subworkflow_by_name: Mapping[str, SubworkflowBinding],
    node_ids: set[str],
    ws_path_to_id: Mapping[Path, str],
    workspaces_root: Path,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Bucket candidate child directories into `(live_by_node, historical_by_node)`."""
    live_by_node: dict[str, list[str]] = {}
    historical_by_node: dict[str, list[str]] = {}
    for child_name, child_directory in candidate_dirs.items():
        if not child_directory.is_dir():
            continue
        wf_info = read_observed_workflow_session(child_directory)
        raw_inner_wf = read_raw_workflow_record(child_directory)
        is_running = bool(wf_info and str(wf_info.get("state") or "") == "running")
        spec_candidate_id = (
            match_session_workspace_node_id(
                str(raw_inner_wf.get("workflow_spec") or ""),
                session_directory=session_root,
                workspaces_directory=workspaces_root,
                node_ids=node_ids,
                workspace_path_to_id=ws_path_to_id,
            )
            if isinstance(raw_inner_wf, Mapping)
            else None
        )
        active_candidate_id: str | None = None
        active_wf_file = child_directory / "runtime" / "active_workflow.json"
        if active_wf_file.is_file():
            with suppress(OSError, ValueError):
                parsed_active_workflow = json.loads(active_wf_file.read_text("utf-8"))
                if isinstance(parsed_active_workflow, Mapping):
                    effective_wf_dir = (
                        str(parsed_active_workflow.get("workflow_dir") or "")
                        if parsed_active_workflow.get("status") == "active"
                        else str(parsed_active_workflow.get("fallback_dir") or "")
                    )
                    if effective_wf_dir:
                        active_candidate_id = match_session_workspace_node_id(
                            effective_wf_dir,
                            session_directory=session_root,
                            workspaces_directory=workspaces_root,
                            node_ids=node_ids,
                            workspace_path_to_id=ws_path_to_id,
                        )

        current_candidate_id = active_candidate_id or spec_candidate_id
        if (
            current_candidate_id is None
            and (bound_sub := subworkflow_by_name.get(child_name)) is not None
        ):
            current_candidate_id = bound_sub.node_id if bound_sub.node_id in node_ids else None
        if current_candidate_id is not None:
            target_bucket = live_by_node if is_running else historical_by_node
            target_bucket.setdefault(current_candidate_id, []).append(child_name)
            if spec_candidate_id is not None and spec_candidate_id != current_candidate_id:
                historical_by_node.setdefault(spec_candidate_id, []).append(child_name)

        history_file = child_directory / "runtime" / "workflow_archive" / "history.jsonl"
        if history_file.is_file():
            with suppress(OSError, ValueError):
                for line in history_file.read_text("utf-8").splitlines():
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if isinstance(row, Mapping):
                        for key in (
                            "previous_workflow_spec",
                            "previous_workflow_dir",
                            "next_workflow_dir",
                        ):
                            archived_candidate_id = match_session_workspace_node_id(
                                str(row.get(key) or ""),
                                session_directory=session_root,
                                workspaces_directory=workspaces_root,
                                node_ids=node_ids,
                                workspace_path_to_id=ws_path_to_id,
                            )
                            if (
                                archived_candidate_id is not None
                                and archived_candidate_id != current_candidate_id
                            ):
                                historical_by_node.setdefault(archived_candidate_id, []).append(
                                    child_name
                                )
    return live_by_node, historical_by_node


def resolve_child_metadata(
    child_name: str,
    *,
    candidate_dirs: Mapping[str, Path],
    subworkflow_by_name: Mapping[str, SubworkflowBinding],
    local_meta: dict[str, tuple[str, str, str, int, int, int]],
    stats_cache: ChildSessionStatsCache | None,
) -> tuple[str, str, str, int, int, int]:
    """Return `(workflow_name, state, summary, total_nodes, mature_nodes, knowledge_count)`."""
    if (cached_meta := local_meta.get(child_name)) is not None:
        return cached_meta
    child_directory = candidate_dirs.get(child_name)
    bound_sub = subworkflow_by_name.get(child_name)
    if child_directory is None or not child_directory.is_dir():
        meta = (
            bound_sub.workflow_name if bound_sub else "",
            bound_sub.state if bound_sub else "",
            bound_sub.summary if bound_sub else "",
            0,
            0,
            0,
        )
        local_meta[child_name] = meta
        return meta

    raw_wf = read_raw_workflow_record(child_directory) or {}
    wf_info = read_observed_workflow_session(child_directory)
    workflow_name = str(
        raw_wf.get("workflow_name") or (bound_sub.workflow_name if bound_sub else "") or ""
    ).strip()
    state_value = (
        str(
            (wf_info or {}).get("state")
            or raw_wf.get("state")
            or (bound_sub.state if bound_sub else "")
            or "completed"
        )
        .strip()
        .lower()
    )
    stats = inspect_child_stats(child_directory, stats_cache=stats_cache)
    summary_value = (bound_sub.summary if (bound_sub and bound_sub.summary) else "") or (
        stats.outcome_summary if state_value != "running" else ""
    )
    meta = (
        workflow_name,
        state_value,
        summary_value,
        stats.total_nodes,
        stats.mature_nodes,
        stats.knowledge_count,
    )
    local_meta[child_name] = meta
    return meta


def inspect_child_stats(
    session_directory: Path,
    *,
    stats_cache: ChildSessionStatsCache | None = None,
) -> CachedChildStats:
    """Read `(total_nodes, mature_nodes, knowledge_count, outcome_summary)` cached by `mtime_ns`."""
    db_path = session_directory / "explorations" / "lineage.sqlite3"
    db_sig: tuple[int, int] | None = None
    with suppress(OSError):
        stat_result = db_path.stat()
        db_sig = (stat_result.st_mtime_ns, stat_result.st_size)

    kb_root = session_directory / "knowledge_base"
    kb_store: KnowledgeBase | None = None
    kb_sig: tuple[tuple[str, int, int], ...] | None = None
    if kb_root.is_dir():
        with suppress(Exception):
            kb_store = KnowledgeBase(session_directory)
            kb_sig = kb_store.session_signature()

    cached = stats_cache.get(session_directory) if stats_cache is not None else None
    if cached is not None and cached.db_sig == db_sig and cached.kb_sig == kb_sig:
        return cached

    total_nodes = 0
    mature_nodes = 0
    latest_mature_summary = ""
    if db_sig is not None:
        with suppress(Exception):
            child_items = ExplorationPool(session_directory, read_only=True).list()
            total_nodes = len(child_items)
            mature_items = [item for item in child_items if item.status == "mature"]
            mature_nodes = len(mature_items)
            if mature_items:
                chosen = mature_items[-1]
                raw_text = (chosen.analysis_summary or chosen.description or chosen.name).strip()
                first_line = next(
                    (line.strip() for line in raw_text.splitlines() if line.strip()), ""
                )
                latest_mature_summary = first_line[:160]

    knowledge_count = 0
    if kb_store is not None:
        with suppress(Exception):
            knowledge_count = len(kb_store.list_session(KNOWLEDGE_KIND)) + len(
                kb_store.list_session(META_KNOWLEDGE_KIND)
            )

    if latest_mature_summary:
        outcome = latest_mature_summary
    else:
        bits: list[str] = []
        if mature_nodes > 0:
            bits.append(f"{mature_nodes} mature")
        if knowledge_count > 0:
            bits.append(f"{knowledge_count} knowledge entries")
        outcome = " · ".join(bits)

    entry = CachedChildStats(
        db_sig=db_sig,
        kb_sig=kb_sig,
        total_nodes=total_nodes,
        mature_nodes=mature_nodes,
        knowledge_count=knowledge_count,
        outcome_summary=outcome,
    )
    if stats_cache is not None:
        stats_cache[session_directory] = entry
    return entry


def read_raw_workflow_record(target_dir: Path) -> dict[str, Any] | None:
    """Parse `<target_dir>/runtime/workflow.json` without process liveness probing."""
    wf_path = target_dir / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
    if not wf_path.is_file():
        return None
    with suppress(OSError, ValueError):
        parsed = json.loads(wf_path.read_text("utf-8"))
        if isinstance(parsed, dict):
            return parsed
    return None


def read_observed_workflow_session(target_dir: Path) -> dict[str, Any] | None:
    """Read live-reconciled session metadata via `WorkflowRunner.read_workflow_session`."""
    with suppress(Exception):
        return WorkflowRunner.read_workflow_session(target_dir)
    return None


def harnesses_tree_signature(harnesses_directory: Path) -> tuple[int, int, int] | None:
    """Return `(file_count, max_mtime_ns, total_bytes)` across `runtime/harnesses/`."""
    if not harnesses_directory.is_dir():
        return None
    file_count = 0
    max_mtime_ns = 0
    total_bytes = 0
    with suppress(OSError):
        for walk_root, _, file_names in os.walk(harnesses_directory):
            root_path = Path(walk_root)
            for file_name in file_names:
                with suppress(OSError):
                    stat_result = (root_path / file_name).stat()
                    file_count += 1
                    total_bytes += stat_result.st_size
                    if stat_result.st_mtime_ns > max_mtime_ns:
                        max_mtime_ns = stat_result.st_mtime_ns
    return (file_count, max_mtime_ns, total_bytes)
