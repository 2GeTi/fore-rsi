# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""On-focus sidebar member pane hydration and focus listener for local SSH mirror sessions.

Leaf module of the `remote_mirror` package (zero imports from sibling mirror modules). Owns
`MemberPaneSynchronizer` — the sole holder of mounted workspace metadata, pane signature caches,
coalesced hydration tasks, and focus-event watcher tasks — promoting `global/coordinator` to live
SSH raw-TTY attachment when focused and keeping background rows as zero-PTY dormant transcript
panes.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
from collections.abc import Collection
from contextlib import suppress
from pathlib import Path

from loguru import logger

from forersi.agent_runtimes.pane_state import (
    AGENT_STATE_METADATA_KEY,
    member_pane_key,
    parse_member_pane_key,
)
from forersi.agent_runtimes.usage.saved_transcript import (
    discover_saved_members,
    member_transcript_signature,
    sync_dormant_member_pane,
    workgroup_order,
)
from forersi.config import read_ui_language, ui_language_path
from forersi.utils.terminal import (
    PANE_FOCUS_EVENTS,
    PANE_FOCUS_SUBSCRIPTIONS,
    can_subscribe_terminal_events,
    ensure_terminal_pane,
    remove_terminal_pane,
    subscribe_terminal_events,
)
from forersi.workflow_runtimes.handoffs.roster import resolve_external_session_member_roster
from forersi.workflow_runtimes.runtime.session_records import read_workflow_session
from forersi.workflow_runtimes.types import WorkflowState

__all__ = [
    "MemberPaneSynchronizer",
]


class MemberPaneSynchronizer:
    """Coalesce sidebar transcript pane hydration and on-focus `Coordinator` attachment for a mirror.

    Owns all pane-sync state (`_mounted_workspace_id`, `_entry_archive_path`, `_pane_signatures`,
    `_sync_task`, `_focus_task`, `_sync_pending`, `_active`) with zero reverse callbacks into
    `RemoteSessionMirror`.
    """

    def __init__(
        self,
        *,
        ssh_target: str,
        local_session_name: str,
        remote_session_name: str,
        mirror_directory: Path,
    ) -> None:
        self._ssh_target = ssh_target
        self._local_session_name = local_session_name
        self._remote_session_name = remote_session_name
        self._mirror_directory = mirror_directory
        self._mounted_workspace_id: str | None = None
        self._entry_archive_path: Path | None = None
        self._pane_signatures: dict[tuple[str, str], tuple[object, ...]] = {}
        self._sync_task: asyncio.Task[None] | None = None
        self._focus_task: asyncio.Task[None] | None = None
        self._sync_pending = False
        self._active = False

    def mount(
        self,
        workspace_id: str,
        *,
        entry_archive_path: Path | None = None,
    ) -> None:
        """Bind the local `TuiRunner` workspace ID and optional archive `PYTHONPATH`."""
        self._mounted_workspace_id = workspace_id
        self._entry_archive_path = entry_archive_path

    def on_delta_paths(self, changed_paths: Collection[str]) -> None:
        """Schedule non-blocking sidebar pane hydration when mirrored transcripts or states change."""
        if self._mounted_workspace_id is None:
            return
        if (
            "runtime/workflow.json" not in changed_paths
            and "runtime/agent_states.json" not in changed_paths
            and not any(
                path.startswith(("runtime/harnesses/", "runtime/turn_senders/"))
                for path in changed_paths
            )
        ):
            return
        self.schedule()

    def schedule(self) -> None:
        """Coalesce background member pane hydration so large rosters never block TUI startup."""
        if self._mounted_workspace_id is None:
            return
        self._active = True
        self._sync_pending = True
        if self._sync_task is None or self._sync_task.done():
            self._sync_task = asyncio.create_task(self._drain_sync())
        if self._focus_task is None or self._focus_task.done():
            self._focus_task = asyncio.create_task(self._watch_pane_focus())

    async def cancel(self) -> None:
        """Cancel any in-flight background member pane hydration or focus listener tasks cleanly."""
        self._active = False
        self._sync_pending = False
        active_task, self._sync_task = self._sync_task, None
        focus_task, self._focus_task = self._focus_task, None
        for task in (focus_task, active_task):
            if task is not None:
                if not task.done():
                    task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await task

    async def _watch_pane_focus(self) -> None:
        """Promote or suspend `global/coordinator` when its sidebar row gains or loses focus."""
        from forersi.ui.tui.coordinator_attach import query_outer_pane_views

        prior_viewed: frozenset[str] | None = None
        while self._mounted_workspace_id is not None and self._active:
            try:
                if can_subscribe_terminal_events(self._local_session_name):
                    async for envelope in subscribe_terminal_events(
                        self._local_session_name,
                        PANE_FOCUS_SUBSCRIPTIONS,
                    ):
                        if self._mounted_workspace_id is None or not self._active:
                            return
                        if envelope.get("event") in PANE_FOCUS_EVENTS:
                            self.schedule()
                else:
                    await asyncio.sleep(0.6)
                    viewed_now, _ = await query_outer_pane_views(self._local_session_name)
                    if viewed_now != prior_viewed:
                        prior_viewed = viewed_now
                        self.schedule()
            except asyncio.CancelledError:
                raise
            except (OSError, subprocess.CalledProcessError, RuntimeError, ValueError) as error:
                logger.debug(
                    "SSH mirror focus listener disconnected ({}): {}",
                    self._local_session_name,
                    error,
                )
            if self._mounted_workspace_id is not None and self._active:
                await asyncio.sleep(0.5)

    async def _drain_sync(self) -> None:
        """Run serialized `_synchronize()` passes until no further refreshes are queued."""
        while self._sync_pending:
            self._sync_pending = False
            try:
                await self._synchronize()
            except asyncio.CancelledError:
                raise
            except (OSError, subprocess.CalledProcessError, RuntimeError, ValueError) as error:
                logger.debug(
                    "Background SSH mirror pane hydration failed ({}): {}",
                    self._ssh_target,
                    error,
                )

    async def _synchronize(self) -> None:
        """Mount on-focus SSH `coordinator_attach` (when viewed) and zero-PTY transcript panes."""
        from forersi.ui.tui.coordinator_attach import (
            build_coordinator_attach_command,
            query_outer_pane_views,
        )

        if self._mounted_workspace_id is None:
            return
        viewed_pane_ids, panes_by_key = await query_outer_pane_views(self._local_session_name)
        record = read_workflow_session(self._mirror_directory) or {}
        workflow_state = str(record.get("state") or WorkflowState.STOPPED.value)
        session_live = workflow_state == WorkflowState.RUNNING.value
        language = read_ui_language(ui_language_path())

        def _load_mirror_roster() -> tuple[
            set[tuple[str, str]],
            list[tuple[str, str, str, str, str, int]],
        ]:
            pairs = discover_saved_members(self._mirror_directory)
            resolved_roster = resolve_external_session_member_roster(
                self._mirror_directory,
                workflow_state=workflow_state,
                session_live=session_live,
                saved_pairs=pairs,
            )
            return (pairs, resolved_roster)

        saved_pairs, roster = await asyncio.to_thread(_load_mirror_roster)
        console_environment: dict[str, str] = {
            "TERM": os.environ.get("TERM") or "xterm-256color",
        }
        if self._entry_archive_path is not None:
            console_environment["PYTHONPATH"] = str(self._entry_archive_path)
        working_directory = self._mirror_directory
        active_pane_keys: set[str] = set()

        for (
            workgroup_name,
            agent_name,
            member_state,
            model_badge,
            _transcript_path,
            tool_calls,
        ) in roster:
            pane_key = member_pane_key(workgroup_name, agent_name)
            existing_pane = panes_by_key.get(pane_key)
            existing_pane_id = existing_pane[0] if existing_pane is not None else ""
            existing_dormant = existing_pane[2] if existing_pane is not None else True
            is_live_coordinator = (
                session_live and workgroup_name == "global" and agent_name == "coordinator"
            )
            if (
                (workgroup_name, agent_name) not in saved_pairs
                and existing_pane is None
                and not is_live_coordinator
                and member_state == "retired"
            ):
                continue
            active_pane_keys.add(pane_key)
            is_pane_viewed = bool(existing_pane_id and existing_pane_id in viewed_pane_ids)
            attach_live_now = bool(is_live_coordinator and is_pane_viewed)
            hydrate_full_dormant = (not session_live) or is_pane_viewed
            transcript_signature: object = None
            if hydrate_full_dormant and not attach_live_now:
                transcript_signature = await asyncio.to_thread(
                    member_transcript_signature,
                    self._mirror_directory,
                    workgroup_name,
                    agent_name,
                    is_zh=(language == "zh"),
                )
            member_signature = (
                session_live,
                is_live_coordinator,
                attach_live_now,
                hydrate_full_dormant,
                member_state,
                model_badge,
                tool_calls if hydrate_full_dormant else None,
                language,
                transcript_signature,
            )
            server_matches_mode = existing_pane is not None and (
                existing_dormant == (not attach_live_now)
            )
            if (
                server_matches_mode
                and self._pane_signatures.get((workgroup_name, agent_name)) == member_signature
            ):
                continue
            pane_tokens = {
                "forersi_group": workgroup_name,
                "forersi_group_order": workgroup_order(workgroup_name),
                "forersi_member": agent_name,
                AGENT_STATE_METADATA_KEY: member_state,
            }
            try:
                if attach_live_now:
                    await ensure_terminal_pane(
                        self._local_session_name,
                        key=pane_key,
                        working_directory=working_directory,
                        workspace_id=self._mounted_workspace_id,
                        label=f"{workgroup_name}/{agent_name}",
                        command=build_coordinator_attach_command(
                            self._mirror_directory,
                            fallback_session_name=self._remote_session_name,
                        ),
                        environment=console_environment,
                        tokens=pane_tokens,
                        dormant=False,
                    )
                    self._pane_signatures[workgroup_name, agent_name] = member_signature
                    continue

                await sync_dormant_member_pane(
                    self._local_session_name,
                    pane_key=pane_key,
                    working_directory=working_directory,
                    workspace_id=self._mounted_workspace_id,
                    label=f"{workgroup_name}/{agent_name}",
                    tokens=pane_tokens,
                    session_directory=self._mirror_directory,
                    workgroup_name=workgroup_name,
                    agent_name=agent_name,
                    model_label=model_badge,
                    live_headless=session_live
                    and (member_state == "running" or is_live_coordinator),
                    hydrate_full=hydrate_full_dormant,
                    tool_calls=tool_calls,
                    existing_pane_id=existing_pane_id,
                    existing_terminal_id=existing_pane[1] if existing_pane else None,
                    existing_dormant_ready=server_matches_mode and existing_pane is not None,
                )
                self._pane_signatures[workgroup_name, agent_name] = member_signature
            except (OSError, subprocess.CalledProcessError) as error:
                logger.debug(
                    "Skipping SSH mirror pane mount for {}/{}: {}",
                    workgroup_name,
                    agent_name,
                    error,
                )

        for managed_key, (_, terminal_id, is_dormant) in panes_by_key.items():
            if not is_dormant or managed_key in active_pane_keys:
                continue
            parsed_pair = parse_member_pane_key(managed_key)
            if parsed_pair is None or parsed_pair in saved_pairs:
                continue
            self._pane_signatures.pop(parsed_pair, None)
            with suppress(OSError, subprocess.CalledProcessError):
                await remove_terminal_pane(
                    self._local_session_name,
                    key=managed_key,
                    terminal_id=terminal_id,
                )
