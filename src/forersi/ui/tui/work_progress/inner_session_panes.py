# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Terminal multiplexer pane synchronization for subordinate subworkflows and inner sessions."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import tempfile
from collections.abc import Callable, Coroutine, Mapping, Sequence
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
from forersi.workflow_runtimes.session_location import read_session_workflow_record

from .subworkflow_sessions import (
    InnerSessionSummary,
    file_stat_signature,
    harnesses_tree_signature,
)

__all__ = [
    "InnerSessionPaneRegistry",
    "MountedInnerSessionPanes",
]


@dataclass(slots=True)
class MountedInnerSessionPanes:
    """Incremental terminal-pane mount state owned for one subordinate inner session."""

    session_signature: object = None
    pane_terminals: dict[str, str] = field(default_factory=dict)
    member_signatures: dict[tuple[str, str], object] = field(default_factory=dict)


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
            with suppress(
                asyncio.CancelledError,
                OSError,
                subprocess.SubprocessError,
                ValueError,
                RuntimeError,
            ):
                await listener

    def ensure_focus_listener(
        self,
        terminal_session: str,
        on_focus_change: Callable[[], Coroutine[Any, Any, None]],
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

    async def watch_focus_events(
        self,
        terminal_session: str,
        on_focus_change: Callable[[], Coroutine[Any, Any, None]],
    ) -> None:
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
            except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as error:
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
                    await remove_server_pane(terminal_session, pane_key, terminal_id)

        viewed_pane_ids, panes_by_key = await query_outer_pane_views(terminal_session)
        console_environment = (
            {"PYTHONPATH": str(entry_archive_path)} if entry_archive_path is not None else None
        )
        raw_root_record = read_session_workflow_record(root_session_directory) or {}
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
            raw_inner_record = read_session_workflow_record(session_directory) or {}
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
            transcript_signatures = read_member_transcript_signatures(
                states_file,
                has_states=(states_signature is not None and not is_ssh_mirror),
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
                transcript_signatures,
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
                is_live_coordinator = (
                    inner_session.live
                    and workgroup_name == "global"
                    and agent_name == "coordinator"
                )
                has_transcript = (workgroup_name, agent_name) in saved_pairs or (
                    bool(transcript_path) and not is_ssh_mirror and Path(transcript_path).is_file()
                )
                if (
                    not has_transcript
                    and not is_live_coordinator
                    and not (inner_session.live and member_state == "running")
                ):
                    continue
                pane_key = (
                    f"forersi.inner.{inner_session.name}."
                    f"{member_pane_key(workgroup_name, agent_name)}"
                )
                active_pane_keys.add(pane_key)
                existing_pane = panes_by_key.get(pane_key)
                existing_pane_id = existing_pane[0] if existing_pane is not None else ""
                existing_dormant = existing_pane[2] if existing_pane is not None else True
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
                    else:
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
                stale_tid = mounted_state.pane_terminals.pop(stale_key, "")
                if stale_tid:
                    await remove_server_pane(terminal_session, stale_key, stale_tid)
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
            await remove_server_pane(terminal_session, managed_key, terminal_id)
        return True


async def remove_server_pane(terminal_session: str, pane_key: str, terminal_id: str) -> None:
    """Remove `pane_key` (`terminal_id`) from `terminal_session`, falling back to CLI on RPC miss."""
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


def read_member_transcript_signatures(
    states_file: Path,
    *,
    has_states: bool,
) -> tuple[tuple[str, tuple[int, int] | None], ...]:
    """Extract `(transcript_path, file_stat_signature)` tuples from `agent_states.json`."""
    if not has_states:
        return ()
    try:
        loaded = json.loads(states_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return ()
    if not isinstance(loaded, Mapping):
        return ()
    signatures: list[tuple[str, tuple[int, int] | None]] = []
    for entry in loaded.get("members", ()) or ():
        if isinstance(entry, Mapping):
            transcript_path = str(entry.get("transcript_path") or "").strip()
            if transcript_path:
                signatures.append((transcript_path, file_stat_signature(Path(transcript_path))))
    return tuple(signatures)
