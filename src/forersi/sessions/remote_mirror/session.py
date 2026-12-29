# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Persistent SSH mirror session orchestrator (`RemoteSessionMirror`).

Composes the acyclic `remote_mirror` modules (`protocol`, `storage`, `controls`, `pane_sync`)
into one lifecycle controller: initial SSH handshake & snapshot hydration, continuous delta
pumping with bounded control forwarding, cancellation-safe reconnect backoff, and clean shutdown.
"""

from __future__ import annotations

import asyncio
import sqlite3
import zlib
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path

from loguru import logger

from forersi.sessions.remote_mirror.controls import MirrorControlForwarder
from forersi.sessions.remote_mirror.pane_sync import MemberPaneSynchronizer
from forersi.sessions.remote_mirror.protocol import (
    REMOTE_HANDSHAKE_TIMEOUT_SECONDS,
    REMOTE_STREAM_IDLE_TIMEOUT_SECONDS,
    close_responder_process,
    open_remote_responder_handshake,
    read_next_protocol_frame,
    send_protocol_command,
)
from forersi.sessions.remote_mirror.storage import MirrorDeltaStore
from forersi.workflow_runtimes.runtime.session_records import (
    read_workflow_session,
    resume_request_path,
)
from forersi.workflow_runtimes.types import WorkflowState

__all__ = [
    "RemoteSessionMirror",
]

_RECOVERABLE_STREAM_ERRORS = (
    EOFError,
    TimeoutError,
    RuntimeError,
    OSError,
    ValueError,
    sqlite3.Error,
    zlib.error,
)


class RemoteSessionMirror:
    """Manage one persistent SSH stdio delta stream into a local mirror session directory.

    Called by `forersi.sessions.remote_ssh.view_remote_ssh_session`.

    Lifecycle flow:
        start(resume_remote)
            --> open_remote_responder_handshake (`ssh -T <target> ...`)
            --> apply initial `delta` batch (`batch_complete=True`) off-loop via `MirrorDeltaStore`
            --> reconcile `MirrorControlForwarder` --> clear `.client-ssh-error`
        run_sync_loop()
            +-- read incoming `delta` frames (60s idle timeout) --> materialize + refresh panes
            +-- poll local controls every 0.25s via `MirrorControlForwarder`
            +-- [unexpected drop] --> record `.client-ssh-error` --> cancel pane sync & reset process
                                  --> backoff 1.5s..15s (woken early by new `.resume-request` stat)
                                  --> reconnect & flush pending controls
        close()
            --> mark `_closing`, clear notices, cancel pane sync, send `quit` & reap SSH subprocess
    """

    def __init__(
        self,
        ssh_target: str,
        remote_session_name: str,
        *,
        remote_output_dir: str | None,
    ) -> None:
        """Initialize mirror subcomponents for `(ssh_target, remote_session_name)` without connecting."""
        self.ssh_target = ssh_target
        self.remote_session_name = remote_session_name
        self.remote_output_dir = remote_output_dir
        self._storage = MirrorDeltaStore(ssh_target, remote_session_name)
        self.local_session_name = self._storage.local_session_name
        self.mirror_output_dir = self._storage.mirror_output_dir
        self.mirror_directory = self._storage.mirror_directory
        self._controls = MirrorControlForwarder(self.mirror_directory)
        self._pane_sync = MemberPaneSynchronizer(
            ssh_target=ssh_target,
            local_session_name=self.local_session_name,
            remote_session_name=remote_session_name,
            mirror_directory=self.mirror_directory,
        )
        self.process: asyncio.subprocess.Process | None = None
        self._closing = False
        self._prefer_posix_discovery = False

    @property
    def batch_in_progress(self) -> bool:
        """Return whether an incomplete multi-frame `delta` batch is currently buffered."""
        return self._storage.batch_in_progress

    def mount_workspace(
        self,
        workspace_id: str,
        *,
        entry_archive_path: Path | None = None,
    ) -> None:
        """Attach a local `TuiRunner` workspace so mirrored transcripts hydrate into sidebar panes."""
        self._pane_sync.mount(workspace_id, entry_archive_path=entry_archive_path)

    def remote_session_is_live(self) -> bool:
        """Return whether the mirrored workflow record currently reports `RUNNING`."""
        record = read_workflow_session(self.mirror_directory)
        return record is not None and str(record.get("state")) == WorkflowState.RUNNING.value

    async def start(self, *, resume_remote: bool = False) -> bool:
        """Connect over SSH, apply the initial session snapshot locally, and return whether live."""
        self._closing = False
        self.mirror_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        payload = {
            "mode": "resume_and_stream" if resume_remote else "stream",
            "session": self.remote_session_name,
            "output_dir": self.remote_output_dir,
        }
        process, first_frame, used_posix = await open_remote_responder_handshake(
            self.ssh_target,
            payload,
            close_stdin=False,
            prefer_posix_discovery=self._prefer_posix_discovery,
        )
        self.process = process
        self._prefer_posix_discovery = used_posix
        try:
            current_frame = first_frame
            while True:
                if current_frame.get("type") == "error":
                    raise RuntimeError(
                        str(current_frame.get("message") or "Remote SSH sync failed.")
                    )
                if current_frame.get("type") != "delta":
                    raise RuntimeError(f"Unexpected remote sync handshake from {self.ssh_target}.")
                await asyncio.to_thread(self.apply_delta_frame, current_frame, initial=True)
                if bool(current_frame.get("batch_complete", True)):
                    break
                assert self.process is not None
                current_frame = await read_next_protocol_frame(
                    self.process,
                    ssh_target=self.ssh_target,
                    timeout_seconds=REMOTE_HANDSHAKE_TIMEOUT_SECONDS,
                )
        except BaseException:
            await self._reset_transport()
            raise
        self._storage.clear_disconnect_notice()
        return self.remote_session_is_live()

    def apply_delta_frame(
        self,
        frame: Mapping[str, object],
        *,
        initial: bool = False,
    ) -> set[str]:
        """Stage one `delta` frame and reconcile control state once `batch_complete=True` commits."""
        applied = self._storage.apply_delta_frame(frame, initial=initial)
        if applied is None:
            return set()
        self._controls.reconcile_after_delta(applied)
        return set(applied.changed_paths)

    async def _send_command(self, payload: Mapping[str, object]) -> bool:
        """Send one JSON control command over the active SSH stdin pipe within a bounded drain."""
        return await send_protocol_command(self.process, payload, ssh_target=self.ssh_target)

    async def forward_local_controls(self) -> None:
        """Forward pending local revisions, clears, preferences, and lifecycle markers over SSH."""
        if self._storage.batch_in_progress:
            return
        await self._controls.forward_pending(self._send_command)

    async def run_sync_loop(self) -> None:
        """Pump incoming SSH delta frames and local controls, surfacing and retrying unexpected drops."""
        if self.process is None:
            return
        self._pane_sync.schedule()
        backoff_seconds = 1.5
        seen_resume_sig: tuple[int, int] | None = None
        while not self._closing:
            if self.process is not None:
                reader_task: asyncio.Task[dict[str, object]] | None = None
                try:
                    while self.process is not None and self.process.returncode is None:
                        if reader_task is None:
                            reader_task = asyncio.create_task(
                                read_next_protocol_frame(
                                    self.process,
                                    ssh_target=self.ssh_target,
                                    timeout_seconds=REMOTE_STREAM_IDLE_TIMEOUT_SECONDS,
                                    phase="stream",
                                )
                            )
                        done, _ = await asyncio.wait({reader_task}, timeout=0.25)
                        if reader_task in done:
                            frame = reader_task.result()
                            reader_task = None
                            backoff_seconds = 1.5
                            if frame.get("type") == "delta":
                                changed = await asyncio.to_thread(
                                    self.apply_delta_frame,
                                    frame,
                                    initial=bool(frame.get("initial", False)),
                                )
                                if changed:
                                    self._pane_sync.on_delta_paths(changed)
                        if self.process is not None and self.process.returncode is None:
                            await self.forward_local_controls()
                    if self._closing:
                        break
                    exit_code = self.process.returncode if self.process is not None else None
                    raise EOFError(
                        f"SSH stream to {self.ssh_target} closed unexpectedly"
                        + (f" (exit status {exit_code})" if exit_code is not None else "")
                    )
                except _RECOVERABLE_STREAM_ERRORS as error:
                    if self._closing:
                        break
                    logger.debug("Remote SSH sync stream closed ({}): {}", self.ssh_target, error)
                    self._storage.record_disconnect_notice(str(error))
                finally:
                    if reader_task is not None:
                        if not reader_task.done():
                            reader_task.cancel()
                        with suppress(asyncio.CancelledError, Exception):
                            await reader_task
                    await self._pane_sync.cancel()

                await self._reset_transport()
            seen_resume_sig = await self._wait_reconnect_backoff(backoff_seconds, seen_resume_sig)
            if self._closing:
                break
            try:
                await self.start(resume_remote=False)
                if self._closing:
                    await self._reset_transport()
                    break
                await self.forward_local_controls()
                self._pane_sync.schedule()
                backoff_seconds = 1.5
                seen_resume_sig = None
            except _RECOVERABLE_STREAM_ERRORS as reconnect_err:
                if not self._closing:
                    self._storage.record_disconnect_notice(str(reconnect_err))
                await self._reset_transport()
                if self._closing:
                    break
                backoff_seconds = min(15.0, backoff_seconds * 1.8)

    async def close(self) -> None:
        """Close the persistent SSH stdio connection without stopping the remote workflow."""
        self._closing = True
        self._storage.clear_all_notices()
        await self._reset_transport()

    async def _wait_reconnect_backoff(
        self,
        backoff_seconds: float,
        seen_resume_sig: tuple[int, int] | None,
    ) -> tuple[int, int] | None:
        """Sleep up to `backoff_seconds`, waking early when a fresh `.resume-request` marker appears."""
        resume_marker = resume_request_path(self.mirror_directory)
        waited = 0.0
        while not self._closing and waited < backoff_seconds:
            if resume_marker.is_file():
                try:
                    st = resume_marker.stat()
                    current_sig: tuple[int, int] | None = (st.st_mtime_ns, st.st_size)
                except OSError:
                    current_sig = None
                if current_sig is not None and current_sig != seen_resume_sig:
                    return current_sig
            await asyncio.sleep(0.25)
            waited += 0.25
        return seen_resume_sig

    async def _reset_transport(self) -> None:
        """Clear pending batch buffers, cancel pane sync, and close any active SSH process."""
        self._storage.reset_pending_batch()
        try:
            await self._pane_sync.cancel()
        finally:
            if self.process is not None:
                active_process, self.process = self.process, None
                await close_responder_process(active_process)
