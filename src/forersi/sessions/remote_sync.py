# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Stream compact remote session data deltas over SSH and render `Work progress` locally.

Implements ForeRSI's `forersi --ssh <target>` data-over-wire architecture:
- A single persistent SSH stdio connection runs an embedded stdlib Python responder on the remote
  host (zero open ports, zero daemon setup), streaming zlib-compressed file deltas, atomic SQLite
  online backup snapshots of `explorations/lineage.sqlite3`, and tail-bounded agent transcripts.
- Local `TuiRunner`, `WorkProgressApp`, high-DPI Matplotlib charts, and dormant/live transcript
  panes render 100% locally on the operator's machine while forwarding `Pause`, `Finish`, `Resume`,
  and budget revision edits back over the same SSH pipe.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import re
import shlex
import sqlite3
import tempfile
import zlib
from collections.abc import Mapping, Sequence
from contextlib import closing, suppress
from pathlib import Path

from loguru import logger

from forersi.agent_runtimes.saved_transcript import (
    discover_saved_members,
    mount_saved_member_panes,
)
from forersi.config import Config, WorkflowConfig, user_state_dir
from forersi.sessions.manager import bind_session_storage, session_startup
from forersi.ui.tui.tui_runner import TuiRunner
from forersi.utils.terminal import run_terminal
from forersi.workflow_runtimes.run_state import WorkflowState
from forersi.workflow_runtimes.session_portability import rebase_relocated_session_directory
from forersi.workflow_runtimes.task_state import TASK_DIR_NAME
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

__all__ = [
    "REMOTE_PROTOCOL_PREFIX",
    "RemoteSessionMirror",
    "build_ssh_invocation",
    "control_remote_ssh_session",
    "extract_explicit_remote_output_dir",
    "list_remote_ssh_sessions",
    "local_mirror_identity",
    "read_next_protocol_frame",
    "view_remote_ssh_session",
]

REMOTE_PROTOCOL_PREFIX = "FORERSI_SYNC:"
HOST_SLUG_PATTERN = re.compile(r"[^A-Za-z0-9._-]+")

REMOTE_STDIO_RESPONDER_SOURCE = r"""
import base64, errno, json, os, shutil, sqlite3, subprocess, sys, tempfile, time, zlib
from contextlib import closing, suppress
from pathlib import Path

PREFIX = "FORERSI_SYNC:"
TAIL_CAP = 524288
FILE_CAP = 2097152
SKIP_DIRS = {
    "workspaces", "artifacts", "report_assets", ".chart_cache",
    "workflow_archive", "__pycache__", ".git",
}
SKIP_FILES = {
    ".client-kitty", ".client-ssh", ".charts-overlay.json",
    ".host-location.json", ".resume-request", ".stop-request",
}

def emit(payload):
    sys.stdout.write(PREFIX + json.dumps(payload, separators=(",", ":")) + "\n")
    sys.stdout.flush()

def state_root():
    if xdg := os.environ.get("XDG_STATE_HOME"):
        return Path(xdg) / "forersi"
    return Path.home() / ".local" / "state" / "forersi"

def read_bindings():
    idx = state_root() / "sessions.sqlite3"
    if not idx.is_file():
        return {}
    out = {}
    with suppress(Exception), closing(sqlite3.connect(f"file:{idx}?mode=ro", uri=True)) as conn:
        for name, out_dir in conn.execute("SELECT session_name, output_dir FROM sessions"):
            out[str(name)] = Path(str(out_dir))
    return out

def resolve_session_dir(session_name, explicit_output_dir):
    bindings = read_bindings()
    candidates = []
    if explicit_output_dir:
        candidates.append(Path(explicit_output_dir).expanduser())
    if session_name in bindings:
        candidates.append(bindings[session_name])
    candidates.append(Path("./outputs"))
    for base in candidates:
        cand = base / session_name
        if (cand / "runtime" / "workflow.json").is_file():
            return cand.resolve()
    return ((Path(explicit_output_dir).expanduser() if explicit_output_dir else bindings.get(session_name, Path("./outputs"))) / session_name).resolve()

def find_forersi_cmd():
    for candidate in (
        shutil.which("forersi"),
        str(Path.home() / ".local" / "bin" / "forersi"),
    ):
        if candidate and Path(candidate).is_file():
            return [candidate]
    return [sys.executable, "-m", "forersi"]

def list_all_sessions(explicit_output_dir):
    bindings = read_bindings()
    roots = []
    if explicit_output_dir:
        roots.append(Path(explicit_output_dir).expanduser())
    else:
        roots.append(Path("./outputs"))
    for bound in bindings.values():
        if bound not in roots:
            roots.append(bound)
    workflows = {}
    for root in roots:
        if not root.is_dir():
            continue
        for child in sorted(root.iterdir()):
            rec = child / "runtime" / "workflow.json"
            if rec.is_file():
                with suppress(Exception):
                    data = json.loads(rec.read_text(encoding="utf-8"))
                    name = str(data.get("session_name") or child.name)
                    if name not in workflows or bindings.get(name) == root:
                        workflows[name] = (
                            str(data.get("workflow_name") or "—"),
                            str(data.get("state") or "—"),
                            "standby" if data.get("standby_live") else ("running" if data.get("state") == "running" else "stopped"),
                        )
    rows = []
    for name in sorted(set(bindings) | set(workflows)):
        wf_name, wf_state, term_state = workflows.get(name, ("—", "—", "—"))
        rows.append([name, wf_name, wf_state, term_state])
    return rows

def should_sync_path(rel_parts):
    if any(part in SKIP_DIRS or part.endswith(".lock") for part in rel_parts):
        return False
    name = rel_parts[-1]
    if name in SKIP_FILES or name.startswith(".stop-") or name.startswith("."):
        return False
    top = rel_parts[0]
    if top == "subworkflows" and len(rel_parts) >= 3:
        return should_sync_path(rel_parts[2:])
    if len(rel_parts) == 1:
        return name == "report.md"
    if top == "explorations":
        if len(rel_parts) == 2 and name in ("lineage.sqlite3", "frontier_brief.md"):
            return True
        return len(rel_parts) >= 3 and rel_parts[1] == "records" and name.endswith((".md", ".json"))
    if top in ("watchdog", "knowledge_base", "shared"):
        return name.endswith((".md", ".json", ".txt", ".py", ".yaml", ".yml"))
    if top == "runtime":
        if len(rel_parts) == 2:
            return name.endswith((".json", ".md"))
        sub = rel_parts[1]
        if sub in ("workflow", "task"):
            return name.endswith((".json", ".md"))
        if sub == "harnesses":
            return not name.endswith((".sock", ".pid", ".lock"))
    return False

def snapshot_sqlite_bytes(db_path):
    with tempfile.NamedTemporaryFile(suffix=".sqlite3", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10.0)) as src, closing(sqlite3.connect(tmp_path)) as dst:
            src.backup(dst)
        return tmp_path.read_bytes()
    finally:
        with suppress(OSError):
            tmp_path.unlink(missing_ok=True)

def collect_delta(session_dir, known):
    updates = {}
    current_paths = set()
    for root, dirs, files in os.walk(session_dir):
        dirs[:] = [d for d in sorted(dirs) if d not in SKIP_DIRS and not d.startswith(".import-")]
        rel_root = Path(root).relative_to(session_dir)
        for fname in sorted(files):
            rel = (rel_root / fname) if rel_root.parts else Path(fname)
            rel_posix = rel.as_posix()
            if not should_sync_path(rel.parts):
                continue
            full = Path(root) / fname
            try:
                st = full.stat()
            except OSError:
                continue
            sig = [st.st_mtime_ns, st.st_size]
            if fname == "lineage.sqlite3":
                for ext in ("-wal", "-shm"):
                    wal = Path(str(full) + ext)
                    with suppress(OSError):
                        wst = wal.stat()
                        sig.extend([wst.st_mtime_ns, wst.st_size])
            sig_tuple = tuple(sig)
            current_paths.add(rel_posix)
            if known.get(rel_posix) == sig_tuple:
                continue
            try:
                if fname == "lineage.sqlite3":
                    raw = snapshot_sqlite_bytes(full)
                elif "harnesses" in rel.parts and st.st_size > TAIL_CAP:
                    with full.open("rb") as fh:
                        fh.seek(max(0, st.st_size - TAIL_CAP))
                        chunk = fh.read()
                    nl = chunk.find(b"\n")
                    raw = chunk[nl + 1 :] if nl != -1 else chunk
                elif st.st_size <= FILE_CAP:
                    raw = full.read_bytes()
                else:
                    continue
            except Exception:
                continue
            known[rel_posix] = sig_tuple
            updates[rel_posix] = base64.b64encode(zlib.compress(raw, level=3)).decode("ascii")
    removed = sorted(set(known) - current_paths)
    for gone in removed:
        known.pop(gone, None)
    return updates, removed

def write_atomic(target, data):
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.tmp-{os.getpid()}"
    tmp.write_bytes(data)
    os.replace(tmp, target)

def handle_command(msg, session_dir, session_name):
    cmd = msg.get("cmd")
    if cmd == "stop_request":
        mode = "finish" if msg.get("mode") == "finish" else "pause"
        write_atomic(session_dir / "runtime" / ".stop-request", (mode + "\n").encode("utf-8"))
        if mode == "finish":
            rec = session_dir / "runtime" / "workflow.json"
            state = ""
            standby = False
            with suppress(Exception):
                parsed = json.loads(rec.read_text(encoding="utf-8"))
                state = str(parsed.get("state") or "")
                standby = bool(parsed.get("standby_live"))
            if state != "running" and not standby:
                subprocess.Popen(
                    [*find_forersi_cmd(), "stop", "--session", session_name, "--output-dir", str(session_dir.parent)],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
    elif cmd == "resume_request":
        rec = session_dir / "runtime" / "workflow.json"
        standby = False
        with suppress(Exception):
            standby = bool(json.loads(rec.read_text(encoding="utf-8")).get("standby_live"))
        if standby:
            write_atomic(session_dir / "runtime" / ".resume-request", b"resume\n")
        else:
            subprocess.Popen(
                [*find_forersi_cmd(), "resume", "--detach", "--session", session_name, "--output-dir", str(session_dir.parent)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
    elif cmd == "push_task_revision":
        fname = str(msg.get("filename") or "")
        if fname.startswith("revision_") and fname.endswith(".json") and "/" not in fname and "\\" not in fname:
            dest = session_dir / "runtime" / "task" / fname
            if not dest.exists():
                raw = base64.b64decode(str(msg.get("content_b64") or ""))
                write_atomic(dest, raw)

def main():
    cfg = json.loads(base64.b64decode(sys.argv[1]).decode("utf-8"))
    mode = cfg["mode"]
    explicit_out = cfg.get("output_dir")
    if mode == "list":
        emit({"type": "list", "rows": list_all_sessions(explicit_out)})
        return
    session_name = cfg["session"]
    session_dir = resolve_session_dir(session_name, explicit_out)
    if mode in ("stop", "resume_detach"):
        sub = "stop" if mode == "stop" else "resume"
        extra = ["--detach"] if mode == "resume_detach" else []
        proc = subprocess.run(
            [*find_forersi_cmd(), sub, *extra, "--session", session_name, "--output-dir", str(session_dir.parent)],
            capture_output=True, text=True,
        )
        emit({"type": "control_result", "returncode": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr})
        return
    if not (session_dir / "runtime" / "workflow.json").is_file():
        emit({"type": "error", "message": f"Session {session_name!r} does not exist on remote host ({session_dir})."})
        return
    if mode == "resume_and_stream":
        rec_data = json.loads((session_dir / "runtime" / "workflow.json").read_text(encoding="utf-8"))
        if rec_data.get("state") != "running":
            proc = subprocess.run(
                [*find_forersi_cmd(), "resume", "--detach", "--session", session_name, "--output-dir", str(session_dir.parent)],
                capture_output=True, text=True,
            )
            if proc.returncode != 0:
                emit({"type": "error", "message": (proc.stderr or proc.stdout or "Remote resume failed.").strip()})
                return
    import queue, threading
    cmd_queue = queue.Queue()
    def drain_stdin():
        with suppress(Exception):
            for raw_line in sys.stdin.buffer:
                cmd_queue.put(raw_line)
        cmd_queue.put(None)
    threading.Thread(target=drain_stdin, daemon=True).start()
    known = {}
    updates, removed = collect_delta(session_dir, known)
    emit({"type": "delta", "initial": True, "remote_dir": str(session_dir), "updates": updates, "removed": removed})
    last_ping = time.monotonic()
    while True:
        try:
            first_item = cmd_queue.get(timeout=0.5)
            batch = [first_item]
            while True:
                try:
                    batch.append(cmd_queue.get_nowait())
                except queue.Empty:
                    break
        except queue.Empty:
            batch = []
        for raw_item in batch:
            if raw_item is None:
                return
            line = raw_item.decode("utf-8", errors="replace").strip()
            if line:
                with suppress(Exception):
                    msg = json.loads(line)
                    if msg.get("cmd") == "quit":
                        return
                    handle_command(msg, session_dir, session_name)
                    emit({"type": "ack", "cmd": str(msg.get("cmd") or "")})
        updates, removed = collect_delta(session_dir, known)
        if updates or removed:
            emit({"type": "delta", "initial": False, "updates": updates, "removed": removed})
            last_ping = time.monotonic()
        elif time.monotonic() - last_ping >= 15.0:
            emit({"type": "keepalive"})
            last_ping = time.monotonic()

main()
"""


class RemoteSessionMirror:
    """Manage one persistent SSH stdio delta stream into a local mirror session directory.

    Lifecycle flow:
        start(initial_mode)
            --> spawn `ssh -T <target> python3 -u -c <responder> <json_cfg>`
            --> await initial `delta` frame --> materialize local mirror & SQLite snapshot
            --> rebase paths (`rebase_relocated_session_directory`)
        run_sync_loop(workspace_id)
            +-- read incoming `delta` frames   --> atomic local updates & transcript pane refreshes
            +-- poll local `.stop-request` / `.resume-request` / `revision_<N>.json` --> send to remote
        close()
            --> send `quit` & terminate SSH subprocess cleanly
    """

    def __init__(
        self,
        ssh_target: str,
        remote_session_name: str,
        *,
        remote_output_dir: str | None,
    ) -> None:
        """Initialize mirror paths for `(ssh_target, remote_session_name)` without connecting yet."""
        self.ssh_target = ssh_target
        self.remote_session_name = remote_session_name
        self.remote_output_dir = remote_output_dir
        self.local_session_name, self.mirror_output_dir = local_mirror_identity(
            ssh_target, remote_session_name
        )
        self.mirror_directory = (self.mirror_output_dir / self.local_session_name).resolve()
        self.process: asyncio.subprocess.Process | None = None
        self.synced_revisions: set[str] = set()
        self.mounted_workspace_id: str | None = None
        self.mounted_members: set[tuple[str, str]] = set()

    async def start(self, *, resume_remote: bool = False) -> bool:
        """Connect over SSH, apply the initial session snapshot locally, and return whether live."""
        self.mirror_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        payload = {
            "mode": "resume_and_stream" if resume_remote else "stream",
            "session": self.remote_session_name,
            "output_dir": self.remote_output_dir,
        }
        command = [
            *build_ssh_invocation(self.ssh_target),
            remote_python_shell_command(payload),
        ]
        self.process = await asyncio.create_subprocess_exec(
            *command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        first_frame = await read_next_protocol_frame(self.process, ssh_target=self.ssh_target)
        if first_frame.get("type") == "error":
            await self.close()
            raise RuntimeError(str(first_frame.get("message") or "Remote SSH sync failed."))
        if first_frame.get("type") != "delta":
            await self.close()
            raise RuntimeError(f"Unexpected remote sync handshake from {self.ssh_target}.")

        await asyncio.to_thread(self.apply_delta_frame, first_frame, initial=True)
        return self.remote_session_is_live()

    def remote_session_is_live(self) -> bool:
        """Return whether the mirrored workflow record currently reports `RUNNING`."""
        record = WorkflowRunner.read_workflow_session(self.mirror_directory)
        return record is not None and str(record.get("state")) == WorkflowState.RUNNING.value

    def apply_delta_frame(self, frame: Mapping[str, object], *, initial: bool = False) -> set[str]:
        """Decompress and apply one `delta` frame onto `self.mirror_directory`, returning updated paths."""
        raw_updates = frame.get("updates")
        raw_removed = frame.get("removed")
        changed_paths: set[str] = set()
        if isinstance(raw_removed, list):
            for entry in raw_removed:
                target = resolve_safe_mirror_path(self.mirror_directory, str(entry))
                if target is not None and target.is_file():
                    with suppress(OSError):
                        target.unlink(missing_ok=True)
                    changed_paths.add(str(entry))

        if isinstance(raw_updates, Mapping):
            for rel_posix, encoded_blob in raw_updates.items():
                rel_str = str(rel_posix)
                target = resolve_safe_mirror_path(self.mirror_directory, rel_str)
                if target is None or not isinstance(encoded_blob, str):
                    continue
                raw_bytes = zlib.decompress(base64.b64decode(encoded_blob))
                if target.name == "lineage.sqlite3":
                    apply_sqlite_snapshot(target, raw_bytes)
                elif rel_str == "runtime/workflow.json":
                    raw_bytes = rewrite_mirrored_workflow_record(
                        raw_bytes,
                        local_session_name=self.local_session_name,
                        ssh_target=self.ssh_target,
                        remote_session_name=self.remote_session_name,
                    )
                    write_atomic_mirror_bytes(target, raw_bytes)
                else:
                    if rel_str.startswith("runtime/task/revision_") and rel_str.endswith(".json"):
                        self.synced_revisions.add(target.name)
                    write_atomic_mirror_bytes(target, raw_bytes)
                changed_paths.add(rel_str)

        if initial:
            rebase_relocated_session_directory(
                self.mirror_directory,
                output_dir=self.mirror_output_dir,
                force=True,
            )
        return changed_paths

    async def send_command(self, payload: Mapping[str, object]) -> None:
        """Send one JSON control command over the active SSH stdin pipe."""
        if (
            self.process is None
            or self.process.stdin is None
            or self.process.returncode is not None
        ):
            return
        encoded = (json.dumps(dict(payload), separators=(",", ":")) + "\n").encode("utf-8")
        with suppress(OSError):
            self.process.stdin.write(encoded)
            await self.process.stdin.drain()

    async def forward_local_controls(self) -> None:
        """Forward local `.stop-request`, `.resume-request`, and new budget revisions to the server."""
        stop_file = WorkflowRunner.stop_request_path(self.mirror_directory)
        if stop_file.is_file():
            try:
                mode = stop_file.read_text(encoding="utf-8", errors="replace").strip().lower()
            except OSError:
                mode = "pause"
            stop_file.unlink(missing_ok=True)
            await self.send_command(
                {"cmd": "stop_request", "mode": "finish" if mode == "finish" else "pause"}
            )

        resume_file = WorkflowRunner.resume_request_path(self.mirror_directory)
        if resume_file.is_file():
            resume_file.unlink(missing_ok=True)
            await self.send_command({"cmd": "resume_request"})

        task_dir = self.mirror_directory / WorkflowConfig.RUNTIME_DIR_NAME / TASK_DIR_NAME
        if task_dir.is_dir():
            for candidate in sorted(task_dir.glob("revision_*.json")):
                if candidate.name in self.synced_revisions:
                    continue
                with suppress(OSError):
                    content_b64 = base64.b64encode(candidate.read_bytes()).decode("ascii")
                    self.synced_revisions.add(candidate.name)
                    await self.send_command(
                        {
                            "cmd": "push_task_revision",
                            "filename": candidate.name,
                            "content_b64": content_b64,
                        }
                    )

    async def refresh_member_panes(self, changed_paths: set[str]) -> None:
        """Mount newly discovered agent panes or refresh updated member transcripts locally."""
        if self.mounted_workspace_id is None:
            return
        harness_changed = any(path.startswith("runtime/harnesses/") for path in changed_paths)
        if not harness_changed and "runtime/workflow.json" not in changed_paths:
            return
        discovered = discover_saved_members(self.mirror_directory)
        if not discovered:
            return
        paused = discovered if not self.remote_session_is_live() else set()
        await mount_saved_member_panes(
            self.local_session_name,
            self.mirror_directory,
            self.mounted_workspace_id,
            paused_members=paused,
        )
        self.mounted_members = set(discovered)

    async def run_sync_loop(self) -> None:
        """Pump incoming SSH delta frames and local control requests until the viewer closes."""
        if self.process is None:
            return
        reader_task: asyncio.Task[dict[str, object]] | None = None
        try:
            while self.process.returncode is None:
                if reader_task is None:
                    reader_task = asyncio.create_task(
                        read_next_protocol_frame(self.process, ssh_target=self.ssh_target)
                    )
                done, _ = await asyncio.wait({reader_task}, timeout=0.25)
                await self.forward_local_controls()
                if reader_task in done:
                    frame = reader_task.result()
                    reader_task = None
                    if frame.get("type") == "delta":
                        changed = await asyncio.to_thread(self.apply_delta_frame, frame)
                        await self.refresh_member_panes(changed)
        except (EOFError, RuntimeError, OSError) as error:
            logger.debug("Remote SSH sync stream closed ({}): {}", self.ssh_target, error)
        finally:
            if reader_task is not None and not reader_task.done():
                reader_task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await reader_task

    async def close(self) -> None:
        """Close the persistent SSH stdio connection without stopping the remote workflow."""
        if self.process is None:
            return
        proc = self.process
        self.process = None
        if proc.returncode is None:
            with suppress(Exception):
                if proc.stdin is not None:
                    proc.stdin.write(b'{"cmd":"quit"}\n')
                    await proc.stdin.drain()
                    proc.stdin.close()
            try:
                await asyncio.wait_for(proc.wait(), timeout=1.0)
            except TimeoutError:
                with suppress(ProcessLookupError):
                    proc.terminate()
                with suppress(Exception):
                    await asyncio.wait_for(proc.wait(), timeout=2.0)


async def view_remote_ssh_session(
    config: Config,
    *,
    explicit_output_dir: str | None,
    resume_remote: bool = False,
) -> None:
    """Stream remote session deltas over SSH and open a 100% local `TuiRunner` workspace.

    Execution flow:
        RemoteSessionMirror.start() --> bind local mirror in `sessions.sqlite3`
            --> start local `TuiRunner` & `WorkProgressApp` + `mount_saved_member_panes`
            --> run background `mirror.run_sync_loop()` alongside foreground `terminal.run()`
            --> on local detach/exit: close SSH stream & stop local mirror terminal server
    """
    assert config.ssh is not None
    remote_name = config.session or Config.DEFAULT_SESSION_NAME
    mirror = RemoteSessionMirror(
        config.ssh,
        remote_name,
        remote_output_dir=explicit_output_dir,
    )
    live = await mirror.start(resume_remote=resume_remote)
    terminal = TuiRunner(mirror.local_session_name)
    sync_task: asyncio.Task[None] | None = None
    try:
        with session_startup(mirror.local_session_name):
            bind_session_storage(mirror.local_session_name, mirror.mirror_output_dir)
            await terminal.start_server(saved=True)
            workspace_id = await terminal.prepare()
            mirror.mounted_workspace_id = workspace_id
            discovered = discover_saved_members(mirror.mirror_directory)
            if discovered:
                await mount_saved_member_panes(
                    mirror.local_session_name,
                    mirror.mirror_directory,
                    workspace_id,
                    paused_members=discovered if not live else set(),
                )
                mirror.mounted_members = set(discovered)
        sync_task = asyncio.create_task(mirror.run_sync_loop())
        await terminal.run(progress=True, live=False)
    finally:
        if sync_task is not None:
            sync_task.cancel()
            with suppress(asyncio.CancelledError):
                await sync_task
        await mirror.close()
        with suppress(Exception):
            await run_terminal(
                ["session", "stop", "--", mirror.local_session_name],
                capture_output=True,
            )


async def list_remote_ssh_sessions(
    ssh_target: str,
    *,
    explicit_output_dir: str | None,
) -> None:
    """List workflow sessions on `ssh_target` over a one-shot SSH query."""
    frame = await run_oneshot_remote_query(
        ssh_target,
        {"mode": "list", "output_dir": explicit_output_dir},
    )
    raw_rows = frame.get("rows")
    table: list[tuple[str, str, str, str]] = [
        ("SESSION", "WORKFLOW", "WORKFLOW_STATE", "REMOTE_STATUS")
    ]
    if isinstance(raw_rows, list):
        for item in raw_rows:
            if isinstance(item, list) and len(item) == 4:
                table.append((str(item[0]), str(item[1]), str(item[2]), str(item[3])))
    widths = [max(len(value) for value in column) for column in zip(*table, strict=True)]
    for row in table:
        print(
            "  ".join(value.ljust(width) for value, width in zip(row, widths, strict=True)).rstrip()
        )


async def control_remote_ssh_session(
    ssh_target: str,
    session_name: str,
    *,
    action: str,
    explicit_output_dir: str | None,
) -> None:
    """Execute `stop` or detached `resume` on `ssh_target` over SSH."""
    mode = "stop" if action == "stop" else "resume_detach"
    frame = await run_oneshot_remote_query(
        ssh_target,
        {"mode": mode, "session": session_name, "output_dir": explicit_output_dir},
    )
    raw_rc = frame.get("returncode")
    returncode = raw_rc if isinstance(raw_rc, int) and not isinstance(raw_rc, bool) else 0
    stdout_text = str(frame.get("stdout") or "").strip()
    stderr_text = str(frame.get("stderr") or "").strip()
    if returncode != 0:
        detail = stderr_text or stdout_text or f"remote {action} exited with status {returncode}"
        raise RuntimeError(detail)
    if stdout_text:
        print(stdout_text)
    elif action == "stop":
        print(f"stopped session {session_name} ({ssh_target})")
    else:
        print(f"Resumed detached session {session_name!r} on {ssh_target}.")


def local_mirror_identity(ssh_target: str, remote_session_name: str) -> tuple[str, Path]:
    """Derive a collision-free `(local_session_name, mirror_output_dir)` pair for an SSH session."""
    clean_host = HOST_SLUG_PATTERN.sub("-", ssh_target.strip()).strip("-") or "remote"
    digest = hashlib.sha256(ssh_target.encode("utf-8")).hexdigest()[:6]
    host_slug = f"{clean_host[:24]}-{digest}"
    local_name = f"ssh-{host_slug}-{remote_session_name}"
    mirror_root = user_state_dir() / "remote_sessions" / host_slug
    return local_name, mirror_root


def build_ssh_invocation(ssh_target: str) -> list[str]:
    """Build the OpenSSH command prefix (or `FORERSI_SSH_COMMAND` test transport override)."""
    if override := os.environ.get("FORERSI_SSH_COMMAND", "").strip():
        parts = [
            token.strip('"') if os.name == "nt" else token
            for token in shlex.split(override, posix=(os.name != "nt"))
        ]
        return [*parts, ssh_target]
    return [
        "ssh",
        "-T",
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=3",
        ssh_target,
    ]


def remote_python_shell_command(payload: Mapping[str, object]) -> str:
    """Encode the Python responder and JSON payload as shell-agnostic Base64 tokens for SSH."""
    script_b64 = base64.b64encode(REMOTE_STDIO_RESPONDER_SOURCE.encode("utf-8")).decode("ascii")
    cfg_b64 = base64.b64encode(
        json.dumps(dict(payload), separators=(",", ":")).encode("utf-8")
    ).decode("ascii")
    return f"python3 -u -c \"import base64;exec(base64.b64decode('{script_b64}'))\" {cfg_b64}"


async def run_oneshot_remote_query(
    ssh_target: str,
    payload: Mapping[str, object],
) -> dict[str, object]:
    """Run one non-streaming remote SSH query and return its parsed `FORERSI_SYNC:` JSON frame."""
    command = [*build_ssh_invocation(ssh_target), remote_python_shell_command(payload)]
    process = await asyncio.create_subprocess_exec(
        *command,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        frame = await read_next_protocol_frame(process, ssh_target=ssh_target)
    finally:
        with suppress(Exception):
            await asyncio.wait_for(process.wait(), timeout=2.0)
    if frame.get("type") == "error":
        raise RuntimeError(str(frame.get("message") or f"Remote query to {ssh_target} failed."))
    return frame


async def read_next_protocol_frame(
    process: asyncio.subprocess.Process,
    *,
    ssh_target: str,
) -> dict[str, object]:
    """Read stdout lines skipping any login banner until the next `FORERSI_SYNC:` JSON frame."""
    assert process.stdout is not None
    prefix_bytes = REMOTE_PROTOCOL_PREFIX.encode("utf-8")
    while True:
        raw_line = await process.stdout.readline()
        if not raw_line:
            stderr_text = ""
            if process.stderr is not None:
                with suppress(Exception):
                    stderr_bytes = await asyncio.wait_for(process.stderr.read(), timeout=1.0)
                    stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
            detail = f": {stderr_text}" if stderr_text else ""
            raise RuntimeError(f"SSH connection to {ssh_target} closed unexpectedly{detail}")
        idx = raw_line.find(prefix_bytes)
        if idx == -1:
            continue
        json_slice = raw_line[idx + len(prefix_bytes) :].decode("utf-8", errors="replace").strip()
        parsed = json.loads(json_slice)
        if isinstance(parsed, dict):
            return parsed


def resolve_safe_mirror_path(mirror_directory: Path, relative_posix: str) -> Path | None:
    """Validate `relative_posix` stays strictly inside `mirror_directory` without traversal."""
    rel = Path(relative_posix)
    if not relative_posix or rel.is_absolute() or ".." in rel.parts:
        return None
    candidate = (mirror_directory / rel).resolve()
    if not candidate.is_relative_to(mirror_directory):
        return None
    return candidate


def write_atomic_mirror_bytes(destination: Path, data: bytes) -> None:
    """Write `data` to `destination` via a sibling temporary file and atomic `os.replace`."""
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=str(destination.parent),
        delete=False,
    ) as handle:
        handle.write(data)
        temp_path = Path(handle.name)
    try:
        os.replace(temp_path, destination)
    except BaseException:
        with suppress(OSError):
            temp_path.unlink(missing_ok=True)
        raise


def apply_sqlite_snapshot(destination: Path, raw_sqlite_bytes: bytes) -> None:
    """Update `destination` SQLite DB in place via SQLite online backup (safe on open Windows handles)."""
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=".lineage-sync-",
        suffix=".sqlite3",
        dir=str(destination.parent),
        delete=False,
    ) as handle:
        handle.write(raw_sqlite_bytes)
        temp_path = Path(handle.name)
    try:
        if not destination.is_file():
            os.replace(temp_path, destination)
            return
        with (
            closing(sqlite3.connect(temp_path, timeout=10.0)) as source_conn,
            closing(sqlite3.connect(destination, timeout=15.0)) as target_conn,
        ):
            source_conn.backup(target_conn)
    finally:
        with suppress(OSError):
            temp_path.unlink(missing_ok=True)


def rewrite_mirrored_workflow_record(
    raw_bytes: bytes,
    *,
    local_session_name: str,
    ssh_target: str,
    remote_session_name: str,
) -> bytes:
    """Bind `session_name` to `local_session_name` and mark `standby_live` so local controls route via file IPC."""
    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError):
        return raw_bytes
    if not isinstance(payload, dict):
        return raw_bytes
    payload["session_name"] = local_session_name
    payload["remote_ssh_target"] = ssh_target
    payload["remote_session_name"] = remote_session_name
    if str(payload.get("state") or "") in ("stopped", "completed", "failed", "interrupted"):
        payload["standby_live"] = True
    return (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def extract_explicit_remote_output_dir(arguments: Sequence[str]) -> str | None:
    """Return the raw `--output-dir` string passed on the CLI before local `Path` resolution, if any."""
    idx = 0
    limit = len(arguments)
    found: str | None = None
    while idx < limit:
        token = arguments[idx]
        if token == "--":
            break
        opt, has_eq, inline_val = token.partition("=")
        if opt.replace("_", "-") == "--output-dir":
            if has_eq and inline_val:
                found = inline_val
                idx += 1
                continue
            if not has_eq and idx + 1 < limit:
                found = arguments[idx + 1]
                idx += 2
                continue
        idx += 1
    return found
