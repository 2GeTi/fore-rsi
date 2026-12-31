# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Self-contained stdlib SSH stdio responder streaming remote session deltas with zero zombies (#51).

Executed remotely over `ssh -T` via `remote_mirror.remote_python_shell_command` using only the
Python standard library plus bundled `forersi.utils.host_resources.sample_host_resources`.
"""

from __future__ import annotations

import base64
import ctypes
import errno
import hashlib
import json
import math
import os
import queue
import re
import shlex
import shutil
import sqlite3
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import zlib
from collections.abc import Generator, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager, suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from forersi.utils.host_resources import sample_host_resources

__all__ = [
    "HEARTBEAT_INTERVAL_SECONDS",
    "INNER_MIRROR_PREFIX",
    "REMOTE_HOST_RESOURCES_RELATIVE_PATH",
    "REMOTE_OPERATOR_PAUSE_RELATIVE_PATH",
    "REMOTE_PROTOCOL_PREFIX",
    "extract_operator_intent_update",
    "resolve_workflow_record_python",
    "run_remote_stdio_responder",
    "sample_host_resources",
]

_WINDOWS_KERNEL32: Any = None
if os.name == "nt":
    from ctypes import wintypes

    _WINDOWS_KERNEL32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _WINDOWS_KERNEL32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    _WINDOWS_KERNEL32.OpenProcess.restype = wintypes.HANDLE
    _WINDOWS_KERNEL32.GetExitCodeProcess.argtypes = (
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.DWORD),
    )
    _WINDOWS_KERNEL32.GetExitCodeProcess.restype = wintypes.BOOL
    _WINDOWS_KERNEL32.CloseHandle.argtypes = (wintypes.HANDLE,)
    _WINDOWS_KERNEL32.CloseHandle.restype = wintypes.BOOL

REMOTE_PROTOCOL_PREFIX = "FORERSI_SYNC:"
INNER_MIRROR_PREFIX = "@inner/"
REMOTE_HOST_RESOURCES_RELATIVE_PATH = "runtime/remote_host_resources.json"
REMOTE_OPERATOR_PAUSE_RELATIVE_PATH = ".operator-pause.json"
HOST_RESOURCES_POLL_INTERVAL_SECONDS = 5.0
ACCOUNT_SNAPSHOT_INTERVAL_SECONDS = 30.0
WORKFLOW_LOG_TAIL_BYTE_CAP = 131_072
APPEND_STREAM_CHUNK_BYTES = 524_288
MAX_SYNCED_FILE_BYTES = 2_097_152
MAX_DELTA_FRAME_ENCODED_BYTES = 1_048_576
HEARTBEAT_INTERVAL_SECONDS = 15.0
CODEX_MISSING_ROLLOUT_RECHECK_SECONDS = 5.0
EXTERNAL_HARNESS_SCAN_INTERVAL_SECONDS = 3.0
_CODEX_INDEX_CACHE: (
    tuple[
        Path,
        tuple[int, ...] | None,
        tuple[
            dict[tuple[str, str], Path],
            dict[str, set[str]],
            dict[tuple[str, str], list[str]],
            dict[tuple[str, str], list[str]],
        ],
    ]
    | None
) = None
_WINDOWS_REPLACE_WINERRORS = frozenset({5, 32})
_WINDOWS_REPLACE_DELAYS = (0.01, 0.02, 0.04, 0.08, 0.1, 0.15, 0.2, 0.25, 0.3)
_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
_CACHED_FORERSI_PYTHON: str | None = None
_ACCOUNT_SNAPSHOT_LOCK = threading.Lock()
_EMIT_FRAME_LOCK = threading.Lock()
_STATE_CODES: dict[str, int] = {
    "running": 1,
    "stopped": 2,
    "completed": 3,
    "failed": 4,
    "interrupted": 5,
}

_ALLOWED_DOT_DIRS = frozenset({".system_generated", ".claude-plugin"})
_EXCLUDED_DIRS = frozenset(
    {
        "workspaces",
        "artifacts",
        "report_assets",
        ".chart_cache",
        "scratch",
        "browser_sandbox",
        "staging",
        "portable_workflow",
        "portable_active_workflow",
        "git_lineage",
        "ephemeral_subagents",
        "tool_outputs",
        "homes",
        "key-slots",
        "__pycache__",
        ".git",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
    }
)
_EXCLUDED_RUNTIME_DIRS = frozenset({"research"})
_EXCLUDED_FILES = frozenset(
    {
        ".account-control.jsonl",
        ".client-cell-size",
        ".client-kitty",
        ".client-light",
        ".client-ssh",
        ".charts-overlay.json",
        ".host-location.json",
        ".operator-pause.json",
        ".resume-request",
        ".stop-request",
        ".view-request",
        ".workflow-switch",
        "account_profiles.json",
        "api_key",
        "api_keys.json",
        "auth.json",
        "coordinator_rotate.request",
        "remote_host_resources.json",
        "transcript_full.jsonl",
    }
)
_EXCLUDED_SUFFIXES = (
    ".lock",
    ".mcp-url",
    ".sock",
    ".pid",
    ".pyc",
    ".pyo",
    ".sqlite3-wal",
    ".sqlite3-shm",
    ".sqlite3-journal",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".pdf",
    ".mp4",
    ".zip",
    ".tar",
    ".tgz",
    ".gz",
    ".xz",
    ".bz2",
    ".zst",
    ".7z",
    ".whl",
    ".bundle",
    ".parquet",
    ".feather",
    ".arrow",
    ".npy",
    ".npz",
    ".pt",
    ".pth",
    ".ckpt",
    ".safetensors",
    ".onnx",
    ".bin",
    ".so",
    ".dylib",
    ".dll",
    ".exe",
)


def run_remote_stdio_responder(encoded_argument: str | None = None) -> None:
    """Decode Base64 startup arguments and serve `list`, control, or continuous delta streaming."""
    arg_token = encoded_argument if encoded_argument is not None else sys.argv[1]
    req = json.loads(base64.b64decode(arg_token).decode("utf-8"))
    mode = str(req["mode"])
    raw_out = req.get("output_dir")
    explicit_out = str(raw_out) if isinstance(raw_out, str) else None

    if mode == "list":
        _emit_frame({"type": "list", "rows": _list_remote_sessions_table(explicit_out)})
        return

    session_name = str(req["session"])
    session_dir = _resolve_remote_session_directory(session_name, explicit_out)

    if mode in ("stop", "resume_detach"):
        subcmd = ("stop",) if mode == "stop" else ("resume", "--detach")
        try:
            done = subprocess.run(
                _build_cli_cmd(*subcmd, session_name=session_name, session_directory=session_dir),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120.0,
                check=False,
                creationflags=_SUBPROCESS_FLAGS,
            )
            _emit_frame(
                {
                    "type": "control_result",
                    "returncode": done.returncode,
                    "stdout": done.stdout,
                    "stderr": done.stderr,
                }
            )
        except subprocess.TimeoutExpired as error:
            _emit_frame(
                {
                    "type": "control_result",
                    "returncode": 124,
                    "stdout": error.stdout if isinstance(error.stdout, str) else "",
                    "stderr": f"Remote {mode} timed out after 120s.",
                }
            )
        return

    record_file = session_dir / "runtime" / "workflow.json"
    if not record_file.is_file():
        _emit_frame(
            {
                "type": "error",
                "message": f"Session {session_name!r} does not exist on remote host ({session_dir}).",
            }
        )
        return

    if mode == "resume_and_stream":
        _, eff_state, _ = _reconcile_record(_read_json(record_file), session_directory=session_dir)
        if eff_state != "running":
            try:
                done = subprocess.run(
                    _build_cli_cmd(
                        "resume",
                        "--detach",
                        session_name=session_name,
                        session_directory=session_dir,
                    ),
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=120.0,
                    check=False,
                    creationflags=_SUBPROCESS_FLAGS,
                )
            except subprocess.TimeoutExpired:
                _emit_frame(
                    {
                        "type": "error",
                        "message": "Remote resume timed out after 120s.",
                    }
                )
                return
            if done.returncode != 0:
                _emit_frame(
                    {
                        "type": "error",
                        "message": (done.stderr or done.stdout or "Remote resume failed.").strip(),
                    }
                )
                return

    cmd_queue: queue.Queue[bytes | None] = queue.Queue()

    def _read_stdin() -> None:
        with suppress(OSError, ValueError):
            for raw_line in sys.stdin.buffer:
                cmd_queue.put(raw_line)
        cmd_queue.put(None)

    threading.Thread(target=_read_stdin, daemon=True).start()

    known_sigs: dict[str, tuple[int, ...]] = {}
    streamed_offsets: dict[str, tuple[int, int, int, int, int]] = {}
    codex_cache: dict[str, tuple[Path | None, float]] = {}
    external_scan_cache: dict[str, Any] = {}
    _refresh_account_pools_snapshot(session_dir, background=False)
    last_acct_at = time.monotonic()
    host_res_bytes = _serialize_host_resources(session_dir)
    last_host_at = time.monotonic()
    u0, a0, r0 = _collect_session_delta(
        session_dir,
        known_sigs,
        streamed_offsets,
        codex_cache,
        host_res_bytes,
        external_scan_cache=external_scan_cache,
    )
    _emit_delta_frames(u0, a0, r0, initial=True)
    last_hb_at = time.monotonic()

    while True:
        for raw_cmd in _drain_commands(cmd_queue, timeout=0.5):
            if raw_cmd is None:
                return
            decoded = raw_cmd.decode("utf-8", errors="replace").strip()
            if not decoded:
                continue
            try:
                msg = json.loads(decoded)
            except json.JSONDecodeError:
                continue
            if not isinstance(msg, dict):
                continue
            cmd_name = str(msg.get("cmd") or "")
            if cmd_name == "quit":
                return
            cmd_err: str | None = None
            try:
                _handle_control_command(msg, session_dir, session_name)
            except Exception as error:
                cmd_err = str(error)
            ack: dict[str, object] = {"type": "ack", "cmd": cmd_name}
            if cmd_err is not None:
                ack["error"] = cmd_err
            _emit_frame(ack)

        now = time.monotonic()
        if now - last_host_at >= HOST_RESOURCES_POLL_INTERVAL_SECONDS:
            host_res_bytes = _serialize_host_resources(session_dir)
            last_host_at = now
        if now - last_acct_at >= ACCOUNT_SNAPSHOT_INTERVAL_SECONDS:
            _refresh_account_pools_snapshot(session_dir, background=True)
            last_acct_at = now
        updates, appends, removed = _collect_session_delta(
            session_dir,
            known_sigs,
            streamed_offsets,
            codex_cache,
            host_res_bytes,
            external_scan_cache=external_scan_cache,
        )
        if updates or appends or removed:
            _emit_delta_frames(updates, appends, removed, initial=False)
            last_hb_at = time.monotonic()
        elif time.monotonic() - last_hb_at >= HEARTBEAT_INTERVAL_SECONDS:
            _emit_frame({"type": "keepalive"})
            last_hb_at = time.monotonic()


def resolve_workflow_record_python(record: Mapping[str, object], *, session_directory: Path) -> str:
    """Resolve the remote Python executable owning `record` without dereferencing venv symlinks."""
    if isinstance(raw_py := record.get("python_executable"), str) and raw_py.strip():
        with suppress(OSError):
            if Path(raw_py.strip()).is_file():
                return raw_py.strip()
    pid = record.get("pid")
    if os.name != "nt" and isinstance(pid, int) and not isinstance(pid, bool) and pid > 0:
        with suppress(OSError):
            arg0 = (
                Path(f"/proc/{pid}/cmdline")
                .read_bytes()
                .split(b"\x00", 1)[0]
                .decode("utf-8", errors="ignore")
                .strip()
            )
            if arg0 and Path(arg0).is_file() and "python" in Path(arg0).name.lower():
                return arg0
    bin_sub = Path("Scripts") if os.name == "nt" else Path("bin")
    py_name, cli_name = ("python.exe", "forersi.exe") if os.name == "nt" else ("python", "forersi")
    raw_wd = record.get("working_directory")
    roots = [
        *([Path(raw_wd.strip())] if isinstance(raw_wd, str) and raw_wd.strip() else []),
        session_directory.parent.parent,
    ]
    for root in roots:
        with suppress(OSError):
            vbin = root / ".venv" / bin_sub
            if (vbin / py_name).is_file() and (vbin / cli_name).is_file():
                return str(vbin / py_name)
    return _discover_forersi_python()


# ------------------------------------------------------------------
# Zero-zombie background execution (#51) and control handlers
# ------------------------------------------------------------------


def _spawn_checked_background(
    argv: Sequence[str],
    *,
    cmd_name: str,
    start_new_session: bool = False,
    timeout_seconds: float = 120.0,
) -> None:
    """Spawn a detached command, reap it on a daemon thread, and emit an `error` frame on failure."""
    proc = subprocess.Popen(
        list(argv),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=(start_new_session and os.name != "nt"),
        creationflags=_SUBPROCESS_FLAGS,
    )

    def _reap_and_report() -> None:
        try:
            stdout, stderr = proc.communicate(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            with suppress(OSError):
                proc.kill()
            with suppress(OSError, subprocess.SubprocessError):
                proc.communicate(timeout=5.0)
            with suppress(OSError, ValueError):
                _emit_frame(
                    {
                        "type": "error",
                        "cmd": cmd_name,
                        "message": f"Remote {cmd_name} timed out after {timeout_seconds:.0f}s.",
                    }
                )
            return
        except (OSError, subprocess.SubprocessError) as error:
            with suppress(OSError, ValueError):
                _emit_frame(
                    {
                        "type": "error",
                        "cmd": cmd_name,
                        "message": str(error) or f"Remote {cmd_name} failed.",
                    }
                )
            return
        if proc.returncode != 0:
            detail = (stderr or stdout or "").strip()
            with suppress(OSError, ValueError):
                _emit_frame(
                    {
                        "type": "error",
                        "cmd": cmd_name,
                        "message": (
                            detail or f"Remote {cmd_name} failed (exit status {proc.returncode})."
                        ),
                    }
                )

    threading.Thread(target=_reap_and_report, daemon=True).start()


def _refresh_account_pools_snapshot(session_directory: Path, *, background: bool) -> None:
    """Run `--snapshot-remote-accounts` without leaking `<defunct>` zombies or overlapping (#51)."""
    remote_py = resolve_workflow_record_python(
        _read_json(session_directory / "runtime" / "workflow.json"),
        session_directory=session_directory,
    )
    argv = [
        remote_py,
        "-m",
        "forersi.agent_runtimes.account_profiles.pool_bridge",
        "--snapshot-remote-accounts",
        str(session_directory),
    ]

    def _run_once() -> None:
        try:
            with suppress(OSError, subprocess.SubprocessError):
                subprocess.run(
                    argv,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=15.0 if background else 5.0,
                    check=False,
                    creationflags=_SUBPROCESS_FLAGS,
                )
        finally:
            if background:
                _ACCOUNT_SNAPSHOT_LOCK.release()

    if background:
        if not _ACCOUNT_SNAPSHOT_LOCK.acquire(blocking=False):
            return
        threading.Thread(target=_run_once, daemon=True).start()
    else:
        _run_once()


def _handle_control_command(
    msg: Mapping[str, object], session_dir: Path, session_name: str
) -> None:
    kind = str(msg.get("cmd") or "")
    target_dir = _resolve_target_workflow_dir(session_dir, msg.get("subworkflow"))
    if target_dir is None:
        return
    target_name = session_name if target_dir == session_dir else target_dir.name
    rec_file = target_dir / "runtime" / "workflow.json"

    if kind == "stop_request":
        stop_mode = "finish" if msg.get("mode") == "finish" else "pause"
        raw_rec = _read_json(rec_file)
        _, eff_state, standby_live = _reconcile_record(raw_rec, session_directory=target_dir)
        if stop_mode == "finish" and eff_state != "running" and not standby_live:
            py = resolve_workflow_record_python(raw_rec, session_directory=target_dir)
            finalized_ok = False
            with suppress(OSError, subprocess.SubprocessError):
                res = subprocess.run(
                    [
                        py,
                        "-m",
                        "forersi.workflow_runtimes.handoffs.quota_recovery",
                        "--finalize-paused-stop",
                        str(target_dir),
                    ],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=15.0,
                    check=False,
                    creationflags=_SUBPROCESS_FLAGS,
                )
                finalized_ok = res.returncode == 0
            if not finalized_ok:
                _write_atomic_bytes(target_dir / "runtime" / ".stop-request", b"finish\n")
                _spawn_checked_background(
                    _build_cli_cmd(
                        "stop",
                        session_name=target_name,
                        session_directory=target_dir,
                        record=raw_rec,
                    ),
                    cmd_name="stop_request",
                    start_new_session=True,
                    timeout_seconds=120.0,
                )
        else:
            _write_atomic_bytes(target_dir / "runtime" / ".stop-request", f"{stop_mode}\n".encode())
    elif kind == "resume_request":
        raw_rec = _read_json(rec_file)
        _, eff_state, standby_live = _reconcile_record(raw_rec, session_directory=target_dir)
        if standby_live or eff_state == "running":
            _write_atomic_bytes(target_dir / "runtime" / ".resume-request", b"resume\n")
        else:
            _spawn_checked_background(
                _build_cli_cmd(
                    "resume",
                    "--detach",
                    session_name=target_name,
                    session_directory=target_dir,
                    record=raw_rec,
                ),
                cmd_name="resume_request",
                start_new_session=True,
                timeout_seconds=120.0,
            )
    elif kind == "rotate_coordinator":
        raw_agent = msg.get("agent")
        agent_name = (
            raw_agent.strip() if isinstance(raw_agent, str) and raw_agent.strip() else "coordinator"
        )
        _write_atomic_bytes(
            target_dir / "runtime" / "workflow" / "coordinator_rotate.request",
            f"{agent_name}\n".encode(),
        )
    elif kind == "push_task_revision":
        fname = str(msg.get("filename") or "")
        stem = fname.removeprefix("revision_").removesuffix(".json")
        if (
            fname.startswith("revision_")
            and fname.endswith(".json")
            and "/" not in fname
            and "\\" not in fname
            and stem.isdigit()
            and int(stem) >= 1
        ):
            rev_num = int(stem)
            incoming = base64.b64decode(str(msg.get("content_b64") or ""))
            task_dir = target_dir / "runtime" / "task"
            dest = task_dir / fname
            if dest.exists():
                with suppress(OSError):
                    if dest.read_bytes() == incoming:
                        return
                raise RuntimeError(
                    f"Task revision conflict: {fname} already exists on remote; "
                    "reload the latest task revision and retry."
                )
            if task_dir.is_dir():
                existing_nums = [
                    int(num_str)
                    for path in task_dir.glob("revision_*.json")
                    if (num_str := path.stem.removeprefix("revision_")).isdigit()
                ]
                if existing_nums and max(existing_nums) > rev_num:
                    raise RuntimeError(
                        f"Task revision conflict: remote already has revision_{max(existing_nums)}.json "
                        f"(newer than {fname}); reload the latest task revision and retry."
                    )
            _write_atomic_bytes_exclusive(dest, incoming)
    elif kind == "clear_task_stop":
        stop_file = target_dir / "runtime" / "task" / "stop.json"
        exp_cause, exp_rev = msg.get("cause"), msg.get("revision_number")
        has_cause = isinstance(exp_cause, str) and bool(exp_cause)
        has_rev = isinstance(exp_rev, int) and not isinstance(exp_rev, bool)
        should_clear = True
        if (has_cause or has_rev) and stop_file.is_file():
            cur = _read_json(stop_file)
            if (has_cause and cur.get("cause") != exp_cause) or (
                has_rev and cur.get("revision_number") != exp_rev
            ):
                should_clear = False
        if should_clear:
            with suppress(OSError):
                stop_file.unlink(missing_ok=True)
    elif kind == "update_workflow_preferences" and rec_file.is_file():
        _apply_workflow_preferences(target_name, target_dir, rec_file, msg)
    elif kind == "set_operator_pause":
        op_path = _operator_pause_state_path(target_dir)
        raw_b64 = msg.get("content_b64")
        if isinstance(raw_b64, str) and raw_b64:
            with suppress(OSError, ValueError):
                _write_atomic_bytes(op_path, base64.b64decode(raw_b64))
        else:
            with suppress(OSError):
                op_path.unlink(missing_ok=True)
    elif kind == "set_operator_intent":
        raw_b64 = msg.get("content_b64")
        if isinstance(raw_b64, str) and raw_b64:
            with suppress(OSError, ValueError):
                incoming = base64.b64decode(raw_b64)
                _apply_remote_operator_intent(
                    target_dir,
                    incoming,
                    source=str(msg.get("source") or "").strip(),
                    summary=str(msg.get("summary") or "").strip(),
                )
    elif kind == "account_control" and (payload_b64 := str(msg.get("payload_b64") or "").strip()):
        py = resolve_workflow_record_python(_read_json(rec_file), session_directory=target_dir)
        res = subprocess.run(
            [
                py,
                "-m",
                "forersi.agent_runtimes.account_profiles.pool_bridge",
                "--apply-account-control",
                str(target_dir),
                payload_b64,
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30.0,
            check=False,
            creationflags=_SUBPROCESS_FLAGS,
        )
        if res.returncode != 0:
            detail = (res.stderr or res.stdout or "").strip()
            raise RuntimeError(
                detail or f"Remote account_control failed (exit status {res.returncode})."
            )


def _apply_workflow_preferences(
    session_name: str, session_dir: Path, rec_file: Path, msg: Mapping[str, object]
) -> None:
    auto_res = msg.get("auto_resume_on_quota_reset")
    raw_harness, has_model, raw_model = (
        msg.get("harness"),
        "entry_model" in msg,
        msg.get("entry_model"),
    )
    prior_stat = None
    with suppress(OSError):
        prior_stat = rec_file.stat()
    parsed = _read_json(rec_file)
    _, eff_state, _ = _reconcile_record(parsed, session_directory=session_dir)
    auto_changed = changed = False
    if parsed:
        if isinstance(auto_res, bool) and (
            parsed.get("auto_resume_on_quota_reset") != auto_res
            or not parsed.get("auto_resume_configured")
        ):
            parsed["auto_resume_on_quota_reset"] = auto_res
            parsed["auto_resume_configured"] = True
            auto_changed = changed = True
        if isinstance(raw_harness, str) and raw_harness and parsed.get("harness") != raw_harness:
            parsed["harness"] = raw_harness
            changed = True
        if (
            has_model
            and (raw_model is None or isinstance(raw_model, str))
            and parsed.get("entry_model") != raw_model
        ):
            parsed["entry_model"] = raw_model
            changed = True
        if changed:
            _write_atomic_bytes(
                rec_file, (json.dumps(parsed, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
            )
            if prior_stat is not None and eff_state != "running":
                with suppress(OSError):
                    os.utime(rec_file, ns=(prior_stat.st_atime_ns, prior_stat.st_mtime_ns))

    if (
        isinstance(auto_res, bool)
        and session_dir.parent.name != "subworkflows"
        and (
            auto_changed
            or (auto_res and eff_state != "running")
            or (
                not auto_res
                and any(
                    (session_dir / "runtime" / f).is_file()
                    for f in (".host-guardian.json", ".quota-auto-resume.json")
                )
            )
        )
    ):
        py = resolve_workflow_record_python(parsed, session_directory=session_dir)
        res = subprocess.run(
            [
                py,
                "-m",
                "forersi.workflow_runtimes.handoffs.quota_recovery",
                "--set-auto-resume",
                session_name,
                str(session_dir),
                "1" if auto_res else "0",
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15.0,
            check=False,
            creationflags=_SUBPROCESS_FLAGS,
        )
        if res.returncode != 0:
            detail = (res.stderr or res.stdout or "").strip()
            raise RuntimeError(
                detail
                or f"Remote update_workflow_preferences failed (exit status {res.returncode})."
            )


# ------------------------------------------------------------------
# Delta scanning, append streaming, and external harness transcripts
# ------------------------------------------------------------------


def _collect_session_delta(
    session_dir: Path,
    known_sigs: dict[str, tuple[int, ...]],
    streamed_offsets: dict[str, tuple[int, int, int, int, int]],
    codex_cache: dict[str, tuple[Path | None, float]],
    host_res_bytes: bytes | None,
    *,
    external_scan_cache: dict[str, Any] | None = None,
) -> tuple[dict[str, str], list[tuple[str, str]], list[str]]:
    updates: dict[str, str] = {}
    appends: list[tuple[str, str]] = []
    current_paths: set[str] = set()
    scan_targets = [
        (session_dir, ""),
        *((d, f"{INNER_MIRROR_PREFIX}{n}/") for n, d in _discover_managed_inners(session_dir)),
    ]
    now = time.monotonic()
    target_key = tuple((str(d), p) for d, p in scan_targets)
    idx_sig = _codex_index_sig(_user_state_dir() / "sessions.sqlite3")
    if (
        external_scan_cache is not None
        and external_scan_cache.get("targets") == target_key
        and external_scan_cache.get("idx_sig") == idx_sig
        and now - float(external_scan_cache.get("at", 0.0)) < EXTERNAL_HARNESS_SCAN_INTERVAL_SECONDS
    ):
        rollouts = dict(external_scan_cache["rollouts"])
        history_blobs = dict(external_scan_cache["history_blobs"])
    else:
        rollouts, history_blobs = _collect_codex_virtual_entries(scan_targets, codex_cache)
        rollouts.update(_collect_external_agy_and_claude_entries(scan_targets))
        if external_scan_cache is not None:
            external_scan_cache["at"] = now
            external_scan_cache["targets"] = target_key
            external_scan_cache["idx_sig"] = idx_sig
            external_scan_cache["rollouts"] = dict(rollouts)
            external_scan_cache["history_blobs"] = dict(history_blobs)

    for root_dir, vprefix in scan_targets:
        for walk_root, dir_names, file_names in os.walk(root_dir):
            wpath = Path(walk_root)
            rel_root = wpath.relative_to(root_dir)
            if wpath.name == "workflow_archive" or rel_root.parts[-2:] == (
                ".system_generated",
                "logs",
            ):
                dir_names[:] = []
            elif wpath.name == ".system_generated":
                dir_names[:] = ["logs"] if "logs" in dir_names else []
            else:
                dir_names[:] = [
                    d for d in sorted(dir_names) if _is_syncable_dir(d, parent_name=wpath.name)
                ]
            for fname in sorted(file_names):
                rel_path = (rel_root / fname) if rel_root.parts else Path(fname)
                if not _should_sync_path(rel_path.parts):
                    continue
                rel_posix = f"{vprefix}{rel_path.as_posix()}"
                if rel_posix in rollouts:
                    continue
                full = wpath / fname
                try:
                    st = full.stat()
                except OSError:
                    continue
                sig = _file_signature(full, rel_path.parts, st)
                current_paths.add(rel_posix)
                if known_sigs.get(rel_posix) == sig:
                    continue
                if _is_append_stream_path(rel_path.parts):
                    if (
                        streamed := _read_append_chunks(
                            full, rel_posix, st.st_size, streamed_offsets
                        )
                    ) is not None:
                        if streamed[0] is not None:
                            updates[rel_posix] = streamed[0]
                        appends.extend(streamed[1])
                        known_sigs[rel_posix] = sig
                    continue
                pre_wal = _sqlite_wal_sig(full) if fname == "lineage.sqlite3" else ()
                data = _read_syncable_bytes(full, rel_path.parts, st.st_size)
                if data is None:
                    continue
                if fname == "lineage.sqlite3" and _sqlite_wal_sig(full) == pre_wal:
                    with suppress(OSError):
                        sig = _file_signature(full, rel_path.parts, full.stat())
                known_sigs[rel_posix] = sig
                updates[rel_posix] = _encode_blob(data)

    for vposix, hbytes in history_blobs.items():
        hsig = (len(hbytes), zlib.crc32(hbytes))
        current_paths.add(vposix)
        if known_sigs.get(vposix) != hsig:
            known_sigs[vposix] = hsig
            updates[vposix] = _encode_blob(hbytes)

    for vposix, rpath in rollouts.items():
        try:
            rst = rpath.stat()
        except OSError:
            continue
        rsig = (rst.st_mtime_ns, rst.st_size)
        current_paths.add(vposix)
        if (
            known_sigs.get(vposix) != rsig
            and (streamed := _read_append_chunks(rpath, vposix, rst.st_size, streamed_offsets))
            is not None
        ):
            if streamed[0] is not None:
                updates[vposix] = streamed[0]
            appends.extend(streamed[1])
            known_sigs[vposix] = rsig

    if host_res_bytes is not None:
        hsig = (len(host_res_bytes), zlib.crc32(host_res_bytes))
        encoded_hr: str | None = None
        for _, vprefix in scan_targets:
            vposix = f"{vprefix}{REMOTE_HOST_RESOURCES_RELATIVE_PATH}"
            current_paths.add(vposix)
            if known_sigs.get(vposix) != hsig:
                if encoded_hr is None:
                    encoded_hr = _encode_blob(host_res_bytes)
                known_sigs[vposix] = hsig
                updates[vposix] = encoded_hr

    for wf_root, vprefix in _iter_workflow_roots(scan_targets):
        op_path = _operator_pause_state_path(wf_root)
        if not op_path.is_file():
            continue
        try:
            op_bytes = op_path.read_bytes()
        except OSError:
            continue
        vposix = f"{vprefix}{REMOTE_OPERATOR_PAUSE_RELATIVE_PATH}"
        osig = (len(op_bytes), zlib.crc32(op_bytes))
        current_paths.add(vposix)
        if known_sigs.get(vposix) != osig:
            known_sigs[vposix] = osig
            updates[vposix] = _encode_blob(op_bytes)

    removed = sorted(set(known_sigs) - current_paths)
    for k in removed:
        known_sigs.pop(k, None)
        streamed_offsets.pop(k, None)
    if codex_cache:
        stale_codex_keys = [
            ckey
            for ckey, (cpath, _) in codex_cache.items()
            if cpath is not None
            and f"{ckey.rsplit(':', 1)[0]}/sessions/{cpath.name}" not in known_sigs
        ]
        for ckey in stale_codex_keys:
            codex_cache.pop(ckey, None)
    return updates, appends, removed


def _operator_pause_state_path(target_dir: Path) -> Path:
    digest = hashlib.sha256(str(target_dir.expanduser().resolve()).encode("utf-8")).hexdigest()[:24]
    return _user_state_dir() / "operator_pause" / f"{digest}.json"


def _iter_workflow_roots(scan_targets: Sequence[tuple[Path, str]]) -> list[tuple[Path, str]]:
    roots: list[tuple[Path, str]] = []
    for base, vprefix in scan_targets:
        roots.append((base, vprefix))
        sub_dir = base / "subworkflows"
        if sub_dir.is_dir():
            with suppress(OSError):
                roots.extend(
                    (c, f"{vprefix}subworkflows/{c.name}/")
                    for c in sorted(sub_dir.iterdir())
                    if c.is_dir()
                )
    return roots


def _collect_codex_virtual_entries(
    scan_targets: Sequence[tuple[Path, str]],
    codex_cache: dict[str, tuple[Path | None, float]],
) -> tuple[dict[str, Path], dict[str, bytes]]:
    owned_homes, owners, idx_members, idx_subs = _read_codex_index()
    default_home = Path(os.environ.get("CODEX_HOME") or (Path.home() / ".codex"))
    now = time.monotonic()
    rollouts: dict[str, Path] = {}
    histories: dict[str, bytes] = {}
    seen_ckeys: set[str] = set()

    for wf_root, prefix in _iter_workflow_roots(scan_targets):
        codex_dir = wf_root / "runtime" / "harnesses" / "codex"
        wf_keys = {str(wf_root), str(wf_root.resolve())}
        owns_native = not _is_relocated_remote_dir(
            wf_root, _read_json(wf_root / "runtime" / "workflow.json")
        )
        mem_threads: dict[str, list[str]] = {}
        sub_threads: dict[str, list[str]] = {}
        owned_idx: set[str] = set()
        active_ids: set[str] = set()
        all_ids: list[str] = []

        def _lines(p: Path) -> Iterator[str]:
            with suppress(OSError):
                for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
                    if (s := ln.strip()) and "/" not in s and "\\" not in s:
                        yield s

        if codex_dir.is_dir():
            for pat, bucket_map in (
                ("*.history-ids", mem_threads),
                ("*.subagent-ids", sub_threads),
            ):
                with suppress(OSError):
                    for fp in sorted(codex_dir.glob(pat)):
                        if (stem := fp.name.split(".", 1)[0]).startswith("member-"):
                            b = bucket_map.setdefault(stem, [])
                            for tid in _lines(fp):
                                if tid not in b:
                                    b.append(tid)
                                if tid not in all_ids:
                                    all_ids.append(tid)
            with suppress(OSError):
                for fp in sorted(codex_dir.glob("*.id")):
                    for tid in _lines(fp):
                        active_ids.add(tid)
                        if tid not in all_ids:
                            all_ids.append(tid)

        for src_map, bucket_map in ((idx_members, mem_threads), (idx_subs, sub_threads)):
            for (iwf, mname), tids in src_map.items():
                if iwf in wf_keys and mname.startswith("member-"):
                    b = bucket_map.setdefault(mname.split(".", 1)[0], [])
                    for tid in tids:
                        owned_idx.add(tid)
                        if tid not in b:
                            b.append(tid)

        if not codex_dir.is_dir() and not mem_threads and not sub_threads:
            continue
        rel_codex = f"{prefix}runtime/harnesses/codex"
        for suffix, bucket_map in ((".history-ids", mem_threads), (".subagent-ids", sub_threads)):
            for stem, tids in sorted(bucket_map.items()):
                if tids:
                    histories[f"{rel_codex}/{stem}{suffix}"] = ("\n".join(tids) + "\n").encode(
                        "utf-8"
                    )
                    for tid in tids:
                        if tid not in all_ids:
                            all_ids.append(tid)

        for tid in all_ids:
            foreign = any(o not in wf_keys for o in owners.get(tid, ()))
            owned_home = next(
                (owned_homes[(wk, tid)] for wk in wf_keys if (wk, tid) in owned_homes), None
            )
            can_native = (
                owns_native
                and not foreign
                and (owned_home is not None or tid in owned_idx or tid in active_ids)
            )
            ckey = f"{rel_codex}:{tid}"
            seen_ckeys.add(ckey)
            rfile: Path | None = None
            if (cached := codex_cache.get(ckey)) is not None:
                cpath, checked_at = cached
                if cpath is not None and cpath.is_file():
                    is_snap = codex_dir.is_dir() and _path_inside(cpath, codex_dir)
                    if not (
                        is_snap
                        and can_native
                        and (
                            tid in active_ids
                            or now - checked_at >= CODEX_MISSING_ROLLOUT_RECHECK_SECONDS
                        )
                    ):
                        rfile = cpath
                elif now - checked_at < CODEX_MISSING_ROLLOUT_RECHECK_SECONDS:
                    continue
            if rfile is None:
                homes: list[Path] = []
                if owned_home is not None and owns_native and not foreign:
                    homes.append(owned_home)
                if (
                    owns_native
                    and not foreign
                    and (tid in owned_idx or tid in active_ids)
                    and default_home not in homes
                ):
                    homes.append(default_home)
                if codex_dir.is_dir() and codex_dir not in homes:
                    homes.append(codex_dir)
                rfile = _locate_codex_rollout(tid, homes)
                codex_cache[ckey] = (rfile, now)
            if rfile is not None:
                rollouts[f"{rel_codex}/sessions/{rfile.name}"] = rfile
    for stale_key in [k for k in codex_cache if k not in seen_ckeys]:
        codex_cache.pop(stale_key, None)
    return rollouts, histories


def _collect_external_agy_and_claude_entries(
    scan_targets: Sequence[tuple[Path, str]],
) -> dict[str, Path]:
    state_dir = _user_state_dir()
    agy_brains = [
        p
        for p in (
            Path.home() / ".gemini" / "antigravity-cli" / "brain",
            Path.home() / ".gemini" / "antigravity" / "brain",
        )
        if p.is_dir()
    ]
    if (ap := state_dir / "account_profiles" / "antigravity" / "profiles").is_dir():
        with suppress(OSError):
            for pd in sorted(ap.iterdir()):
                for sub in (
                    pd / "brain",
                    pd / ".gemini" / "antigravity-cli" / "brain",
                    pd / ".gemini" / "antigravity" / "brain",
                ):
                    if sub.is_dir() and sub not in agy_brains:
                        agy_brains.append(sub)

    claude_roots: list[Path] = []
    cl_acct = state_dir / "account_profiles" / "claude"
    active_cid = str(_read_json(cl_acct / "active.json").get("profile_id") or "").strip()
    if (
        active_cid
        and active_cid not in ("default", "none")
        and (p := cl_acct / "profiles" / active_cid).is_dir()
    ):
        claude_roots.append(p)
    if (
        (env_cl := os.environ.get("CLAUDE_CONFIG_DIR", "").strip())
        and not _is_foreign_os(env_cl)
        and (p := _expand_user_path(env_cl)).is_dir()
    ):
        claude_roots.append(p)
    if (def_cl := Path.home() / ".claude").is_dir():
        claude_roots.append(def_cl)
    if (cp := cl_acct / "profiles").is_dir():
        with suppress(OSError):
            claude_roots.extend(d for d in sorted(cp.iterdir()) if d.is_dir())
    claude_roots = list(dict.fromkeys(claude_roots))

    entries: dict[str, Path] = {}
    for wf_root, prefix in _iter_workflow_roots(scan_targets):
        if _is_relocated_remote_dir(wf_root, _read_json(wf_root / "runtime" / "workflow.json")):
            continue
        agy_dir = wf_root / "runtime" / "harnesses" / "agy"
        if agy_dir.is_dir() and agy_brains:
            seen_pairs: set[tuple[str, str]] = set()
            for pat in ("member-*.history-ids", "member-*.id"):
                with suppress(OSError):
                    for mf in sorted(agy_dir.glob(pat)):
                        if not (stem := mf.name.split(".", 1)[0]).startswith("member-"):
                            continue
                        for line in mf.read_text(encoding="utf-8", errors="replace").splitlines():
                            cid = line.strip()
                            if (
                                cid
                                and "/" not in cid
                                and "\\" not in cid
                                and (stem, cid) not in seen_pairs
                            ):
                                seen_pairs.add((stem, cid))
                                owned = (
                                    agy_dir
                                    / "conversations"
                                    / stem
                                    / cid
                                    / ".system_generated"
                                    / "logs"
                                    / "transcript.jsonl"
                                )
                                best_key = (
                                    (owned.stat().st_size, owned.stat().st_mtime_ns)
                                    if owned.is_file()
                                    else (-1, -1)
                                )
                                best_path: Path | None = None
                                for br in agy_brains:
                                    ext = (
                                        br / cid / ".system_generated" / "logs" / "transcript.jsonl"
                                    )
                                    if not ext.is_file():
                                        continue
                                    with suppress(OSError):
                                        if owned.is_file() and os.path.samefile(ext, owned):
                                            continue
                                        st = ext.stat()
                                        if (st.st_size, st.st_mtime_ns) > best_key:
                                            best_key, best_path = (st.st_size, st.st_mtime_ns), ext
                                if best_path is not None:
                                    entries[
                                        f"{prefix}runtime/harnesses/agy/conversations/{stem}/{cid}/.system_generated/logs/transcript.jsonl"
                                    ] = best_path

        cl_dir = wf_root / "runtime" / "harnesses" / "claude"
        if cl_dir.is_dir():
            bindings: list[tuple[str, dict[str, object]]] = []
            with suppress(OSError):
                for hf in sorted(cl_dir.glob("member-*.history-sessions")):
                    if (stem := hf.name.split(".", 1)[0]).startswith("member-"):
                        for ln in hf.read_text(encoding="utf-8", errors="replace").splitlines():
                            with suppress(ValueError):
                                if isinstance(p := json.loads(ln), dict):
                                    bindings.append((stem, p))
                for sf in sorted(cl_dir.glob("member-*.session")):
                    if (stem := sf.name.split(".", 1)[0]).startswith("member-") and (
                        p := _read_json(sf)
                    ):
                        bindings.append((stem, p))
            for stem, parsed in bindings:
                cid = str(parsed.get("id") or "").strip()
                if not cid or "/" in cid or "\\" in cid:
                    continue
                raw_prev = parsed.get("previous_transcript_links")
                links = [str(parsed.get("transcript_link") or "").strip()] + [
                    str(x).strip()
                    for x in (raw_prev if isinstance(raw_prev, list) else ())
                    if isinstance(x, str) and x.strip()
                ]
                cands = [
                    _expand_user_path(s)
                    for s in dict.fromkeys(links)
                    if s and not _is_foreign_os(s)
                ]
                if not (cands and cands[0].is_file()):
                    raw_prof = str(parsed.get("native_profile") or "").strip()
                    profs = (
                        [_expand_user_path(raw_prof)]
                        if raw_prof and not _is_foreign_os(raw_prof)
                        else []
                    ) + claude_roots
                    for pd in dict.fromkeys(profs):
                        if (pr := pd / "projects").is_dir():
                            with suppress(OSError):
                                cands.extend(sorted(pr.glob(f"*/{cid}.jsonl")))
                owned_cl = cl_dir / "projects" / "agents" / stem / f"{cid}.jsonl"
                best_k = (
                    (owned_cl.stat().st_size, owned_cl.stat().st_mtime_ns)
                    if owned_cl.is_file()
                    else (-1, -1)
                )
                best_cl: Path | None = None
                for c in dict.fromkeys(cands):
                    with suppress(OSError):
                        if c.is_symlink() and not _path_inside(c.resolve(), wf_root):
                            continue
                        if not c.is_file() or (
                            owned_cl.is_file() and os.path.samefile(c, owned_cl)
                        ):
                            continue
                        st = c.stat()
                        if (not c.is_symlink() and st.st_nlink > 1) or (
                            st.st_size,
                            st.st_mtime_ns,
                        ) <= best_k:
                            continue
                        best_k, best_cl = (st.st_size, st.st_mtime_ns), c
                if best_cl is not None:
                    entries[
                        f"{prefix}runtime/harnesses/claude/projects/agents/{stem}/{cid}.jsonl"
                    ] = best_cl
    return entries


# ------------------------------------------------------------------
# Low-level framing, SQLite backup, process liveness, and path helpers
# ------------------------------------------------------------------


def _serialize_host_resources(session_dir: Path) -> bytes:
    return (
        json.dumps(sample_host_resources(session_dir), separators=(",", ":"), sort_keys=True) + "\n"
    ).encode("utf-8")


def _encode_blob(raw: bytes) -> str:
    return base64.b64encode(zlib.compress(raw, level=3)).decode("ascii")


def _emit_frame(payload: Mapping[str, object]) -> None:
    line = (
        REMOTE_PROTOCOL_PREFIX + json.dumps(dict(payload), separators=(",", ":")) + "\n"
    ).encode("utf-8")
    with _EMIT_FRAME_LOCK:
        sys.stdout.buffer.write(line)
        sys.stdout.buffer.flush()


def _emit_delta_frames(
    updates: Mapping[str, str],
    appends: Sequence[tuple[str, str]],
    removed: Sequence[str],
    *,
    initial: bool,
) -> None:
    removed_list = list(removed)
    if not updates and not appends:
        _emit_frame(
            {
                "type": "delta",
                "initial": initial,
                "batch_complete": True,
                "updates": {},
                "removed": removed_list,
            }
        )
        return
    batches: list[tuple[dict[str, str], list[list[str]]]] = []
    cur_u: dict[str, str] = {}
    cur_a: list[list[str]] = []
    cur_b = 0
    for is_app, k, v in (
        *((False, k, v) for k, v in updates.items()),
        *((True, k, v) for k, v in appends),
    ):
        sz = len(k) + len(v) + 12
        if (cur_u or cur_a) and cur_b + sz > MAX_DELTA_FRAME_ENCODED_BYTES:
            batches.append((cur_u, cur_a))
            cur_u, cur_a, cur_b = {}, [], 0
        if is_app:
            cur_a.append([k, v])
        else:
            cur_u[k] = v
        cur_b += sz
    if cur_u or cur_a:
        batches.append((cur_u, cur_a))
    for i, (bu, ba) in enumerate(batches):
        frame: dict[str, object] = {
            "type": "delta",
            "initial": initial,
            "batch_complete": i == len(batches) - 1,
            "updates": bu,
            "removed": removed_list if i == 0 else [],
        }
        if ba:
            frame["appends"] = ba
        _emit_frame(frame)


def _drain_commands(q: queue.Queue[bytes | None], *, timeout: float) -> list[bytes | None]:
    batch: list[bytes | None] = []
    try:
        batch.append(q.get(timeout=timeout))
        while True:
            batch.append(q.get_nowait())
    except queue.Empty:
        pass
    return batch


def _is_append_stream_path(parts: Sequence[str]) -> bool:
    tail = tuple(parts)
    if len(tail) >= 2 and tail[0] == "@inner":
        tail = tail[2:]
    if len(tail) >= 2 and tail[0] == "subworkflows":
        tail = tail[2:]
    if len(tail) < 2 or tail[0] != "runtime" or not tail[-1].endswith(".jsonl"):
        return False
    return (
        (len(tail) == 2 and tail[1] == "activity.jsonl")
        or (len(tail) == 3 and tail[1] == "turn_senders")
        or (len(tail) >= 4 and tail[1] == "harnesses")
    )


def _read_append_chunks(
    full_path: Path,
    rel_posix: str,
    file_size: int,
    offsets: dict[str, tuple[int, int, int, int, int]],
) -> tuple[str | None, list[tuple[str, str]]] | None:
    try:
        with full_path.open("rb") as fh:
            if (prev := offsets.get(rel_posix)) is not None:
                poff, phcrc, phlen, ptcrc, ptlen = prev
                head = fh.read(min(256, max(0, file_size)))
                head_ok = file_size >= poff and (
                    phlen == 0 or (len(head) >= phlen and zlib.crc32(head[:phlen]) == phcrc)
                )
                seam = b""
                seam_ok = head_ok
                if head_ok and ptlen > 0:
                    fh.seek(poff - ptlen)
                    seam = fh.read(ptlen)
                    seam_ok = len(seam) == ptlen and zlib.crc32(seam) == ptcrc
                if seam_ok:
                    if file_size == poff:
                        return (None, [])
                    fh.seek(poff)
                    extra: list[tuple[str, str]] = []
                    tail, added = seam, 0
                    while chunk := fh.read(APPEND_STREAM_CHUNK_BYTES):
                        extra.append((rel_posix, _encode_blob(chunk)))
                        added += len(chunk)
                        tail = chunk[-256:] if len(chunk) >= 256 else (tail + chunk)[-256:]
                    if not added:
                        return (None, [])
                    new_off = poff + added
                    if phlen == 0:
                        fh.seek(0)
                        nh = fh.read(min(256, new_off))
                        phcrc, phlen = zlib.crc32(nh), len(nh)
                    offsets[rel_posix] = (new_off, phcrc, phlen, zlib.crc32(tail), len(tail))
                    return (None, extra)
            fh.seek(0)
            first = fh.read(APPEND_STREAM_CHUNK_BYTES)
            head_s, tail, total = first[:256], first[-256:], len(first)
            extra = []
            while chunk := fh.read(APPEND_STREAM_CHUNK_BYTES):
                extra.append((rel_posix, _encode_blob(chunk)))
                total += len(chunk)
                tail = chunk[-256:] if len(chunk) >= 256 else (tail + chunk)[-256:]
            offsets[rel_posix] = (
                total,
                zlib.crc32(head_s),
                len(head_s),
                zlib.crc32(tail),
                len(tail),
            )
            return (_encode_blob(first), extra)
    except OSError:
        return None


def _discover_managed_inners(session_dir: Path) -> list[tuple[str, Path]]:
    ckpt = _read_json(session_dir / "runtime" / "workflow" / "checkpoint.json")
    raw_managed = ckpt.get("managed_inner_sessions")
    refs: list[str] = [
        x.strip()
        for x in (raw_managed if isinstance(raw_managed, list) else ())
        if isinstance(x, str) and x.strip()
    ]
    if (
        isinstance(act := ckpt.get("active_inner_session"), str)
        and act.strip()
        and act.strip() not in refs
    ):
        refs.append(act.strip())
    out_root, sub_root = session_dir.parent, session_dir / "subworkflows"
    found: list[tuple[str, Path]] = []
    seen_dirs: set[Path] = set()
    seen_names: set[str] = set()
    for raw in refs:
        leaf = raw.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
        cand = _expand_user_path(raw)
        for p in (cand, out_root / leaf) if cand.is_absolute() else (out_root / leaf,):
            with suppress(OSError):
                r = p.resolve()
                if (
                    r != session_dir.resolve()
                    and not _path_inside(r, sub_root)
                    and r not in seen_dirs
                    and r.name
                    and r.name not in seen_names
                    and r.is_dir()
                    and (
                        (r / "runtime" / "workflow.json").is_file()
                        or (r / "explorations" / "lineage.sqlite3").is_file()
                    )
                ):
                    seen_dirs.add(r)
                    seen_names.add(r.name)
                    found.append((r.name, r))
                    break
    return found[-2:]


def _resolve_target_workflow_dir(session_dir: Path, raw_sub: object) -> Path | None:
    if raw_sub is None or raw_sub == "":
        return session_dir
    if not isinstance(raw_sub, str) or not (scope := raw_sub.strip().strip("/")):
        return session_dir if raw_sub == "" else None
    base = session_dir
    if scope.startswith(INNER_MIRROR_PREFIX):
        iname, _, tail = scope[len(INNER_MIRROR_PREFIX) :].partition("/")
        if (idir := dict(_discover_managed_inners(session_dir)).get(iname)) is None:
            return None
        if not tail:
            return idir
        base, scope = idir, tail.removeprefix("subworkflows/")
    sname = scope.removeprefix("subworkflows/")
    if not sname or sname in (".", "..") or "/" in sname or "\\" in sname:
        return None
    cand = (base / "subworkflows" / sname).resolve()
    return cand if cand.parent == (base / "subworkflows").resolve() and cand.is_dir() else None


def _is_syncable_dir(name: str, *, parent_name: str = "") -> bool:
    if parent_name == "runtime" and name in _EXCLUDED_RUNTIME_DIRS:
        return False
    return name not in _EXCLUDED_DIRS and not (
        name.startswith(".") and name not in _ALLOWED_DOT_DIRS
    )


def _should_sync_path(parts: Sequence[str]) -> bool:
    if not parts:
        return False
    for idx, part in enumerate(parts[:-1]):
        parent = parts[idx - 1] if idx > 0 else ""
        if not _is_syncable_dir(part, parent_name=parent):
            return False
    fname = parts[-1]
    if "workflow_archive" in parts[:-1]:
        return parts[-2] == "workflow_archive" and fname == "history.jsonl"
    if ".system_generated" in parts:
        idx = parts.index(".system_generated")
        return tuple(parts[idx:]) == (".system_generated", "logs", "transcript.jsonl")
    if (
        len(parts) >= 4
        and parts[-3:-1] == ("harnesses", "codex")
        and fname.endswith((".history-ids", ".subagent-ids"))
    ):
        return False
    return not (
        fname in _EXCLUDED_FILES
        or (fname.startswith("workflow.") and fname.endswith(".log") and fname != "workflow.log")
        or fname.startswith(".")
        or fname.endswith(_EXCLUDED_SUFFIXES)
    )


def _is_workflow_record_parts(parts: Sequence[str]) -> bool:
    return tuple(parts) == ("runtime", "workflow.json") or (
        len(parts) == 4
        and parts[0] == "subworkflows"
        and tuple(parts[2:]) == ("runtime", "workflow.json")
    )


def _sqlite_wal_sig(db_path: Path) -> tuple[int, int] | tuple[()]:
    with suppress(OSError):
        st = Path(f"{db_path}-wal").stat()
        return (st.st_mtime_ns, st.st_size)
    return ()


def _file_signature(full: Path, parts: Sequence[str], st: os.stat_result) -> tuple[int, ...]:
    sig = [st.st_mtime_ns, st.st_size]
    if full.name == "lineage.sqlite3":
        for suf in ("-wal", "-shm"):
            with suppress(OSError):
                ws = Path(f"{full}{suf}").stat()
                sig.extend([ws.st_mtime_ns, ws.st_size])
    elif _is_workflow_record_parts(parts):
        _, eff_state, standby = _reconcile_record(
            _read_json(full), session_directory=full.parent.parent
        )
        sig.extend([_STATE_CODES.get(eff_state, 0), 1 if standby else 0])
    return tuple(sig)


def _read_syncable_bytes(full: Path, parts: Sequence[str], size: int) -> bytes | None:
    try:
        if full.name == "lineage.sqlite3":
            return _snapshot_sqlite_bytes(full)
        if _is_workflow_record_parts(parts):
            raw = _read_json(full)
            if not raw:
                return full.read_bytes() if size <= MAX_SYNCED_FILE_BYTES else None
            sdir = full.parent.parent
            rec, _, _ = _reconcile_record(raw, session_directory=sdir)
            rec["remote_session_directory"] = str(sdir)
            rec["remote_python_executable"] = resolve_workflow_record_python(
                rec, session_directory=sdir
            )
            return (json.dumps(rec, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        if (
            len(parts) >= 2
            and tuple(parts[-2:]) == ("runtime", "workflow.log")
            and size > WORKFLOW_LOG_TAIL_BYTE_CAP
        ):
            with full.open("rb") as fh:
                fh.seek(max(0, size - WORKFLOW_LOG_TAIL_BYTE_CAP))
                chunk = fh.read()
            nl = chunk.find(b"\n")
            return chunk[nl + 1 :] if nl != -1 else chunk
        return full.read_bytes() if size <= MAX_SYNCED_FILE_BYTES else None
    except (OSError, sqlite3.Error, UnicodeError, ValueError):
        return None


def _codex_index_sig(idx_file: Path) -> tuple[int, ...] | None:
    try:
        st = idx_file.stat()
    except OSError:
        return None
    sig = [st.st_mtime_ns, st.st_size]
    for suf in ("-wal", "-shm"):
        with suppress(OSError):
            ws = Path(f"{idx_file}{suf}").stat()
            sig.extend([ws.st_mtime_ns, ws.st_size])
    return tuple(sig)


def _read_codex_index() -> tuple[
    dict[tuple[str, str], Path],
    dict[str, set[str]],
    dict[tuple[str, str], list[str]],
    dict[tuple[str, str], list[str]],
]:
    global _CODEX_INDEX_CACHE
    idx_file = _user_state_dir() / "sessions.sqlite3"
    sig = _codex_index_sig(idx_file)
    if sig is None:
        _CODEX_INDEX_CACHE = None
        return {}, {}, {}, {}
    if (
        _CODEX_INDEX_CACHE is not None
        and _CODEX_INDEX_CACHE[0] == idx_file
        and _CODEX_INDEX_CACHE[1] == sig
    ):
        return _CODEX_INDEX_CACHE[2]
    owned: dict[tuple[str, str], Path] = {}
    owners: dict[str, set[str]] = {}
    members: dict[tuple[str, str], list[str]] = {}
    subs: dict[tuple[str, str], list[str]] = {}
    with (
        suppress(OSError, sqlite3.Error, ValueError),
        closing(sqlite3.connect(_ro_sqlite_uri(idx_file), uri=True, timeout=5.0)) as conn,
    ):
        for tbl, target in (
            ("codex_thread_history", members),
            ("codex_threads", members),
            ("codex_subagent_threads", subs),
        ):
            with (
                suppress(sqlite3.Error),
                closing(
                    conn.execute(
                        f"SELECT workflow, member, thread_id, codex_home FROM {tbl} ORDER BY rowid ASC"
                    )
                ) as cur,
            ):
                for wf, mem, tid, home in cur.fetchall():
                    cwf, cid = str(wf or ""), str(tid or "")
                    if not (cwf and cid):
                        continue
                    rwf: str | None = None
                    with suppress(OSError):
                        rwf = str(Path(cwf).resolve())
                        if home:
                            owned[(rwf, cid)] = Path(str(home))
                    owners.setdefault(cid, set()).add(rwf or cwf)
                    if home:
                        owned[(cwf, cid)] = Path(str(home))
                    if mem:
                        for wk in (cwf, rwf) if rwf and rwf != cwf else (cwf,):
                            b = target.setdefault((wk, str(mem)), [])
                            if cid not in b:
                                b.append(cid)
    result = (owned, owners, members, subs)
    _CODEX_INDEX_CACHE = (idx_file, sig, result)
    return result


def _locate_codex_rollout(thread_id: str, homes: Sequence[Path]) -> Path | None:
    pat = f"rollout-*-{thread_id}*.jsonl"
    cands: list[tuple[int, Path]] = []
    for idx, home in enumerate(homes):
        for sub, glob_fn in ((home / "sessions", "rglob"), (home / "archived_sessions", "glob")):
            if sub.is_dir():
                with suppress(OSError):
                    cands.extend((idx, m) for m in getattr(sub, glob_fn)(pat) if m.is_file())
    if not cands:
        return None

    def _key(entry: tuple[int, Path]) -> tuple[int, int, int]:
        with suppress(OSError):
            st = entry[1].stat()
            return (st.st_mtime_ns, st.st_size, -entry[0])
        return (0, 0, -entry[0])

    return max(cands, key=_key)[1]


def _is_relocated_remote_dir(session_dir: Path, raw_record: Mapping[str, object]) -> bool:
    resolved = session_dir.resolve()
    is_sub = resolved.parent.name == "subworkflows"
    root = resolved.parent.parent if is_sub else resolved
    host = os.uname().nodename if hasattr(os, "uname") else os.environ.get("COMPUTERNAME", "")
    has_root_marker = False
    for probe in (resolved, root) if is_sub else (resolved,):
        if (m := _read_json(probe / "runtime" / ".host-location.json")) and isinstance(
            m.get("host_location"), str
        ):
            if probe == root:
                has_root_marker = True
            if m["host_location"] != f"{host}:{probe}":
                return True
    root_rec = _read_json(root / "runtime" / "workflow.json") if is_sub else raw_record
    if isinstance(sname := root_rec.get("session_name"), str) and sname and sname != root.name:
        return True
    if has_root_marker:
        return False
    for p_root, p_rec in (
        ((root, root_rec), (resolved, raw_record)) if is_sub else ((root, root_rec),)
    ):
        if (
            isinstance(wd := p_rec.get("working_directory"), str)
            and wd.strip()
            and not _expand_user_path(wd).is_dir()
        ):
            return True
        if (
            isinstance(t := p_rec.get("task"), str)
            and t.strip()
            and not _expand_user_path(t).is_file()
        ):
            return True
        if isinstance(
            subs := _read_json(p_root / "runtime" / "subworkflows.json").get("subworkflows"), list
        ):
            for e in subs:
                if (
                    isinstance(e, dict)
                    and (sd := str(e.get("directory") or "").strip())
                    and not _path_inside(_expand_user_path(sd), p_root)
                ):
                    return True
    return False


def _live_foreign_host_heartbeat(session_dir: Path, *, ttl_seconds: float = 35.0) -> bool:
    resolved = session_dir.resolve()
    is_sub = resolved.parent.name == "subworkflows"
    roots = (resolved, resolved.parent.parent) if is_sub else (resolved,)
    local_host = os.uname().nodename if hasattr(os, "uname") else os.environ.get("COMPUTERNAME", "")
    now = time.time()
    for root in roots:
        hb_path = root / "runtime" / ".host-heartbeat.json"
        parsed = _read_json(hb_path)
        remote_host = parsed.get("host")
        remote_path = parsed.get("path")
        if (
            not isinstance(remote_host, str)
            or not remote_host
            or remote_host == local_host
            or not isinstance(remote_path, str)
            or remote_path != str(root)
        ):
            continue
        hb_at = parsed.get("heartbeat_at")
        if (
            isinstance(hb_at, (int, float))
            and not isinstance(hb_at, bool)
            and math.isfinite(float(hb_at))
        ):
            if abs(now - float(hb_at)) <= ttl_seconds:
                return True
            continue
        try:
            if abs(now - hb_path.stat().st_mtime) <= ttl_seconds:
                return True
        except OSError:
            continue
    return False


def _reconcile_record(
    raw: Mapping[str, object], *, session_directory: Path | None
) -> tuple[dict[str, object], str, bool]:
    rec = dict(raw)
    raw_state = str(rec.get("state") or "")
    if (
        session_directory is not None
        and raw_state == "running"
        and _live_foreign_host_heartbeat(session_directory)
    ):
        eff_state, standby = "running", False
    elif session_directory is not None and _is_relocated_remote_dir(session_directory, rec):
        if session_directory.parent.name != "subworkflows":
            rec["session_name"] = session_directory.name
        eff_state, standby = ("stopped" if raw_state == "running" else raw_state), False
    else:
        alive = _is_process_alive(rec.get("pid"), rec.get("process_created_at"))
        eff_state = "interrupted" if (raw_state == "running" and not alive) else raw_state
        standby = _is_process_alive(rec.get("standby_pid"), rec.get("standby_created_at"))
    if raw_state:
        rec["state"] = eff_state
    rec["remote_standby_live"] = standby
    return rec, eff_state, standby


def _expand_user_path(path: Path | str) -> Path:
    """Expand leading `~` or `~/` only; never expand `~user` or prose like `~50` (#68)."""
    raw = os.fspath(path)
    if raw == "~" or raw.startswith("~/") or (os.name == "nt" and raw.startswith("~\\")):
        return Path(raw).expanduser()
    return path if isinstance(path, Path) else Path(raw)


def _is_process_alive(pid: object, created_at: object = None) -> bool:
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False
    exp_ct = (
        float(created_at)
        if (
            isinstance(created_at, (int, float))
            and not isinstance(created_at, bool)
            and math.isfinite(float(created_at))
            and float(created_at) > 0.0
        )
        else None
    )
    if os.name == "nt":
        if _WINDOWS_KERNEL32 is None:
            return False
        handle = _WINDOWS_KERNEL32.OpenProcess(0x1000, False, pid)
        if not handle:
            return bool(ctypes.get_last_error() == 5)
        try:
            code = ctypes.c_ulong(0)
            return bool(
                _WINDOWS_KERNEL32.GetExitCodeProcess(handle, ctypes.byref(code))
                and code.value == 259
            )
        finally:
            _WINDOWS_KERNEL32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except PermissionError:
        pass
    except OSError:
        return False
    proc_stat = Path(f"/proc/{pid}/stat")
    if proc_stat.is_file():
        with suppress(OSError, ValueError):
            txt = proc_stat.read_text(encoding="utf-8", errors="replace")
            if (rp := txt.rfind(")")) != -1:
                fields = txt[rp + 2 :].split()
                if fields and fields[0] == "Z":
                    return False
                if (
                    exp_ct is not None
                    and len(fields) > 19
                    and (btime := _linux_boot_time()) is not None
                ):
                    clk = int(os.sysconf("SC_CLK_TCK"))
                    if clk > 0 and abs((btime + int(fields[19]) / float(clk)) - exp_ct) > 5.0:
                        return False
    elif sys.platform == "darwin":
        with suppress(OSError, subprocess.SubprocessError, ValueError):
            proc_info = subprocess.run(
                ["ps", "-o", "stat=,lstart=", "-p", str(pid)],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env={**os.environ, "TZ": "UTC", "LC_ALL": "C"},
                timeout=2.0,
                check=False,
            )
            if proc_info.returncode != 0:
                return False
            line = proc_info.stdout.strip()
            if not line:
                return False
            parts = line.split(None, 1)
            if parts and "Z" in parts[0]:
                return False
            if exp_ct is not None and len(parts) == 2:
                parsed_ct = (
                    datetime.strptime(parts[1].strip(), "%a %b %d %H:%M:%S %Y")
                    .replace(tzinfo=timezone.utc)  # noqa: UP017  # remote hosts may run Python 3.8-3.10
                    .timestamp()
                )
                if abs(parsed_ct - exp_ct) > 5.0:
                    return False
    return True


def _linux_boot_time() -> float | None:
    p = Path("/proc/stat")
    if p.is_file():
        with suppress(OSError, ValueError):
            for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("btime "):
                    return float(line.split()[1])
    return None


def _list_remote_sessions_table(explicit_out: str | None) -> list[list[str]]:
    bindings = _read_session_bindings()
    roots = list(
        dict.fromkeys(
            [
                _expand_user_path(explicit_out) if explicit_out else Path("./outputs"),
                *bindings.values(),
            ]
        )
    )
    workflows: dict[str, tuple[str, str, str]] = {}
    for root in roots:
        if not root.is_dir():
            continue
        try:
            child_entries = sorted(root.iterdir())
        except OSError:
            continue
        for child in child_entries:
            if not child.is_dir():
                continue
            if not (rec := _read_json(child / "runtime" / "workflow.json")):
                continue
            if child.name not in workflows or bindings.get(child.name) == root:
                _, state, standby = _reconcile_record(rec, session_directory=child)
                wf_state = state or "—"
                rstatus = (
                    "standby" if standby else ("running" if wf_state == "running" else "stopped")
                )
                workflows[child.name] = (str(rec.get("workflow_name") or "—"), wf_state, rstatus)
    return [[n, *workflows.get(n, ("—", "—", "—"))] for n in sorted(set(bindings) | set(workflows))]


def _resolve_remote_session_directory(session_name: str, explicit_out: str | None) -> Path:
    if explicit_out:
        return (_expand_user_path(explicit_out) / session_name).resolve()
    bindings = _read_session_bindings()
    cands = [
        *([bindings[session_name]] if session_name in bindings else []),
        Path("./outputs"),
    ]
    for base in cands:
        if ((d := base / session_name) / "runtime" / "workflow.json").is_file():
            return d.resolve()
    fb = bindings.get(session_name, Path("./outputs"))
    return (fb / session_name).resolve()


def _user_state_dir() -> Path:
    if xdg := os.environ.get("XDG_STATE_HOME"):
        return Path(xdg) / "forersi"
    if os.name == "nt":
        for env in ("LOCALAPPDATA", "USERPROFILE"):
            if val := os.environ.get(env):
                return (
                    (Path(val) / "forersi")
                    if env == "LOCALAPPDATA"
                    else (Path(val) / "AppData" / "Local" / "forersi")
                )
        return Path.home() / "AppData" / "Local" / "forersi"
    return Path.home() / ".local" / "state" / "forersi"


def _ro_sqlite_uri(path: Path) -> str:
    return f"{path.resolve().as_uri()}?mode=ro"


def _read_session_bindings() -> dict[str, Path]:
    idx = _user_state_dir() / "sessions.sqlite3"
    if not idx.is_file():
        return {}
    out: dict[str, Path] = {}
    with (
        suppress(OSError, sqlite3.Error, ValueError),
        closing(sqlite3.connect(_ro_sqlite_uri(idx), uri=True, timeout=5.0)) as conn,
    ):
        for name, directory in conn.execute(
            "SELECT session_name, output_dir FROM sessions"
        ).fetchall():
            out[str(name)] = Path(str(directory))
    return out


def _uv_bin_dirs() -> list[Path]:
    sub = "Scripts" if os.name == "nt" else "bin"
    dirs = [Path(u) / "forersi" / sub] if (u := os.environ.get("UV_TOOL_DIR")) else []
    if os.name == "nt":
        if ap := os.environ.get("APPDATA"):
            dirs.append(Path(ap) / "uv" / "tools" / "forersi" / "Scripts")
        dirs.append(Path.home() / "AppData" / "Roaming" / "uv" / "tools" / "forersi" / "Scripts")
    else:
        if xdg := os.environ.get("XDG_DATA_HOME"):
            dirs.append(Path(xdg) / "uv" / "tools" / "forersi" / "bin")
        dirs.append(Path.home() / ".local" / "share" / "uv" / "tools" / "forersi" / "bin")
    return dirs


def _discover_forersi_executable() -> Path | None:
    exe = "forersi.exe" if os.name == "nt" else "forersi"
    cands: list[Path] = [
        *([Path(w)] if (w := shutil.which("forersi")) else []),
        *(Path(v) / exe for k in ("UV_TOOL_BIN_DIR", "XDG_BIN_HOME") if (v := os.environ.get(k))),
        Path.home() / ".local" / "bin" / exe,
        *(d / exe for d in _uv_bin_dirs()),
    ]
    return next((c for c in cands if c.is_file()), None)


def _discover_forersi_python() -> str:
    global _CACHED_FORERSI_PYTHON
    if _CACHED_FORERSI_PYTHON is not None:
        return _CACHED_FORERSI_PYTHON
    cli = _discover_forersi_executable()
    py_name = "python.exe" if os.name == "nt" else "python"
    resolved = sys.executable
    if os.name == "nt":
        cands = (
            [cli.with_name(py_name), cli.parent.parent / "Scripts" / py_name] if cli else []
        ) + [d / py_name for d in _uv_bin_dirs()]
        resolved = next((str(c) for c in cands if c.is_file()), sys.executable)
    else:
        if cli is not None:
            with suppress(OSError), cli.open("rb") as fh:
                hdr = fh.read(1024)
            if (interp := _parse_shebang_python(hdr)) and Path(interp).is_file():
                resolved = interp
            else:
                resolved = next(
                    (
                        str(cli.with_name(n))
                        for n in ("python", "python3")
                        if cli.with_name(n).is_file()
                    ),
                    sys.executable,
                )
        if resolved == sys.executable:
            resolved = next(
                (str(d / py_name) for d in _uv_bin_dirs() if (d / py_name).is_file()),
                sys.executable,
            )
    _CACHED_FORERSI_PYTHON = resolved
    return resolved


def _parse_shebang_python(header: bytes) -> str | None:
    if not header.startswith(b"#!"):
        return None
    lines = header.decode("utf-8", errors="replace").splitlines()
    if not lines:
        return None
    try:
        tokens = shlex.split(lines[0][2:].strip())
    except ValueError:
        tokens = lines[0][2:].strip().split()
    if not tokens:
        return None
    cand: str | None = None
    first = Path(tokens[0]).name.lower()
    if first == "env":
        cand = next((t for t in tokens[1:] if not t.startswith("-") and "=" not in t), None)
    elif first in ("sh", "dash", "bash"):
        for ln in lines[1:6]:
            if "exec" in ln:
                with suppress(ValueError):
                    et = shlex.split(ln.strip())
                    if len(et) >= 2 and et[0] == "exec":
                        cand = et[1]
                        break
    else:
        cand = tokens[0]
    return cand if (cand and "python" in Path(cand).name.lower()) else None


def _build_cli_cmd(
    *subcmd: str,
    session_name: str,
    session_directory: Path,
    record: Mapping[str, object] | None = None,
) -> list[str]:
    cli = _discover_forersi_executable()
    launcher = (
        [str(cli)]
        if cli is not None
        else [
            resolve_workflow_record_python(record or {}, session_directory=session_directory),
            "-m",
            "forersi",
        ]
    )
    return [
        *launcher,
        *subcmd,
        "--session",
        session_name,
        "--output-dir",
        str(session_directory.parent),
    ]


def _snapshot_sqlite_bytes(db_path: Path) -> bytes:
    with tempfile.NamedTemporaryFile(suffix=".sqlite3", delete=False) as tf:
        tmp = Path(tf.name)
    try:
        with (
            closing(sqlite3.connect(_ro_sqlite_uri(db_path), uri=True, timeout=10.0)) as src,
            closing(sqlite3.connect(tmp)) as dst,
        ):
            src.backup(dst)
        return tmp.read_bytes()
    finally:
        with suppress(OSError):
            tmp.unlink(missing_ok=True)


def _path_inside(cand: Path, root: Path) -> bool:
    try:
        cand.resolve().relative_to(root.resolve())
        return True
    except (OSError, ValueError):
        return False


def _is_foreign_os(raw: str) -> bool:
    if os.name != "nt":
        return "\\" in raw or (len(raw) >= 2 and raw[0].isalpha() and raw[1] == ":")
    return raw.startswith("/") and not raw.startswith("//")


def _read_json(path: Path) -> dict[str, object]:
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else {}
    except (
        FileNotFoundError,
        IsADirectoryError,
        NotADirectoryError,
        PermissionError,
        UnicodeError,
        json.JSONDecodeError,
    ):
        return {}


def _write_atomic_bytes_exclusive(dest: Path, data: bytes) -> None:
    """Atomically write `data` to `dest` without overwriting a concurrently created file."""
    dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent), delete=False
        ) as fh:
            tmp = Path(fh.name)
            fh.write(data)
        try:
            os.link(tmp, dest)
            return
        except FileExistsError:
            with suppress(OSError):
                if dest.read_bytes() == data:
                    return
            raise RuntimeError(
                f"Task revision conflict: {dest.name} already exists on remote; "
                "reload the latest task revision and retry."
            ) from None
        except OSError as link_err:
            if link_err.errno not in {
                errno.EPERM,
                errno.EACCES,
                errno.EXDEV,
                getattr(errno, "ENOTSUP", errno.EOPNOTSUPP),
                getattr(errno, "EOPNOTSUPP", errno.EPERM),
            }:
                raise
            if dest.exists():
                with suppress(OSError):
                    if dest.read_bytes() == data:
                        return
                raise RuntimeError(
                    f"Task revision conflict: {dest.name} already exists on remote; "
                    "reload the latest task revision and retry."
                ) from None
            _write_atomic_bytes(dest, data)
    finally:
        if tmp is not None:
            with suppress(OSError):
                tmp.unlink(missing_ok=True)


_OPERATOR_INTENT_BLOCK_SPLIT_RE = re.compile(
    r"(?m)(?=^## \[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}Z\] \S)"
)
_OPERATOR_INTENT_HEADING_RE = re.compile(
    r"^## \[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}Z\]\s+(.+?)\s*$"
)
_OPERATOR_INTENT_NEXT_SUBHEADING_RE = re.compile(r"(?m)^###\s+")


def extract_operator_intent_update(
    previous_bytes: bytes | None,
    current_bytes: bytes,
) -> tuple[str, str]:
    """Derive `(source, summary)` for the newly added section in an updated `operator_intent.md`."""
    cur_text = current_bytes.decode("utf-8", errors="replace")
    prev_text = previous_bytes.decode("utf-8", errors="replace") if previous_bytes else ""

    def _split_blocks(text: str) -> list[tuple[str, str]]:
        blocks: list[tuple[str, str]] = []
        for chunk in _OPERATOR_INTENT_BLOCK_SPLIT_RE.split(text):
            stripped = chunk.strip()
            if not stripped:
                continue
            head, _, body = stripped.partition("\n")
            match = _OPERATOR_INTENT_HEADING_RE.match(head.strip())
            if match is not None:
                blocks.append((match.group(1).strip(), body.strip()))
        return blocks

    prev_blocks = _split_blocks(prev_text)
    cur_blocks = _split_blocks(cur_text)
    prev_bodies = {" ".join(body.split()) for _, body in prev_blocks}
    new_blocks = [
        (src, body) for src, body in cur_blocks if " ".join(body.split()) not in prev_bodies
    ]
    if new_blocks:
        src, body = new_blocks[-1]
        marker = "### User request"
        if marker in body:
            after = body.split(marker, 1)[1]
            next_sub = _OPERATOR_INTENT_NEXT_SUBHEADING_RE.search(after)
            summary = (after[: next_sub.start()] if next_sub is not None else after).strip()
        else:
            summary = body.strip()
        if summary:
            return src or "Operator intent update (TUI)", summary

    prev_lines = {ln.strip() for ln in prev_text.splitlines() if ln.strip()}
    added_lines = [
        ln.strip() for ln in cur_text.splitlines() if ln.strip() and ln.strip() not in prev_lines
    ]
    if added_lines:
        return "Operator intent update (TUI)", "\n".join(added_lines[:8])
    return "Operator intent update (TUI)", ""


@contextmanager
def _exclusive_file_lock(lock_path: Path, *, timeout_seconds: float = 10.0) -> Generator[None]:
    """Acquire a best-effort cross-process file lock using only Python stdlib primitives."""
    lock_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    flags = os.O_RDWR | os.O_CREAT
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    fd = os.open(str(lock_path), flags, 0o600)
    handle = os.fdopen(fd, "r+b", buffering=0)
    locked = False
    deadline = time.monotonic() + max(0.05, timeout_seconds)
    backoff = 0.02
    try:
        while True:
            try:
                if os.name == "nt":
                    import msvcrt

                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
                break
            except OSError:
                if time.monotonic() >= deadline:
                    break
                time.sleep(backoff)
                backoff = min(0.25, backoff * 1.5)
        yield
    finally:
        if locked:
            with suppress(OSError):
                if os.name == "nt":
                    import msvcrt

                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        with suppress(OSError):
            handle.close()


def _apply_remote_operator_intent(
    target_dir: Path,
    incoming: bytes,
    *,
    source: str = "",
    summary: str = "",
) -> None:
    """Persist `operator_intent.md`, bump revision state, and enqueue a remote `intent_notice`."""
    intent_path = target_dir / "operator_intent.md"
    prev_bytes: bytes | None = None
    if intent_path.is_file():
        with suppress(OSError):
            prev_bytes = intent_path.read_bytes()
    if prev_bytes == incoming:
        return
    _write_atomic_bytes(intent_path, incoming)

    rev_path = target_dir / "runtime" / ".operator-intent-revision.json"
    raw_rev = _read_json(rev_path).get("revision")
    cur_rev = (
        raw_rev
        if isinstance(raw_rev, int) and not isinstance(raw_rev, bool) and raw_rev >= 0
        else 0
    )
    _write_atomic_bytes(rev_path, (json.dumps({"revision": cur_rev + 1}) + "\n").encode("utf-8"))

    derived_source, derived_summary = extract_operator_intent_update(prev_bytes, incoming)
    eff_source = source or derived_source or "Operator intent update (TUI)"
    eff_summary = summary or derived_summary or "Operator updated operator_intent.md remotely."

    queue_path = target_dir / "runtime" / "workflow" / "coordinator_events.jsonl"
    event_row = {
        "event_id": uuid.uuid4().hex[:12],
        "kind": "intent_notice",
        "source": eff_source,
        "summary": eff_summary,
        "candidate_id": None,
        "coalesce_key": "",
        "relay_to_team": True,
        "metadata": {},
        "created_at_utc": datetime.now(timezone.utc).isoformat(),  # noqa: UP017
    }
    serialized_line = json.dumps(event_row, ensure_ascii=False) + "\n"
    with _exclusive_file_lock(queue_path.with_suffix(".lock")):
        prior = ""
        if queue_path.is_file():
            with suppress(OSError):
                prior = queue_path.read_text(encoding="utf-8")
        merged = f"{prior.rstrip()}\n{serialized_line}" if prior.strip() else serialized_line
        _write_atomic_bytes(queue_path, merged.encode("utf-8"))


def _write_atomic_bytes(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent), delete=False
        ) as fh:
            tmp = Path(fh.name)
            fh.write(data)
        for delay in (*_WINDOWS_REPLACE_DELAYS, None):
            try:
                os.replace(tmp, dest)
                break
            except OSError as err:
                if (
                    os.name != "nt"
                    or getattr(err, "winerror", None) not in _WINDOWS_REPLACE_WINERRORS
                    or delay is None
                ):
                    raise
                with suppress(OSError):
                    if stat.S_ISDIR(tmp.stat().st_mode) != stat.S_ISDIR(dest.stat().st_mode):
                        raise
                time.sleep(delay)
    finally:
        if tmp is not None:
            with suppress(OSError):
                tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    run_remote_stdio_responder()
