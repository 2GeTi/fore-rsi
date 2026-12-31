# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""On-focus raw-TTY attachment to a child or remote session's native interactive `Coordinator` PTY."""

from __future__ import annotations

import argparse
import base64
import json
import os
import shlex
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import NamedTuple

from forersi.agent_runtimes.base_runtime import member_pane_key
from forersi.config import WorkflowConfig, read_ui_language, ui_language_path
from forersi.sessions.manager import resolve_session_storage
from forersi.ui.tui.tui_runner import sanitized_terminal_env
from forersi.utils.paths import read_json_object
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS
from forersi.utils.terminal import (
    list_terminal_panes,
    terminal_command,
    terminal_executable,
    terminal_session_snapshot,
)
from forersi.workflow_runtimes.types import WorkflowState
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

__all__ = [
    "OuterPaneView",
    "build_coordinator_attach_command",
    "build_interactive_ssh_invocation",
    "query_outer_pane_views",
    "remote_coordinator_attach_shell_command",
    "run_coordinator_attach_cli",
]

COORDINATOR_PANE_KEY = member_pane_key("global", "coordinator")
POLL_INTERVAL_SECONDS = 0.35
TRANSIENT_STOP_GRACE_SECONDS = 1.5
STARTUP_DORMANT_GRACE_SECONDS = 15.0


class OuterPaneView(NamedTuple):
    """Authoritative outer terminal pane state returned by `query_outer_pane_views`."""

    pane_id: str
    terminal_id: str
    dormant: bool
    dormant_text_loaded: bool


async def query_outer_pane_views(
    terminal_session: str,
) -> tuple[frozenset[str], dict[str, OuterPaneView]]:
    """Return `(active_viewed_pane_ids, panes_by_key)` for `terminal_session`."""
    snapshot = await terminal_session_snapshot(terminal_session)
    viewed_ids: set[str] = set()
    raw_panes: list[object] | None = None
    if isinstance(snapshot, Mapping):
        rc = snapshot.get("attached_clients")
        clients = (
            int(rc)
            if (isinstance(rc, (int, float, str)) and not isinstance(rc, bool) and rc != "")
            else 0
        )
        rv = snapshot.get("viewed_pane_ids")
        if clients > 0 and isinstance(rv, list):
            viewed_ids = {str(x) for x in rv if x}
        if isinstance(cp := snapshot.get("panes"), list):
            raw_panes = cp
    if raw_panes is None:
        raw_panes = list(await list_terminal_panes(terminal_session) or ())
    panes_by_key: dict[str, OuterPaneView] = {}
    for entry in raw_panes:
        if not isinstance(entry, Mapping):
            continue
        mk = str(entry.get("managed_key") or entry.get("key") or "").strip()
        tid = str(entry.get("terminal_id") or "").strip()
        if mk and tid:
            panes_by_key[mk] = OuterPaneView(
                pane_id=str(entry.get("pane_id") or "").strip(),
                terminal_id=tid,
                dormant=bool(entry.get("dormant")),
                dormant_text_loaded=bool(entry.get("dormant_text_loaded")),
            )
    return frozenset(viewed_ids), panes_by_key


def build_coordinator_attach_command(
    session_directory: Path, *, fallback_session_name: str | None = None
) -> list[str]:
    """Build the Python `-m` command attaching raw TTY stdio to `session_directory`'s `Coordinator`."""
    rec = (
        read_json_object(
            session_directory / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
        )
        or {}
    )
    base = [sys.executable, "-P", "-m", "forersi.ui.tui.coordinator_attach"]
    if ssh_target := str(rec.get("remote_ssh_target") or "").strip():
        rsess = str(
            rec.get("remote_session_name")
            or rec.get("session_name")
            or fallback_session_name
            or session_directory.name
        ).strip()
        fb_rsess = ""
        if session_directory.parent.name == WorkflowConfig.SUBWORKFLOWS_DIR_NAME:
            prec = (
                read_json_object(
                    session_directory.parent.parent
                    / WorkflowConfig.RUNTIME_DIR_NAME
                    / WorkflowConfig.SESSION_RECORD_NAME
                )
                or {}
            )
            fb_rsess = str(
                prec.get("remote_session_name") or prec.get("session_name") or ""
            ).strip()
        cmd = [
            *base,
            "--ssh-target",
            ssh_target,
            "--remote-session",
            rsess,
            "--mirror-dir",
            str(session_directory),
        ]
        if rdir := str(rec.get("remote_session_directory") or "").strip():
            cmd.extend(["--remote-session-dir", rdir])
        if rpy := str(rec.get("remote_python_executable") or "").strip():
            cmd.extend(["--remote-python", rpy])
        if fb_rsess and fb_rsess != rsess:
            cmd.extend(["--fallback-remote-session", fb_rsess])
        return cmd
    tsess = str(rec.get("session_name") or fallback_session_name or session_directory.name).strip()
    return [*base, "--session", tsess, "--session-dir", str(session_directory)]


def run_coordinator_attach_cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="forersi-coordinator-attach")
    for flag in (
        "--session",
        "--session-dir",
        "--fallback-session",
        "--ssh-target",
        "--remote-session",
        "--remote-session-dir",
        "--remote-python",
        "--fallback-remote-session",
        "--mirror-dir",
    ):
        parser.add_argument(flag, default="")
    p = parser.parse_args(list(argv) if argv is not None else None)
    if p.ssh_target:
        return run_remote_coordinator_attach(
            ssh_target=p.ssh_target,
            remote_session=p.remote_session,
            remote_session_directory=p.remote_session_dir,
            remote_python=p.remote_python,
            fallback_remote_session=p.fallback_remote_session,
            mirror_directory=Path(p.mirror_dir).resolve() if p.mirror_dir else None,
        )
    if not (ts := p.session.strip()):
        return 2
    sdir = (
        Path(p.session_dir).expanduser().resolve()
        if p.session_dir
        else (resolve_session_storage(ts, (Path.cwd() / "outputs").resolve()) / ts).resolve()
    )
    return run_local_coordinator_attach(
        session_name=ts, session_directory=sdir, fallback_session_name=p.fallback_session.strip()
    )


def run_local_coordinator_attach(
    *, session_name: str, session_directory: Path, fallback_session_name: str = ""
) -> int:
    env = sanitized_terminal_env(strip_forersi_pane=True) or dict(os.environ)
    stop_dl: float | None = None
    unready_dl: float | None = None
    while True:
        if _session_running_locally(session_directory):
            stop_dl = None
        else:
            now = time.monotonic()
            if stop_dl is None:
                stop_dl = now + TRANSIENT_STOP_GRACE_SECONDS
            elif now >= stop_dl:
                return 0
        res = resolve_coordinator_terminal(
            session_name=session_name, fallback_session_name=fallback_session_name, environment=env
        )
        if res is None or res[2]:
            now = time.monotonic()
            if unready_dl is None:
                unready_dl = now + STARTUP_DORMANT_GRACE_SECONDS
            elif now >= unready_dl:
                return 0
            time.sleep(POLL_INTERVAL_SECONDS)
            continue
        unready_dl = None
        rsess, tid, _ = res
        subprocess.run(
            [
                str(terminal_executable()),
                "--session",
                rsess,
                "terminal",
                "attach",
                tid,
                "--takeover",
                "--no-detach-prefix",
            ],
            env=env,
            check=False,
        )
        if not _session_running_locally(session_directory):
            return 0
        after = resolve_coordinator_terminal(
            session_name=session_name, fallback_session_name=fallback_session_name, environment=env
        )
        if after is not None and after[0] == rsess and after[1] == tid and not after[2]:
            if not _wait_reattach():
                return 0
            continue
        time.sleep(POLL_INTERVAL_SECONDS)


def run_remote_coordinator_attach(
    *,
    ssh_target: str,
    remote_session: str,
    remote_session_directory: str,
    remote_python: str,
    fallback_remote_session: str,
    mirror_directory: Path | None,
) -> int:
    env = sanitized_terminal_env(strip_forersi_pane=True) or dict(os.environ)
    py = remote_python.strip() or os.environ.get("FORERSI_SSH_PYTHON", "").strip() or "python3"
    rargv = ["--session", remote_session]
    if remote_session_directory:
        rargv.extend(["--session-dir", remote_session_directory])
    if fallback_remote_session:
        rargv.extend(["--fallback-session", fallback_remote_session])
    rcmd = remote_coordinator_attach_shell_command(rargv, python_executable=py)
    while True:
        if mirror_directory is not None and not _mirror_running(mirror_directory):
            return 0
        t0 = time.monotonic()
        done = subprocess.run(
            [*build_interactive_ssh_invocation(ssh_target), rcmd], env=env, check=False
        )
        if done.returncode == 0 or (
            mirror_directory is not None and not _mirror_running(mirror_directory)
        ):
            return 0
        if time.monotonic() - t0 < 1.0 and not sys.stdin.isatty():
            return done.returncode
        if not _wait_reattach(remote_disconnected=True):
            return 0


def remote_coordinator_attach_shell_command(
    remote_argv: Sequence[str], *, python_executable: str = "python3"
) -> str:
    py = python_executable.strip().replace("\r", "").replace("\n", "") or "python3"
    qpy = f'"{py}"' if (any(c.isspace() for c in py) and not py.startswith('"')) else py
    b64 = base64.b64encode(
        json.dumps(list(remote_argv), separators=(",", ":")).encode("utf-8")
    ).decode("ascii")
    boot = "import base64,json,sys;from forersi.ui.tui.coordinator_attach import run_coordinator_attach_cli;raise SystemExit(run_coordinator_attach_cli(json.loads(base64.b64decode(sys.argv[1]).decode('utf-8'))))"
    return f'{qpy} -P -c "{boot}" {b64}'


def build_interactive_ssh_invocation(ssh_target: str) -> list[str]:
    if ov := os.environ.get("FORERSI_SSH_COMMAND", "").strip():
        parts = [
            t.strip('"') if os.name == "nt" else t for t in shlex.split(ov, posix=(os.name != "nt"))
        ]
        if parts and Path(parts[0]).stem.lower() == "ssh":
            upd = ["-tt" if t == "-T" else t for t in parts]
            if "-tt" not in upd and "-t" not in upd:
                upd.insert(1, "-tt")
            return [*upd, ssh_target]
        return [*parts, ssh_target]
    return ["ssh", "-tt", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3", ssh_target]


def resolve_coordinator_terminal(
    *, session_name: str, fallback_session_name: str, environment: Mapping[str, str]
) -> tuple[str, str, bool] | None:
    cands = [(session_name, COORDINATOR_PANE_KEY)]
    if fallback_session_name and fallback_session_name != session_name:
        cands.append(
            (fallback_session_name, f"forersi.inner.{session_name}.{COORDINATOR_PANE_KEY}")
        )
    for csess, ekey in cands:
        for entry in _query_panes_sync(csess, environment=environment):
            if str(entry.get("managed_key") or entry.get("key") or "") == ekey and (
                tid := str(entry.get("terminal_id") or "")
            ):
                return (csess, tid, bool(entry.get("dormant")))
    return None


def _query_panes_sync(
    session_name: str, *, environment: Mapping[str, str]
) -> list[dict[str, object]]:
    try:
        done = subprocess.run(
            terminal_command(["pane", "list"], session_name),
            env=dict(environment),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5.0,
            check=False,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if done.returncode != 0 or not done.stdout:
        return []
    try:
        parsed = json.loads(done.stdout)
    except json.JSONDecodeError:
        return []
    res = parsed.get("result") if isinstance(parsed, Mapping) else None
    raw = res.get("panes") if isinstance(res, Mapping) else None
    return [dict(x) for x in raw if isinstance(x, Mapping)] if isinstance(raw, list) else []


def _session_running_locally(session_directory: Path) -> bool:
    rec = (
        WorkflowRunner.read_workflow_session(session_directory)
        if session_directory.is_dir()
        else None
    )
    return isinstance(rec, Mapping) and str(rec.get("state") or "") == WorkflowState.RUNNING.value


def _mirror_running(mirror_directory: Path) -> bool:
    rec = (
        read_json_object(
            mirror_directory / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
        )
        or {}
    )
    return str(rec.get("state") or "") == WorkflowState.RUNNING.value


def _wait_reattach(*, remote_disconnected: bool = False) -> bool:
    zh = read_ui_language(ui_language_path()) == "zh"
    if remote_disconnected:
        prompt = (
            "\r\n[SSH 连接已断开，按回车重新连接协调者]\r\n"
            if zh
            else "\r\n[SSH connection closed. Press Enter to reconnect Coordinator]\r\n"
        )
    else:
        prompt = (
            "\r\n[协调者正在另一窗口使用，按回车在此接管]\r\n"
            if zh
            else "\r\n[Coordinator is active in another window. Press Enter to attach here]\r\n"
        )
    with suppress(OSError):
        sys.stdout.write(prompt)
        sys.stdout.flush()
    try:
        return bool(sys.stdin.readline())
    except (OSError, KeyboardInterrupt):
        return False


if __name__ == "__main__":
    raise SystemExit(run_coordinator_attach_cli())
