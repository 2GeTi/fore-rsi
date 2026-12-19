# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""On-focus raw-TTY attachment to a child or remote session's native interactive `Coordinator` PTY.

Promoted in-place onto a focused outer `forersi-terminal` sidebar pane (`forersi.inner.<name>.*` or
an `--ssh` mirror's `forersi.agent/global/coordinator`) and forwards raw TTY stdio directly to the
target session's real native CLI `Coordinator` pane via `forersi-terminal terminal attach --takeover
--no-detach-prefix` (locally or over `ssh -tt`). When the pane is unfocused, its owning registry
suspends it back to a zero-PTY `dormant` transcript pane so background tabs never hold PTY resize
locks or open unused SSH connections.
"""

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

from forersi.agent_runtimes.base_runtime import member_pane_key
from forersi.config import WorkflowConfig, read_ui_language, ui_language_path
from forersi.sessions.manager import resolve_session_storage
from forersi.ui.tui.tui_runner import sanitized_terminal_env
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS
from forersi.utils.terminal import (
    list_terminal_panes,
    terminal_command,
    terminal_executable,
    terminal_session_snapshot,
)
from forersi.workflow_runtimes.run_state import WorkflowState
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

__all__ = [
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


async def query_outer_pane_views(
    terminal_session: str,
) -> tuple[frozenset[str], dict[str, tuple[str, str, bool]]]:
    """Return `(active_viewed_pane_ids, panes_by_key)` for `terminal_session`.

    `active_viewed_pane_ids` is populated only while at least one interactive shell client is
    attached (`attached_clients > 0`). `panes_by_key` maps `managed_key` to
    `(pane_id, terminal_id, is_dormant)` from the server's authoritative pane table.
    """
    snapshot = await terminal_session_snapshot(terminal_session)
    viewed_ids: set[str] = set()
    raw_panes: list[object] | None = None
    if isinstance(snapshot, Mapping):
        raw_clients = snapshot.get("attached_clients")
        attached_clients = (
            int(raw_clients)
            if isinstance(raw_clients, int | float | str) and raw_clients != ""
            else 0
        )
        raw_viewed = snapshot.get("viewed_pane_ids")
        if attached_clients > 0 and isinstance(raw_viewed, list):
            viewed_ids = {str(item) for item in raw_viewed if item}
        candidate_panes = snapshot.get("panes")
        if isinstance(candidate_panes, list):
            raw_panes = candidate_panes
    if raw_panes is None:
        raw_panes = list(await list_terminal_panes(terminal_session) or ())

    panes_by_key: dict[str, tuple[str, str, bool]] = {}
    for entry in raw_panes:
        if not isinstance(entry, Mapping):
            continue
        managed_key = str(entry.get("managed_key") or entry.get("key") or "").strip()
        pane_id = str(entry.get("pane_id") or "").strip()
        terminal_id = str(entry.get("terminal_id") or "").strip()
        if managed_key and terminal_id:
            panes_by_key[managed_key] = (pane_id, terminal_id, bool(entry.get("dormant")))
    return frozenset(viewed_ids), panes_by_key


def build_coordinator_attach_command(
    session_directory: Path,
    *,
    fallback_session_name: str | None = None,
) -> list[str]:
    """Build the Python `-m` command attaching raw TTY stdio to `session_directory`'s `Coordinator`.

    Command selection flow:
        read `<session_directory>/runtime/workflow.json`
            +-- `remote_ssh_target` present --> `coordinator_attach --ssh-target <host> ...`
            +---------------------------------> `coordinator_attach --session <name> --session-dir <dir>`
    """
    raw_record = read_raw_json_record(
        session_directory / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
    )
    ssh_target = str(raw_record.get("remote_ssh_target") or "").strip()
    base_command = [
        sys.executable,
        "-P",
        "-m",
        "forersi.ui.tui.coordinator_attach",
    ]
    if ssh_target:
        remote_session = str(
            raw_record.get("remote_session_name")
            or raw_record.get("session_name")
            or fallback_session_name
            or session_directory.name
        ).strip()
        remote_session_dir = str(raw_record.get("remote_session_directory") or "").strip()
        remote_python = str(raw_record.get("remote_python_executable") or "").strip()
        fallback_remote_session = ""
        if session_directory.parent.name == WorkflowConfig.SUBWORKFLOWS_DIR_NAME:
            parent_record = read_raw_json_record(
                session_directory.parent.parent
                / WorkflowConfig.RUNTIME_DIR_NAME
                / WorkflowConfig.SESSION_RECORD_NAME
            )
            fallback_remote_session = str(
                parent_record.get("remote_session_name") or parent_record.get("session_name") or ""
            ).strip()
        command = [
            *base_command,
            "--ssh-target",
            ssh_target,
            "--remote-session",
            remote_session,
            "--mirror-dir",
            str(session_directory),
        ]
        if remote_session_dir:
            command.extend(["--remote-session-dir", remote_session_dir])
        if remote_python:
            command.extend(["--remote-python", remote_python])
        if fallback_remote_session and fallback_remote_session != remote_session:
            command.extend(["--fallback-remote-session", fallback_remote_session])
        return command

    target_session = str(
        raw_record.get("session_name") or fallback_session_name or session_directory.name
    ).strip()
    return [
        *base_command,
        "--session",
        target_session,
        "--session-dir",
        str(session_directory),
    ]


def run_coordinator_attach_cli(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and attach stdio to a local or `--ssh` native `Coordinator` terminal."""
    parser = argparse.ArgumentParser(prog="forersi-coordinator-attach")
    parser.add_argument("--session", default="")
    parser.add_argument("--session-dir", default="")
    parser.add_argument("--fallback-session", default="")
    parser.add_argument("--ssh-target", default="")
    parser.add_argument("--remote-session", default="")
    parser.add_argument("--remote-session-dir", default="")
    parser.add_argument("--remote-python", default="")
    parser.add_argument("--fallback-remote-session", default="")
    parser.add_argument("--mirror-dir", default="")
    parsed = parser.parse_args(list(argv) if argv is not None else None)

    if parsed.ssh_target:
        return run_remote_coordinator_attach(
            ssh_target=parsed.ssh_target,
            remote_session=parsed.remote_session,
            remote_session_directory=parsed.remote_session_dir,
            remote_python=parsed.remote_python,
            fallback_remote_session=parsed.fallback_remote_session,
            mirror_directory=Path(parsed.mirror_dir).resolve() if parsed.mirror_dir else None,
        )

    target_session = parsed.session.strip()
    if not target_session:
        return 2
    session_directory = (
        Path(parsed.session_dir).expanduser().resolve()
        if parsed.session_dir
        else resolve_default_session_directory(target_session)
    )
    return run_local_coordinator_attach(
        session_name=target_session,
        session_directory=session_directory,
        fallback_session_name=parsed.fallback_session.strip(),
    )


def run_local_coordinator_attach(
    *,
    session_name: str,
    session_directory: Path,
    fallback_session_name: str = "",
) -> int:
    """Attach raw TTY stdio to `session_name`'s live `forersi.agent/global/coordinator` terminal.

    Local attach flow:
        sanitize outer `HERDR_*` env --> loop while `session_directory` remains `running`
            --> query `pane list` on `session_name` (or `fallback_session_name` for in-process subworkflows)
            --> wait up to `STARTUP_DORMANT_GRACE_SECONDS` while Coordinator transitions out of startup/dormant
            --> `forersi-terminal --session <target> terminal attach <id> --takeover --no-detach-prefix`
            --> if same `<id>` remains live (taken over elsewhere): wait for Enter before re-attaching
    """
    clean_env = sanitized_terminal_env(strip_forersi_pane=True) or dict(os.environ)
    stop_grace_deadline: float | None = None
    unready_deadline: float | None = None

    while True:
        if is_session_running_locally(session_directory):
            stop_grace_deadline = None
        else:
            now = time.monotonic()
            if stop_grace_deadline is None:
                stop_grace_deadline = now + TRANSIENT_STOP_GRACE_SECONDS
            elif now >= stop_grace_deadline:
                return 0

        resolved = resolve_coordinator_terminal(
            session_name=session_name,
            fallback_session_name=fallback_session_name,
            environment=clean_env,
        )
        if resolved is None or resolved[2]:
            now = time.monotonic()
            if unready_deadline is None:
                unready_deadline = now + STARTUP_DORMANT_GRACE_SECONDS
            elif now >= unready_deadline:
                return 0
            time.sleep(POLL_INTERVAL_SECONDS)
            continue

        unready_deadline = None
        resolved_session, terminal_id, _ = resolved
        subprocess.run(
            [
                str(terminal_executable()),
                "--session",
                resolved_session,
                "terminal",
                "attach",
                terminal_id,
                "--takeover",
                "--no-detach-prefix",
            ],
            env=clean_env,
            check=False,
        )

        if not is_session_running_locally(session_directory):
            return 0
        after_attach = resolve_coordinator_terminal(
            session_name=session_name,
            fallback_session_name=fallback_session_name,
            environment=clean_env,
        )
        if (
            after_attach is not None
            and after_attach[0] == resolved_session
            and after_attach[1] == terminal_id
            and not after_attach[2]
        ):
            if not wait_for_operator_reattach_confirmation():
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
    """Attach raw TTY stdio over `ssh -tt` to `remote_session`'s native `Coordinator` PTY.

    Remote attach flow:
        encode remote CLI args as metacharacter-free Base64 JSON
            --> spawn `ssh -tt <ssh_target> <python> -P -c <bootstrap> <payload_b64>`
                +-- exit 0 or mirrored session no longer `running` --> exit 0
                +-- disconnect while session still `running`       --> wait for Enter to reconnect
    """
    clean_env = sanitized_terminal_env(strip_forersi_pane=True) or dict(os.environ)
    python_executable = (
        remote_python.strip() or os.environ.get("FORERSI_SSH_PYTHON", "").strip() or "python3"
    )
    remote_argv = ["--session", remote_session]
    if remote_session_directory:
        remote_argv.extend(["--session-dir", remote_session_directory])
    if fallback_remote_session:
        remote_argv.extend(["--fallback-session", fallback_remote_session])
    remote_shell_command = remote_coordinator_attach_shell_command(
        remote_argv,
        python_executable=python_executable,
    )

    while True:
        if mirror_directory is not None and not is_mirrored_session_running(mirror_directory):
            return 0
        started_at = time.monotonic()
        completed = subprocess.run(
            [*build_interactive_ssh_invocation(ssh_target), remote_shell_command],
            env=clean_env,
            check=False,
        )
        if completed.returncode == 0:
            return 0
        if mirror_directory is not None and not is_mirrored_session_running(mirror_directory):
            return 0
        if time.monotonic() - started_at < 1.0 and not sys.stdin.isatty():
            return completed.returncode
        if not wait_for_operator_reattach_confirmation(remote_disconnected=True):
            return 0


def remote_coordinator_attach_shell_command(
    remote_argv: Sequence[str],
    *,
    python_executable: str = "python3",
) -> str:
    """Build a shell-metacharacter-free SSH command decoding `remote_argv` from Base64 JSON."""
    clean_python = python_executable.strip().replace("\r", "").replace("\n", "") or "python3"
    quoted_python = (
        f'"{clean_python}"'
        if (any(ch.isspace() for ch in clean_python) and not clean_python.startswith('"'))
        else clean_python
    )
    payload_b64 = base64.b64encode(
        json.dumps(list(remote_argv), separators=(",", ":")).encode("utf-8")
    ).decode("ascii")
    bootstrap = (
        "import base64,json,sys;"
        "from forersi.ui.tui.coordinator_attach import run_coordinator_attach_cli;"
        "raise SystemExit(run_coordinator_attach_cli("
        "json.loads(base64.b64decode(sys.argv[1]).decode('utf-8'))))"
    )
    return f'{quoted_python} -P -c "{bootstrap}" {payload_b64}'


def build_interactive_ssh_invocation(ssh_target: str) -> list[str]:
    """Build an interactive TTY `ssh -tt` prefix (honoring `FORERSI_SSH_COMMAND` overrides)."""
    if override := os.environ.get("FORERSI_SSH_COMMAND", "").strip():
        parts = [
            token.strip('"') if os.name == "nt" else token
            for token in shlex.split(override, posix=(os.name != "nt"))
        ]
        if parts and Path(parts[0]).stem.lower() == "ssh":
            updated = ["-tt" if token == "-T" else token for token in parts]
            if "-tt" not in updated and "-t" not in updated:
                updated.insert(1, "-tt")
            return [*updated, ssh_target]
        return [*parts, ssh_target]
    return [
        "ssh",
        "-tt",
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=3",
        ssh_target,
    ]


def resolve_coordinator_terminal(
    *,
    session_name: str,
    fallback_session_name: str,
    environment: Mapping[str, str],
) -> tuple[str, str, bool] | None:
    """Return `(terminal_session, terminal_id, dormant)` for the target `Coordinator`."""
    candidates: list[tuple[str, str]] = [(session_name, COORDINATOR_PANE_KEY)]
    if fallback_session_name and fallback_session_name != session_name:
        candidates.append(
            (
                fallback_session_name,
                f"forersi.inner.{session_name}.{COORDINATOR_PANE_KEY}",
            )
        )
    for candidate_session, expected_key in candidates:
        panes = query_session_panes_sync(candidate_session, environment=environment)
        if not panes:
            continue
        for entry in panes:
            managed_key = str(entry.get("managed_key") or entry.get("key") or "")
            terminal_id = str(entry.get("terminal_id") or "")
            if managed_key == expected_key and terminal_id:
                return (
                    candidate_session,
                    terminal_id,
                    bool(entry.get("dormant")),
                )
    return None


def query_session_panes_sync(
    session_name: str,
    *,
    environment: Mapping[str, str],
) -> list[dict[str, object]]:
    """Run `forersi-terminal --session <session_name> pane list` synchronously."""
    try:
        completed = subprocess.run(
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
    if completed.returncode != 0 or not completed.stdout:
        return []
    try:
        parsed = json.loads(completed.stdout)
    except json.JSONDecodeError:
        return []
    result = parsed.get("result") if isinstance(parsed, Mapping) else None
    raw_panes = result.get("panes") if isinstance(result, Mapping) else None
    if not isinstance(raw_panes, list):
        return []
    return [dict(item) for item in raw_panes if isinstance(item, Mapping)]


def is_session_running_locally(session_directory: Path) -> bool:
    """Return `True` when `session_directory` currently has a live running workflow host."""
    if not session_directory.is_dir():
        return False
    record = WorkflowRunner.read_workflow_session(session_directory)
    if not isinstance(record, Mapping):
        return False
    return str(record.get("state") or "") == WorkflowState.RUNNING.value


def is_mirrored_session_running(mirror_directory: Path) -> bool:
    """Return `True` when the local SSH mirror record reports `state == 'running'`."""
    raw_record = read_raw_json_record(
        mirror_directory / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
    )
    return str(raw_record.get("state") or "") == WorkflowState.RUNNING.value


def resolve_default_session_directory(session_name: str) -> Path:
    """Locate `session_name`'s storage directory on this host via `resolve_session_storage`."""
    default_outputs = (Path.cwd() / "outputs").resolve()
    output_root = resolve_session_storage(session_name, default_outputs)
    return (output_root / session_name).resolve()


def read_raw_json_record(record_path: Path) -> dict[str, object]:
    """Read a JSON dictionary from `record_path`, returning `{}` on missing or partial files."""
    if not record_path.is_file():
        return {}
    with suppress(OSError, UnicodeError, json.JSONDecodeError):
        loaded = json.loads(record_path.read_text(encoding="utf-8"))
        if isinstance(loaded, Mapping):
            return dict(loaded)
    return {}


def wait_for_operator_reattach_confirmation(*, remote_disconnected: bool = False) -> bool:
    """Prompt for `Enter` before re-running `--takeover` so two windows never ping-pong focus."""
    language = read_ui_language(ui_language_path())
    if remote_disconnected:
        prompt = (
            "\r\n[SSH 连接已断开，按回车重新连接协调者]\r\n"
            if language == "zh"
            else "\r\n[SSH connection closed. Press Enter to reconnect Coordinator]\r\n"
        )
    else:
        prompt = (
            "\r\n[协调者正在另一窗口使用，按回车在此接管]\r\n"
            if language == "zh"
            else "\r\n[Coordinator is active in another window. Press Enter to attach here]\r\n"
        )
    with suppress(OSError):
        sys.stdout.write(prompt)
        sys.stdout.flush()
    try:
        line = sys.stdin.readline()
    except (OSError, KeyboardInterrupt):
        return False
    return bool(line)


if __name__ == "__main__":
    raise SystemExit(run_coordinator_attach_cli())
