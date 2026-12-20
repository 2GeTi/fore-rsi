# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Contract tests for `sessions/`, CLI lifecycle commands, relocation portability, and `--ssh` sync."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Literal

import pytest

from forersi import BaseWorkflow, WorkflowConfig, WorkflowState
from forersi.config import user_state_dir
from forersi.sessions.manager import (
    bind_session_storage,
    read_session_bindings,
    stop_inactive_session,
)
from forersi.sessions.remote_mirror import (
    LOCAL_VIEWER_TRANSIENT_RUNTIME_FILES,
    RemoteSessionMirror,
)
from forersi.sessions.remote_responder import EXCLUDED_FILE_NAMES
from forersi.utils.paths import write_private_text
from forersi.utils.terminal import run_terminal, terminal_attached_clients
from forersi.workflow_runtimes import WorkflowRunner
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationPool
from forersi.workflow_runtimes.session_location import (
    HOST_LOCATION_MARKER_NAME,
    current_host_name,
    is_relocated_session_directory,
)
from forersi.workflow_runtimes.session_portability import rebase_relocated_session_directory
from forersi.workflow_runtimes.task import Task

from .conftest import SANDBOX_ID_ENV, ForersiSandbox, wait_until_async
from .test_stores_and_git_lineage import build_sample_submission, init_git_repo

__all__ = [
    "test_cli_list_stop_dead_pid_and_delete_prunes_worktrees",
    "test_host_location_marker_o1_relocation_and_rebase",
    "test_orphaned_workflow_runner_exits_without_resurrecting_storage",
    "test_remote_session_mirror_batch_atomic_deltas_and_control_forwarding",
    "test_ssh_mirror_preserves_viewer_transient_files",
    "test_unlinked_terminal_server_socket_exits_cleanly",
]


def test_cli_list_stop_dead_pid_and_delete_prunes_worktrees(
    isolated_forersi_sandbox: ForersiSandbox,
) -> None:
    """Reconcile dead host PIDs on `forersi stop` and prune cached worktrees + read-only files on `delete`."""
    session_name = "lifecycle-cli"
    output_dir = isolated_forersi_sandbox.output_dir
    cache_dir = isolated_forersi_sandbox.cache_dir
    session_dir = WorkflowRunner.session_directory(output_dir, session_name)
    runtime_dir = session_dir / "runtime"
    runtime_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    bind_session_storage(session_name, output_dir)

    cached_repo = cache_dir / "repos" / "demo-repo"
    init_git_repo(cached_repo)
    linked_wt = session_dir / "workspaces" / "0-baseline"
    linked_wt.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "-C", str(cached_repo), "worktree", "add", "-q", "--detach", str(linked_wt)],
        check=True,
    )

    readonly_pack = linked_wt / ".git-pack-sim" / "pack.idx"
    write_private_text(readonly_pack, "idx\n")
    readonly_pack.chmod(0o444)
    readonly_pack.parent.chmod(0o555)

    record_file = WorkflowRunner.session_record_path(output_dir, session_name)
    write_private_text(
        record_file,
        json.dumps(
            {
                "session_name": session_name,
                "workflow_name": "task-default",
                "workflow_spec": "task-default",
                "state": "running",
                "pid": 99_999_999,
                "process_created_at": 1.0,
                "cache_dir": str(cache_dir),
            }
        )
        + "\n",
    )

    list_res = isolated_forersi_sandbox.run_cli(["list", "--output-dir", str(output_dir)])
    assert list_res.returncode == 0
    assert session_name in list_res.stdout

    stop_res = isolated_forersi_sandbox.run_cli(
        ["stop", "--session", session_name, "--output-dir", str(output_dir)]
    )
    assert stop_res.returncode == 0
    reconciled = json.loads(record_file.read_text(encoding="utf-8"))
    assert reconciled["state"] == WorkflowState.STOPPED

    del_res = isolated_forersi_sandbox.run_cli(
        ["delete", "--session", session_name, "--output-dir", str(output_dir)]
    )
    assert del_res.returncode == 0
    assert not session_dir.exists()
    assert session_name not in read_session_bindings()
    assert cached_repo.is_dir()

    wt_list = subprocess.run(
        ["git", "-C", str(cached_repo), "worktree", "list", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert str(session_dir) not in wt_list


@pytest.mark.asyncio
async def test_orphaned_workflow_runner_exits_without_resurrecting_storage(
    isolated_forersi_sandbox: ForersiSandbox,
) -> None:
    """Self-stop an active `WorkflowRunner` cleanly when its session directory is removed externally."""
    entered = asyncio.Event()

    class AbandonProbeWorkflow(BaseWorkflow):
        workflow_name = "abandon-probe"

        def __init__(
            self,
            config: WorkflowConfig,
            session_directory: Path,
            *,
            cache_directory: Path | None = None,
        ) -> None:
            super().__init__(config, session_directory, cache_directory=cache_directory)
            self.task = Task(self.session_directory)

        async def run_workflow(self, workspace_id: str) -> Literal[WorkflowState.STOPPED] | None:
            _ = workspace_id
            self.task.publish_task(build_sample_submission("Verify orphan self-stop."))
            entered.set()
            await asyncio.sleep(30.0)
            return None

        async def close_workflow(self) -> None:
            self.task.close_submissions()

    session_name = "orphan-session"
    output_dir = isolated_forersi_sandbox.output_dir
    session_dir = WorkflowRunner.session_directory(output_dir, session_name)
    runner = WorkflowRunner(
        AbandonProbeWorkflow,
        WorkflowConfig(workflow_name="abandon-probe"),
        session_name,
        output_dir,
        cache_dir=isolated_forersi_sandbox.cache_dir,
    )
    run_task = asyncio.create_task(runner.run(""))
    await asyncio.wait_for(entered.wait(), timeout=5.0)
    shutil.rmtree(session_dir)
    await asyncio.wait_for(run_task, timeout=5.0)
    assert not session_dir.exists()
    assert runner.workflow.storage_abandoned is True
    assert await stop_inactive_session(session_name, output_dir) is True
    assert not session_dir.exists()


def test_host_location_marker_o1_relocation_and_rebase(
    isolated_forersi_sandbox: ForersiSandbox,
) -> None:
    """Detect `.host-location.json` moves in O(1) and rebase internal paths onto the new directory."""
    src_dir = isolated_forersi_sandbox.output_dir / "orig-session"
    pool = ExplorationPool(src_dir)
    ws0 = src_dir / "workspaces" / "0-baseline"
    ws0.mkdir(parents=True)
    write_private_text(ws0 / "main.py", "X = 1\n")
    pool.add(
        ExplorationItem(
            name="Baseline",
            description="Initial workspace",
            code_workspace_path=str(ws0),
            status="mature",
        ),
        task_revision_number=1,
    )
    runtime_dir = src_dir / "runtime"
    runtime_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_private_text(
        runtime_dir / "workflow.json",
        json.dumps(
            {"session_name": "orig-session", "workflow_name": "task-default", "state": "stopped"}
        )
        + "\n",
    )
    write_private_text(
        runtime_dir / HOST_LOCATION_MARKER_NAME,
        json.dumps({"host_location": f"{current_host_name()}:{src_dir.resolve()}"}) + "\n",
    )
    assert is_relocated_session_directory(src_dir) is False

    moved_dir = isolated_forersi_sandbox.output_dir / "moved-session"
    shutil.move(str(src_dir), str(moved_dir))
    assert is_relocated_session_directory(moved_dir) is True

    rebase_relocated_session_directory(
        moved_dir,
        output_dir=isolated_forersi_sandbox.output_dir,
        cache_dir=isolated_forersi_sandbox.cache_dir,
    )
    assert is_relocated_session_directory(moved_dir) is False
    rebased_item = ExplorationPool(moved_dir).get("0")
    assert rebased_item.code_workspace_path == str(
        (moved_dir / "workspaces" / "0-baseline").resolve()
    )


def test_ssh_mirror_preserves_viewer_transient_files() -> None:
    """Keep `.client-light` excluded from remote overwrites so local TUI theme switches persist."""
    assert ".client-light" in LOCAL_VIEWER_TRANSIENT_RUNTIME_FILES
    assert ".client-light" in EXCLUDED_FILE_NAMES


@pytest.mark.asyncio
async def test_remote_session_mirror_batch_atomic_deltas_and_control_forwarding(
    isolated_forersi_sandbox: ForersiSandbox,
) -> None:
    """Stage multi-chunk `--ssh` deltas atomically and forward pause/resume/revision controls only when idle."""
    _ = isolated_forersi_sandbox
    import base64
    import zlib

    def encode_blob(payload: bytes) -> str:
        return base64.b64encode(zlib.compress(payload)).decode("ascii")

    mirror = RemoteSessionMirror(
        "gpu-host",
        "remote-exp",
        remote_output_dir="/remote/outputs",
    )
    mirror.mirror_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_private_text(mirror.mirror_directory / "runtime" / ".client-light", "1\n")
    write_private_text(mirror.mirror_directory / "stale.txt", "remove-on-initial\n")

    # Chunk 1 (`batch_complete=False`) stages updates in memory without touching disk yet.
    partial_changed = mirror.apply_delta_frame(
        {
            "type": "delta",
            "batch_complete": False,
            "updates": {
                "runtime/workflow.json": encode_blob(
                    json.dumps(
                        {
                            "session_name": "remote-exp",
                            "workflow_name": "task-default",
                            "state": "running",
                        }
                    ).encode("utf-8")
                )
            },
            "removed": [],
        },
        initial=True,
    )
    assert partial_changed == set()
    assert mirror.batch_in_progress is True
    assert not (mirror.mirror_directory / "runtime" / "workflow.json").exists()

    # Chunk 2 (`batch_complete=True`) commits atomically, purges unlisted stale files, and keeps `.client-light`.
    final_changed = mirror.apply_delta_frame(
        {
            "type": "delta",
            "batch_complete": True,
            "updates": {"report.md": encode_blob(b"# Mirrored Report\n")},
            "removed": [],
        },
        initial=True,
    )
    assert "runtime/workflow.json" in final_changed and "report.md" in final_changed
    assert mirror.batch_in_progress is False
    assert not (mirror.mirror_directory / "stale.txt").exists()
    assert (mirror.mirror_directory / "runtime" / ".client-light").is_file()
    mirrored_rec = WorkflowRunner.read_workflow_session(mirror.mirror_directory)
    assert mirrored_rec is not None and mirrored_rec.get("remote_ssh_target") == "gpu-host"

    # Incremental multi-chunk delta (`initial=False`, `batch_complete=False`) defers control forwarding.
    mirror.apply_delta_frame(
        {
            "type": "delta",
            "batch_complete": False,
            "updates": {"frontier_brief.md": encode_blob(b"# Frontier\n")},
            "removed": [],
        },
        initial=False,
    )
    sent_commands: list[dict[str, object]] = []

    async def record_command(payload) -> None:
        sent_commands.append(dict(payload))

    mirror.send_command = record_command  # type: ignore[method-assign]
    write_private_text(WorkflowRunner.stop_request_path(mirror.mirror_directory), "finish\n")
    await mirror.forward_local_controls()
    assert sent_commands == []
    assert WorkflowRunner.stop_request_path(mirror.mirror_directory).is_file()

    # Completing the incremental batch unlocks revision + finish-stop + resume forwarding in order.
    mirror.apply_delta_frame(
        {"type": "delta", "batch_complete": True, "updates": {}, "removed": []},
        initial=False,
    )
    rev_path = mirror.mirror_directory / "runtime" / "task" / "revision_1.json"
    write_private_text(rev_path, '{"revision_number": 1}\n')
    write_private_text(WorkflowRunner.resume_request_path(mirror.mirror_directory), "1\n")
    await mirror.forward_local_controls()
    cmds = [str(item["cmd"]) for item in sent_commands]
    assert cmds == ["push_task_revision", "stop_request", "resume_request"]
    assert sent_commands[1]["mode"] == "finish"
    assert not WorkflowRunner.stop_request_path(mirror.mirror_directory).exists()
    assert not WorkflowRunner.resume_request_path(mirror.mirror_directory).exists()


async def is_terminal_stopped(session_name: str) -> bool:
    """Return `True` once `forersi-terminal` reports no live server socket for `session_name`."""
    return await terminal_attached_clients(session_name) is None


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_unlinked_terminal_server_socket_exits_cleanly(
    isolated_forersi_sandbox: ForersiSandbox,
) -> None:
    """Self-exit detached `forersi-terminal` without recreating `session.json` when its socket is unlinked."""
    _ = isolated_forersi_sandbox
    sandbox_id = os.environ.get(SANDBOX_ID_ENV, "")
    assert sandbox_id
    orphan_name = "orphan-sock-e2e"
    await run_terminal(["server", "start"], orphan_name, capture_output=True)
    state_dir = user_state_dir() / "sessions" / orphan_name
    sock_path = state_dir / "herdr.sock"
    assert sock_path.exists()

    if os.name == "nt":
        sock_path.unlink()
    else:
        shutil.rmtree(state_dir)

    await wait_until_async(
        lambda: is_terminal_stopped(orphan_name),
        timeout=8.0,
        interval=0.1,
        description="orphaned terminal self-exit",
    )
    assert not (state_dir / "session.json").exists()
    shutil.rmtree(state_dir, ignore_errors=True)
