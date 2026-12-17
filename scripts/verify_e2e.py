# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single end-to-end verifier for packaged ForeRSI distributions (zero LLM API calls).

Re-executes inside a short-path disposable OS sandbox (`HOME`/`XDG_*`/`LOCALAPPDATA`) before
importing `forersi` so session locks, SQLite indices, and `forersi-terminal` daemons never
touch host state, then exercises one complete ForeRSI session lifecycle from CLI to teardown.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import closing, suppress
from importlib.metadata import distribution
from pathlib import Path
from typing import Any, ClassVar
from uuid import uuid4

import psutil

SANDBOX_SENTINEL = "FORERSI_E2E_SANDBOX"
SANDBOX_ID_ENV = "FORERSI_E2E_SANDBOX_ID"


def main(argv: list[str] | None = None) -> int:
    """Enter an isolated OS state sandbox and run the end-to-end session verification flow.

    Execution flow:
        SANDBOX_SENTINEL unset --> create short-path temp sandbox --> isolate env --> re-exec
        inside sandbox         --> verify CLI/package provenance & fault classification
                               --> start `forersi-terminal` & prepare `Work progress` pane
                               --> run `WorkflowRunner` + `ToolMcpHost`/`tool_stdio.py` MCP
                                   (`record_candidate_report`, `stop_workflow`, `resume_workflow`)
                                   + `ExplorationPool` + `WatchdogReports` + `report.md`/charts
                               --> mount headless `WorkProgressApp` TUI & verify DAG/banner
                               --> run `forersi list` -> `forersi stop` -> `forersi delete`
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--expect-version",
        help="Require `forersi --version` to match this exact version string.",
    )
    args = parser.parse_args(argv)

    if os.environ.get(SANDBOX_SENTINEL) != "1":
        return run_in_isolated_sandbox(sys.argv[1:] if argv is None else argv)

    root = Path.cwd()
    try:
        asyncio.run(
            verify_end_to_end(
                root / "outputs",
                root / "cache",
                expect_version=args.expect_version,
            )
        )
    except BaseException:
        dump_failure_logs(root)
        raise
    print("ForeRSI end-to-end verification passed.")
    return 0


async def verify_end_to_end(
    output_dir: Path, cache_dir: Path, *, expect_version: str | None
) -> None:
    """Exercise packaged CLI, terminal workspace, MCP bridge, SQLite pool, report, TUI, and cleanup."""
    from forersi import BaseWorkflow, WorkflowConfig, WorkflowState
    from forersi.config import user_config_dir, user_state_dir
    from forersi.sessions.manager import bind_session_storage, read_session_bindings
    from forersi.ui.tui.tui_runner import TuiRunner
    from forersi.utils.paths import write_private_text
    from forersi.utils.terminal import run_terminal
    from forersi.workflow_runtimes import WorkflowRunner

    verify_cli_and_fault_contracts(expect_version=expect_version)
    await verify_agy_post_error_retry_state_machine()
    await verify_submit_and_failure_reporting()
    await verify_multi_gpu_experimenter_dispatch()
    await verify_scalable_pool_usage_and_reporting()
    await verify_checker_pool_and_subagents()
    await verify_directory_workflow_and_live_switching()

    session_name = "e2e-session"
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    session_dir = WorkflowRunner.session_directory(output_dir, session_name)
    terminal = TuiRunner(session_name)
    workflow_class = build_e2e_workflow_class()

    try:
        await terminal.start_server()
        bind_session_storage(session_name, output_dir)
        workspace_id = await terminal.prepare()

        # Verify Python and Rust `forersi-terminal` unify runtime state under `user_state_dir()`.
        if not (user_state_dir() / "sessions" / session_name).is_dir():
            raise AssertionError(
                f"Expected forersi-terminal session dir under {user_state_dir() / 'sessions'}."
            )
        if (user_config_dir() / "sessions").exists():
            raise AssertionError(f"Unexpected session state leaked into {user_config_dir()}.")

        panes_res = await run_terminal(
            ["pane", "list", "--workspace", workspace_id], session_name, capture_output=True
        )
        panes = json.loads(panes_res.stdout)["result"]["panes"]
        if not any(
            dict(pane.get("tokens", ())).get("forersi_view") == "progress" for pane in panes
        ):
            raise AssertionError(f"Work progress pane missing in terminal workspace: {panes}")

        runner = WorkflowRunner(
            workflow_class,
            WorkflowConfig(workflow_name="e2e-contract"),
            session_name,
            output_dir,
            cache_dir=cache_dir,
        )
        if await runner.run(workspace_id) != WorkflowState.STOPPED:
            raise AssertionError(
                "WorkflowRunner did not reach STOPPED state after `stop_workflow`."
            )

        post_panes_res = await run_terminal(
            ["pane", "list", "--workspace", workspace_id], session_name, capture_output=True
        )
        post_panes = json.loads(post_panes_res.stdout)["result"]["panes"]
        managed_keys = [str(p.get("managed_key") or "") for p in post_panes if p.get("managed_key")]
        if len(managed_keys) != len(set(managed_keys)) or not any(
            str(p.get("managed_key") or "").startswith("forersi.agent/")
            and dict(p.get("tokens", ())).get("forersi_state") == "paused"
            for p in post_panes
        ):
            raise AssertionError(
                f"Expected stopped session to keep unique canonical paused panes in sidebar: {post_panes}"
            )
        await verify_outputs_and_tui(session_dir)
        await verify_dormant_pane_and_persistent_ipc(session_name, workspace_id, output_dir)

        # Verify `--reference` resolves prior session(s) read-only, persists across resume,
        # enters prompts, and selectively adopts mature frontier nodes + knowledge into a new pool.
        from forersi.reporting.task_report import write_task_report
        from forersi.workflow_runtimes.exploration_pool import (
            ExplorationItem,
            ExplorationPool,
        )
        from forersi.workflow_runtimes.loader import load_workflow_class
        from forersi.workflow_runtimes.task import TaskSubmission
        from forersi.workflows.task.default.reference_adoption import (
            ReferenceAdoptionSubmission,
            ReferenceNodeSelection,
            commit_reference_adoption,
            format_adoption_plan_for_review,
            plan_reference_adoption,
        )

        cached_repo = cache_dir.resolve() / "repos" / "demo-engine"
        src_pool = ExplorationPool(session_dir)
        base_wt = session_dir / "workspaces" / "0-Baseline"
        leaf_wt = session_dir / "workspaces" / "4-Coalesced Frontier"
        await asyncio.to_thread(
            subprocess.run,
            ["git", "-C", str(cached_repo), "worktree", "add", "-q", "--detach", str(base_wt)],
            check=True,
        )
        await asyncio.to_thread(
            subprocess.run,
            ["git", "-C", str(cached_repo), "worktree", "add", "-q", "--detach", str(leaf_wt)],
            check=True,
        )
        write_private_text(leaf_wt / "frontier_opt.py", "SPEEDUP = 2\n")
        src_pool.update("0", code_workspace_path=str(base_wt))
        leaf_id = src_pool.add(
            ExplorationItem(
                name="Coalesced Frontier",
                description="Extend #2 with zero-copy frontier fastpath",
                parent_exploration_ids=["2"],
                code_workspace_path=str(leaf_wt),
                experiment_duration_seconds=480,
                status="mature",
                adopted_conditions=["agentx-256k-c16"],
                experiment_result="Verified 1350 tok/s.",
                experiment_summary="1350 tok/s (+35%)",
                measurements=src_pool.get("0").measurements[:1],
            ),
            task_revision_number=1,
        )

        inference_cls = load_workflow_class("task-inference")
        ref_session_name = f"{session_name}-v2"
        ref_session_dir = output_dir / ref_session_name
        ref_runner = WorkflowRunner(
            inference_cls,
            WorkflowConfig(workflow_name="task-inference", references=(session_name,)),
            ref_session_name,
            output_dir,
            cache_dir=cache_dir,
        )
        if (
            len(ref_runner.reference_sessions) != 1
            or ref_runner.reference_sessions[0].name != session_name
            or ref_runner.reference_sessions[0].directory != session_dir.resolve()
            or ref_runner.reference_sessions[0].report_path != session_dir.resolve() / "report.md"
            or ref_runner.reference_sessions[0].explorations_dir
            != session_dir.resolve() / "explorations"
            or ref_runner.reference_sessions[0].workspaces_dir
            != session_dir.resolve() / "workspaces"
            or ref_runner.reference_sessions[0].knowledge_base_dir
            != session_dir.resolve() / "knowledge_base"
        ):
            raise AssertionError(
                f"Unexpected resolved reference sessions: {ref_runner.reference_sessions!r}"
            )
        ref_common_prompt = ref_runner.workflow.render_role_prompt("common/system.j2")
        if (
            str(session_dir.resolve() / "report.md") not in ref_common_prompt
            or "strictly read-only" not in ref_common_prompt
            or "freely adapting compatible verified code" not in ref_common_prompt
        ):
            raise AssertionError(
                f"`common/system.j2` did not expose read-only reference paths:\n{ref_common_prompt}"
            )

        ref_wf = ref_runner.workflow
        if ref_wf.initial_reference_resolved.is_set():
            raise AssertionError(
                "Expected `initial_reference_resolved` to start cleared on empty `--reference` session."
            )
        ref_task_sub = TaskSubmission.model_validate_json(
            (session_dir / "runtime" / "task" / "revision_1.json").read_text(encoding="utf-8")
        )
        ref_wf.task.publish_task(ref_task_sub)
        unmeasured_retired_id = src_pool.add(
            ExplorationItem(
                name="UnmeasuredRetired",
                description="Retired branch with zero valid measurements",
                parent_exploration_ids=["0"],
                status="retired",
            ),
            task_revision_number=1,
        )
        for bad_ids in (["999"], ["0", unmeasured_retired_id]):
            try:
                plan_reference_adoption(
                    ReferenceAdoptionSubmission(
                        nodes=[
                            ReferenceNodeSelection(session=session_name, exploration_id=eid)
                            for eid in bad_ids
                        ],
                        rationale="invalid selection check",
                    ),
                    workflow=ref_wf,
                )
            except ValueError:
                pass
            else:
                raise AssertionError(f"Expected `plan_reference_adoption` to reject {bad_ids!r}.")

        write_private_text(
            session_dir / "shared" / "target_profile.md",
            "# Target Profile\n- Decode memory-bound on A100.\n",
        )
        write_private_text(
            session_dir / "shared" / "experiment_runbook.md",
            "# Experiment Runbook\n- Reuse warm server via `/flush_cache`.\n",
        )
        write_private_text(
            session_dir / "shared" / "profiles" / "steady_state.md",
            "# Steady State\n- Decode 68%, Prefill 24%.\n",
        )
        adoption_plan = plan_reference_adoption(
            ReferenceAdoptionSubmission(
                nodes=[
                    ReferenceNodeSelection(session=session_name, exploration_id="0"),
                    ReferenceNodeSelection(session=session_name, exploration_id=leaf_id),
                ],
                knowledge_sessions=[session_name],
                rationale="Same target model, hardware, and evaluation protocol; adopt #0 and leaf #4.",
            ),
            workflow=ref_wf,
        )
        plan_text = format_adoption_plan_for_review(adoption_plan)
        if f"#{leaf_id}` (`mature`) -> `#1`" not in plan_text:
            raise AssertionError(f"Unexpected adoption review summary:\n{plan_text}")
        committed = commit_reference_adoption(
            adoption_plan,
            workflow=ref_wf,
            workgroup_name="explorers",
            explorer_name="explorer-1",
            checker_name="checker-1",
            checker_reason="Verified identical evaluation protocol and frontier selection.",
        )
        adopted_items = ref_wf.exploration_pool.list()
        adopted_leaf = ref_wf.exploration_pool.get("1")
        adopted_leaf_ws = Path(adopted_leaf.code_workspace_path or "")
        adopted_leaf_report_md = ref_wf.exploration_pool.item_file(
            "1", "experiment_report.md", name=adopted_leaf.name
        )
        adopted_leaf_report_json = json.loads(
            ref_wf.exploration_pool.item_file(
                "1", "experiment_report.json", name=adopted_leaf.name
            ).read_text(encoding="utf-8")
        )
        if (
            committed != ["0", "1"]
            or len(adopted_items) != 2
            or adopted_leaf.parent_exploration_ids != ["0"]
            or adopted_leaf.reused_from != f"{session_name} #{leaf_id}"
            or adopted_leaf.experiment_duration_seconds is not None
            or not (adopted_leaf_ws / "frontier_opt.py").is_file()
            or not adopted_leaf_report_md.is_file()
            or "report" in adopted_leaf_report_json
            or not ref_wf.has_target_profile()
            or not ref_wf.has_experiment_runbook()
            or not ref_wf.needs_target_profile_study()
            or not ref_wf.needs_runbook_study()
            or not (ref_wf.shared_directory / "profiles" / "steady_state.md").is_file()
            or not ref_wf.knowledge_base.list_session("knowledge")
            or not ref_wf.knowledge_base.list_session("meta-knowledge")
        ):
            raise AssertionError(
                f"Reference adoption did not materialize expected state: {adopted_items!r}"
            )
        from forersi.ui.tui.work_progress.exploration_graph import (
            format_status_with_duration,
        )

        if (
            format_status_with_duration("Mature", adopted_leaf, "mature", reused_label="Reused")
            != "Mature · Reused"
        ):
            raise AssertionError("Expected reused status label on adopted reference card.")
        ref_report = write_task_report(
            ref_wf.exploration_pool,
            ref_task_sub.goal,
            selecting_focuses=("explorer-2: CycleSuperGraph decode fusion",),
        )
        ref_report_text = ref_report.read_text(encoding="utf-8")
        ref_brief_text = ref_wf.frontier_brief_path.read_text(encoding="utf-8")
        if (
            "Coalesced Frontier" not in ref_report_text
            or ref_report_text.count(f"Reused {session_name} #{leaf_id}") != 1
            or "explorer-2: CycleSuperGraph decode fusion" not in ref_brief_text
        ):
            raise AssertionError(
                "Adopted frontier node, reused marker, or live focus missing from report/brief."
            )

        # Verify direct strongest-node `#0` continuation from a `retired` `valid`-measured node whose
        # live checkout was already reclaimed into `workspace.patch` (zero `#0` re-measurement).
        from forersi.workflow_runtimes.experiment_report import MetricTarget
        from forersi.workflow_runtimes.workspace_patches import (
            archive_retired_workspace,
        )

        reclaimed_wt = session_dir / "workspaces" / "6-StrongestRetiredPatch"
        await asyncio.to_thread(
            subprocess.run,
            ["git", "-C", str(cached_repo), "worktree", "add", "-q", "--detach", str(reclaimed_wt)],
            check=True,
        )
        write_private_text(reclaimed_wt / "patch_only_opt.py", "PATCH_RECONSTRUCTED = True\n")
        reclaimed_id = src_pool.add(
            ExplorationItem(
                name="StrongestRetiredPatch",
                description="Strongest valid throughput node reclaimed into workspace.patch",
                parent_exploration_ids=["0"],
                code_workspace_path=str(reclaimed_wt),
                status="retired",
                experiment_result="succeeded",
                experiment_summary="1420 tok/s (+42%)",
                target_metrics=[
                    MetricTarget(
                        condition="c16",
                        metric="throughput",
                        unit="tok/s",
                        direction="higher",
                        expected_value=1450.0,
                    )
                ],
                measurements=src_pool.get("0").measurements[:1],
            ),
            task_revision_number=1,
        )
        reclaimed_patch = src_pool.item_file(
            reclaimed_id, "workspace.patch", name="StrongestRetiredPatch"
        )
        archive_retired_workspace(reclaimed_wt, reclaimed_patch)
        shutil.rmtree(reclaimed_wt)
        ref_wf.shared_cache.prune_worktrees()
        if reclaimed_wt.exists() or not reclaimed_patch.is_file():
            raise AssertionError(
                "Expected reclaimed retired workspace to leave only `workspace.patch`."
            )
        direct_runner = WorkflowRunner(
            inference_cls,
            WorkflowConfig(workflow_name="task-inference", references=(session_name,)),
            f"{session_name}-direct-root",
            output_dir,
            cache_dir=cache_dir,
        )
        direct_wf = direct_runner.workflow
        direct_wf.task.publish_task(ref_task_sub)
        direct_plan = plan_reference_adoption(
            ReferenceAdoptionSubmission(
                nodes=[ReferenceNodeSelection(session=session_name, exploration_id=reclaimed_id)],
                rationale="Start directly from strongest verified prior node without re-running #0.",
            ),
            workflow=direct_wf,
        )
        direct_committed = commit_reference_adoption(
            direct_plan,
            workflow=direct_wf,
            workgroup_name="explorers",
            explorer_name="explorer-1",
            checker_name="checker-1",
            checker_reason="Verified direct strongest-node #0 reconstruction from workspace.patch.",
        )
        direct_root = direct_wf.exploration_pool.get("0")
        direct_root_ws = Path(direct_root.code_workspace_path or "")
        git_dirty = await asyncio.to_thread(
            subprocess.run,
            ["git", "-C", str(direct_root_ws), "status", "--porcelain"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        if (
            direct_committed != ["0"]
            or direct_root.status != "mature"
            or direct_root.reused_from != f"{session_name} #{reclaimed_id}"
            or not direct_root.target_metrics
            or any(t.expected_value is not None for t in direct_root.target_metrics)
            or not (direct_root_ws / "patch_only_opt.py").is_file()
            or git_dirty.stdout.strip() != ""
        ):
            raise AssertionError(
                f"Direct strongest-node #0 reconstruction failed: root={direct_root!r}, dirty={git_dirty.stdout!r}"
            )
        shutil.rmtree(direct_wf.session_directory, ignore_errors=True)
        direct_wf.shared_cache.prune_worktrees()

        ref_runner.write_session_record(WorkflowState.STOPPED, None)
        ref_record_path = WorkflowRunner.session_record_path(output_dir, ref_session_name)
        ref_resumed = WorkflowRunner(
            inference_cls,
            WorkflowConfig(workflow_name="task-inference"),
            ref_session_name,
            output_dir,
            cache_dir=cache_dir,
            resume=True,
        )
        if ref_resumed.reference_sessions != ref_runner.reference_sessions:
            raise AssertionError(
                "Resumed WorkflowRunner did not reload persisted reference sessions."
            )
        if (
            ref_resumed.workflow.needs_target_profile_study()
            or ref_resumed.workflow.needs_runbook_study()
        ):
            raise AssertionError(
                "Same-session resume should not re-trigger reference study refresh."
            )
        if "--reference" not in WorkflowRunner.conflicting_new_session_options(
            ref_record_path,
            WorkflowConfig(workflow_name="task-inference", references=("other-session",)),
            {"--reference"},
        ):
            raise AssertionError(
                "Expected conflicting `--reference` detection on existing session."
            )
        ref_del_proc = await asyncio.to_thread(
            run_cli, ["delete", "--session", ref_session_name, "--output-dir", str(output_dir)]
        )
        if ref_del_proc.returncode != 0 or ref_session_dir.exists():
            raise AssertionError(
                f"`forersi delete` failed on {ref_session_name}: {ref_del_proc.stderr}"
            )

        list_proc = await asyncio.to_thread(run_cli, ["list", "--output-dir", str(output_dir)])
        if list_proc.returncode != 0 or session_name not in list_proc.stdout:
            raise AssertionError(f"`forersi list` missing {session_name}: {list_proc.stdout}")

        record_file = WorkflowRunner.session_record_path(output_dir, session_name)
        saved_record = json.loads(record_file.read_text(encoding="utf-8"))
        expected_reason = "Stopped by user request: Target speedup reached; user requested stop."
        if saved_record.get("stop_reason") != expected_reason or saved_record.get(
            "cache_dir"
        ) != str(cache_dir.resolve()):
            raise AssertionError(f"Unexpected persisted session record: {saved_record!r}")

        # Verify detach/inactive teardown keeps `RUNNING` sessions alive while stopping unattached
        # stopped/standby terminal servers automatically.
        from forersi.sessions.manager import stop_inactive_session
        from forersi.utils.process import process_create_time
        from forersi.utils.terminal import terminal_attached_clients

        self_proc = psutil.Process()
        self_ctime = process_create_time(self_proc)
        if sys.platform == "darwin":
            import importlib

            psosx: Any = importlib.import_module("psutil._psosx")
            orig_boot = float(psosx.INIT_BOOT_TIME)
            psosx.INIT_BOOT_TIME = orig_boot - 3600.0
            try:
                if (
                    process_create_time(psutil.Process(self_proc.pid)) != self_ctime
                    or WorkflowRunner.observe_workflow_state(
                        WorkflowState.RUNNING, self_proc.pid, self_ctime
                    )
                    != WorkflowState.RUNNING
                ):
                    raise AssertionError(
                        "Expected `process_create_time` and `observe_workflow_state` to remain "
                        "invariant across macOS `kern.boottime` NTP/sleep adjustments."
                    )
            finally:
                psosx.INIT_BOOT_TIME = orig_boot
        write_private_text(
            record_file,
            json.dumps(
                {
                    **saved_record,
                    "state": "running",
                    "pid": self_proc.pid,
                    "process_created_at": self_ctime,
                }
            )
            + "\n",
        )
        if await stop_inactive_session(session_name, output_dir) or (
            await terminal_attached_clients(session_name) != 0
        ):
            raise AssertionError(
                "Expected `stop_inactive_session` to leave an active `RUNNING` session untouched."
            )
        write_private_text(record_file, json.dumps(saved_record) + "\n")
        if not await stop_inactive_session(session_name, output_dir):
            raise AssertionError(
                "Expected `stop_inactive_session` to stop an unattached non-running session."
            )
        stop_deadline = time.monotonic() + 5.0
        while await terminal_attached_clients(session_name) is not None:
            if time.monotonic() >= stop_deadline:
                raise AssertionError(
                    "Expected unattached stopped session's `forersi-terminal` server to exit."
                )
            await asyncio.sleep(0.05)

        # Simulate a dead host PID in `runtime/workflow.json` and verify `forersi stop` reconciles it.
        write_private_text(
            record_file,
            json.dumps(
                {**saved_record, "state": "running", "pid": 99999999, "process_created_at": 1.0}
            )
            + "\n",
        )
        stop_proc = await asyncio.to_thread(
            run_cli, ["stop", "--session", session_name, "--output-dir", str(output_dir)]
        )
        reconciled = json.loads(record_file.read_text(encoding="utf-8"))
        if stop_proc.returncode != 0 or reconciled.get("state") != WorkflowState.STOPPED:
            raise AssertionError(
                f"`forersi stop` failed to reconcile interrupted host: {stop_proc.stderr}"
            )

        cached_repo = cache_dir.resolve() / "repos" / "demo-engine"
        readonly_pack = (
            session_dir / "workspaces" / "2-Batch Coalescer" / ".git-pack-sim" / "pack.idx"
        )
        write_private_text(readonly_pack, "idx\n")
        readonly_pack.chmod(0o444)
        readonly_pack.parent.chmod(0o555)
        delete_proc = await asyncio.to_thread(
            run_cli, ["delete", "--session", session_name, "--output-dir", str(output_dir)]
        )
        if (
            delete_proc.returncode != 0
            or session_dir.exists()
            or session_name in read_session_bindings()
        ):
            raise AssertionError(
                f"`forersi delete` left residual session state: {delete_proc.stderr}"
            )
        from forersi.agent_runtimes.antigravity.record_file import is_link_or_junction

        descendant_sub_id = "00000000-0000-0000-0000-000000000099"
        agy_cleanup_store = Path.home() / ".gemini" / "antigravity-cli"
        if (
            (agy_cleanup_store / "conversations" / f"{descendant_sub_id}.pb").exists()
            or (agy_cleanup_store / "conversations" / f"{descendant_sub_id}.db").exists()
            or (agy_cleanup_store / "brain" / descendant_sub_id).exists()
            or is_link_or_junction(agy_cleanup_store / "brain" / descendant_sub_id)
        ):
            raise AssertionError(
                "`forersi delete` did not clean up descendant `agy` subagent storage."
            )
        if not cached_repo.is_dir():
            raise AssertionError("`forersi delete` must preserve reusable assets in `--cache-dir`.")
        wt_list = (
            await asyncio.to_thread(
                subprocess.run,
                ["git", "-C", str(cached_repo), "worktree", "list", "--porcelain"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
        ).stdout
        if str(session_dir) in wt_list or session_dir.resolve().as_posix() in wt_list:
            raise AssertionError(
                f"`forersi delete` did not prune cached repo worktrees:\n{wt_list}"
            )

        # Verify orphaned `WorkflowRunner` hosts self-stop without resurrecting deleted directories.
        from forersi.workflow_runtimes.task import Task

        abandon_entered = asyncio.Event()

        class AbandonCheckWorkflow(BaseWorkflow):
            workflow_name = "abandon-check"

            def __init__(
                self,
                config: WorkflowConfig,
                session_directory: Path,
                *,
                cache_directory: Path | None = None,
            ) -> None:
                super().__init__(config, session_directory, cache_directory=cache_directory)
                self.task = Task(self.session_directory)

            async def run_workflow(self, workspace_id: str) -> WorkflowState | None:
                self.task.publish_task(ref_task_sub)
                abandon_entered.set()
                await asyncio.sleep(30.0)
                return WorkflowState.COMPLETED

            async def close_workflow(self) -> None:
                self.task.close_submissions()

        abandon_name = "abandon-session"
        abandon_dir = WorkflowRunner.session_directory(output_dir, abandon_name)
        abandon_runner = WorkflowRunner(
            AbandonCheckWorkflow,
            WorkflowConfig(workflow_name="abandon-check"),
            abandon_name,
            output_dir,
            cache_dir=cache_dir,
        )
        abandon_task = asyncio.create_task(abandon_runner.run(""))
        await asyncio.wait_for(abandon_entered.wait(), timeout=5.0)
        shutil.rmtree(abandon_dir)
        await asyncio.wait_for(abandon_task, timeout=5.0)
        if abandon_dir.exists() or not abandon_runner.workflow.storage_abandoned:
            raise AssertionError(
                "Expected orphaned `WorkflowRunner` to exit without recreating its deleted session directory."
            )

        # Verify detached `forersi-terminal` servers self-exit without recreating `session.json`
        # if their session socket (or socket directory on Unix) is unlinked externally.
        orphan_term_name = "orphan-sock-check"
        await run_terminal(["server", "start"], orphan_term_name, capture_output=True)
        orphan_state_dir = user_state_dir() / "sessions" / orphan_term_name
        orphan_sock = orphan_state_dir / "herdr.sock"
        if not orphan_sock.exists():
            raise AssertionError("Expected `orphan-sock-check` socket before unlinking.")
        if os.name == "nt":
            orphan_sock.unlink()
        else:
            shutil.rmtree(orphan_state_dir)
        deadline = time.monotonic() + 8.0
        while find_sandbox_processes(os.environ.get(SANDBOX_ID_ENV, ""), needle="forersi-terminal"):
            if time.monotonic() >= deadline:
                raise AssertionError(
                    "Detached `forersi-terminal server` did not self-exit after its socket was removed."
                )
            await asyncio.sleep(0.15)
        if (orphan_state_dir / "session.json").exists() or (
            os.name != "nt" and orphan_state_dir.exists()
        ):
            raise AssertionError(
                "Unlinked `forersi-terminal` server recreated its deleted session state on shutdown."
            )
        shutil.rmtree(orphan_state_dir, ignore_errors=True)
    finally:
        if session_dir.exists() or session_name in read_session_bindings():
            await asyncio.to_thread(
                run_cli, ["delete", "--session", session_name, "--output-dir", str(output_dir)]
            )
        with suppress(Exception):
            await run_terminal(["session", "stop", "--", session_name], capture_output=True)
        with suppress(Exception):
            await run_terminal(["session", "delete", "--", session_name], capture_output=True)


async def verify_dormant_pane_and_persistent_ipc(
    session_name: str,
    workspace_id: str,
    tmp_root: Path,
) -> None:
    """Verify persistent socket RPCs and zero-PTY `dormant -> live -> dormant` pane transitions."""
    from forersi.utils.terminal import (
        call_terminal_rpc,
        ensure_terminal_pane,
        run_terminal,
    )

    dormant_key = "forersi.agent/explorers/explorer-9"
    dormant_pane = await ensure_terminal_pane(
        session_name,
        key=dormant_key,
        working_directory=tmp_root,
        workspace_id=workspace_id,
        label="explorers/explorer-9",
        tokens={"forersi_group": "explorers", "forersi_state": "sleeping"},
        dormant=True,
        dormant_text="\x1b[1;36mexplorers/explorer-9\x1b[0m\n\nSaved turn summary\n",
    )
    if os.name != "nt":
        read_res = await call_terminal_rpc(
            session_name,
            "pane.read",
            {"pane_id": dormant_pane["pane_id"], "source": "recent", "strip_ansi": True},
        )
        if read_res is None or "Saved turn summary" not in str(
            read_res.get("read", {}).get("text")
        ):
            raise AssertionError(
                f"Expected dormant pane.read to return transcript, got: {read_res}"
            )

    # Activate live runtime in place on the exact same `pane_id` and `terminal_id`, including a
    # `start_new_session=True` grandchild on POSIX to verify full process-tree pane teardown.
    setsid_pid_file = tmp_root / "setsid_grandchild.pid"
    setsid_pid_file.unlink(missing_ok=True)
    pane_script = (
        "import os, signal, subprocess, sys, time, pathlib\n"
        "if os.name != 'nt':\n"
        "    child = subprocess.Popen(\n"
        "        [sys.executable, '-c', 'import signal, time; signal.signal(signal.SIGHUP, signal.SIG_IGN); time.sleep(30)'],\n"
        "        start_new_session=True,\n"
        "    )\n"
        f"    pathlib.Path({str(setsid_pid_file)!r}).write_text(str(child.pid), encoding='utf-8')\n"
        "print('LIVE_OK', flush=True)\n"
        "time.sleep(30)\n"
    )
    live_pane = await ensure_terminal_pane(
        session_name,
        key=dormant_key,
        working_directory=tmp_root,
        workspace_id=workspace_id,
        label="explorers/explorer-9",
        command=[sys.executable, "-c", pane_script],
        tokens={"forersi_group": "explorers", "forersi_state": "running"},
        dormant=False,
    )
    if (
        live_pane["pane_id"] != dormant_pane["pane_id"]
        or live_pane["terminal_id"] != dormant_pane["terminal_id"]
    ):
        raise AssertionError(
            f"Expected in-place dormant->live activation to preserve IDs: {dormant_pane} vs {live_pane}"
        )
    setsid_grandchild_pid: int | None = None
    if os.name != "nt":
        pid_deadline = time.monotonic() + 5.0
        while not setsid_pid_file.is_file():
            if time.monotonic() >= pid_deadline:
                raise AssertionError(
                    "Timed out waiting for live pane `setsid` grandchild to start."
                )
            await asyncio.sleep(0.05)
        setsid_grandchild_pid = int(setsid_pid_file.read_text(encoding="utf-8").strip())

    # Suspend back to zero-PTY dormant mode in place while preserving `pane_id` and `terminal_id`.
    suspended_pane = await ensure_terminal_pane(
        session_name,
        key=dormant_key,
        working_directory=tmp_root,
        workspace_id=workspace_id,
        label="explorers/explorer-9",
        tokens={"forersi_group": "explorers", "forersi_state": "sleeping"},
        dormant=True,
        dormant_text="\x1b[1;36mexplorers/explorer-9\x1b[0m\n\nUpdated dormant summary\n",
    )
    if (
        suspended_pane["pane_id"] != dormant_pane["pane_id"]
        or suspended_pane["terminal_id"] != dormant_pane["terminal_id"]
    ):
        raise AssertionError("Expected live->dormant suspension to preserve pane and terminal IDs.")
    if setsid_grandchild_pid is not None:
        reap_deadline = time.monotonic() + 3.0
        while psutil.pid_exists(setsid_grandchild_pid):
            with suppress(psutil.Error):
                if psutil.Process(setsid_grandchild_pid).status() == psutil.STATUS_ZOMBIE:
                    break
            if time.monotonic() >= reap_deadline:
                with suppress(OSError):
                    os.kill(setsid_grandchild_pid, 9)
                raise AssertionError(
                    f"Pane teardown leaked `setsid` grandchild PID {setsid_grandchild_pid}."
                )
            await asyncio.sleep(0.05)

    if sys.platform == "darwin":
        import signal as host_signal

        from forersi.agent_runtimes.antigravity.native_status import stage_agy_script
        from forersi.utils.paths import write_private_text

        reaper_pid_file = tmp_root / "agy_reaper_child.pid"
        reaper_pid_file.unlink(missing_ok=True)
        dummy_agy = tmp_root / "dummy_agy.py"
        write_private_text(
            dummy_agy,
            f"#!{sys.executable}\n"
            "import os, pathlib, signal, time\n"
            "signal.signal(signal.SIGHUP, signal.SIG_IGN)\n"
            f"pathlib.Path({str(reaper_pid_file)!r}).write_text(str(os.getpid()), encoding='utf-8')\n"
            "time.sleep(30)\n",
        )
        dummy_agy.chmod(0o755)
        launcher_proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-I",
            "-S",
            str(stage_agy_script("agy_launch.py")),
            "",
            str(dummy_agy),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            pid_deadline = time.monotonic() + 5.0
            while not reaper_pid_file.is_file():
                if time.monotonic() >= pid_deadline:
                    raise AssertionError("Timed out waiting for `agy_launch.py` child to start.")
                await asyncio.sleep(0.05)
            detached_agy_pid = int(reaper_pid_file.read_text(encoding="utf-8").strip())
            os.kill(launcher_proc.pid, host_signal.SIGKILL)
            await asyncio.wait_for(launcher_proc.wait(), timeout=3.0)
            reap_deadline = time.monotonic() + 3.5
            while psutil.pid_exists(detached_agy_pid):
                if time.monotonic() >= reap_deadline:
                    with suppress(OSError):
                        os.kill(detached_agy_pid, host_signal.SIGKILL)
                    raise AssertionError(
                        f"`agy_launch.py` SIGKILL leaked orphan child PID {detached_agy_pid}."
                    )
                await asyncio.sleep(0.05)
        finally:
            if launcher_proc.returncode is None:
                launcher_proc.kill()
                await launcher_proc.wait()
    if os.name != "nt":
        snap_res = await call_terminal_rpc(session_name, "session.snapshot")
        if snap_res is None or snap_res.get("snapshot", {}).get("attached_clients", 0) != 0:
            raise AssertionError(f"Expected `attached_clients=0` in headless test: {snap_res}")
    await run_terminal(
        ["pane", "remove", "--key", dormant_key, "--terminal-id", suspended_pane["terminal_id"]],
        session_name,
        capture_output=True,
    )

    # Verify turn-permit retention across active turns, in-place `suspend_if_idle`, viewer-detach
    # eviction, and monotonic usage + storage cleanup across `reset_conversation()`.
    from forersi.agent_runtimes.claude_code.runtime import ClaudeCodeAgentRuntime
    from forersi.agent_runtimes.pane_activation import get_pane_activation_manager
    from forersi.agent_runtimes.pi.runtime import PiAgentRuntime
    from forersi.agent_runtimes.tool_mcp import ToolMcpHost
    from forersi.agent_runtimes.usage import collect_session_usage
    from forersi.config import AgentConfig
    from forersi.utils.terminal import terminal_command

    rt_session_dir = tmp_root / session_name
    mcp_host = ToolMcpHost()
    async with mcp_host.serve():
        pi_rt = PiAgentRuntime(
            AgentConfig(harness="pi", model="openai/gpt-5.4"),
            rt_session_dir,
            workgroup_name="explorers",
            agent_name="explorer-8",
            tool_mcp_host=mcp_host,
        )
        claude_rt = ClaudeCodeAgentRuntime(
            AgentConfig(harness="claude", model="claude-sonnet-4-6"),
            rt_session_dir,
            workgroup_name="checkers",
            agent_name="checker-8",
            tool_mcp_host=mcp_host,
        )
        try:
            manager = get_pane_activation_manager(session_name)
            standby_entry_rt = PiAgentRuntime(
                AgentConfig(harness="pi", model="openai/gpt-5.4"),
                rt_session_dir,
                workgroup_name="global",
                agent_name="coordinator-standby",
                tool_mcp_host=mcp_host,
            )
            await standby_entry_rt.start(
                workspace_id,
                initial_state="paused",
                is_entry=True,
                focus_pane=False,
                dormant=True,
                system_prompt="Standby Coordinator",
            )
            if (
                not standby_entry_rt.dormant
                or standby_entry_rt.has_live_pane_process()
                or standby_entry_rt.terminal_id is None
                or standby_entry_rt.pane_id is None
                or manager.runtimes_by_pane.get(standby_entry_rt.pane_id) is not standby_entry_rt
            ):
                raise AssertionError(
                    "Expected standby entry runtime (`dormant=True`) to mount and register zero-PTY dormant pane."
                )
            standby_tid = standby_entry_rt.terminal_id
            await standby_entry_rt.close(fast=True)
            await run_terminal(
                [
                    "pane",
                    "remove",
                    "--key",
                    standby_entry_rt.pane_key,
                    "--terminal-id",
                    standby_tid,
                ],
                session_name,
                capture_output=True,
            )

            await pi_rt.start(
                workspace_id, initial_state="sleeping", is_entry=False, system_prompt="Role"
            )
            if not pi_rt.dormant or pi_rt.pane_id is None or pi_rt.terminal_id is None:
                raise AssertionError(
                    "Expected non-entry `PiAgentRuntime.start` to mount zero-PTY dormant pane."
                )
            initial_pane_id, initial_terminal_id = pi_rt.pane_id, pi_rt.terminal_id

            live_sub_pane = await ensure_terminal_pane(
                session_name,
                key=pi_rt.pane_key,
                working_directory=tmp_root,
                workspace_id=workspace_id,
                label="explorers/explorer-8",
                command=[sys.executable, "-c", "import time; time.sleep(30)"],
                tokens={"forersi_group": "explorers", "forersi_state": "running"},
                dormant=False,
            )
            pi_rt.dormant = False
            pi_rt.pane_id, pi_rt.terminal_id = (
                live_sub_pane["pane_id"],
                live_sub_pane["terminal_id"],
            )
            await pi_rt.ensure_turn_ready()
            if pi_rt not in manager.turn_permit_holders or len(manager.turn_permit_holders) != 1:
                raise AssertionError(
                    "Expected `ensure_turn_ready` to retain turn-process permit until settle."
                )

            if os.name != "nt":
                import select

                from forersi.ui.tui.tui_runner import sanitized_terminal_env

                master_fd, client_proc = spawn_unix_pty(
                    terminal_command(["client", "--forersi"], session_name),
                    env={**sanitized_terminal_env(), "TERM": "xterm-256color"},
                    dimensions=(30, 100),
                )
                try:
                    attach_deadline = time.monotonic() + 5.0
                    while time.monotonic() < attach_deadline:
                        with suppress(OSError):
                            while client_proc.poll() is None:
                                rlist, _, _ = select.select([master_fd], [], [], 0)
                                if not rlist:
                                    break
                                if not os.read(master_fd, 65536):
                                    break
                        snap = await call_terminal_rpc(session_name, "session.snapshot")
                        if snap and snap.get("snapshot", {}).get("attached_clients", 0) >= 1:
                            break
                        await asyncio.sleep(0.05)
                    await manager.refresh_snapshot_views()
                    if manager.attached_clients < 1:
                        raise AssertionError(
                            "Expected `attached_clients >= 1` while terminal client is attached."
                        )
                finally:
                    close_unix_pty(master_fd, client_proc)
                detach_deadline = time.monotonic() + 5.0
                while manager.attached_clients != 0 and time.monotonic() < detach_deadline:
                    await asyncio.sleep(0.05)
                if manager.attached_clients != 0:
                    raise AssertionError(
                        "Expected viewer detach to notify `PaneActivationManager` (`attached_clients=0`)."
                    )

            await pi_rt.publish_agent_state_to_pane("sleeping")
            suspend_deadline = time.monotonic() + 5.0
            while not pi_rt.dormant and time.monotonic() < suspend_deadline:
                await asyncio.sleep(0.05)
            if (
                not pi_rt.dormant
                or pi_rt.pane_id != initial_pane_id
                or pi_rt.terminal_id != initial_terminal_id
                or pi_rt in manager.turn_permit_holders
                or manager.runtimes_by_pane.get(initial_pane_id) is not pi_rt
            ):
                raise AssertionError(
                    "Expected post-turn `suspend_if_idle` to preserve `pane_id`/`terminal_id` and release permit."
                )

            # Verify `reset_conversation()` preserves monotonic usage, resets active prompt tokens,
            # and cleans archived Claude symlinks.
            from forersi.agent_runtimes.usage import latest_member_prompt_tokens

            pi_rt.record_file.write_text(
                json.dumps({"type": "session", "id": "pi-old-id"})
                + "\n"
                + json.dumps(
                    {
                        "id": "e1",
                        "message": {
                            "role": "assistant",
                            "model": "gpt-5.4",
                            "provider": "openai",
                            "usage": {
                                "input": 1000,
                                "output": 200,
                                "cacheRead": 0,
                                "cacheWrite": 0,
                            },
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            if latest_member_prompt_tokens(rt_session_dir, "explorers", "explorer-8", "pi") != 1000:
                raise AssertionError("Expected active Pi prompt token count of 1000 before reset.")
            if not await pi_rt.reset_conversation():
                raise AssertionError(
                    "Expected `PiAgentRuntime.reset_conversation` to archive `session.jsonl`."
                )
            if latest_member_prompt_tokens(rt_session_dir, "explorers", "explorer-8", "pi") != 0:
                raise AssertionError("Expected active Pi prompt token count to reset to 0.")
            pi_rt.record_file.write_text(
                json.dumps({"type": "session", "id": "pi-new-id"})
                + "\n"
                + json.dumps(
                    {
                        "id": "e2",
                        "message": {
                            "role": "assistant",
                            "model": "gpt-5.4",
                            "provider": "openai",
                            "content": [
                                {"type": "text", "text": "Continuous explorer implementation log"}
                            ],
                            "usage": {"input": 700, "output": 100, "cacheRead": 0, "cacheWrite": 0},
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            if not pi_rt.has_saved_conversation() or not PiAgentRuntime.has_saved_member(
                rt_session_dir, "explorers", "explorer-8"
            ):
                raise AssertionError(
                    "Expected continuous Pi member to report `has_saved_conversation=True` and `has_saved_member=True`."
                )
            from forersi.agent_runtimes.saved_transcript import (
                discover_saved_members,
                render_saved_member_transcript,
            )

            if ("explorers", "explorer-8") not in discover_saved_members(rt_session_dir) or (
                "Continuous explorer implementation log"
                not in render_saved_member_transcript(rt_session_dir, "explorers", "explorer-8")
            ):
                raise AssertionError(
                    "Expected `discover_saved_members` and `render_saved_member_transcript` to surface active `session.jsonl`."
                )
            if latest_member_prompt_tokens(rt_session_dir, "explorers", "explorer-8", "pi") != 700:
                raise AssertionError("Expected active continuous Pi prompt tokens (700).")
            from forersi.utils.terminal import ensure_terminal_pane

            long_dormant = "\x1b[1;36mexplorers/explorer-8\x1b[0m\n\n" + "".join(
                f"scroll-line-{i:03d}\n" for i in range(60)
            )
            await ensure_terminal_pane(
                pi_rt.terminal_session_name,
                key=pi_rt.pane_key,
                working_directory=tmp_root,
                workspace_id=workspace_id,
                label="explorers/explorer-8",
                dormant=True,
                dormant_text=long_dormant,
            )
            assert pi_rt.pane_id is not None
            if os.name != "nt":
                scroll_res = await call_terminal_rpc(
                    pi_rt.terminal_session_name,
                    "pane.scroll",
                    {"pane_id": pi_rt.pane_id, "offset_from_bottom": 12},
                )
                scroll_info = (scroll_res or {}).get("pane", {}).get("scroll")
                if not isinstance(scroll_info, dict) or scroll_info.get("offset_from_bottom") != 12:
                    raise AssertionError(
                        f"Expected `pane.scroll` on dormant pane to return offset_from_bottom=12, got: {scroll_res}"
                    )

            await claude_rt.start(
                workspace_id, initial_state="sleeping", is_entry=False, system_prompt="Checker"
            )
            old_claude_id = claude_rt.native_session_id()
            assert old_claude_id is not None
            old_session_json = json.loads(
                claude_rt.get_agent_file_path(".session").read_text(encoding="utf-8")
            )
            old_owned_jsonl = (
                claude_rt.harness_directory
                / "projects"
                / "agents"
                / claude_rt.get_agent_file_path("").name
                / f"{old_claude_id}.jsonl"
            )
            old_owned_jsonl.parent.mkdir(parents=True, exist_ok=True)
            old_owned_jsonl.write_text(
                json.dumps(
                    {
                        "message": {
                            "id": "cm1",
                            "role": "assistant",
                            "model": "claude-sonnet-4-6",
                            "usage": {"input_tokens": 800, "output_tokens": 150},
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            ext_link_dir = tmp_root / "claude-ext-links"
            ext_link_dir.mkdir(parents=True, exist_ok=True)
            ext_link = ext_link_dir / f"{old_claude_id}.jsonl"
            if os.name != "nt":
                ext_link.symlink_to(old_owned_jsonl)
                old_session_json["transcript_link"] = str(ext_link)
                claude_rt.get_agent_file_path(".session").write_text(
                    json.dumps(old_session_json), encoding="utf-8"
                )
            if (
                latest_member_prompt_tokens(rt_session_dir, "checkers", "checker-8", "claude")
                != 800
            ):
                raise AssertionError(
                    "Expected active Claude prompt token count of 800 before reset."
                )
            if not await claude_rt.reset_conversation():
                raise AssertionError(
                    "Expected `ClaudeCodeAgentRuntime.reset_conversation` to archive `.session`."
                )
            if latest_member_prompt_tokens(rt_session_dir, "checkers", "checker-8", "claude") != 0:
                raise AssertionError("Expected active Claude prompt token count to reset to 0.")
            new_claude_id = claude_rt.native_session_id()
            if not new_claude_id or new_claude_id == old_claude_id:
                raise AssertionError("Expected fresh Claude UUID after `reset_conversation()`.")

            summary = collect_session_usage(rt_session_dir)
            by_member = {(m.workgroup, m.agent): m.usage.total_tokens for m in summary.members}
            if (
                by_member.get(("explorers", "explorer-8")) != 2000
                or by_member.get(("checkers", "checker-8")) != 950
            ):
                raise AssertionError(
                    f"Expected monotonic usage across archived/stashed conversations, got: {by_member}"
                )
            stashed_scope_id = "00000000-0000-0000-0000-000000000959"
            stashed_owned_jsonl = old_owned_jsonl.parent / f"{stashed_scope_id}.jsonl"
            stashed_owned_jsonl.write_text(
                '{"message":{"role":"assistant","content":"stashed"}}\n', encoding="utf-8"
            )
            stashed_ext_link = ext_link_dir / f"{stashed_scope_id}.jsonl"
            if os.name != "nt":
                stashed_ext_link.symlink_to(stashed_owned_jsonl)
                claude_rt.get_agent_file_path(".scope-node-9.session").write_text(
                    json.dumps(
                        {
                            "id": stashed_scope_id,
                            "native_profile": old_session_json["native_profile"],
                            "transcript_link": str(stashed_ext_link),
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )
            await ClaudeCodeAgentRuntime.remove_workflow_storage(rt_session_dir)
            if os.name != "nt" and (ext_link.is_symlink() or stashed_ext_link.is_symlink()):
                raise AssertionError(
                    "Expected `ClaudeCodeAgentRuntime.remove_workflow_storage` to unlink both archived and stashed `.scope-*` symlinks."
                )

            # Verify PTY-less headless turns for `ClaudeCodeAgentRuntime` (40 concurrent turns > PTY cap)
            # and `PiAgentRuntime` (`--mode rpc` IPC socket), plus post-turn dormant suspension.
            headless_bin = tmp_root / "headless-shims"
            headless_bin.mkdir(parents=True, exist_ok=True)
            claude_hl_py = headless_bin / "claude_hl.py"
            claude_hl_py.write_text(
                "import json, os, sys, time\n"
                "from pathlib import Path\n"
                "sys.stdin.reconfigure(encoding='utf-8', errors='replace')\n"
                "sys.stdout.reconfigure(encoding='utf-8', errors='replace')\n"
                "args = sys.argv[1:]\n"
                "if args[:2] == ['auth', 'status']:\n"
                "    print(json.dumps({'loggedIn': True}))\n"
                "    raise SystemExit(0)\n"
                "prompt = sys.stdin.read().strip()\n"
                "sid = None\n"
                "for flag in ('--session-id', '--resume'):\n"
                "    if flag in args:\n"
                "        sid = args[args.index(flag) + 1]\n"
                "        break\n"
                "profile = Path(os.environ.get('CLAUDE_CONFIG_DIR') or (Path.home() / '.claude'))\n"
                "proj = profile / 'projects' / 'headless-test'\n"
                "proj.mkdir(parents=True, exist_ok=True)\n"
                "if sid:\n"
                "    tfile = proj / f'{sid}.jsonl'\n"
                "    with tfile.open('a', encoding='utf-8') as fh:\n"
                "        fh.write(json.dumps({'type': 'user', 'message': {'role': 'user', 'content': prompt}}) + '\\n')\n"
                "        fh.write(json.dumps({'type': 'assistant', 'message': {'id': f'm-{time.time_ns()}', 'role': 'assistant', 'model': 'claude-sonnet-4-6', 'content': [{'type': 'text', 'text': f'Headless reply: {prompt}'}], 'usage': {'input_tokens': 50, 'output_tokens': 10}}}) + '\\n')\n"
                "time.sleep(0.15)\n"
                "print(json.dumps({'type': 'system', 'subtype': 'init', 'model': 'claude-sonnet-4-6', 'session_id': sid}), flush=True)\n"
                "print(json.dumps({'type': 'assistant', 'message': {'model': 'claude-sonnet-4-6', 'content': [{'type': 'text', 'text': f'Headless reply: {prompt}'}]}}), flush=True)\n"
                "print(json.dumps({'type': 'result', 'subtype': 'success', 'is_error': False, 'result': f'Headless reply: {prompt}'}), flush=True)\n",
                encoding="utf-8",
            )
            pi_hl_py = headless_bin / "pi_hl.py"
            pi_hl_py.write_text(
                "import asyncio, json, os, sys\n"
                "from contextlib import suppress\n"
                "from pathlib import Path\n"
                "args = sys.argv[1:]\n"
                "if args[:2] == ['auth', 'check']:\n"
                "    print(json.dumps({'status': 'ready'}))\n"
                "    raise SystemExit(0)\n"
                "if '--list-models' in args:\n"
                "    print('openai/gpt-5.4')\n"
                "    raise SystemExit(0)\n"
                "if '--mode' not in args or args[args.index('--mode') + 1] != 'rpc':\n"
                "    raise SystemExit(2)\n"
                "tok = Path(args[args.index('--forersi-ipc-token-file') + 1]).read_text(encoding='utf-8').strip()\n"
                "rec = Path(args[args.index('--session') + 1]).resolve()\n"
                "rec.parent.mkdir(parents=True, exist_ok=True)\n"
                "if not rec.is_file():\n"
                "    rec.write_text(json.dumps({'type': 'session', 'id': 'pi-hl-sid'}) + '\\n', encoding='utf-8')\n"
                "sock = args[args.index('--forersi-ipc-socket') + 1] if '--forersi-ipc-socket' in args else None\n"
                "port = int(args[args.index('--forersi-ipc-port') + 1]) if '--forersi-ipc-port' in args else None\n"
                "seq = 0\n"
                "async def handle(reader, writer):\n"
                "    global seq\n"
                "    raw = await reader.readuntil(b'\\r\\n\\r\\n')\n"
                "    hdr = raw.decode('utf-8', errors='replace')\n"
                "    lines = hdr.splitlines()\n"
                "    method, path, _ = lines[0].split(' ', 2)\n"
                "    auth = ''\n"
                "    clen = 0\n"
                "    for ln in lines[1:]:\n"
                "        low = ln.lower()\n"
                "        if low.startswith('authorization:'):\n"
                "            auth = ln.split(':', 1)[1].strip()\n"
                "        elif low.startswith('content-length:'):\n"
                "            clen = int(ln.split(':', 1)[1].strip())\n"
                "    body = await reader.readexactly(clen) if clen else b''\n"
                "    if auth != f'Bearer {tok}':\n"
                "        writer.write(b'HTTP/1.1 403 Forbidden\\r\\nConnection: close\\r\\nContent-Length: 0\\r\\n\\r\\n')\n"
                "        await writer.drain()\n"
                "        writer.close()\n"
                "        with suppress(Exception):\n"
                "            await writer.wait_closed()\n"
                "        return\n"
                "    if method == 'GET' and path == '/state':\n"
                "        payload = json.dumps({'record_file': str(rec), 'session_id': 'pi-hl-sid'}).encode()\n"
                "        writer.write(b'HTTP/1.1 200 OK\\r\\nConnection: close\\r\\nContent-Type: application/json\\r\\nContent-Length: ' + str(len(payload)).encode() + b'\\r\\n\\r\\n' + payload)\n"
                "    elif method == 'POST' and path == '/message':\n"
                "        msg = json.loads(body)['message']\n"
                "        after = seq\n"
                "        with rec.open('a', encoding='utf-8') as fh:\n"
                "            fh.write(json.dumps({'id': f'p-{seq}', 'message': {'role': 'assistant', 'model': 'gpt-5.4', 'provider': 'openai', 'content': f'Pi headless: {msg}', 'usage': {'input': 40, 'output': 10, 'cacheRead': 0, 'cacheWrite': 0}}}) + '\\n')\n"
                "        seq += 1\n"
                "        payload = json.dumps({'after': after}).encode()\n"
                "        writer.write(b'HTTP/1.1 202 Accepted\\r\\nConnection: close\\r\\nContent-Type: application/json\\r\\nContent-Length: ' + str(len(payload)).encode() + b'\\r\\n\\r\\n' + payload)\n"
                "    elif method == 'GET' and path.startswith('/settled'):\n"
                "        payload = json.dumps({'settled_seq': seq, 'aborted': False}).encode()\n"
                "        writer.write(b'HTTP/1.1 200 OK\\r\\nConnection: close\\r\\nContent-Type: application/json\\r\\nContent-Length: ' + str(len(payload)).encode() + b'\\r\\n\\r\\n' + payload)\n"
                "    await writer.drain()\n"
                "    writer.close()\n"
                "    with suppress(Exception):\n"
                "        await writer.wait_closed()\n"
                "async def main():\n"
                "    srv = await (asyncio.start_unix_server(handle, path=sock) if sock else asyncio.start_server(handle, '127.0.0.1', port))\n"
                "    async with srv:\n"
                "        loop = asyncio.get_running_loop()\n"
                "        await loop.run_in_executor(None, sys.stdin.read)\n"
                "asyncio.run(main())\n",
                encoding="utf-8",
            )
            agy_hl_cid = "00000000-0000-0000-0000-000000000777"
            agy_hl_log = headless_bin / "agy_hl_calls.jsonl"
            agy_models_log = headless_bin / "agy_models_calls.jsonl"
            agy_signed_out_flag = headless_bin / "agy_signed_out.flag"
            agy_hl_py = headless_bin / "agy_hl.py"
            agy_hl_py.write_text(
                "import json, os, subprocess, sys\n"
                "from pathlib import Path\n"
                "args = sys.argv[1:]\n"
                f"signed_out = Path({str(agy_signed_out_flag)!r}).exists()\n"
                "if args == ['models']:\n"
                f"    with Path({str(agy_models_log)!r}).open('a', encoding='utf-8') as mf:\n"
                "        mf.write(json.dumps({'signed_in': not signed_out}) + '\\n')\n"
                "    if signed_out:\n"
                "        sys.stderr.write('Error: Please sign in to view available models.\\n')\n"
                "        raise SystemExit(1)\n"
                "    print('gemini-4-hydrogen-low\\tGemini 4 Hydrogen (Low)')\n"
                "    raise SystemExit(0)\n"
                "if signed_out:\n"
                f"    with Path({str(agy_hl_log)!r}).open('a', encoding='utf-8') as lf:\n"
                "        lf.write(json.dumps({'browser_popup_while_signed_out': True, 'args': args}) + '\\n')\n"
                "    sys.stderr.write('Error: Print mode: auth timed out\\n')\n"
                "    raise SystemExit(1)\n"
                "prompt = ''\n"
                "conv_arg = None\n"
                "for arg in args:\n"
                "    if arg.startswith('--print='):\n"
                "        prompt = arg.split('=', 1)[1]\n"
                "    elif arg.startswith('--conversation='):\n"
                "        conv_arg = arg.split('=', 1)[1]\n"
                "if '--output-format' not in args or args[args.index('--output-format') + 1] != 'stream-json':\n"
                "    raise SystemExit(2)\n"
                f"cid = conv_arg or {agy_hl_cid!r}\n"
                f"with Path({str(agy_hl_log)!r}).open('a', encoding='utf-8') as lf:\n"
                "    lf.write(json.dumps({'conv_arg': conv_arg, 'prompt': prompt}) + '\\n')\n"
                "add_dirs = [args[i + 1] for i, a in enumerate(args[:-1]) if a == '--add-dir']\n"
                "ws_dir = Path(add_dirs[-1])\n"
                "hooks = json.loads((ws_dir / '.agents' / 'hooks.json').read_text(encoding='utf-8'))['forersi']\n"
                "hook_cmd = hooks['PreInvocation'][0]['command']\n"
                "shell_argv = ['cmd', '/c', hook_cmd] if os.name == 'nt' else ['sh', '-c', hook_cmd]\n"
                "pre0 = json.loads(subprocess.run(shell_argv, input=json.dumps({'hookEventName': 'PreInvocation', 'conversationId': cid, 'invocationNum': 0}), text=True, encoding='utf-8', capture_output=True, check=True).stdout or '{}')\n"
                "deny_ask = json.loads(subprocess.run(shell_argv, input=json.dumps({'hookEventName': 'PreToolUse', 'conversationId': cid, 'toolCall': {'name': 'ask_permission'}}), text=True, encoding='utf-8', capture_output=True, check=True).stdout)\n"
                "if deny_ask.get('decision') != 'deny':\n"
                "    raise SystemExit(3)\n"
                "injected_steps = pre0.get('injectSteps')\n"
                "stop_reply = None\n"
                "if 'BG_WAIT_HOLD' in prompt:\n"
                "    import time as _t\n"
                "    print(json.dumps({'event': 'init', 'conversation_id': cid, 'init': {'model': 'gemini-4-hydrogen-low'}}), flush=True)\n"
                "    print(json.dumps({'event': 'step_update', 'step_update': {'conversation_id': cid, 'step_index': 7, 'state': 'ACTIVE', 'step_type': 'tool', 'tool_name': 'run_command'}}), flush=True)\n"
                "    subprocess.run(shell_argv, input=json.dumps({'hookEventName': 'Stop', 'conversationId': cid, 'terminationReason': 'NO_TOOL_CALL', 'fullyIdle': False}), text=True, encoding='utf-8', capture_output=True, check=True)\n"
                "    _t.sleep(30.0)\n"
                "    raise SystemExit(0)\n"
                "if 'STEER_HOLD' in prompt:\n"
                "    print(json.dumps({'event': 'init', 'conversation_id': cid, 'init': {'model': 'gemini-4-hydrogen-low'}}), flush=True)\n"
                "    import time as _t\n"
                "    for _ in range(40):\n"
                "        if injected_steps:\n"
                "            break\n"
                "        _t.sleep(0.05)\n"
                "        pre1 = json.loads(subprocess.run(shell_argv, input=json.dumps({'hookEventName': 'PreInvocation', 'conversationId': cid, 'invocationNum': 1}), text=True, encoding='utf-8', capture_output=True, check=True).stdout or '{}')\n"
                "        if pre1.get('injectSteps'):\n"
                "            injected_steps = pre1['injectSteps']\n"
                "            break\n"
                "store = Path.home() / '.gemini' / 'antigravity-cli'\n"
                "(store / 'conversations').mkdir(parents=True, exist_ok=True)\n"
                "(store / 'conversations' / f'{cid}.db').write_bytes(b'headless-agy')\n"
                "tp = store / 'brain' / cid / '.system_generated' / 'logs' / 'transcript.jsonl'\n"
                "tp.parent.mkdir(parents=True, exist_ok=True)\n"
                "with tp.open('a', encoding='utf-8') as fh:\n"
                "    fh.write(json.dumps({'type': 'USER_INPUT', 'content': f'<USER_REQUEST>{prompt}</USER_REQUEST>'}) + '\\n')\n"
                "    fh.write(json.dumps({'type': 'PLANNER_RESPONSE', 'step_index': 1, 'created_at': f't-{prompt}', 'model': 'gemini-4-hydrogen-low', 'input_tokens': 60, 'output_tokens': 15, 'content': f'Agy headless: {prompt}'}) + '\\n')\n"
                "if 'STEER_HOLD' not in prompt:\n"
                "    print(json.dumps({'event': 'init', 'conversation_id': cid, 'init': {'model': 'gemini-4-hydrogen-low'}}), flush=True)\n"
                "print(json.dumps({'event': 'step_update', 'step_update': {'conversation_id': cid, 'step_index': 1, 'state': 'DONE', 'step_type': 'agent_response'}}), flush=True)\n"
                "stop_reply = json.loads(subprocess.run(shell_argv, input=json.dumps({'hookEventName': 'Stop', 'conversationId': cid, 'terminationReason': 'NO_TOOL_CALL', 'fullyIdle': True}), text=True, encoding='utf-8', capture_output=True, check=True).stdout or '{}')\n"
                "if 'STEER_HOLD' in prompt:\n"
                f"    with Path({str(agy_hl_log)!r}).open('a', encoding='utf-8') as lf:\n"
                "        lf.write(json.dumps({'hook_steer_observed': True, 'injected_steps': injected_steps, 'stop_reply': stop_reply}) + '\\n')\n"
                "print(json.dumps({'event': 'result', 'result': {'conversation_id': cid, 'status': 'SUCCESS', 'response': f'Agy headless: {prompt}'}}), flush=True)\n",
                encoding="utf-8",
            )
            if os.name == "nt":
                claude_hl_exe = headless_bin / "claude.cmd"
                claude_hl_exe.write_text(
                    f'@"{sys.executable}" "{claude_hl_py}" %*\r\n', encoding="utf-8"
                )
                pi_hl_exe = headless_bin / "pi.cmd"
                pi_hl_exe.write_text(f'@"{sys.executable}" "{pi_hl_py}" %*\r\n', encoding="utf-8")
                agy_hl_exe = headless_bin / "agy.cmd"
                agy_hl_exe.write_text(f'@"{sys.executable}" "{agy_hl_py}" %*\r\n', encoding="utf-8")
            else:
                claude_hl_exe = headless_bin / "claude"
                claude_hl_exe.write_text(
                    f"#!{sys.executable}\n" + claude_hl_py.read_text(encoding="utf-8"),
                    encoding="utf-8",
                )
                claude_hl_exe.chmod(0o755)
                pi_hl_exe = headless_bin / "pi"
                pi_hl_exe.write_text(
                    f"#!{sys.executable}\n" + pi_hl_py.read_text(encoding="utf-8"), encoding="utf-8"
                )
                pi_hl_exe.chmod(0o755)
                agy_hl_exe = headless_bin / "agy"
                agy_hl_exe.write_text(
                    f"#!{sys.executable}\n" + agy_hl_py.read_text(encoding="utf-8"),
                    encoding="utf-8",
                )
                agy_hl_exe.chmod(0o755)

            from forersi.agent_runtimes.antigravity.runtime import (
                AntigravityAgentRuntime,
            )

            prev_claude_env = os.environ.get("FORERSI_CLAUDE_EXECUTABLE")
            prev_path_env = os.environ.get("PATH", "")
            orig_pty_sem = manager.turn_process_semaphore
            # Tighten PTY semaphore to 2 permits to prove 36 concurrent headless turns never touch PTY permits.
            manager.turn_process_semaphore = asyncio.Semaphore(2)
            hl_claude_runtimes: list[ClaudeCodeAgentRuntime] = []
            hl_pi_rt = PiAgentRuntime(
                AgentConfig(harness="pi", model="openai/gpt-5.4"),
                rt_session_dir,
                workgroup_name="workgroup-hl-pi",
                agent_name="explorer-hl-pi",
                tool_mcp_host=mcp_host,
            )
            hl_agy_rt = AntigravityAgentRuntime(
                AgentConfig(harness="agy", model="gemini-4-hydrogen", effort="low"),
                rt_session_dir,
                workgroup_name="workgroup-hl-agy",
                agent_name="explorer-hl-agy",
                tool_mcp_host=mcp_host,
            )
            try:
                os.environ["FORERSI_CLAUDE_EXECUTABLE"] = str(claude_hl_exe)
                os.environ["PATH"] = f"{headless_bin}{os.pathsep}{prev_path_env}"

                observed_hl_tps: list[Path] = []
                hl_agy_rt.on_model_selection_changed = lambda: observed_hl_tps.extend(
                    hl_agy_rt.conversation_files()
                )
                await hl_agy_rt.start(
                    workspace_id, initial_state="sleeping", is_entry=False, system_prompt="AgyHL"
                )
                await hl_agy_rt.send_message("Turn 1 headless Agy", mode="queue")
                if (
                    not hl_agy_rt.headless_active
                    or hl_agy_rt in manager.turn_permit_holders
                    or hl_agy_rt not in manager.headless_permit_holders
                ):
                    raise AssertionError(
                        "Expected `AntigravityAgentRuntime` background turn to run headlessly without PTY permit."
                    )
                await hl_agy_rt.wait_for_settle()
                turn1_files = hl_agy_rt.conversation_files()
                if (
                    not turn1_files
                    or not turn1_files[0].is_relative_to(rt_session_dir.resolve())
                    or not observed_hl_tps
                    or observed_hl_tps[-1] != turn1_files[0]
                ):
                    raise AssertionError(
                        f"Expected headless `agy` turn settle to migrate `transcript.jsonl` into `{rt_session_dir}` "
                        f"before notifying state publishers, got files={turn1_files}, published={observed_hl_tps}"
                    )
                await hl_agy_rt.send_message("Turn 2 headless Agy STEER_HOLD", mode="queue")
                steer_deadline = time.monotonic() + 5.0
                while hl_agy_rt.headless_process is None and time.monotonic() < steer_deadline:
                    await asyncio.sleep(0.02)
                await hl_agy_rt.send_message(
                    "Urgent Watchdog steer: bank milestone now", mode="steer"
                )
                await hl_agy_rt.wait_for_settle()
                raw_agy_entries = [
                    json.loads(line)
                    for line in agy_hl_log.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                agy_calls = [entry for entry in raw_agy_entries if "conv_arg" in entry]
                steer_obs = [entry for entry in raw_agy_entries if entry.get("hook_steer_observed")]
                if (
                    len(agy_calls) != 2
                    or agy_calls[0]["conv_arg"] is not None
                    or agy_calls[1]["conv_arg"] != agy_hl_cid
                    or hl_agy_rt.native_session_id() != agy_hl_cid
                    or not steer_obs
                    or steer_obs[0].get("injected_steps")
                    != [
                        {
                            "systemMessage": {
                                "systemMessage": "Urgent Watchdog steer: bank milestone now"
                            }
                        }
                    ]
                ):
                    raise AssertionError(
                        f"Expected 2-turn headless `agy` session continuity + in-turn `PreInvocation` steer injection, "
                        f"got calls={agy_calls}, steer_obs={steer_obs}"
                    )
                # Verify `Stop(fullyIdle=False)` with an `ACTIVE` backgrounded `run_command` step is
                # preempted immediately on `mode="steer"` rather than deadlocking behind `headless_in_flight_steps`.
                await hl_agy_rt.send_message("Turn 3 headless Agy BG_WAIT_HOLD", mode="queue")
                bg_deadline = time.monotonic() + 5.0
                while not hl_agy_rt.headless_awaiting_background and time.monotonic() < bg_deadline:
                    await asyncio.sleep(0.02)
                if not hl_agy_rt.headless_awaiting_background or hl_agy_rt.headless_in_flight_steps:
                    raise AssertionError(
                        "Expected `Stop(fullyIdle=False)` to arm `headless_awaiting_background` and clear foreground `headless_in_flight_steps`."
                    )
                await hl_agy_rt.send_message("Preempt wedged background command now", mode="steer")
                await asyncio.wait_for(hl_agy_rt.wait_for_settle(), timeout=5.0)
                post_bg_calls = [
                    json.loads(line)
                    for line in agy_hl_log.read_text(encoding="utf-8").splitlines()
                    if line.strip() and "conv_arg" in json.loads(line)
                ]
                if (
                    len(post_bg_calls) != 4
                    or post_bg_calls[3]["conv_arg"] != agy_hl_cid
                    or post_bg_calls[3]["prompt"] != "Preempt wedged background command now"
                ):
                    raise AssertionError(
                        f"Expected `Stop(fullyIdle=False)` steer preemption to launch follow-up turn immediately, got {post_bg_calls}"
                    )
                await hl_agy_rt.publish_agent_state_to_pane("sleeping")
                hl_agy_deadline = time.monotonic() + 5.0
                while not hl_agy_rt.dormant and time.monotonic() < hl_agy_deadline:
                    await asyncio.sleep(0.05)
                if not hl_agy_rt.dormant or not hl_agy_rt.conversation_files():
                    raise AssertionError(
                        "Expected headless `AntigravityAgentRuntime` to persist `transcript.jsonl` and suspend dormant."
                    )

                from forersi.agent_runtimes.antigravity import (
                    auth_gate as agy_auth_gate,
                )
                from forersi.agent_runtimes.antigravity.acp import check_auth_method

                if await check_auth_method(agy_hl_exe, os.environ, method_id="gemini-api-key"):
                    raise AssertionError(
                        "Expected mock `agy` without ACP server to fail `check_auth_method` cleanly without TypeError."
                    )

                orig_auth_poll = agy_auth_gate.AGY_AUTH_POLL_INTERVAL_SECONDS
                agy_auth_Peers: list[AntigravityAgentRuntime] = []
                try:
                    agy_auth_gate.AGY_AUTH_POLL_INTERVAL_SECONDS = 0.25
                    agy_signed_out_flag.write_text("signed-out\n", encoding="utf-8")
                    agy_auth_gate.invalidate_agy_headless_auth(agy_hl_exe)
                    agy_models_log.unlink(missing_ok=True)
                    calls_before_switch = len(post_bg_calls)

                    for peer_idx in range(5):
                        peer_rt = AntigravityAgentRuntime(
                            AgentConfig(harness="agy", model="gemini-4-hydrogen", effort="low"),
                            rt_session_dir,
                            workgroup_name=f"wg-agy-auth-{peer_idx}",
                            agent_name=f"explorer-agy-auth-{peer_idx}",
                            tool_mcp_host=mcp_host,
                        )
                        await peer_rt.start(
                            workspace_id,
                            initial_state="sleeping",
                            is_entry=False,
                            system_prompt="AgyAuthGate",
                        )
                        agy_auth_Peers.append(peer_rt)

                    gate_runtimes = [hl_agy_rt, *agy_auth_Peers]
                    auth_transitions: list[bool] = []
                    for rt_member in gate_runtimes:
                        rt_member.on_auth_required_changed = auth_transitions.append

                    from forersi.config import WorkflowConfig
                    from forersi.ui.tui.work_progress.agent_team_graph import (
                        build_agent_team_snapshot,
                    )
                    from forersi.workflows.task.default.workflow import TaskDefaultWorkflow

                    auth_wf_dir = tmp_root / "auth-indicator-session"
                    auth_wf = TaskDefaultWorkflow(WorkflowConfig(harness="agy"), auth_wf_dir)
                    coord_cls = auth_wf.agent_roles["Coordinator"]
                    coord_member = coord_cls(
                        "coordinator",
                        auth_wf.workgroups.global_workgroup,
                        AgentConfig(harness="agy"),
                        workflow=auth_wf,
                    )
                    auth_wf.workgroups.global_workgroup.agents["coordinator"] = coord_member
                    hl_agy_rt.on_auth_required_changed = lambda req: (
                        auth_wf.set_harness_auth_required("agy", req)
                    )

                    async def run_gated_agy_turn(
                        idx: int, rt_member: AntigravityAgentRuntime
                    ) -> None:
                        await rt_member.send_message(
                            f"Post-switch account turn {idx}", mode="queue"
                        )
                        await rt_member.wait_for_settle()

                    async def simulate_external_account_relogin() -> None:
                        deadline_probe = time.monotonic() + 5.0
                        while time.monotonic() < deadline_probe:
                            if (
                                agy_models_log.is_file()
                                and agy_models_log.read_text(encoding="utf-8").strip()
                            ):
                                break
                            await asyncio.sleep(0.05)
                        deadline_badge = time.monotonic() + 2.0
                        while (
                            "agy" not in auth_wf.auth_required_harnesses
                            and time.monotonic() < deadline_badge
                        ):
                            await asyncio.sleep(0.02)
                        if auth_wf.effective_sidebar_state(coord_member) != "auth_required":
                            raise AssertionError(
                                "Expected Coordinator sidebar state to switch to `auth_required` while signed out."
                            )
                        raw_auth_states = json.loads(
                            (auth_wf.runtime_directory / "agent_states.json").read_text(
                                encoding="utf-8"
                            )
                        )
                        auth_team_snap = build_agent_team_snapshot(
                            raw_auth_states,
                            None,
                            items=(),
                            explorer_slots=None,
                            watchdog_review_count=0,
                        )
                        if (
                            auth_team_snap.auth_required_harnesses != ("agy",)
                            or auth_team_snap.members[0].state != "auth_required"
                        ):
                            raise AssertionError(
                                f"Expected `agent_states.json` to project Coordinator `auth_required`: {raw_auth_states}"
                            )
                        mid_calls = [
                            entry
                            for line in agy_hl_log.read_text(encoding="utf-8").splitlines()
                            if line.strip()
                            and not (entry := json.loads(line)).get("hook_steer_observed")
                        ]
                        if len(mid_calls) != calls_before_switch:
                            raise AssertionError(
                                f"Headless `agy --print` spawned while signed out: {mid_calls[calls_before_switch:]}"
                            )
                        await asyncio.sleep(0.2)
                        agy_signed_out_flag.unlink(missing_ok=True)

                    await asyncio.wait_for(
                        asyncio.gather(
                            simulate_external_account_relogin(),
                            *(run_gated_agy_turn(i, m) for i, m in enumerate(gate_runtimes)),
                        ),
                        timeout=20.0,
                    )
                    if (
                        auth_wf.auth_required_harnesses
                        or auth_wf.effective_sidebar_state(coord_member) != "ready"
                        or True not in auth_transitions
                        or auth_transitions[-1] is not False
                    ):
                        raise AssertionError(
                            f"Expected Coordinator `auth_required` to auto-clear after re-login: "
                            f"harnesses={auth_wf.auth_required_harnesses}, transitions={auth_transitions}"
                        )
                    post_switch_calls = [
                        entry
                        for line in agy_hl_log.read_text(encoding="utf-8").splitlines()
                        if line.strip()
                        and not (entry := json.loads(line)).get("hook_steer_observed")
                    ]
                    model_probes = [
                        json.loads(line)
                        for line in agy_models_log.read_text(encoding="utf-8").splitlines()
                        if line.strip()
                    ]
                    if (
                        any(
                            item.get("browser_popup_while_signed_out") for item in post_switch_calls
                        )
                        or len(post_switch_calls) != calls_before_switch + len(gate_runtimes)
                        or not any(not item["signed_in"] for item in model_probes)
                        or sum(1 for item in model_probes if item["signed_in"]) != 1
                    ):
                        raise AssertionError(
                            f"Singleflight `agy` auth gate invariant failed: calls={post_switch_calls}, probes={model_probes}"
                        )
                finally:
                    agy_auth_gate.AGY_AUTH_POLL_INTERVAL_SECONDS = orig_auth_poll
                    agy_signed_out_flag.unlink(missing_ok=True)
                    await asyncio.gather(
                        *(p.close(fast=True) for p in agy_auth_Peers), return_exceptions=True
                    )

                await hl_pi_rt.start(
                    workspace_id, initial_state="sleeping", is_entry=False, system_prompt="PiHL"
                )
                await hl_pi_rt.send_message("Run headless Pi probe", mode="queue")
                if (
                    not hl_pi_rt.headless_active
                    or hl_pi_rt in manager.turn_permit_holders
                    or hl_pi_rt not in manager.headless_permit_holders
                ):
                    raise AssertionError(
                        "Expected `PiAgentRuntime` background turn to run headlessly without PTY permit."
                    )
                await hl_pi_rt.wait_for_settle()
                await hl_pi_rt.publish_agent_state_to_pane("sleeping")
                hl_pi_deadline = time.monotonic() + 5.0
                while not hl_pi_rt.dormant and time.monotonic() < hl_pi_deadline:
                    await asyncio.sleep(0.05)
                if not hl_pi_rt.dormant or not hl_pi_rt.conversation_files():
                    raise AssertionError(
                        "Expected headless `PiAgentRuntime` to persist `session.jsonl` and suspend dormant."
                    )

                for idx in range(36):
                    rt_item = ClaudeCodeAgentRuntime(
                        AgentConfig(harness="claude", model="claude-sonnet-4-6"),
                        rt_session_dir,
                        workgroup_name=f"wg-hl-{idx}",
                        agent_name=f"explorer-hl-{idx}",
                        tool_mcp_host=mcp_host,
                    )
                    await rt_item.start(
                        workspace_id,
                        initial_state="sleeping",
                        is_entry=False,
                        system_prompt="ClaudeHL",
                    )
                    hl_claude_runtimes.append(rt_item)

                async def run_one_hl_turn(idx: int, rt_item: ClaudeCodeAgentRuntime) -> None:
                    await rt_item.send_message(f"Parallel headless prompt {idx}", mode="queue")
                    if not rt_item.headless_active or rt_item in manager.turn_permit_holders:
                        raise AssertionError(
                            "Headless Claude turn unexpectedly acquired a PTY turn permit."
                        )
                    await rt_item.wait_for_settle()
                    if not rt_item.conversation_files():
                        raise AssertionError(
                            f"Headless Claude runtime {idx} did not bind `<uuid>.jsonl` transcript."
                        )

                await asyncio.wait_for(
                    asyncio.gather(
                        *(run_one_hl_turn(i, r) for i, r in enumerate(hl_claude_runtimes))
                    ),
                    timeout=30.0,
                )
            finally:
                manager.turn_process_semaphore = orig_pty_sem
                if prev_claude_env is None:
                    os.environ.pop("FORERSI_CLAUDE_EXECUTABLE", None)
                else:
                    os.environ["FORERSI_CLAUDE_EXECUTABLE"] = prev_claude_env
                os.environ["PATH"] = prev_path_env
                await hl_agy_rt.close(fast=True)
                await hl_pi_rt.close(fast=True)
                await asyncio.gather(
                    *(r.close(fast=True) for r in hl_claude_runtimes), return_exceptions=True
                )
                await AntigravityAgentRuntime.remove_workflow_storage(rt_session_dir)
                await ClaudeCodeAgentRuntime.remove_workflow_storage(rt_session_dir)
                shutil.rmtree(hl_pi_rt.session_directory, ignore_errors=True)
        finally:
            await pi_rt.close(fast=True)
            await claude_rt.close(fast=True)
            shutil.rmtree(pi_rt.session_directory, ignore_errors=True)
            for cleanup_path in (
                pi_rt.get_agent_file_path(".instructions.md"),
                claude_rt.get_agent_file_path(".session"),
                claude_rt.get_agent_file_path(".history-sessions"),
                claude_rt.get_agent_file_path(".instructions.md"),
                claude_rt.harness_directory
                / "projects"
                / "agents"
                / claude_rt.get_agent_file_path("").name,
            ):
                if cleanup_path.is_dir():
                    shutil.rmtree(cleanup_path, ignore_errors=True)
                else:
                    cleanup_path.unlink(missing_ok=True)


def verify_cli_and_fault_contracts(*, expect_version: str | None) -> None:
    """Verify CLI version/validation, runtime entry points, and quota vs burst/network classification."""
    import forersi
    from forersi.agent_runtimes import AGENT_ENTRY_POINTS, get_agent_runtime_class
    from forersi.agent_runtimes.antigravity.runtime import resolve_agy_model_args
    from forersi.workflow_runtimes.base_agent import (
        AgentNonRetryableTurnError,
        AgentQuotaExhaustedError,
        AgentTransientTurnError,
        ExpectedToolCalls,
        StepToolCalls,
        build_step_retry_prompt,
        classify_turn_error,
        first_recoverable_fault,
    )
    from forersi.workflow_runtimes.loader import load_workflow_class

    dist_version = distribution("forersi").version
    version_proc = run_cli(["--version"])
    reported_version = version_proc.stdout.strip().removeprefix("forersi ").strip()
    if version_proc.returncode != 0 or reported_version != dist_version:
        raise AssertionError(
            f"`forersi --version` mismatch: {version_proc.stdout!r} vs {dist_version!r}"
        )
    scripts_dir = Path(sys.executable).parent
    expected_forersi = scripts_dir / ("forersi.exe" if os.name == "nt" else "forersi")
    resolved_forersi = shutil.which("forersi")
    if (
        resolved_forersi is None
        or not expected_forersi.is_file()
        or not os.path.samefile(resolved_forersi, expected_forersi)
    ):
        raise AssertionError(
            f"Clean-room PATH leaked external `forersi`: got {resolved_forersi!r}, expected {expected_forersi}"
        )
    expected_ruff = scripts_dir / ("ruff.exe" if os.name == "nt" else "ruff")
    resolved_ruff = shutil.which("ruff")
    if resolved_ruff is not None and (
        not expected_ruff.is_file() or not os.path.samefile(resolved_ruff, expected_ruff)
    ):
        raise AssertionError(
            f"Clean-room PATH leaked ambient `ruff` outside test environment: {resolved_ruff!r}"
        )
    for cli_name in ("forersi", "fore-rsi", "frsi"):
        exe_name = f"{cli_name}.exe" if os.name == "nt" else cli_name
        cli_path = scripts_dir / exe_name
        if not cli_path.is_file():
            raise AssertionError(f"Expected console script {cli_path} in Python environment.")
        bin_proc = subprocess.run(
            [str(cli_path), "--version"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if bin_proc.returncode != 0 or bin_proc.stdout.strip() != f"forersi {dist_version}":
            raise AssertionError(
                f"`{cli_name} --version` failed: {bin_proc.stdout!r} / {bin_proc.stderr!r}"
            )
        help_proc = subprocess.run(
            [str(cli_path), "--help"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if help_proc.returncode != 0 or "usage:" not in help_proc.stdout.lower():
            raise AssertionError(
                f"`{cli_name} --help` failed: {help_proc.stdout!r} / {help_proc.stderr!r}"
            )
    if expect_version is not None and reported_version != expect_version:
        raise AssertionError(f"Expected version {expect_version!r}, got {reported_version!r}")
    if run_cli(["list", "--task", "nonexistent.md"]).returncode != 2:
        raise AssertionError("Expected exit status 2 on conflicting CLI arguments.")
    if run_cli(["list", "--cache-dir", "unused-cache"]).returncode != 2:
        raise AssertionError("Expected exit status 2 when passing `--cache-dir` to `list`.")
    if run_cli(["list", "--reference", "prior-a"]).returncode != 2:
        raise AssertionError("Expected exit status 2 when passing `--reference` to `list`.")
    if run_cli(["resume", "--session", "prior-b", "--reference", "prior-a"]).returncode != 2:
        raise AssertionError("Expected exit status 2 when passing `--reference` to `resume`.")
    if run_cli(["run", "--session", "same", "--reference", "same"]).returncode != 2:
        raise AssertionError(
            "Expected exit status 2 when `--reference` points to `--session` itself."
        )
    if run_cli(["list", "--detach"]).returncode != 2:
        raise AssertionError("Expected exit status 2 when passing `--detach` to `list`.")
    if run_cli(["stop", "--detach", "--session", "prior-a"]).returncode != 2:
        raise AssertionError("Expected exit status 2 when passing `--detach` to `stop`.")
    if run_cli(["delete", "--detach", "--session", "prior-a"]).returncode != 2:
        raise AssertionError("Expected exit status 2 when passing `--detach` to `delete`.")

    from forersi.cli.parser import parse_args
    from forersi.utils.process import BACKGROUND_PROCESS_FLAGS, process_create_time

    expected_bg_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    if expected_bg_flags != BACKGROUND_PROCESS_FLAGS:
        raise AssertionError(f"Unexpected BACKGROUND_PROCESS_FLAGS: {BACKGROUND_PROCESS_FLAGS!r}")
    self_proc = psutil.Process(os.getpid())
    self_created = process_create_time(self_proc)
    if (
        not isinstance(self_created, float)
        or self_created <= 0.0
        or self_created != process_create_time(self_proc)
    ):
        raise AssertionError(f"Unexpected process_create_time result: {self_created!r}")

    parsed_multi = parse_args(["--session", "exp-v2", "--reference", "s1", "s2"])
    parsed_repeat = parse_args(["--session", "exp-v2", "--reference", "s1", "--reference", "s2"])
    parsed_comma = parse_args(["--session", "exp-v2", "--reference", "s1,s2,s1"])
    if (
        parsed_multi.workflow.references != ("s1", "s2")
        or parsed_repeat.workflow.references != ("s1", "s2")
        or parsed_comma.workflow.references != ("s1", "s2")
    ):
        raise AssertionError(
            f"Unexpected `--reference` parsing results: {parsed_multi.workflow.references}, "
            f"{parsed_repeat.workflow.references}, {parsed_comma.workflow.references}"
        )

    parsed_detach_run = parse_args(
        ["run", "--detach", "--session", "child-run", "--workflow", "rsi-default"]
    )
    parsed_detach_res = parse_args(["resume", "--detach", "--session", "child-run"])
    if (
        not parsed_detach_run.detach
        or parsed_detach_run.workflow.workflow_name != "rsi-default"
        or not parsed_detach_res.detach
        or parsed_detach_res.session_action != "resume"
    ):
        raise AssertionError(
            f"Unexpected `--detach` / `rsi-default` parse result: {parsed_detach_run}, {parsed_detach_res}"
        )

    if load_workflow_class("task-default") is not forersi.TaskDefaultWorkflow:
        raise AssertionError("Failed to resolve built-in `TaskDefaultWorkflow`.")
    if load_workflow_class("task-inference") is not forersi.TaskInferenceWorkflow:
        raise AssertionError("Failed to resolve built-in `TaskInferenceWorkflow`.")
    if load_workflow_class("rsi-default") is not forersi.RsiDefaultWorkflow:
        raise AssertionError("Failed to resolve built-in `RsiDefaultWorkflow`.")
    if load_workflow_class("forersi-maintain") is not forersi.ForersiMaintainWorkflow:
        raise AssertionError("Failed to resolve built-in `ForersiMaintainWorkflow`.")
    if load_workflow_class("sidecar-checker") is not forersi.SidecarCheckerWorkflow:
        raise AssertionError("Failed to resolve built-in `SidecarCheckerWorkflow`.")
    if load_workflow_class("sidecar-watchdog") is not forersi.SidecarWatchdogWorkflow:
        raise AssertionError("Failed to resolve built-in `SidecarWatchdogWorkflow`.")
    if load_workflow_class("sidecar-knowledge") is not forersi.SidecarKnowledgeWorkflow:
        raise AssertionError("Failed to resolve built-in `SidecarKnowledgeWorkflow`.")
    verify_builtin_workflows_and_prompts()
    for harness_name in AGENT_ENTRY_POINTS:
        get_agent_runtime_class(harness_name)
    verify_windows_launcher_resolution()
    verify_atomic_replace_retry()

    quota_err, quota_delay = classify_turn_error(
        "explorers/explorer-1", RuntimeError("Error: credit balance is too low (HTTP 402)")
    )
    sub_quota_err, sub_quota_delay = classify_turn_error(
        "explorers/explorer-1",
        RuntimeError("Individual quota reached. Please upgrade your subscription"),
    )
    rpm_substring_err, _ = classify_turn_error(
        "explorers/explorer-1", RuntimeError("Quota exceeded while fetching build.rpm")
    )
    burst_err, burst_delay = classify_turn_error(
        "explorers/explorer-1", RuntimeError("429 quota exceeded: 60 requests/min")
    )
    port_err, port_delay = classify_turn_error(
        "explorers/explorer-1", ConnectionResetError("Connection reset on 127.0.0.1:42910")
    )
    cancel_err, cancel_delay = classify_turn_error(
        "global/coordinator", RuntimeError("Antigravity turn ended: USER_CANCELED.")
    )
    entity_404_err, entity_404_delay = classify_turn_error(
        "explorers/explorer-1",
        RuntimeError(
            "NOT_FOUND (code 404): Requested entity was not found.\n"
            "Error ID: b91bf29b-080c-430a-99ad-d34428c9c814-431"
        ),
    )
    bad_model_err, bad_model_delay = classify_turn_error(
        "explorers/explorer-1 (gemini-typo)",
        RuntimeError("models/gemini-typo is not found for API version v1beta"),
        model_verified=False,
    )
    verified_model_blip_err, _ = classify_turn_error(
        "explorers/explorer-1 (gemini-4-neon)",
        RuntimeError("models/gemini-4-neon is not found for API version v1beta"),
        model_verified=True,
    )
    missing_traj_err, missing_traj_delay = classify_turn_error(
        "explorers/explorer-1",
        RuntimeError("trajectory b91bf29b-080c-430a-99ad-d34428c9c814 not found"),
    )
    bad_key_err, bad_key_delay = classify_turn_error(
        "explorers/explorer-1",
        RuntimeError("Authentication error: API_KEY_INVALID"),
    )
    relogin_err, relogin_delay = classify_turn_error(
        "explorers/explorer-1",
        RuntimeError(
            "Antigravity headless turn failed: Print mode: auth timed out (please sign in)"
        ),
    )
    nested = ExceptionGroup("subflows", [quota_err])
    if (
        not isinstance(quota_err, AgentQuotaExhaustedError)
        or quota_delay != 0.0
        or not isinstance(sub_quota_err, AgentQuotaExhaustedError)
        or sub_quota_delay != 0.0
        or not isinstance(rpm_substring_err, AgentQuotaExhaustedError)
        or not isinstance(burst_err, AgentTransientTurnError)
        or burst_delay != 5.0
        or not isinstance(port_err, AgentTransientTurnError)
        or port_delay != 2.0
        or not isinstance(cancel_err, AgentNonRetryableTurnError)
        or cancel_delay != 0.0
        or not isinstance(entity_404_err, AgentTransientTurnError)
        or entity_404_delay != 5.0
        or not isinstance(bad_model_err, AgentNonRetryableTurnError)
        or bad_model_delay != 0.0
        or not isinstance(verified_model_blip_err, AgentTransientTurnError)
        or not isinstance(missing_traj_err, AgentNonRetryableTurnError)
        or missing_traj_delay != 0.0
        or not isinstance(bad_key_err, AgentQuotaExhaustedError)
        or bad_key_delay != 0.0
        or not isinstance(relogin_err, AgentTransientTurnError)
        or relogin_delay != 5.0
        or first_recoverable_fault(nested) is not quota_err
    ):
        raise AssertionError("Turn error classification failed quota vs 404/model/port invariants.")
    if resolve_agy_model_args("gemini-4-neon", "high") != ["--model", "gemini-4-neon-high"]:
        raise AssertionError(
            "Expected `gemini-4-neon` + `high` to resolve to `gemini-4-neon-high`."
        )
    from pydantic import TypeAdapter

    from forersi.workflow_runtimes.types import SingleLineText

    if (
        TypeAdapter(SingleLineText).validate_python("line 1\n  line\t2\r\nline 3")
        != "line 1 line 2 line 3"
    ):
        raise AssertionError(
            "Expected `SingleLineText` to collapse embedded line breaks into single spaces."
        )
    if os.name != "nt":
        from forersi.agent_runtimes.antigravity.native_status import stage_agy_script

        launcher_path = stage_agy_script("agy_launch.py")
        with tempfile.TemporaryDirectory(prefix="frsi-agy-pty-") as launch_tmp:
            probe_out = Path(launch_tmp) / "probe.json"
            pty_child_code = (
                "import json, os, signal, termios, time\n"
                "from pathlib import Path\n"
                "signal.signal(signal.SIGHUP, signal.SIG_IGN)\n"
                "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
                "try:\n"
                "    fd = os.open('/dev/tty', os.O_RDWR | os.O_NONBLOCK)\n"
                "    os.close(fd)\n"
                "    ctty_open = True\n"
                "except OSError:\n"
                "    ctty_open = False\n"
                "cflag = termios.tcgetattr(0)[2]\n"
                f"Path({str(probe_out)!r}).write_text(json.dumps({{\n"
                "    'pid': os.getpid(),\n"
                "    'sid': os.getsid(0),\n"
                "    'herdr_agent': os.environ.get('HERDR_AGENT'),\n"
                "    'clocal': bool(cflag & termios.CLOCAL),\n"
                "    'ctty_open': ctty_open,\n"
                "}), encoding='utf-8')\n"
                "time.sleep(30)\n"
            )
            launch_fd, launch_proc = spawn_unix_pty(
                [
                    sys.executable,
                    "-I",
                    "-S",
                    str(launcher_path),
                    "",
                    sys.executable,
                    "-I",
                    "-S",
                    "-c",
                    pty_child_code,
                ],
                env={**os.environ, "HERDR_AGENT": "agy"},
                dimensions=(24, 80),
            )
            try:
                deadline = time.monotonic() + 5.0
                while not probe_out.is_file() and time.monotonic() < deadline:
                    time.sleep(0.05)
                probe = json.loads(probe_out.read_text(encoding="utf-8"))
                if sys.platform == "darwin" and (
                    probe["herdr_agent"] is not None
                    or not probe["clocal"]
                    or probe["ctty_open"]
                    or probe["sid"] == launch_proc.pid
                ):
                    raise AssertionError(f"macOS `agy_launch.py` PTY isolation failed: {probe!r}")
            finally:
                close_unix_pty(launch_fd, launch_proc)
            if psutil.pid_exists(int(probe["pid"])):
                raise AssertionError("`close_unix_pty` leaked detached child process.")
    expected_step = ExpectedToolCalls(step="parse_task", tools=frozenset({"submit_task"}))
    sample_calls = StepToolCalls(
        expected_step, attempt_number=1, tool_errors=[("submit_task", "missing goals")]
    )
    nudge = build_step_retry_prompt(expected_step, sample_calls)
    if "missing goals" not in nudge or "Do not repeat" not in nudge:
        raise AssertionError(f"Unexpected default step retry prompt: {nudge!r}")


async def verify_agy_post_error_retry_state_machine() -> None:
    """Verify `AntigravityAgentRuntime` preserves `Stop` 404 errors and stays retry-dispatchable."""
    from forersi.agent_runtimes.antigravity.runtime import (
        SETTLED_COMPOSER_STATES,
        AntigravityAgentRuntime,
    )
    from forersi.agent_runtimes.tool_mcp import ToolMcpHost
    from forersi.config import AgentConfig

    with tempfile.TemporaryDirectory(prefix="frsi-agy-err-") as tmp:
        runtime = AntigravityAgentRuntime(
            AgentConfig(harness="agy", model="gemini-4-neon"),
            Path(tmp),
            workgroup_name="explorers",
            agent_name="explorer-1",
            tool_mcp_host=ToolMcpHost(),
        )
        runtime.terminal_id = "t1"
        runtime.status_ready = True
        runtime.mcp_ready = True
        runtime.workflow_turn_active = True
        runtime.active_turn = True
        runtime.pre_invocation_seen = True
        runtime.last_prompt_accepted = True

        # Simulate `status.json` posting `agent_state="error"` right before the `Stop` hook arrives.
        runtime.apply_status_snapshot({"agent_state": "error", "pending_input_count": 0})
        if not runtime.workflow_turn_active or runtime.failure is not None:
            raise AssertionError(
                "`agent_state='error'` must yield briefly to `Stop` hook when `PreInvocation` ran."
            )

        class FakeStopRequest:
            async def json(self) -> dict[str, object]:
                return {
                    "hookEventName": "Stop",
                    "terminationReason": "ERROR",
                    "error": "NOT_FOUND (code 404): Requested entity was not found.",
                }

        await runtime.on_turn_event(FakeStopRequest())  # type: ignore[arg-type]
        try:
            await runtime.wait_for_settle()
        except RuntimeError as exc:
            if "NOT_FOUND (code 404): Requested entity was not found." not in str(exc):
                raise AssertionError(f"Expected preserved 404 detail, got: {exc!r}") from exc
        else:
            raise AssertionError("Expected `wait_for_settle()` to raise the 404 turn error.")

        # After consuming `self.failure`, `agent_state` is still `"error"` on disk until the
        # retry prompt runs; `send_message` + `SETTLED_COMPOSER_STATES` must stay unblocked.
        await runtime.send_message("Continue after transient 404", mode="queue")
        if (
            runtime.agent_state not in SETTLED_COMPOSER_STATES
            or not runtime.queue
            or runtime.workflow_turn_active
            or runtime.active_turn
            or runtime.awaiting_turn_start
        ):
            raise AssertionError("Retry message remained blocked after `agent_state='error'`.")
        runtime.queue.clear()
        await runtime.wait_for_settle()

        # Verify `Stop(fullyIdle=False)` holds the workflow turn open across `idle` status frames
        # until the background task wakes `PreInvocation` and completes the required step tool.
        class JsonPayloadRequest:
            def __init__(self, body: dict[str, object]) -> None:
                self.body = body

            async def json(self) -> dict[str, object]:
                return self.body

        runtime.reset_step_completion()
        runtime.workflow_turn_active = True
        runtime.awaiting_turn_start = True
        await runtime.on_turn_event(
            JsonPayloadRequest({"hookEventName": "PreInvocation"})  # type: ignore[arg-type]
        )
        runtime.apply_status_snapshot({"agent_state": "working", "pending_input_count": 0})
        await runtime.on_turn_event(
            JsonPayloadRequest(  # type: ignore[arg-type]
                {"hookEventName": "Stop", "terminationReason": "NO_TOOL_CALL", "fullyIdle": False}
            )
        )
        runtime.apply_status_snapshot({"agent_state": "idle", "pending_input_count": 0})
        if not runtime.workflow_turn_active or not runtime.awaiting_background_tasks:
            raise AssertionError(
                "Expected `Stop(fullyIdle=False)` with unsubmitted step tools to wait for wakeup."
            )
        settle_task = asyncio.create_task(runtime.wait_for_settle())
        await asyncio.sleep(0.05)
        if settle_task.done():
            raise AssertionError(
                "`wait_for_settle()` settled prematurely while background task ran."
            )
        await runtime.on_turn_event(
            JsonPayloadRequest({"hookEventName": "PreInvocation"})  # type: ignore[arg-type]
        )
        if runtime.awaiting_background_tasks or not runtime.active_turn:
            raise AssertionError(
                "`PreInvocation` wakeup did not clear `awaiting_background_tasks`."
            )
        runtime.notify_step_completed()
        await runtime.on_turn_event(
            JsonPayloadRequest(  # type: ignore[arg-type]
                {"hookEventName": "Stop", "terminationReason": "NO_TOOL_CALL", "fullyIdle": False}
            )
        )
        await asyncio.wait_for(settle_task, timeout=2.0)

        # Verify an uncompleted background wait that exceeds its deadline raises a turn fault
        # (marking readiness false for `reconnect()`) rather than silently releasing the turn.
        runtime.reset_step_completion()
        runtime.status_ready = True
        runtime.mcp_ready = True
        runtime.workflow_turn_active = True
        await runtime.on_turn_event(
            JsonPayloadRequest({"hookEventName": "PreInvocation"})  # type: ignore[arg-type]
        )
        await runtime.on_turn_event(
            JsonPayloadRequest(  # type: ignore[arg-type]
                {"hookEventName": "Stop", "terminationReason": "NO_TOOL_CALL", "fullyIdle": False}
            )
        )
        runtime.background_wait_deadline = time.monotonic() - 1.0
        try:
            await runtime.wait_for_settle()
        except RuntimeError as exc:
            if "background task did not wake" not in str(exc):
                raise AssertionError(f"Unexpected background timeout error: {exc!r}") from exc
            if runtime.status_ready or runtime.mcp_ready or runtime.workflow_turn_active:
                raise AssertionError(
                    "Expired background wait must clear readiness so `reconnect()` restarts the pane."
                ) from exc
        else:
            raise AssertionError("Expected expired background wait to raise `RuntimeError`.")

        # Verify `has_active_foreground_work()` & `interrupt_completed_turn()` never send `esc`
        # during an active `"working"` post-submission invocation, and settle in memory once `idle`.
        runtime.reset_step_completion()
        runtime.status_ready = True
        runtime.mcp_ready = True
        runtime.terminal_id = "term-test-1"
        runtime.workflow_turn_active = True
        await runtime.on_turn_event(
            JsonPayloadRequest({"hookEventName": "PreInvocation"})  # type: ignore[arg-type]
        )
        runtime.apply_status_snapshot({"agent_state": "working", "pending_input_count": 0})
        runtime.notify_step_completed()
        if not runtime.has_active_foreground_work():
            raise AssertionError(
                "Expected `has_active_foreground_work()` during active `working` turn."
            )
        await runtime.interrupt_completed_turn()
        if runtime.completed_step_cancelled or not runtime.workflow_turn_active:
            raise AssertionError("`interrupt_completed_turn()` cancelled an active `working` turn.")
        runtime.active_turn = False
        runtime.pre_invocation_seen = False
        runtime.agent_state = "idle"
        await runtime.interrupt_completed_turn()
        if runtime.workflow_turn_active or runtime.completed_step_cancelled:
            raise AssertionError(
                "`interrupt_completed_turn()` did not settle idle completed turn in memory."
            )

        # Verify `remove_workflow_storage` cleans `.db`/`.db-wal`/`.pb`, `brain/<uuid>`,
        # `member-*.history-ids`, `checkpoint.json` `retired_records`, `conversation_summaries.db`,
        # and `mcp/frsi_*` while leaving unrelated conversations untouched.
        from forersi.utils.paths import write_private_text

        member_cid = str(uuid4())
        history_cid = str(uuid4())
        retired_cid = str(uuid4())
        keep_cid = str(uuid4())
        write_private_text(runtime.id_file, member_cid + "\n")
        write_private_text(runtime.id_file.with_suffix(".history-ids"), history_cid + "\n")
        write_private_text(runtime.harness_directory / "mcp-name", "frsi_testcleanup\n")
        agy_store = Path.home() / ".gemini" / "antigravity-cli"
        conv_dir = agy_store / "conversations"
        conv_dir.mkdir(parents=True, exist_ok=True)
        (agy_store / "mcp" / "frsi_testcleanup").mkdir(parents=True, exist_ok=True)
        for cid in (member_cid, history_cid, retired_cid, keep_cid):
            write_private_text(conv_dir / f"{cid}.db", "sqlite-stub")
            write_private_text(conv_dir / f"{cid}.db-wal", "wal-stub")
            write_private_text(
                agy_store / "brain" / cid / ".system_generated" / "logs" / "transcript.jsonl",
                "{}\n",
            )
        retired_transcript = (
            agy_store / "brain" / retired_cid / ".system_generated" / "logs" / "transcript.jsonl"
        )
        write_private_text(
            Path(tmp) / "runtime" / "workflow" / "checkpoint.json",
            json.dumps({"retired_records": {"explorers/explorer-1": [str(retired_transcript)]}}),
        )
        with closing(sqlite3.connect(agy_store / "conversation_summaries.db")) as conn, conn:
            conn.execute("CREATE TABLE conversation_summaries (conversation_id TEXT PRIMARY KEY)")
            conn.execute("CREATE TABLE conversations_fts (conversation_id TEXT)")
            conn.execute("CREATE TABLE conversation_parents (conversation_id TEXT, parent_id TEXT)")
            for cid in (member_cid, history_cid, retired_cid, keep_cid):
                conn.execute("INSERT INTO conversation_summaries VALUES (?)", (cid,))
                conn.execute("INSERT INTO conversations_fts VALUES (?)", (cid,))
            conn.execute(
                "INSERT INTO conversation_parents VALUES (?, ?)", (member_cid, history_cid)
            )

        await AntigravityAgentRuntime.remove_workflow_storage(Path(tmp))
        for removed_cid in (member_cid, history_cid, retired_cid):
            if (
                (conv_dir / f"{removed_cid}.db").exists()
                or (conv_dir / f"{removed_cid}.db-wal").exists()
                or (agy_store / "brain" / removed_cid).exists()
            ):
                raise AssertionError(f"`remove_workflow_storage` leaked files for {removed_cid}.")
        if (agy_store / "mcp" / "frsi_testcleanup").exists():
            raise AssertionError("`remove_workflow_storage` leaked `mcp/frsi_testcleanup`.")
        if (
            not (conv_dir / f"{keep_cid}.db").is_file()
            or not (agy_store / "brain" / keep_cid).is_dir()
        ):
            raise AssertionError("`remove_workflow_storage` touched an unrelated conversation.")
        with closing(sqlite3.connect(agy_store / "conversation_summaries.db")) as conn:
            remaining = [
                r[0] for r in conn.execute("SELECT conversation_id FROM conversation_summaries")
            ]
            if remaining != [keep_cid]:
                raise AssertionError(f"Unexpected remaining conversation summaries: {remaining!r}")


async def verify_submit_and_failure_reporting() -> None:
    """Verify `.md`-draft Explorer/Experimenter submissions, incompatible-session lifecycle, and `stop_reason`."""
    import forersi
    from forersi import WorkflowConfig
    from forersi.config import AgentConfig, Config
    from forersi.utils.paths import write_private_text
    from forersi.workflow_runtimes.base_agent import ExpectedToolCalls, StepToolCalls
    from forersi.workflow_runtimes.experiment_report import (
        ExperimentMetricResult,
        ExperimentReportSubmission,
        MetricTarget,
    )
    from forersi.workflow_runtimes.task import (
        AgentTeam,
        ExperimentResources,
        Resource,
        TaskConstraints,
        TaskSubmission,
    )
    from forersi.workflows.task.default.agents.explorer.agent import ExplorerAgent
    from forersi.workflows.task.default.agents.explorer.tools import (
        submit_exploration_item,
        submit_exploration_update,
        submit_next_action,
        switch_primary_parent,
    )
    from forersi.workflows.task.default.checkpoint import (
        ExplorerSlotCheckpoint,
        TaskDefaultWorkflowCheckpoint,
    )
    from forersi.workflows.task.default.subflows.exploration_subflow import (
        ExplorationSubflow,
    )

    with tempfile.TemporaryDirectory(prefix="frsi-submit-") as tmp:
        scratch = Path(tmp).resolve()
        wf = forersi.TaskDefaultWorkflow(
            WorkflowConfig(workflow_name="task-default"),
            scratch / "session",
            cache_directory=scratch / "cache",
        )
        wf.task.publish_task(
            TaskSubmission(
                goal="Test baseline registration",
                constraints=TaskConstraints(
                    common_constraints={},
                    resources=Resource(
                        deployment_resources={"gpu": "1xA100"},
                        experiment_resources=ExperimentResources(units={"gpu0": "A100-80GB"}),
                    ),
                    stop_conditions=[],
                    time_budget=None,
                ),
                agent_team=AgentTeam(roles={}, watchdog_interval_seconds=None, team_comments=[]),
                environment_variables={},
                task_comments=[],
            )
        )
        wg = await wf.workgroups.create(workspace_id="w1", workgroup_name="explorers")
        ex_agent = ExplorerAgent(
            "explorer-1", wg, AgentConfig(harness="pi", model="gpt-5.4"), workflow=wf
        )
        wg.agents[ex_agent.agent_name] = ex_agent
        baseline_checkout = wf.workspaces_directory / "0-baseline"
        write_private_text(baseline_checkout / "main.py", "print(1)\n")
        record_draft_path = scratch / "baseline-record.md"
        spec_draft_path = scratch / "baseline-spec.md"
        write_private_text(
            record_draft_path,
            "## Baseline\n\nClean checkout with unescaped \"quotes\" and ```python\nprint('ok')\n```.",
        )
        write_private_text(spec_draft_path, "Run baseline benchmark.")
        ex_agent.record_draft_path = record_draft_path
        ex_agent.spec_draft_path = spec_draft_path
        ex_agent.step_tool_calls = StepToolCalls(
            ExpectedToolCalls(
                step="prepare_baseline", tools=frozenset({"submit_exploration_item"})
            ),
            attempt_number=1,
        )
        submitted = await submit_exploration_item(
            name="Baseline",
            description="Unmodified reference",
            parent_exploration_ids=[],
            code_workspace_path=str(baseline_checkout),
            target_metrics=[
                MetricTarget(
                    condition="c16",
                    metric="output_throughput",
                    unit="tok/s",
                    direction="higher",
                )
            ],
            explorer=ex_agent,
        )
        saved = wf.exploration_pool.get(submitted["exploration_id"])
        if (
            saved is None
            or saved.workgroup_name != "explorers"
            or saved.explorer_name != "explorer-1"
            or saved.checker_name is not None
            or saved.experiment_spec != "Run baseline benchmark."
            or len(saved.target_metrics) != 1
        ):
            raise AssertionError(
                f"Expected `submit_exploration_item` to record workgroup/explorer/spec, got {saved}"
            )
        from forersi.workflow_runtimes.experiment_report import validate_local_evidence

        item0_dir = wf.exploration_pool.item_directory("0", saved.name)
        write_private_text(item0_dir / "artifacts" / "bench.json", "{}\n")
        long_note = "; " + ("metric_detail=" * 25)
        validate_local_evidence(
            f"artifacts/bench.json{long_note}",
            local_roots=(wf.session_directory,),
            relative_base=item0_dir,
        )
        try:
            validate_local_evidence(
                f"artifacts/missing.json{long_note}",
                local_roots=(wf.session_directory,),
                relative_base=item0_dir,
            )
            raise AssertionError("Expected `validate_local_evidence` to reject missing artifact.")
        except ValueError:
            pass

        # Verify incompatible saved sessions surface `incompatible` in `forersi list`, fail fast on
        # `resume` and `--reference` without booting terminal servers, and clean up via `forersi delete`.
        from forersi.sessions import bind_session_storage, resume_existing_workflow
        from forersi.sessions.manager import (
            read_session_bindings,
            resolve_session_storage,
            unbind_session_storage,
        )
        from forersi.ui.tui.tui_runner import TuiRunner
        from forersi.utils.paths import resolve_project_path
        from forersi.workflow_runtimes import WorkflowRunner

        # Verify relative `--output-dir` bindings canonicalize to absolute paths so `forersi --session`
        # and `forersi resume --session` work from any working directory (such as `~`).
        bind_session_storage("rel-path-sess", Path("outputs"))
        try:
            rel_bound = read_session_bindings().get("rel-path-sess")
            expected_abs = resolve_project_path(Path("outputs"))
            if rel_bound != expected_abs or not rel_bound.is_absolute():
                raise AssertionError(
                    f"Expected canonical absolute session binding {expected_abs!r}, got {rel_bound!r}"
                )
            prev_cwd = Path.cwd()
            try:
                os.chdir(scratch)
                if resolve_session_storage("rel-path-sess", None) != expected_abs:
                    raise AssertionError(
                        "Cross-directory `resolve_session_storage` returned wrong path."
                    )
            finally:
                os.chdir(prev_cwd)
        finally:
            unbind_session_storage("rel-path-sess", Path("outputs"))

        incompat_out = scratch / "incompat-outputs"
        incompat_dir = WorkflowRunner.session_directory(incompat_out, "incompat-sess")
        bind_session_storage("incompat-sess", incompat_out)
        write_private_text(
            WorkflowRunner.session_record_path(incompat_out, "incompat-sess"),
            json.dumps(
                {
                    "session_name": "incompat-sess",
                    "workflow_name": "task-default",
                    "state": "stopped",
                    "harness": "pi",
                    "cache_dir": str(scratch / "cache"),
                }
            )
            + "\n",
        )
        write_private_text(
            incompat_dir / "runtime" / "workflow" / "checkpoint.json",
            json.dumps({"checker_name": "checker-1"}) + "\n",
        )
        list_incompat = run_cli(["list", "--output-dir", str(incompat_out)])
        if list_incompat.returncode != 0 or "incompatible" not in list_incompat.stdout:
            raise AssertionError(
                f"Expected `forersi list` to report `incompatible`, got: {list_incompat.stdout!r}"
            )
        # `--reference` reads session stores (`ExplorationPool`, `Task`, `WatchdogReports`) without
        # loading `checkpoint.json`, so checkpoint-only upgrades remain referenceable while corrupted
        # stores or invalid harnesses are rejected.
        resolved_ckpt_diff = WorkflowRunner.resolve_reference_sessions(
            ("incompat-sess",), incompat_out
        )
        if len(resolved_ckpt_diff) != 1 or resolved_ckpt_diff[0].name != "incompat-sess":
            raise AssertionError(
                f"Expected `resolve_reference_sessions` to allow store-valid reference: {resolved_ckpt_diff}"
            )
        bind_session_storage("corrupt-ref", incompat_out)
        write_private_text(
            WorkflowRunner.session_record_path(incompat_out, "corrupt-ref"),
            json.dumps(
                {
                    "session_name": "corrupt-ref",
                    "workflow_name": "task-default",
                    "state": "stopped",
                    "harness": "invalid-harness",
                }
            )
            + "\n",
        )
        try:
            WorkflowRunner.resolve_reference_sessions(("corrupt-ref",), incompat_out)
            raise AssertionError(
                "Expected `resolve_reference_sessions` to reject invalid reference."
            )
        except ValueError:
            pass
        run_cli(["delete", "--session", "corrupt-ref", "--output-dir", str(incompat_out)])
        try:
            await resume_existing_workflow(
                Config(session="incompat-sess", session_action="resume", output_dir=incompat_out),
                TuiRunner("incompat-sess"),
                ["resume", "--session", "incompat-sess"],
                standby=False,
            )
            raise AssertionError(
                "Expected `resume_existing_workflow` to reject incompatible checkpoint."
            )
        except ValueError as err:
            if "checker_name" not in str(err):
                raise AssertionError(
                    f"Expected offending field in incompatible checkpoint error: {err}"
                ) from err
        del_incompat = run_cli(
            ["delete", "--session", "incompat-sess", "--output-dir", str(incompat_out)]
        )
        if del_incompat.returncode != 0 or incompat_dir.exists():
            raise AssertionError(
                f"Expected `forersi delete` to clean up incompatible session: {del_incompat.stderr!r}"
            )
        write_private_text(record_draft_path, "Refined baseline request.")
        write_private_text(spec_draft_path, "Measure c=16 output_throughput.")
        ex_agent.step_tool_calls = StepToolCalls(
            ExpectedToolCalls(step="exploration", tools=frozenset({"submit_exploration_update"})),
            attempt_number=1,
        )
        await submit_exploration_update(
            exploration_id="0",
            has_experiment=True,
            explorer=ex_agent,
        )
        report_md_path = wf.exploration_pool.item_file("0", "experiment_report.md", name="Baseline")
        write_private_text(
            report_md_path, "## Baseline Run\n\nVerified 1000 tok/s with clean teardown.\n"
        )
        parsed_report = ExperimentReportSubmission(
            exploration_id="0",
            experiment_commands=["python main.py"],
            estimated_seconds=15,
            experiment_summary="1000 tok/s",
            resources_released=True,
            measurements=[
                ExperimentMetricResult(
                    condition="c16",
                    metric="output_throughput",
                    unit="tok/s",
                    direction="higher",
                    status="valid",
                    value=1000.0,
                    evidence="main.py",
                )
            ],
        ).report_for("0", report_markdown_path=report_md_path)
        wf.exploration_pool.update(
            "0",
            experiment_result=parsed_report.text,
            experiment_summary=parsed_report.summary,
            measurements=parsed_report.measurements,
        )
        write_private_text(
            record_draft_path, "### Diagnostics\n\nBaseline c16 anchored at 1000 tok/s."
        )
        ex_agent.step_tool_calls = StepToolCalls(
            ExpectedToolCalls(step="conclude_exploration", tools=frozenset({"submit_next_action"})),
            attempt_number=1,
        )
        await submit_next_action(
            exploration_id="0",
            action="start_new_round",
            analysis_summary="Baseline #0 verified at 1000 tok/s.",
            adopted_conditions=["c16"],
            publish=True,
            explorer=ex_agent,
        )
        concluded = wf.exploration_pool.get("0")
        record_body = wf.exploration_pool.exploration_record_path("0", name="Baseline").read_text(
            encoding="utf-8"
        )
        if (
            concluded.adopted_conditions != ["c16"]
            or 'unescaped "quotes"' not in record_body
            or "Baseline c16 anchored at 1000 tok/s." not in record_body
        ):
            raise AssertionError(
                f"Expected `.md` draft flow to persist cleanly on #0, got {concluded}"
            )
        wf.exploration_pool.update("0", status="mature")

        # Verify unmeasured multi-stage `advance_experiment` progression on a single candidate node.
        from mcp.server.mcpserver.exceptions import ToolError

        assert wf.task.current_task is not None
        ex_agent.current_exploration_item_id = None
        write_private_text(record_draft_path, "## Proposal\n\nTwo-stage scheduler architecture.")
        ex_agent.step_tool_calls = StepToolCalls(
            ExpectedToolCalls(
                step="select_direction", tools=frozenset({"submit_exploration_item"})
            ),
            attempt_number=1,
        )
        cand = await submit_exploration_item(
            name="Staged Scheduler",
            description="- Bottleneck: dispatch\n- Idea: two-stage refactor\n- Test: slice then full",
            parent_exploration_ids=["0"],
            code_workspace_path=None,
            explorer=ex_agent,
        )
        cand_id = cand["exploration_id"]
        cand_ws = Path(cand["code_workspace_path"])
        cand_ws.mkdir(parents=True, exist_ok=True)
        (cand_ws / "scheduler.py").write_text("STAGE = 1\n", encoding="utf-8")
        wf.exploration_pool.update(cand_id, status="exploring")
        ex_agent.current_exploration_item_id = cand_id
        write_private_text(
            record_draft_path, "Completed Stage 1 scaffold; syntax & unit checks green."
        )
        ex_agent.step_tool_calls = StepToolCalls(
            ExpectedToolCalls(step="exploration", tools=frozenset({"submit_exploration_update"})),
            attempt_number=1,
        )
        await submit_exploration_update(
            exploration_id=cand_id,
            has_experiment=False,
            explorer=ex_agent,
        )
        rendered_conclude = wf.render_role_prompt(
            "explorer/conclude_exploration.j2",
            {
                "task_file": wf.task.current_task.revision_file_path,
                "feedback": None,
                "exploration_item": wf.exploration_pool.get(cand_id),
                "exploration_record_path": wf.exploration_pool.exploration_record_path(
                    cand_id, name="Staged Scheduler"
                ),
                "comparison_catalog": wf.exploration_pool.comparison_catalog(),
                "record_draft_path": record_draft_path,
                "tool": "submit_next_action",
            },
        )
        if (
            '"advance_experiment"' not in rendered_conclude
            or '"retry_experiment"' in rendered_conclude
        ):
            raise AssertionError(
                "Expected unmeasured conclude prompt to expose `advance_experiment` only."
            )
        ex_agent.step_tool_calls = StepToolCalls(
            ExpectedToolCalls(step="conclude_exploration", tools=frozenset({"submit_next_action"})),
            attempt_number=1,
        )
        try:
            await submit_next_action(
                exploration_id=cand_id,
                action="retry_experiment",
                analysis_summary="Should reject retry without report.",
                adopted_conditions=[],
                publish=False,
                explorer=ex_agent,
            )
            raise AssertionError("Expected `retry_experiment` without report to raise ToolError.")
        except ToolError:
            pass
        ex_agent.step_tool_calls = StepToolCalls(
            ExpectedToolCalls(step="conclude_exploration", tools=frozenset({"submit_next_action"})),
            attempt_number=1,
        )
        await submit_next_action(
            exploration_id=cand_id,
            action="advance_experiment",
            analysis_summary="Stage 1 scaffold ready; advance to Stage 2 benchmark.",
            adopted_conditions=[],
            publish=False,
            explorer=ex_agent,
        )
        stale_conclude_cp = TaskDefaultWorkflowCheckpoint(
            explorer_pool_slots=[
                ExplorerSlotCheckpoint(
                    explorer_name="explorer-1",
                    stage="conclude",
                    item_id=cand_id,
                    completed_stages=0,
                )
            ]
        )
        subflow_before = ExplorationSubflow(wf, "w1")
        subflow_before.restore_from_checkpoint(stale_conclude_cp)
        slot_before = subflow_before.slots.get("explorer-1")
        if slot_before is None or slot_before.stage != "conclude":
            raise AssertionError("Expected unadvanced conclude checkpoint to stay at `conclude`.")
        advanced = wf.exploration_pool.advance_experiment_stage(cand_id)
        subflow_after = ExplorationSubflow(wf, "w1")
        subflow_after.restore_from_checkpoint(stale_conclude_cp)
        slot_after = subflow_after.slots.get("explorer-1")
        if slot_after is None or slot_after.stage != "implement":
            raise AssertionError(
                "Expected stale conclude checkpoint after `advance_experiment_stage` to reconcile to `implement`."
            )
        wf.workgroups.workgroups_by_name["explorers"] = wg
        rendered_stage2_explore = wf.render_role_prompt(
            "explorer/exploration.j2",
            {
                "task_file": wf.task.current_task.revision_file_path,
                "feedback": None,
                "exploration_item": advanced,
                "exploration_record_path": wf.exploration_pool.exploration_record_path(
                    cand_id, name="Staged Scheduler"
                ),
                "ancestor_ids": ["0"],
                "shared_cache": wf.shared_cache,
                "comparison_catalog": wf.exploration_pool.comparison_catalog(),
                "record_draft_path": record_draft_path,
                "spec_draft_path": spec_draft_path,
                "tool": "submit_exploration_update",
            },
        )
        if (
            "Continue stage 2 on this node after completed stage(s)" not in rendered_stage2_explore
            or "Checker requested changes" in rendered_stage2_explore
        ):
            raise AssertionError(
                "Expected Stage 2 `exploration.j2` to render stage-continuation guidance."
            )
        ex_agent.current_exploration_item_id = "0"
        ex_agent.step_tool_calls = StepToolCalls(
            ExpectedToolCalls(step="conclude_exploration", tools=frozenset({"submit_next_action"})),
            attempt_number=1,
        )
        try:
            await submit_next_action(
                exploration_id="0",
                action="advance_experiment",
                analysis_summary="Baseline #0 must reject advance_experiment.",
                adopted_conditions=[],
                publish=False,
                explorer=ex_agent,
            )
            raise AssertionError("Expected baseline #0 to reject `advance_experiment`.")
        except ToolError:
            pass
        ex_agent.current_exploration_item_id = cand_id
        write_private_text(record_draft_path, "Stage 2 wired into hot path.")
        write_private_text(spec_draft_path, "Run 30s c16 reference slice.")
        ex_agent.step_tool_calls = StepToolCalls(
            ExpectedToolCalls(step="exploration", tools=frozenset({"submit_exploration_update"})),
            attempt_number=1,
        )
        await submit_exploration_update(
            exploration_id=cand_id,
            has_experiment=True,
            explorer=ex_agent,
        )
        cand_record = wf.exploration_pool.exploration_record_path(
            cand_id, name="Staged Scheduler"
        ).read_text(encoding="utf-8")
        if (
            advanced.prior_stage_durations != [0]
            or advanced.status != "exploring"
            or "**Archived stage 1 (unmeasured milestone) summary:** Stage 1 scaffold ready"
            not in cand_record
            or "## Stage 2 submission" not in cand_record
        ):
            raise AssertionError(f"Unexpected unmeasured multi-stage progression state: {advanced}")
        wf.exploration_pool.update(cand_id, status="retired")

        # Verify multi-parent primary-parent ordering, patch-base reconstruction, BFS ancestor
        # fallback, `switch_primary_parent` (with `target_metrics` sync, ancestor pruning, and
        # post-attempt guards), fallback prompt warning, and `frontier_brief.md` source tags.
        from forersi.reporting.frontier_brief import write_frontier_brief
        from forersi.workflow_runtimes.exploration_pool import (
            ExplorationItem,
            ExplorationPool,
        )
        from forersi.workflow_runtimes.workspace_patches import (
            archive_retired_workspace,
            provision_workspace_from_parent,
            reclaim_retired_workspaces,
        )
        from forersi.workflow_runtimes.workspace_provisioning import (
            provision_workspace_checkout,
        )
        from forersi.workflows.sidecar.checker.agents.verifier.agent import (
            resolve_parent_workspaces,
        )

        rev_num = wf.task.current_task.revision_number
        ws_a = wf.workspaces_directory / "branch-a"
        write_private_text(ws_a / "main.py", "print('A')\n")
        write_private_text(ws_a / "a_only.py", "A = 1\n")
        id_a = wf.exploration_pool.add(
            ExplorationItem(
                name="Branch A Core",
                description="Deep layout branch",
                parent_exploration_ids=["0"],
                code_workspace_path=str(ws_a),
                status="mature",
            ),
            task_revision_number=rev_num,
            record_entry="## Branch A\n",
        )
        ws_b = wf.workspaces_directory / "branch-b"
        write_private_text(ws_b / "main.py", "print('B')\n")
        write_private_text(ws_b / "b_only.py", "B = 2\n")
        id_b = wf.exploration_pool.add(
            ExplorationItem(
                name="Branch B Plugin",
                description="Localized plugin branch",
                parent_exploration_ids=["0"],
                code_workspace_path=str(ws_b),
                status="mature",
            ),
            task_revision_number=rev_num,
            record_entry="## Branch B\n",
        )
        ws_p = wf.workspaces_directory / "branch-p"
        write_private_text(ws_p / "main.py", "print(1)\n")
        write_private_text(ws_p / "p_only.py", "P = 4\n")
        id_p = wf.exploration_pool.add(
            ExplorationItem(
                name="Branch P Archived",
                description="Reclaimed branch with workspace.patch",
                parent_exploration_ids=["0"],
                code_workspace_path=str(ws_p),
                status="mature",
            ),
            task_revision_number=rev_num,
            record_entry="## Branch P\n",
        )
        archive_retired_workspace(
            ws_p,
            wf.exploration_pool.item_directory(id_p, "Branch P Archived") / "workspace.patch",
            base_checkout=baseline_checkout,
            base_parent_id="0",
        )
        shutil.rmtree(ws_p)
        id_ms = wf.exploration_pool.add(
            ExplorationItem(
                name="Shared Probe Milestone",
                description="Non-code milestone under Branch A",
                parent_exploration_ids=[id_a],
                code_workspace_path=None,
                status="mature",
            ),
            task_revision_number=rev_num,
            record_entry="## Milestone\n",
        )

        # Single-parent child of a non-code milestone resolves to nearest ancestor `id_a`, not `#0`.
        id_ms_child = wf.exploration_pool.add(
            ExplorationItem(
                name="Milestone Child",
                description="Inherits Branch A via milestone",
                parent_exploration_ids=[id_ms],
                status="exploring",
            ),
            task_revision_number=rev_num,
            record_entry="## Child\n",
            workspace_root=wf.workspaces_directory,
        )
        await subflow_after.ensure_candidate_workspace_provisioned(id_ms_child)
        ms_child = wf.exploration_pool.get(id_ms_child)
        if (
            ms_child.provisioned_from_parent_id != id_a
            or not (Path(ms_child.code_workspace_path or "") / "a_only.py").is_file()
        ):
            raise AssertionError(f"Expected milestone child to inherit #{id_a}, got {ms_child}")

        # Reject non-code milestone placed first ahead of a code-bearing parent in a merge.
        ex_agent.current_exploration_item_id = None
        ex_agent.required_parent_exploration_id = None
        write_private_text(record_draft_path, "## Merge\nCombine milestone + Branch A.\n")
        ex_agent.step_tool_calls = StepToolCalls(
            ExpectedToolCalls(
                step="select_direction", tools=frozenset({"submit_exploration_item"})
            ),
            attempt_number=1,
        )
        try:
            await submit_exploration_item(
                name="Invalid NonCode Primary",
                description="Must reject code-less primary ahead of code parent",
                parent_exploration_ids=[id_ms, id_a],
                code_workspace_path=None,
                explorer=ex_agent,
            )
            raise AssertionError("Expected non-code primary ahead of code parent to fail.")
        except ToolError:
            pass

        # Allow continuation parent `id_a` second when `id_b` is chosen first, provision from `id_b`,
        # then switch primary parent across live, patch-reconstructed, and ancestor bases.
        ex_agent.spec_draft_path = None
        ex_agent.required_parent_exploration_id = id_a
        write_private_text(record_draft_path, "## Merge A+B\nStart from B.\n")
        ex_agent.step_tool_calls = StepToolCalls(
            ExpectedToolCalls(
                step="select_direction", tools=frozenset({"submit_exploration_item"})
            ),
            attempt_number=1,
        )
        merge_sub = await submit_exploration_item(
            name="Merge Core And Plugin",
            description="Combine Branch A and Branch B",
            parent_exploration_ids=[id_b, id_a, id_b],
            code_workspace_path=None,
            target_metrics=[
                MetricTarget(
                    condition="c16",
                    metric="output_throughput",
                    unit="tok/s",
                    direction="higher",
                    expected_value=1150.0,
                )
            ],
            explorer=ex_agent,
        )
        merge_id = merge_sub["exploration_id"]
        merge_ws = Path(merge_sub["code_workspace_path"])
        await subflow_after.ensure_candidate_workspace_provisioned(merge_id)
        merge_item = wf.exploration_pool.get(merge_id)
        if (
            merge_item.parent_exploration_ids != [id_b, id_a]
            or merge_item.provisioned_from_parent_id != id_b
            or not (merge_ws / "b_only.py").is_file()
        ):
            raise AssertionError(f"Unexpected initial merge checkout state: {merge_item}")

        ex_agent.current_exploration_item_id = merge_id
        ex_agent.step_tool_calls = StepToolCalls(
            ExpectedToolCalls(step="exploration", tools=frozenset({"submit_exploration_update"})),
            attempt_number=1,
        )
        await switch_primary_parent(
            exploration_id=merge_id,
            primary_parent_id=id_p,
            reason="Reconstruct archived patch base #P.",
            target_metrics=[
                MetricTarget(
                    condition="c16",
                    metric="output_throughput",
                    unit="tok/s",
                    direction="higher",
                    expected_value=1280.0,
                )
            ],
            explorer=ex_agent,
        )
        after_p = wf.exploration_pool.get(merge_id)
        if (
            after_p.parent_exploration_ids != [id_p, id_b, id_a]
            or after_p.provisioned_from_parent_id != id_p
            or after_p.target_metrics[0].expected_value != 1280.0
            or not (merge_ws / "p_only.py").is_file()
            or (merge_ws / "b_only.py").exists()
        ):
            raise AssertionError(f"Expected patch-reconstructed switch to #{id_p}, got {after_p}")

        # Switch to common ancestor `#0`, then back to `id_a` (confirming subsumed `#0` is pruned).
        await switch_primary_parent(
            exploration_id=merge_id,
            primary_parent_id="0",
            reason="Rebuild cleanly from common ancestor #0.",
            explorer=ex_agent,
        )
        await switch_primary_parent(
            exploration_id=merge_id,
            primary_parent_id=id_a,
            reason="Branch A core layout preserves higher net gain.",
            explorer=ex_agent,
        )
        after_a = wf.exploration_pool.get(merge_id)
        merge_rec = wf.exploration_pool.exploration_record_path(
            merge_id, name=after_a.name
        ).read_text(encoding="utf-8")
        if (
            after_a.parent_exploration_ids != [id_a, id_p, id_b]
            or after_a.provisioned_from_parent_id != id_a
            or not (merge_ws / "a_only.py").is_file()
            or f"Primary parent switched to `#{id_a}`" not in merge_rec
        ):
            raise AssertionError(f"Expected ancestor-pruned switch to #{id_a}, got {after_a}")

        # Reject no-op switch, post-submission/rework states, and post-attempt switches.
        try:
            await switch_primary_parent(
                exploration_id=merge_id,
                primary_parent_id=id_a,
                reason="Duplicate switch",
                explorer=ex_agent,
            )
            raise AssertionError("Expected duplicate active primary-parent switch to fail.")
        except ToolError:
            pass
        for guard_fields in (
            {"experiment_spec": "Run fast slice"},
            {"analysis_summary": "Awaiting checker rework"},
        ):
            wf.exploration_pool.update(merge_id, guard_fields)
            try:
                await switch_primary_parent(
                    exploration_id=merge_id,
                    primary_parent_id=id_b,
                    reason="Rework switch must fail",
                    explorer=ex_agent,
                )
                raise AssertionError(
                    f"Expected `switch_primary_parent` to reject rework state {guard_fields}."
                )
            except ToolError:
                pass
            wf.exploration_pool.update(merge_id, {key: None for key in guard_fields})
        attempt_file = (
            wf.exploration_pool.item_directory(merge_id, after_a.name)
            / "experiment_report.attempt-1.json"
        )
        write_private_text(attempt_file, "{}\n")
        try:
            await switch_primary_parent(
                exploration_id=merge_id,
                primary_parent_id=id_b,
                reason="Post-attempt switch must fail",
                explorer=ex_agent,
            )
            raise AssertionError("Expected post-attempt `switch_primary_parent` to fail.")
        except ToolError:
            pass
        attempt_file.unlink()

        # Verify single-parent retired continuation node preserves its continuation parent on switch,
        # and sidecar-checker `resolve_parent_workspaces` surfaces fallback `provisioned_from_parent_id`.
        id_ret_cont = wf.exploration_pool.add(
            ExplorationItem(
                name="Retired Continuation Parent",
                description="Completed retired branch for continuation",
                parent_exploration_ids=["0"],
                code_workspace_path=str(ws_a),
                status="retired",
                analysis_summary="Completed retired parent analysis.",
            ),
            task_revision_number=rev_num,
            record_entry="## Retired continuation\n",
        )
        id_cont_child = wf.exploration_pool.add(
            ExplorationItem(
                name="Continuation Child",
                description="Continues retired parent",
                parent_exploration_ids=[id_ret_cont],
                status="exploring",
            ),
            task_revision_number=rev_num,
            record_entry="## Continuation child\n",
            workspace_root=wf.workspaces_directory,
        )
        await subflow_after.ensure_candidate_workspace_provisioned(id_cont_child)
        ex_agent.current_exploration_item_id = id_cont_child
        await switch_primary_parent(
            exploration_id=id_cont_child,
            primary_parent_id=id_b,
            reason="Keep continuation lineage while starting from Branch B.",
            explorer=ex_agent,
        )
        if wf.exploration_pool.get(id_cont_child).parent_exploration_ids != [id_b, id_ret_cont]:
            raise AssertionError("Expected retired continuation parent to be preserved on switch.")
        checker_parent_ids = [
            parent_id for parent_id, _ in resolve_parent_workspaces(wf.exploration_pool, ms_child)
        ]
        if id_a not in checker_parent_ids:
            raise AssertionError(
                f"Expected sidecar-checker `resolve_parent_workspaces` to include fallback base #{id_a}, got {checker_parent_ids}"
            )

        # Verify local `git commit` inside a retired Git worktree is archived against its parent HEAD
        # and reconstructs cleanly after reclamation.
        git_repo_root = scratch / "git-commit-reclaim"
        git_base_dir = git_repo_root / "0-git-base"
        git_base_dir.mkdir(parents=True, exist_ok=True)
        write_private_text(git_base_dir / "app.py", "VAL = 0\n")
        for git_args in (
            ["init", "-q"],
            ["config", "user.name", "Test"],
            ["config", "user.email", "test@example.com"],
            ["add", "-A"],
            ["commit", "-q", "-m", "init"],
        ):
            subprocess.run(["git", "-C", str(git_base_dir), *git_args], check=True)
        git_pool = ExplorationPool(git_repo_root / "session")
        git_pool.add(
            ExplorationItem(
                name="Git Base",
                description="Git baseline",
                code_workspace_path=str(git_base_dir),
                status="mature",
            ),
            task_revision_number=1,
            record_entry="## Git Base\n",
        )
        git_cand_dir = git_repo_root / "session" / "workspaces" / "1-committed"
        provision_workspace_checkout(git_base_dir, git_cand_dir)
        write_private_text(git_cand_dir / "app.py", "VAL = 42\n")
        for git_args in (
            ["config", "user.name", "Test"],
            ["config", "user.email", "test@example.com"],
            ["add", "-A"],
            ["commit", "-q", "-m", "local candidate commit"],
        ):
            subprocess.run(["git", "-C", str(git_cand_dir), *git_args], check=True)
        git_cand_id = git_pool.add(
            ExplorationItem(
                name="Committed Retired Candidate",
                description="Committed locally before retirement",
                parent_exploration_ids=["0"],
                provisioned_from_parent_id="0",
                code_workspace_path=str(git_cand_dir),
                status="retired",
            ),
            task_revision_number=1,
            record_entry="## Committed\n",
        )
        reclaim_retired_workspaces(git_pool, git_repo_root / "session" / "workspaces")
        rebuilt_dir = git_repo_root / "session" / "workspaces" / "2-rebuilt"
        if (
            git_cand_dir.exists()
            or not provision_workspace_from_parent(git_pool, git_cand_id, rebuilt_dir)
            or (rebuilt_dir / "app.py").read_text(encoding="utf-8") != "VAL = 42\n"
        ):
            raise AssertionError(
                "Expected local git commit in retired worktree to survive patch reconstruction."
            )

        # Verify 2-hop retired chains (`#0 -> #1 -> #2`) reclaimed in a single pass remain
        # reconstructible across Git local commits, Git zero-diff, and plain directories.
        git_hop1_dir = git_repo_root / "session" / "workspaces" / "3-git-hop1"
        provision_workspace_checkout(git_base_dir, git_hop1_dir)
        write_private_text(git_hop1_dir / "app.py", "VAL = 10\n")
        for git_args in (
            ["config", "user.name", "Test"],
            ["config", "user.email", "test@example.com"],
            ["add", "-A"],
            ["commit", "-q", "-m", "hop1 commit"],
        ):
            subprocess.run(["git", "-C", str(git_hop1_dir), *git_args], check=True)
        git_hop1_id = git_pool.add(
            ExplorationItem(
                name="Git Hop 1",
                description="First retired hop",
                parent_exploration_ids=["0"],
                provisioned_from_parent_id="0",
                code_workspace_path=str(git_hop1_dir),
                status="retired",
            ),
            task_revision_number=1,
            record_entry="## Hop 1\n",
        )
        git_hop2_dir = git_repo_root / "session" / "workspaces" / "4-git-hop2"
        provision_workspace_checkout(git_hop1_dir, git_hop2_dir)
        write_private_text(git_hop2_dir / "app.py", "VAL = 20\n")
        for git_args in (
            ["config", "user.name", "Test"],
            ["config", "user.email", "test@example.com"],
            ["add", "-A"],
            ["commit", "-q", "-m", "hop2 commit"],
        ):
            subprocess.run(["git", "-C", str(git_hop2_dir), *git_args], check=True)
        git_hop2_id = git_pool.add(
            ExplorationItem(
                name="Git Hop 2",
                description="Second retired hop reclaimed together with Hop 1",
                parent_exploration_ids=[git_hop1_id],
                provisioned_from_parent_id=git_hop1_id,
                code_workspace_path=str(git_hop2_dir),
                status="retired",
            ),
            task_revision_number=1,
            record_entry="## Hop 2\n",
        )
        git_zero1_dir = git_repo_root / "session" / "workspaces" / "5-git-zero1"
        provision_workspace_checkout(git_base_dir, git_zero1_dir)
        git_zero1_id = git_pool.add(
            ExplorationItem(
                name="Git Zero 1",
                description="First retired zero-diff Git hop",
                parent_exploration_ids=["0"],
                provisioned_from_parent_id="0",
                code_workspace_path=str(git_zero1_dir),
                status="retired",
            ),
            task_revision_number=1,
            record_entry="## Zero 1\n",
        )
        git_zero2_dir = git_repo_root / "session" / "workspaces" / "6-git-zero2"
        provision_workspace_checkout(git_zero1_dir, git_zero2_dir)
        git_zero2_id = git_pool.add(
            ExplorationItem(
                name="Git Zero 2",
                description="Second retired zero-diff Git hop",
                parent_exploration_ids=[git_zero1_id],
                provisioned_from_parent_id=git_zero1_id,
                code_workspace_path=str(git_zero2_dir),
                status="retired",
            ),
            task_revision_number=1,
            record_entry="## Zero 2\n",
        )
        reclaim_retired_workspaces(git_pool, git_repo_root / "session" / "workspaces")
        rebuilt_git_hop2 = git_repo_root / "session" / "workspaces" / "7-rebuilt-hop2"
        rebuilt_git_zero2 = git_repo_root / "session" / "workspaces" / "8-rebuilt-zero2"
        if (
            git_hop1_dir.exists()
            or git_hop2_dir.exists()
            or not provision_workspace_from_parent(git_pool, git_hop2_id, rebuilt_git_hop2)
            or (rebuilt_git_hop2 / "app.py").read_text(encoding="utf-8") != "VAL = 20\n"
            or not provision_workspace_from_parent(git_pool, git_zero2_id, rebuilt_git_zero2)
            or (rebuilt_git_zero2 / "app.py").read_text(encoding="utf-8") != "VAL = 0\n"
        ):
            raise AssertionError(
                "Expected 2-hop retired Git commit and zero-diff chains to survive single-pass reclamation."
            )

        # Verify plain non-Git `#0` -> child running `git init` + `git commit` survives reclamation,
        # and `switch_primary_parent` rejects same-turn calls once `submit_exploration_update` fired.
        plain_to_git_root = scratch / "plain-to-git-reclaim"
        plain_base_dir = plain_to_git_root / "0-plain-base"
        write_private_text(plain_base_dir / "app.py", "VAL = 0\n")
        plain_pool = ExplorationPool(plain_to_git_root / "session")
        plain_pool.add(
            ExplorationItem(
                name="Plain Base",
                description="Non-Git baseline",
                code_workspace_path=str(plain_base_dir),
                status="mature",
            ),
            task_revision_number=1,
            record_entry="## Plain Base\n",
        )
        git_init_child_dir = plain_to_git_root / "session" / "workspaces" / "1-git-init"
        provision_workspace_checkout(plain_base_dir, git_init_child_dir)
        write_private_text(git_init_child_dir / "app.py", "VAL = 99\n")
        for git_args in (
            ["init", "-q"],
            ["config", "user.name", "Test"],
            ["config", "user.email", "test@example.com"],
            ["add", "-A"],
            ["commit", "-q", "-m", "child local git init"],
        ):
            subprocess.run(["git", "-C", str(git_init_child_dir), *git_args], check=True)
        git_init_child_id = plain_pool.add(
            ExplorationItem(
                name="Git Init Child",
                description="Initialized Git inside plain parent checkout",
                parent_exploration_ids=["0"],
                provisioned_from_parent_id="0",
                code_workspace_path=str(git_init_child_dir),
                status="retired",
            ),
            task_revision_number=1,
            record_entry="## Git Init Child\n",
        )
        plain_hop1_dir = plain_to_git_root / "session" / "workspaces" / "3-plain-hop1"
        provision_workspace_checkout(plain_base_dir, plain_hop1_dir)
        write_private_text(plain_hop1_dir / "app.py", "VAL = 11\n")
        plain_hop1_id = plain_pool.add(
            ExplorationItem(
                name="Plain Hop 1",
                description="First retired plain hop",
                parent_exploration_ids=["0"],
                provisioned_from_parent_id="0",
                code_workspace_path=str(plain_hop1_dir),
                status="retired",
            ),
            task_revision_number=1,
            record_entry="## Plain Hop 1\n",
        )
        plain_hop2_dir = plain_to_git_root / "session" / "workspaces" / "4-plain-hop2"
        provision_workspace_checkout(plain_hop1_dir, plain_hop2_dir)
        write_private_text(plain_hop2_dir / "app.py", "VAL = 22\n")
        plain_hop2_id = plain_pool.add(
            ExplorationItem(
                name="Plain Hop 2",
                description="Second retired plain hop reclaimed together with Hop 1",
                parent_exploration_ids=[plain_hop1_id],
                provisioned_from_parent_id=plain_hop1_id,
                code_workspace_path=str(plain_hop2_dir),
                status="retired",
            ),
            task_revision_number=1,
            record_entry="## Plain Hop 2\n",
        )
        reclaim_retired_workspaces(plain_pool, plain_to_git_root / "session" / "workspaces")
        rebuilt_plain_child = plain_to_git_root / "session" / "workspaces" / "2-rebuilt-plain"
        rebuilt_plain_hop2 = plain_to_git_root / "session" / "workspaces" / "5-rebuilt-plain-hop2"
        if (
            git_init_child_dir.exists()
            or plain_hop1_dir.exists()
            or plain_hop2_dir.exists()
            or not provision_workspace_from_parent(
                plain_pool, git_init_child_id, rebuilt_plain_child
            )
            or (rebuilt_plain_child / "app.py").read_text(encoding="utf-8") != "VAL = 99\n"
            or not provision_workspace_from_parent(plain_pool, plain_hop2_id, rebuilt_plain_hop2)
            or (rebuilt_plain_hop2 / "app.py").read_text(encoding="utf-8") != "VAL = 22\n"
        ):
            raise AssertionError(
                "Expected child `git init` + 2-hop plain retired chain to survive reclamation."
            )

        # Verify parent-relative modified diffs without trailing EOF newlines, zero-diff reclaimed
        # checkouts, and symlink destination rejection before `.resolve()`.
        no_nl_base = plain_to_git_root / "no-nl-base"
        write_private_text(no_nl_base / "first_edit.py", "line1\nline2\nline3")
        write_private_text(no_nl_base / "append_edit.py", "a1\na2")
        write_private_text(no_nl_base / "eof_only.py", "only1\nonly2")
        write_private_text(no_nl_base / "crlf_same.py", "same1\nsame2\n")
        no_nl_pool = ExplorationPool(plain_to_git_root / "no-nl-session")
        no_nl_pool.add(
            ExplorationItem(
                name="No Newline Base",
                description="Base with missing EOF newlines",
                code_workspace_path=str(no_nl_base),
                status="mature",
            ),
            task_revision_number=1,
            record_entry="## Base\n",
        )
        no_nl_child = plain_to_git_root / "no-nl-session" / "workspaces" / "1-no-nl-child"
        provision_workspace_checkout(no_nl_base, no_nl_child)
        (no_nl_child / "first_edit.py").write_bytes(b"LINE1\nline2\nline3")
        (no_nl_child / "append_edit.py").write_bytes(b"a1\na2\na3\n")
        (no_nl_child / "eof_only.py").write_bytes(b"only1\nonly2\n")
        (no_nl_child / "crlf_same.py").write_bytes(b"same1\r\nsame2\r\n")
        no_nl_child_id = no_nl_pool.add(
            ExplorationItem(
                name="No Newline Child",
                description="Edits files lacking trailing newlines",
                parent_exploration_ids=["0"],
                provisioned_from_parent_id="0",
                code_workspace_path=str(no_nl_child),
                status="retired",
            ),
            task_revision_number=1,
            record_entry="## Child\n",
        )
        zero_diff_child = plain_to_git_root / "no-nl-session" / "workspaces" / "2-zero-diff"
        provision_workspace_checkout(no_nl_base, zero_diff_child)
        zero_diff_id = no_nl_pool.add(
            ExplorationItem(
                name="Zero Diff Flag Branch",
                description="Identical files to #0",
                parent_exploration_ids=["0"],
                provisioned_from_parent_id="0",
                code_workspace_path=str(zero_diff_child),
                status="retired",
            ),
            task_revision_number=1,
            record_entry="## Zero Diff\n",
        )
        reclaim_retired_workspaces(no_nl_pool, plain_to_git_root / "no-nl-session" / "workspaces")
        rebuilt_no_nl = plain_to_git_root / "no-nl-session" / "workspaces" / "3-rebuilt-no-nl"
        rebuilt_zero_diff = plain_to_git_root / "no-nl-session" / "workspaces" / "4-rebuilt-zero"
        symlink_target = plain_to_git_root / "protected-target"
        write_private_text(symlink_target / "keep.txt", "protected\n")
        symlink_dest = plain_to_git_root / "symlink-dest"
        os.symlink(symlink_target, symlink_dest)
        from forersi.workflow_runtimes.workspace_patches import (
            replace_provisioned_workspace_from_parent,
        )

        if (
            not provision_workspace_from_parent(no_nl_pool, no_nl_child_id, rebuilt_no_nl)
            or (rebuilt_no_nl / "first_edit.py").read_bytes() != b"LINE1\nline2\nline3"
            or (rebuilt_no_nl / "append_edit.py").read_bytes() != b"a1\na2\na3\n"
            or (rebuilt_no_nl / "eof_only.py").read_bytes() != b"only1\nonly2\n"
            or not provision_workspace_from_parent(no_nl_pool, zero_diff_id, rebuilt_zero_diff)
            or (rebuilt_zero_diff / "first_edit.py").read_bytes() != b"line1\nline2\nline3"
            or provision_workspace_checkout(no_nl_base, symlink_dest, overwrite_non_empty=True)
            or provision_workspace_from_parent(
                no_nl_pool, "0", symlink_dest, overwrite_non_empty=True
            )
            or replace_provisioned_workspace_from_parent(no_nl_pool, "0", symlink_dest)
            or (symlink_target / "keep.txt").read_text(encoding="utf-8") != "protected\n"
        ):
            raise AssertionError(
                "Expected EOF-newline patch replay, zero-diff reclamation, and symlink-dest guard to pass."
            )

        assert ex_agent.step_tool_calls is not None
        ex_agent.step_tool_calls.successful_tools.add("submit_exploration_update")
        try:
            await switch_primary_parent(
                exploration_id=id_cont_child,
                primary_parent_id=id_a,
                reason="Must reject same-turn switch after submit_exploration_update.",
                explorer=ex_agent,
            )
            raise AssertionError(
                "Expected `switch_primary_parent` to reject call after `submit_exploration_update`."
            )
        except ToolError:
            pass
        finally:
            ex_agent.step_tool_calls.successful_tools.discard("submit_exploration_update")

        rendered_merge_prompt = wf.render_role_prompt(
            "explorer/exploration.j2",
            {
                "task_file": wf.task.current_task.revision_file_path,
                "feedback": None,
                "exploration_item": after_a,
                "exploration_record_path": wf.exploration_pool.exploration_record_path(
                    merge_id, name=after_a.name
                ),
                "primary_parent_id": id_a,
                "provisioned_from_parent_id": "0",
                "primary_parent_fallback": True,
                "ancestor_ids": ["0", id_a, id_b, id_p],
                "shared_cache": wf.shared_cache,
                "comparison_catalog": wf.exploration_pool.comparison_catalog(),
                "record_draft_path": record_draft_path,
                "spec_draft_path": spec_draft_path,
                "tool": "submit_exploration_update",
            },
        )
        merge_brief = write_frontier_brief(
            wf.exploration_pool,
            "Verify primary parent synthesis reference",
        ).read_text(encoding="utf-8")
        if (
            f"WARNING: Requested primary parent `#{id_a}` had no usable checkout"
            not in rendered_merge_prompt
            or "1280.0" not in rendered_merge_prompt
            or "switch_primary_parent" not in rendered_merge_prompt
            or "live checkout" not in merge_brief
            or "patch only" not in merge_brief
            or f"`#{merge_id}` (#{id_a} #{id_p} #{id_b}, `exploring`)" not in merge_brief
        ):
            raise AssertionError(
                f"Expected fallback warning, target_metrics, and brief tags:\n{rendered_merge_prompt}\n---\n{merge_brief}"
            )
        ex_agent.required_parent_exploration_id = None
        ex_agent.current_exploration_item_id = None
        ex_agent.step_tool_calls = None

        ex_agent.last_unexpected_tool_error = "submit_exploration_item: AttributeError: boom"
        failure_desc = wf.describe_unhandled_failure(
            ExceptionGroup("subflows", [RuntimeError("explorer-1 did not register the baseline")])
        )

        # Verify companion `SidecarWatchdogWorkflow` (`observe` + blind-`Checker`-verified `intervene`):
        # 1-turn observational report publication + peer nudges (live, dormant/saved, and clean skip of
        # Coordinator/unknown targets), plus blind-checked quota/resource/direction/KB intervention.
        from forersi.workflow_runtimes.agent_scheduler import AgentAllocation
        from forersi.workflow_runtimes.base_agent import AgentState
        from forersi.workflows.sidecar.watchdog.agents.auditor import (
            AuditorAgent,
            WatchdogAuditDecision,
        )
        from forersi.workflows.sidecar.watchdog.agents.auditor.tools import (
            commit_watchdog_audit,
            stage_knowledge_intervention,
        )
        from forersi.workflows.sidecar.watchdog.agents.checker import (
            CheckerAgent as WatchdogCheckerAgent,
        )
        from forersi.workflows.sidecar.watchdog.agents.checker import InterventionCheckDecision
        from forersi.workflows.sidecar.watchdog.attach import (
            build_watchdog_sidecar_submission,
        )
        from forersi.workflows.sidecar.watchdog.subflows.watchdog_subflow import (
            execute_watchdog_decision,
        )
        from forersi.workflows.sidecar.watchdog.workflow import SidecarWatchdogWorkflow
        from forersi.workflows.task.default.agents.coordinator.agent import (
            CoordinatorAgent,
        )
        from forersi.workflows.task.default.subflows.experiment_subflow import (
            ExperimentSubflow,
        )

        global_wg = wf.workgroups.global_workgroup
        coord_agent = CoordinatorAgent(
            "coordinator", global_wg, AgentConfig(harness="pi", model="gpt-5.4"), workflow=wf
        )
        wf.coordinator = coord_agent
        wf.agent_scheduler.active_agents.update(
            {
                coord_agent: (CoordinatorAgent, ("pi", "gpt-5.4", "high")),
                ex_agent: (wf.agent_roles["Explorer"], ("pi", "gpt-5.4", "high")),
            }
        )
        ex_agent.state = AgentState.RUNNING
        assert wf.task.current_task is not None
        base_sub = wf.task.current_task.task_submission
        wf.task.publish_task(
            base_sub.model_copy(
                update={
                    "agent_team": base_sub.agent_team.model_copy(
                        update={
                            "roles": {
                                "Explorer": [
                                    AgentAllocation(
                                        harness="pi", model="gpt-5.4", effort="high", quota=2
                                    )
                                ],
                                "Checker": [
                                    AgentAllocation(
                                        harness="pi", model="gpt-5.4", effort="high", quota=1
                                    )
                                ],
                                "Experimenter": [
                                    AgentAllocation(
                                        harness="pi", model="gpt-5.4", effort="high", quota=2
                                    )
                                ],
                                "Watchdog": [
                                    AgentAllocation(
                                        harness="pi", model="gpt-5.4", effort="high", quota=1
                                    )
                                ],
                            },
                            "watchdog_interval_seconds": 600,
                        }
                    )
                }
            )
        )
        wf.exploration = ExplorationSubflow(wf, "w1")
        wf.experiments = ExperimentSubflow(wf, "w1")
        wf.report_requested.clear()

        wd_sidecar_dir = wf.session_directory / "subworkflows" / "sidecar-watchdog"
        wd_wf = SidecarWatchdogWorkflow(
            WorkflowConfig(workflow_name="sidecar-watchdog"),
            wd_sidecar_dir,
            cache_directory=scratch / "cache",
        )
        wd_wf.attached_parent = wf
        wd_sub = build_watchdog_sidecar_submission(wf, wf.task.current_task)
        assert wd_sub is not None
        wd_rev = wd_wf.task.publish_task(wd_sub)
        auditor_wg = wd_wf.workgroups.ensure("auditors")
        wd_auditor = AuditorAgent(
            "auditor-1", auditor_wg, AgentConfig(harness="pi", model="gpt-5.4"), workflow=wd_wf
        )
        wd_checker = WatchdogCheckerAgent(
            "checker-1",
            wd_wf.workgroups.ensure("checkers"),
            AgentConfig(harness="claude", model="claude-opus-4-6"),
            workflow=wd_wf,
        )
        wd_auditor.review_number = 1
        wd_auditor.current_draft_report_path = wd_sidecar_dir / "watchdog" / "auditor-1-review-1.md"
        write_private_text(
            wd_auditor.current_draft_report_path,
            "# Watchdog #1\n\n## Critique\n- Regression on C=16.\n",
        )
        for bad_decision in (
            WatchdogAuditDecision(
                action="intervene",
                summary="Zero Explorer quota must fail.",
                role_quotas={"Explorer": 0},
            ),
            WatchdogAuditDecision(
                action="observe",
                summary="Coordinator nudge must fail.",
                nudges={"global/coordinator": "Forbidden"},
            ),
        ):
            try:
                commit_watchdog_audit(wd_auditor, bad_decision)
                raise AssertionError(
                    f"Expected `commit_watchdog_audit` to reject {bad_decision!r}."
                )
            except ToolError:
                pass

        staged_kb_res = await stage_knowledge_intervention(
            name="C16 Epilogue Note",
            description="Record C16 decode epilogue bandwidth bound.",
            auditor=wd_auditor,
        )
        staged_kb_path = Path(str(staged_kb_res["staged_knowledge_dir"]))
        (staged_kb_path / "knowledge" / "kernel").mkdir(parents=True, exist_ok=True)
        write_private_text(
            staged_kb_path / "knowledge" / "kernel" / "epilogue-bound.md",
            "# Epilogue Bandwidth Bound\n\n"
            "Fusing cast into GEMM epilogue removes one global round-trip at C16.\n\n"
            "## Motivation\n\n"
            "Separate cast kernels read and write the full hidden activation tensor from HBM after "
            "each projection at C16, adding avoidable memory traffic on bandwidth-bound decode steps "
            "where naive standalone post-GEMM cast launches waste an extra full tensor read/write pass "
            "and kernel launch latency across all 40 decoder layers.\n\n"
            "## Principles and Analysis\n\nIn-register cast eliminates the intermediate global store.\n\n"
            "## Method\n\nEmit BF16 output directly from the GEMM epilogue.\n\n"
            "## Results and Boundaries\n\n+4.5% C16 decode throughput.\n\n"
            "## References\n\n- #1\n",
        )
        write_private_text(
            staged_kb_path / "knowledge" / "index.md",
            "# Domain Knowledge\n\n## Kernel\n"
            "- [Epilogue Bandwidth Bound](kernel/epilogue-bound.md): Fuse epilogue cast in registers.\n",
        )
        validated_wd_dec = commit_watchdog_audit(
            wd_auditor,
            WatchdogAuditDecision(
                action="intervene",
                summary="Rebalance Experimenters to 4 slots, stage KB note, and request trunk synthesis.",
                nudges={
                    "explorers/explorer-1": "Synthesize unmerged mature branches.",
                    "explorers/retired-9": "Should be ignored cleanly.",
                },
                staged_knowledge_candidate_id=str(staged_kb_res["candidate_id"]),
                requested_directions=["Synthesize mature leaves into a unified trunk."],
                role_quotas={"Experimenter": 4},
                experiment_resource_units={
                    "slot-1": "A100-80GB",
                    "slot-2": "A100-80GB",
                    "slot-3": "A100-80GB",
                    "slot-4": "A100-80GB",
                },
            ),
        )

        async def approve_wd_intervention(*_a: object, **_kw: object) -> InterventionCheckDecision:
            return InterventionCheckDecision(
                approved=True,
                summary="Verified physical 4-GPU inventory, synthesis gap, and staged KB note.",
            )

        wd_checker.review_intervention = approve_wd_intervention  # type: ignore[method-assign]
        wd_wf.ensure_checker_member = lambda _ws: asyncio.sleep(0, result=wd_checker)  # type: ignore[method-assign]
        await execute_watchdog_decision(
            wd_wf,
            revision=wd_rev,
            auditor=wd_auditor,
            target_dir=wf.session_directory,
            decision=validated_wd_dec,
            draft_report_path=wd_auditor.current_draft_report_path,
            target_context={},
            tree_diff=wd_auditor.last_validated_diff,
            workspace_id="w1",
        )
        if (
            not wf.report_requested.is_set()
            or coord_agent.inbox
            or list(wf.exploration.requested_directions)
            != ["Synthesize mature leaves into a unified trunk."]
            or set(wf.experiments.resource_units) != {"slot-1", "slot-2", "slot-3", "slot-4"}
            or wf.agent_scheduler.max_concurrent_workgroups((wf.agent_roles["Experimenter"],)) != 4
            or len(ex_agent.inbox) != 1
            or "Synthesize unmerged mature branches." not in ex_agent.inbox[0]["message"]
            or not (
                wf.session_directory
                / "knowledge_base"
                / "knowledge"
                / "kernel"
                / "epilogue-bound.md"
            ).is_file()
            or not (wf.session_directory / "watchdog" / "published.json").is_file()
        ):
            raise AssertionError(
                f"SidecarWatchdogWorkflow intervention failed: coord={coord_agent.inbox}, "
                f"dirs={list(wf.exploration.requested_directions)}, ex={ex_agent.inbox}"
            )

        # Verify `observe` fallback report synthesis when `draft_report_path` is missing on disk.
        obs_wd_dec = commit_watchdog_audit(
            wd_auditor,
            WatchdogAuditDecision(
                action="observe",
                summary="Steady Wave-2 throughput progress; no intervention required.",
                nudges={"explorers/explorer-1": "Keep isolating epilogue bandwidth."},
            ),
        )
        await execute_watchdog_decision(
            wd_wf,
            revision=wd_rev,
            auditor=wd_auditor,
            target_dir=wf.session_directory,
            decision=obs_wd_dec,
            draft_report_path=wd_wf.session_directory / "watchdog" / "missing-draft.md",
            target_context={},
            tree_diff="",
            workspace_id="w1",
        )
        if (
            len(ex_agent.inbox) != 2
            or "Watchdog #2" not in ex_agent.inbox[-1]["message"]
            or str(wf.session_directory / "watchdog") not in ex_agent.inbox[-1]["message"]
        ):
            raise AssertionError(
                f"Expected synthesized Watchdog review #2 path in nudge header, got {ex_agent.inbox[-1]}"
            )

        # Verify online `ExperimentSubflow` team resize does not freeze `can_start_measurements`
        # during scale-up (`2 -> 4`) or partial scale-down (`3 -> 2` while one member runs in background).
        from forersi.workflows.task.default.agents.experimenter.agent import (
            ExperimenterAgent,
        )
        from forersi.workflows.task.default.subflows.experiment_tracking import (
            ExperimentEntry,
        )

        wf.experiments.runbook_study_attempted = True
        exp_wg_online = wf.workgroups.ensure("experimenters")
        online_m1 = ExperimenterAgent(
            "experimenter-1", exp_wg_online, AgentConfig(harness="pi", model="gpt-5.4"), workflow=wf
        )
        online_m2 = ExperimenterAgent(
            "experimenter-2", exp_wg_online, AgentConfig(harness="pi", model="gpt-5.4"), workflow=wf
        )
        online_m3 = ExperimenterAgent(
            "experimenter-3", exp_wg_online, AgentConfig(harness="pi", model="gpt-5.4"), workflow=wf
        )
        for om in (online_m1, online_m2, online_m3):
            slot_key = ("pi", "gpt-5.4", "high")
            wf.agent_scheduler.active_agents[om] = (ExperimenterAgent, slot_key)

            async def noop_park(target_agent: ExperimenterAgent = om) -> None:
                wf.agent_scheduler.active_agents.pop(target_agent, None)

            om.park_in_place = noop_park  # type: ignore[method-assign]
        wf.experiments.members[:] = [online_m1, online_m2]
        active_bg_entry = ExperimentEntry(
            "bg-online", asyncio.get_running_loop().create_future(), mode="team"
        )
        active_bg_entry.assign_launch(online_m2, ("slot-1",), 0.0)
        wf.experiments.entries["bg-online"] = active_bg_entry
        if not wf.experiments.can_start_measurements:
            raise AssertionError(
                "Expected online Experimenter scale-up (`2 -> 4`) with an active background run "
                "to keep `can_start_measurements == True` instead of freezing new claims."
            )
        wf.experiments.members.append(online_m3)
        await wf.apply_watchdog_rebalance(
            reviewed_revision=wf.task.current_task,
            role_quotas={"Experimenter": 2},
            experiment_resource_units={"slot-1": "A100", "slot-2": "A100"},
        )
        assert wf.experiments.pending_team_revision is not None
        if (
            set(wf.experiments.resource_units) != {"slot-1", "slot-2"}
            or wf.experiments.planned_retiring_members() != frozenset({online_m3})
            or not wf.experiments.can_start_measurements
        ):
            raise AssertionError(
                f"Expected synchronous `resource_units` update and targeted surplus retirement (`online_m3`) "
                f"without blocking retained members: units={wf.experiments.resource_units}, "
                f"retiring={wf.experiments.planned_retiring_members()}, can_start={wf.experiments.can_start_measurements}"
            )
        if not wf.experiments.should_run_team_preparation(wf.experiments.pending_team_revision):
            raise AssertionError(
                "Expected online scale-down (`3 -> 2`) to run without waiting for active runs."
            )
        await wf.experiments.prepare_experiment_team(wf.experiments.pending_team_revision)
        if (
            len(wf.experiments.members) != 2
            or online_m2 not in wf.experiments.members
            or wf.experiments.pending_team_revision is not None
            or not wf.experiments.can_start_measurements
        ):
            raise AssertionError(
                f"Expected online scale-down (`3 -> 2`) to park only idle surplus while keeping busy `online_m2` "
                f"and re-enabling claims immediately: members={wf.experiments.members}, "
                f"pending={wf.experiments.pending_team_revision}"
            )
        for om in (online_m1, online_m2, online_m3):
            wf.agent_scheduler.active_agents.pop(om, None)

        dup_kb_md = wf.session_directory / "knowledge_base" / "knowledge" / "kernel" / "dup-note.md"
        dup_kb_asset = (
            wf.session_directory
            / "knowledge_base"
            / "knowledge"
            / "kernel"
            / "dup-note"
            / "probe.py"
        )
        write_private_text(
            dup_kb_md,
            "# Duplicate Kernel Note\n\n"
            "Epilogue fusion overlaps with the canonical roofline note. "
            "Measured on C1, fusing the final cast eliminates an extra global write.\n\n"
            "## Motivation\n\n"
            "Standalone cast kernels after FP16 GEMM spend an extra round-trip through global memory "
            "at batch size 1, adding measurable decode latency when the canonical epilogue note "
            "already covers the same bandwidth-bound bottleneck.\n\n"
            "## Principles and Analysis\n\nSame roofline bound.\n\n"
            "## Method\n\nFuse epilogue.\n\n"
            "## Results and Boundaries\n\n+5% on C1.\n\n"
            "## References\n\n- #1\n",
        )
        write_private_text(dup_kb_asset, "print('asset')\n")
        # Direct on-disk session `.md` files are auto-discovered even before `index.md` exists,
        # and programmatic `KnowledgeBase.record` / `remove` still maintain `index.md` cleanly.
        if not any(e.slug == "dup-note" for e in wf.knowledge_base.list_session("knowledge")):
            raise AssertionError(
                "Expected direct on-disk session knowledge file to be auto-discovered."
            )
        wf.knowledge_base.record(
            "knowledge",
            "kernel/dup-note.md",
            "Overlapping note slated for Watchdog compaction.",
        )
        removed_rel = wf.knowledge_base.remove("knowledge", "kernel/dup-note.md")
        if (
            removed_rel != "kernel/dup-note.md"
            or dup_kb_md.exists()
            or dup_kb_asset.parent.exists()
            or any(e.slug == "dup-note" for e in wf.knowledge_base.list_session("knowledge"))
        ):
            raise AssertionError(
                f"`KnowledgeBase.remove` did not compact entry & assets: {removed_rel}"
            )
        for tmp_agent in (coord_agent, ex_agent):
            wf.agent_scheduler.active_agents.pop(tmp_agent, None)
        wf.coordinator = None
        ex_agent.inbox.clear()
        ex_agent.state = AgentState.READY
        if (
            "explorer-1 did not register the baseline" not in failure_desc
            or "AttributeError: boom" not in failure_desc
        ):
            raise AssertionError(
                f"Expected unwrapped leaf + tool error in failure_desc, got {failure_desc!r}"
            )

        # Verify legacy revision compatibility, unpriced-model `cost_budget` guard, and `budget` stop/resume.
        from mcp.server.mcpserver.exceptions import ToolError

        from forersi.agent_runtimes.pricing import resolve_model_pricing
        from forersi.workflow_runtimes.agent_scheduler import AgentAllocation
        from forersi.workflow_runtimes.exploration_pool import ExplorationItem
        from forersi.workflow_runtimes.task import (
            Task,
            TaskStop,
            find_unpriced_budget_models,
            read_task_stop,
        )
        from forersi.workflows.task.default.agents.coordinator.tools import (
            submit_task,
        )
        from forersi.workflows.task.default.subflows.experiment_subflow import (
            ExperimentSubflow,
        )
        from forersi.workflows.task.default.subflows.exploration_subflow import (
            ExplorationSubflow,
            NewExplorationRound,
        )

        for shorthand_alias in ("opus", "opusplan", "opus[1m]", "sonnet", "haiku"):
            if resolve_model_pricing(shorthand_alias) is None:
                raise AssertionError(
                    f"Expected built-in pricing support for CLI alias {shorthand_alias!r}."
                )
        if find_unpriced_budget_models(
            wf,
            {
                "Explorer": [
                    AgentAllocation(harness="claude", model="opus", effort="high", quota=1)
                ],
                "Checker": [
                    AgentAllocation(harness="codex", model="gpt-5.4", effort="high", quota=1)
                ],
            },
            wf.collect_usage(),
        ):
            raise AssertionError(
                "Expected `opus` and `gpt-5.4` to pass `cost_budget` pricing validation."
            )

        legacy_json = json.loads(wf.task.current_revision_file.read_text(encoding="utf-8"))
        legacy_json["constraints"].pop("token_budget", None)
        legacy_json["constraints"].pop("cost_budget", None)
        parsed_legacy = TaskSubmission.model_validate_json(json.dumps(legacy_json))
        if (
            parsed_legacy.constraints.token_budget is not None
            or parsed_legacy.constraints.cost_budget is not None
        ):
            raise AssertionError(
                "Legacy revision JSON without token/cost budgets failed to default to None."
            )

        unpriced_submission = TaskSubmission(
            goal="Verify cost_budget pricing check",
            constraints=TaskConstraints(
                common_constraints={},
                resources=Resource(
                    deployment_resources={},
                    experiment_resources=ExperimentResources(units={}),
                ),
                stop_conditions=[],
                time_budget=None,
                token_budget=None,
                cost_budget=5.0,
            ),
            agent_team=AgentTeam(
                roles={
                    "Explorer": [
                        AgentAllocation(model="custom-unpriced-70b", effort="high", quota=1)
                    ],
                    "Checker": [AgentAllocation(model="gpt-5.4", effort="high", quota=1)],
                },
                watchdog_interval_seconds=None,
                team_comments=[],
            ),
            environment_variables={},
            task_comments=[],
        )
        try:
            await submit_task(unpriced_submission, workflow=wf)
        except ToolError as err:
            if "pricing.toml" not in str(err) or "constraints.token_budget" not in str(err):
                raise AssertionError(f"Unexpected unpriced `cost_budget` ToolError: {err}") from err
        else:
            raise AssertionError(
                "Expected `submit_task` to reject `cost_budget` with an unpriced model."
            )

        budget_dir = scratch / "budget-session"
        budget_task = Task(budget_dir)
        base_budget_sub = unpriced_submission.model_copy(
            update={
                "constraints": TaskConstraints(
                    common_constraints={},
                    resources=Resource(
                        deployment_resources={},
                        experiment_resources=ExperimentResources(units={}),
                    ),
                    stop_conditions=[],
                    time_budget=None,
                    token_budget=200_000,
                    cost_budget=1.0,
                ),
                "agent_team": AgentTeam(roles={}, watchdog_interval_seconds=None, team_comments=[]),
            }
        )
        budget_task.publish_task(base_budget_sub)
        stop_waiter = asyncio.create_task(budget_task.wait_for_stop())
        await asyncio.sleep(0)
        latched = budget_task.record_usage(total_tokens=150_000, cost_usd=1.25)
        awaited_stop = await asyncio.wait_for(stop_waiter, timeout=1.0)
        if (
            latched is None
            or latched.cause != "budget"
            or awaited_stop != latched
            or read_task_stop(budget_dir) != latched
            or "$1.25 / $1.00" not in latched.reason
        ):
            raise AssertionError(
                f"Expected `cost_budget` to latch and persist `budget` TaskStop, got {latched!r}"
            )
        for still_exhausted in (
            {"token_budget": 200_000, "cost_budget": 1.25},
            {"token_budget": 150_000, "cost_budget": 5.0},
        ):
            try:
                budget_task.publish_task(
                    base_budget_sub.model_copy(
                        update={
                            "constraints": base_budget_sub.constraints.model_copy(
                                update=still_exhausted
                            )
                        }
                    ),
                    allow_clear_stop=True,
                )
            except ValueError:
                pass
            else:
                raise AssertionError(
                    f"Expected `publish_task` to reject exhausted budget {still_exhausted!r}"
                )
        resumed_rev = budget_task.publish_task(
            base_budget_sub.model_copy(
                update={
                    "constraints": base_budget_sub.constraints.model_copy(
                        update={"token_budget": 500_000, "cost_budget": 5.0}
                    )
                }
            ),
            allow_clear_stop=True,
        )
        if (
            resumed_rev.revision_number != 2
            or budget_task.recorded_stop is not None
            or read_task_stop(budget_dir) is not None
        ):
            raise AssertionError(
                "Raising `token_budget`/`cost_budget` on resume did not clear `stop.json`."
            )
        tok_latched = budget_task.record_usage(total_tokens=520_000, cost_usd=2.10)
        if (
            tok_latched is None
            or tok_latched.cause != "budget"
            or "520K / 500K tokens" not in tok_latched.reason
        ):
            raise AssertionError(
                f"Expected `token_budget` to latch `budget` TaskStop, got {tok_latched!r}"
            )

        from forersi.config import AgentConfig
        from forersi.reporting.task_report import write_task_report
        from forersi.workflows.task.default.agents.experimenter.agent import (
            ExperimenterAgent,
        )

        wf.exploration = ExplorationSubflow(wf, "w1")
        wf.experiments = ExperimentSubflow(wf, "w1")

        # Finalize a non-published diagnostic through real `submit_next_action` + `conclude_item` self-check.
        diagnostic_id = wf.exploration_pool.add(
            ExplorationItem(
                name="Diagnostic",
                description="Duplicate finding with no further work",
                parent_exploration_ids=["0"],
                status="exploring",
            ),
            task_revision_number=1,
        )
        assert diagnostic_id is not None
        ex_agent.current_exploration_item_id = diagnostic_id
        write_private_text(record_draft_path, "Compared the diagnosis against the baseline record.")
        ex_agent.step_tool_calls = StepToolCalls(
            ExpectedToolCalls(step="conclude_exploration", tools=frozenset({"submit_next_action"})),
            attempt_number=1,
        )
        await submit_next_action(
            exploration_id=diagnostic_id,
            action="start_new_round",
            analysis_summary="The diagnostic reproduced a known result.",
            adopted_conditions=[],
            publish=False,
            explorer=ex_agent,
        )
        assert ex_agent.next_action is not None
        diag_decision = ex_agent.next_action
        diag_slot = wf.exploration.slot("explorer-1")
        diag_slot.explorer = ex_agent

        async def return_prepared_decision(*_args: object, **_kwargs: object) -> object:
            return diag_decision

        orig_conclude_ex = ex_agent.conclude_exploration
        ex_agent.conclude_exploration = return_prepared_decision  # type: ignore[method-assign]
        try:
            next_round = await wf.exploration.conclude_item(diag_slot, diagnostic_id)
        finally:
            ex_agent.conclude_exploration = orig_conclude_ex  # type: ignore[method-assign]
        diagnostic_record = wf.exploration_pool.exploration_record_path(diagnostic_id).read_text(
            encoding="utf-8"
        )
        if (
            next_round != NewExplorationRound()
            or wf.exploration_pool.get(diagnostic_id).status != "retired"
            or diag_slot.rounds_without_progress != 1
            or "Retired after Explorer self-check" not in diagnostic_record
        ):
            raise AssertionError(
                "A `publish=False` node should retire directly after Explorer self-check."
            )

        # Verify pure infrastructure / conceptual (`基建` / `理念`) milestones can request `publish=True`
        # with `adopted_conditions=[]` even when their auto-allocated workspace directory is empty.
        empty_concept_ws = wf.workspaces_directory / "concept-milestone-empty"
        empty_concept_ws.mkdir(parents=True, exist_ok=True)
        concept_id = wf.exploration_pool.add(
            ExplorationItem(
                name="Exact Bilinear Rank Bound",
                description="Verified algebraic reformulation and shared fast verifier",
                parent_exploration_ids=["0"],
                status="exploring",
                code_workspace_path=str(empty_concept_ws),
            ),
            task_revision_number=1,
        )
        assert concept_id is not None
        ex_agent.current_exploration_item_id = concept_id
        write_private_text(
            record_draft_path, "Proved exact rank reduction and shipped shared verifier."
        )
        ex_agent.step_tool_calls = StepToolCalls(
            ExpectedToolCalls(step="conclude_exploration", tools=frozenset({"submit_next_action"})),
            attempt_number=1,
        )
        await submit_next_action(
            exploration_id=concept_id,
            action="start_new_round",
            analysis_summary="Verified algebraic rank reduction and shared verifier infrastructure.",
            adopted_conditions=[],
            publish=True,
            explorer=ex_agent,
        )
        wf.exploration_pool.update(concept_id, status="mature")
        concept_settled = wf.exploration_pool.get(concept_id)
        if concept_settled.code_workspace_path is not None or empty_concept_ws.exists():
            raise AssertionError(
                "Expected empty workspace on a pure `adopted_conditions=[]` milestone to be released cleanly."
            )
        from forersi.reporting.frontier_brief import write_frontier_brief

        brief_txt = write_frontier_brief(wf.exploration_pool, "Optimize throughput").read_text(
            encoding="utf-8"
        )
        if "[milestone]" not in brief_txt and "[里程碑]" not in brief_txt:
            raise AssertionError(
                f"Expected `[milestone]` badge in frontier_brief, got:\n{brief_txt}"
            )

        # Verify budget exhaustion preserves in-flight worktrees/status until explicit `Terminate`.
        inflight_ws = wf.workspaces_directory / "2-Inflight"
        write_private_text(inflight_ws / "kernel.py", "x = 2\n")
        cand_id = wf.exploration_pool.add(
            ExplorationItem(
                name="Inflight",
                description="Active candidate when budget cap hit",
                parent_exploration_ids=["0"],
                status="exploring",
                code_workspace_path=str(inflight_ws),
            ),
            task_revision_number=1,
        )
        exp_cand_id = wf.exploration_pool.add(
            ExplorationItem(
                name="InflightExp",
                description="Running experiment when budget cap hit",
                parent_exploration_ids=["0"],
                status="exploring",
                code_workspace_path=str(inflight_ws),
                experiment_spec="Run 300s benchmark",
            ),
            task_revision_number=1,
        )
        queued_cand_id = wf.exploration_pool.add(
            ExplorationItem(
                name="QueuedExp",
                description="Queued experiment when budget cap hit",
                parent_exploration_ids=["0"],
                status="queued_for_experiment",
                code_workspace_path=str(inflight_ws),
            ),
            task_revision_number=1,
        )
        rejected_cand_id = wf.exploration_pool.add(
            ExplorationItem(
                name="RejectedDup",
                description="Duplicate direction rejected before measurement",
                parent_exploration_ids=["0"],
                status="rejected",
                analysis_summary="Duplicate of active sibling.",
            ),
            task_revision_number=1,
        )
        assert (
            cand_id is not None
            and exp_cand_id is not None
            and queued_cand_id is not None
            and rejected_cand_id is not None
        )
        exp_wg = wf.experiments.ensure_experimenter_workgroup("budget-exp")
        budget_exp = ExperimenterAgent(
            "experimenter-1",
            exp_wg,
            AgentConfig(harness="pi", model="gpt-5.4"),
            workflow=wf,
        )
        wf.experiments.members = [budget_exp]
        wf.experiments.resource_units = {"gpu0": "A100"}
        wf.experiments.queue_exploration_item_for_experiment(exp_cand_id)
        wf.exploration_pool.update(exp_cand_id, status="experimenting")
        wf.experiments.entries[exp_cand_id].assign_launch(budget_exp, ("gpu0",), time.monotonic())
        active_sibs = wf.exploration_pool.active_items_summary(exclude_id=cand_id)
        active_sib_ids = {str(entry["id"]) for entry in active_sibs}
        if (
            exp_cand_id not in active_sib_ids
            or queued_cand_id not in active_sib_ids
            or cand_id in active_sib_ids
            or rejected_cand_id in active_sib_ids
        ):
            raise AssertionError(f"Unexpected `active_items_summary`: {active_sibs!r}")
        cur_sub = wf.task.current_task.task_submission
        wf.task.publish_task(
            cur_sub.model_copy(
                update={
                    "constraints": cur_sub.constraints.model_copy(
                        update={"time_budget": 300.0, "cost_budget": 10.0}
                    )
                }
            )
        )
        from forersi.agent_runtimes.usage import SessionUsageSummary, TokenUsage

        wf.node_usage_loaded = True
        wf.by_node_usage[cand_id] = TokenUsage(
            turns=4,
            input_tokens=40_000,
            cache_read_tokens=160_000,
            output_tokens=5_000,
            cost_usd=0.85,
            priced_tokens=205_000,
        )
        wf.cached_usage_summary = SessionUsageSummary(
            total=TokenUsage(
                turns=18,
                input_tokens=120_000,
                cache_read_tokens=480_000,
                output_tokens=25_000,
                cost_usd=3.40,
                priced_tokens=625_000,
            ),
            by_node=dict(wf.by_node_usage),
        )
        pace = wf.pace_telemetry()
        cand_spend = wf.node_spend_telemetry(cand_id)
        watchdog_budget = wf.task.budget_status()
        if (
            pace is None
            or pace.get("session_calls") != 18
            or pace.get("session_cost_usd") != "$3.40"
            or pace.get("cache_hit_rate") != "80%"
            or "remaining_seconds" in pace
            or "time_budget_seconds" in pace
            or "cost_budget_usd" in pace
            or "avg_cost_per_mature" in pace
            or "new_mature_nodes" in pace
            or cand_spend is None
            or cand_spend.get("turns") != 4
            or cand_spend.get("cost_usd") != "$0.85"
            or watchdog_budget is None
            or watchdog_budget.get("time_budget_seconds") != 300
            or watchdog_budget.get("cost_budget_usd") != 10.0
            or watchdog_budget.get("remaining_seconds") is None
        ):
            raise AssertionError(
                f"Unexpected pace/node/budget telemetry: pace={pace!r}, node={cand_spend!r}, budget={watchdog_budget!r}"
            )
        from pydantic import ValidationError

        from forersi.workflow_runtimes.exploration_pool import ExplorationSubmission

        try:
            ExplorationSubmission(
                name="BadEst",
                description="Explorer must not guess runtime seconds",
                parent_exploration_ids=["0"],
                estimated_seconds=120,  # type: ignore[call-arg]
            )
            raise AssertionError("Expected `ExplorationSubmission` to reject `estimated_seconds`.")
        except ValidationError:
            pass
        rendered_sel = wf.render_role_prompt(
            "explorer/select_direction.j2",
            {
                "task_file": wf.task.current_revision_file,
                "workspaces_directory": wf.workspaces_directory,
                "record_draft_path": wf.session_directory / "draft.md",
                "tool": "submit_exploration_item",
                "comparison_catalog": [],
                "feedback": None,
                "explorer_name": "explorer-1",
                "selecting_peers": ["explorer-2", "explorer-3"],
                "active_items": active_sibs,
            },
        )
        rendered_conc_spend = wf.render_role_prompt(
            "explorer/conclude_exploration.j2",
            {
                "task_file": wf.task.current_revision_file,
                "feedback": None,
                "exploration_item": wf.exploration_pool.get(cand_id),
                "exploration_record_path": wf.exploration_pool.exploration_record_path(cand_id),
                "record_draft_path": wf.session_directory / "conc-draft.md",
                "comparison_catalog": [],
                "node_spend": cand_spend,
                "tool": "submit_next_action",
            },
            exploration_id=cand_id,
        )
        from forersi.workflows.task.default.subflows.experiment_leases import (
            watchdog_snapshot,
        )

        rendered_wd = wd_wf.render_role_prompt(
            "auditor/review.j2",
            {
                "review_number": 2,
                "revision": 2,
                "task_file": wf.task.current_revision_file,
                "target_session_dir": wf.session_directory,
                "is_attached": True,
                "wake_reasons": (),
                "draft_report_path": wf.session_directory / "watchdog.md",
                "target_snapshot": None,
                "live_queues": watchdog_snapshot(wf.experiments),
                "target_context": {
                    "usage_summary": pace,
                    "budget_status": watchdog_budget,
                },
                "active_staged_candidate_id": None,
                "staged_items": (),
                "feedback": None,
                "stage_tool": "stage_knowledge_intervention",
                "tool": "submit_watchdog_audit",
            },
        )
        if (
            "Session budget status:" in rendered_sel
            or "Session resource telemetry:" not in rendered_sel
            or "Active in-flight branches" not in rendered_sel
            or "Concurrent Explorers currently selecting" not in rendered_sel
            or "Session resource telemetry:" not in rendered_conc_spend
            or "Current node usage:" not in rendered_conc_spend
            or "budget_status" not in rendered_wd
        ):
            raise AssertionError(
                f"Unexpected telemetry/sibling context in prompts:\n{rendered_sel}\n---\n{rendered_conc_spend}\n---\n{rendered_wd}"
            )
        tracked_res = wf.experiments.track_member_experiment(
            budget_exp,
            exp_cand_id,
            "running",
            "host=zxcpu1 gpu=0",
            experiment_commands=["bash run.sh"],
            estimated_seconds=600,
        )
        if "budget_warning" in tracked_res:
            raise AssertionError(f"Unexpected slacking-inducing `budget_warning`: {tracked_res!r}")
        budget_stop_obj = TaskStop("budget", "Task cost budget exhausted ($5.10 / $5.00).", 1)
        wf.task.record_stop(budget_stop_obj)
        if not wf.is_resumable_shutdown:
            raise AssertionError(
                "Expected `is_resumable_shutdown` immediately on budget exhaustion."
            )
        await wf.experiments.check_member_experiments(budget_exp, (exp_cand_id,))
        wf.shutting_down = True
        wf.finalize_progress(completed=False, task_stop=budget_stop_obj)
        if (
            wf.exploration_pool.get(cand_id).status != "exploring"
            or wf.exploration_pool.get(exp_cand_id).status != "experimenting"
            or wf.experiments.entries[exp_cand_id].resume_pin is None
            or exp_cand_id not in wf.checkpoint.interrupted_runs
            or not inflight_ws.is_dir()
            or wf.report_outcome != budget_stop_obj.reason
        ):
            raise AssertionError(
                "Budget exhaustion prematurely clobbered in-flight candidate or running experiment: "
                f"cand={wf.exploration_pool.get(cand_id).status!r}, "
                f"exp={wf.exploration_pool.get(exp_cand_id).status!r}, "
                f"ir={list(wf.checkpoint.interrupted_runs)!r}, "
                f"stop={wf.task.stop_decision!r}, out={wf.report_outcome!r}"
            )
        wf.exploration_pool.update(rejected_cand_id, analysis_summary="冗长拒绝说明 " * 80)
        wf.request_report_refresh()
        await asyncio.gather(wf.ensure_fresh_report(), wf.ensure_fresh_report())
        if wf.report_flushed_seq < wf.report_dirty_seq:
            raise AssertionError("Expected `ensure_fresh_report` to flush dirty sequence.")
        zh_paused_report = write_task_report(
            wf.exploration_pool,
            "测试预算耗尽暂停展示",
            outcome=wf.report_outcome,
        ).read_text(encoding="utf-8")
        if (
            "探索中（已暂停）" not in zh_paused_report
            or "实验中（已暂停）" not in zh_paused_report
            or "已暂停（预计 10m）" not in zh_paused_report
            or "排队待测（已暂停）" not in zh_paused_report
            or "已拒绝 | \\<1s | 未测量 | 冗长拒绝说明" not in zh_paused_report
            or "…" not in zh_paused_report
            or ("冗长拒绝说明 " * 60) in zh_paused_report
            or "评测运行中" in zh_paused_report
        ):
            raise AssertionError(
                f"Unexpected Chinese paused `report.md` statuses:\n{zh_paused_report}"
            )
        en_paused_report = write_task_report(
            wf.exploration_pool,
            "Verify paused budget report",
            outcome=wf.report_outcome,
        ).read_text(encoding="utf-8")
        if (
            "exploring (paused)" not in en_paused_report
            or "experimenting (paused)" not in en_paused_report
            or "Paused (est. 10m)" not in en_paused_report
            or "Queued (paused)" not in en_paused_report
            or "Running (est." in en_paused_report
        ):
            raise AssertionError(
                f"Unexpected English paused `report.md` statuses:\n{en_paused_report}"
            )
        forersi.TaskDefaultWorkflow.finalize_paused_session_stop(
            wf.session_directory, "Stopped from UI"
        )
        final_stop = read_task_stop(wf.session_directory)
        if (
            wf.exploration_pool.get(cand_id).status != "retired"
            or wf.exploration_pool.get(exp_cand_id).status != "retired"
            or wf.exploration_pool.get(queued_cand_id).status != "retired"
            or final_stop is None
            or final_stop.cause != "operator"
        ):
            raise AssertionError(
                f"Explicit `Terminate` did not finalize budget-stopped session: {final_stop!r}"
            )


async def verify_multi_gpu_experimenter_dispatch() -> None:
    """Verify 2 Experimenters saturate 4 GPUs in one batch, avoid 60s PID churn, and coalesce 3-GPU runs."""
    import forersi
    from forersi import WorkflowConfig
    from forersi.config import AgentConfig
    from forersi.utils.paths import write_private_text
    from forersi.workflow_runtimes import ExperimentReport, ExplorationItem
    from forersi.workflow_runtimes.task import (
        AgentAllocation,
        AgentTeam,
        ExperimentResources,
        Resource,
        TaskConstraints,
        TaskSubmission,
    )
    from forersi.workflows.task.default.agents.experimenter.agent import (
        ExperimenterAgent,
    )
    from forersi.workflows.task.default.subflows.experiment_subflow import (
        ExperimentSubflow,
    )
    from forersi.workflows.task.default.subflows.exploration_subflow import (
        ExplorationSubflow,
    )

    class DeterministicExperimenter(ExperimenterAgent):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)  # type: ignore[arg-type]
            self.dispatched_batches: list[tuple[str, ...]] = []
            self.reclaimed_batches: list[tuple[str, ...]] = []

        async def reclaim_cleanup_holds(self, cleanup_ids: tuple[str, ...]) -> None:
            self.reclaimed_batches.append(cleanup_ids)
            for cid in cleanup_ids:
                self.workflow.experiments.confirm_cleanup(cid, "verified GPU processes terminated")

        async def run_experiments(  # type: ignore[override]
            self,
            assignments: object = (),
            *,
            menu_item_ids: object = (),
            wave_index: int = 1,
            wave_size: int = 1,
            wave_peers: object = (),
        ) -> str | None:
            from forersi.workflows.task.default.subflows.experiment_leases import (
                free_units as pool_free_units,
            )
            from forersi.workflows.task.default.subflows.experiment_leases import (
                reusable_member_units as pool_reusable_units,
            )
            from forersi.workflows.task.default.subflows.experiment_leases import (
                unit_warm_level as pool_unit_warm_level,
            )

            del wave_peers
            team = self.workflow.experiments
            pairs = list(assignments)  # type: ignore[call-overload]
            claimed_ids: list[str] = [eid for eid, _ in pairs]
            menu_ids = list(menu_item_ids)  # type: ignore[call-overload]
            if menu_ids:
                now = time.monotonic()
                free_now = list(pool_free_units(team))
                remaining_peers = max(1, wave_size - wave_index + 1)
                target_share = (
                    max(1, (len(free_now) + remaining_peers - 1) // remaining_peers)
                    if free_now
                    else 1
                )
                units_claimed = 0
                # Prefer warm-affine candidates first, then clean menu order (just like an Experimenter).
                scored_menu = sorted(
                    menu_ids,
                    key=lambda cid: (
                        -max(
                            (
                                pool_unit_warm_level(
                                    team,
                                    self.workflow.exploration_pool.get(cid),
                                    u,
                                    set(free_now),
                                    now,
                                )
                                for u in free_now
                            ),
                            default=0,
                        ),
                        menu_ids.index(cid),
                    ),
                )
                if wave_size > 1:
                    strided = [
                        *scored_menu[wave_index - 1 :: wave_size],
                        *scored_menu,
                    ]
                    scored_menu = list(dict.fromkeys(strided))
                for cid in scored_menu:
                    c_entry = team.entries.get(cid)
                    if c_entry is None or not c_entry.is_team_waiting:
                        continue
                    c_item = self.workflow.exploration_pool.get(cid)
                    needed = max(1, c_item.required_units)
                    free_now = list(pool_free_units(team))
                    if len(free_now) >= needed:
                        if units_claimed >= target_share and claimed_ids:
                            break
                        warm_sorted = sorted(
                            free_now,
                            key=lambda u: (
                                -pool_unit_warm_level(team, c_item, u, set(free_now), now),
                                int(u.removeprefix("gpu")) % wave_size != (wave_index - 1)
                                if u.startswith("gpu") and wave_size > 1
                                else False,
                                free_now.index(u),
                            ),
                        )
                        picked_units = warm_sorted[:needed]
                        team.claim_member_experiment(
                            self, cid, picked_units, "Selected from pending menu"
                        )
                        claimed_ids.append(cid)
                        units_claimed += needed
                    elif (
                        needed == 1
                        and not free_now
                        and team.member_capacity.get(self) == "multiplex_once"
                    ):
                        own_reusable = list(pool_reusable_units(team, self))
                        if own_reusable:
                            team.claim_member_experiment(
                                self, cid, own_reusable[:1], "Multiplexed onto leased unit"
                            )
                            claimed_ids.append(cid)
                            break
                    elif needed > len(free_now) and not claimed_ids:
                        # Reserve free unit(s) to coalesce multi-GPU candidate `#5` without starvation.
                        team.track_member_experiment(
                            self,
                            cid,
                            "waiting_for_capacity",
                            f"Coalescing {needed} GPUs for #{cid}",
                            required_units=needed,
                        )
                        return None

            batch_ids = tuple(claimed_ids)
            if batch_ids:
                self.dispatched_batches.append(batch_ids)
            for eid in batch_ids:
                if eid == "4":
                    team.finish_measurement(
                        eid,
                        ExperimentReport(
                            text="Fast 1-GPU screen complete.",
                            summary="screen ok",
                            resources_released=True,
                            experiment_commands=["python bench.py"],
                            estimated_seconds=20,
                        ),
                    )
                    self.turn_settled_ids.add(eid)
                else:
                    fast_tracked = team.track_member_experiment(
                        self,
                        eid,
                        "running",
                        f"host=zxcpu1 units={team.entries[eid].leased_units}",
                        experiment_commands=["bash run_fast_screen.sh"],
                        estimated_seconds=180,
                        pid=os.getpid(),
                    )
                    if float(fast_tracked["next_check_in_seconds"]) <= 240.0:  # type: ignore[arg-type]
                        raise AssertionError(
                            f"Expected <=300s fast screen to wait on 2s OS PID exit / overrun horizon without 2-4m polling churn, got {fast_tracked}"
                        )
                    first_tracked = team.track_member_experiment(
                        self,
                        eid,
                        "running",
                        f"host=zxcpu1 units={team.entries[eid].leased_units}",
                        experiment_commands=["bash run_wrapper.sh"],
                        estimated_seconds=600,
                        pid=os.getpid(),
                    )
                    if not (240.0 <= float(first_tracked["next_check_in_seconds"]) <= 480.0):  # type: ignore[arg-type]
                        raise AssertionError(
                            f"Expected long candidate run (>=360s) to schedule coarse periodic_progress_check (240-480s), got {first_tracked}"
                        )
                    tracked = team.track_member_experiment(
                        self,
                        eid,
                        "running",
                        f"host=zxcpu1 units={team.entries[eid].leased_units}",
                        pid=os.getpid(),
                    )
                    if not (240.0 <= float(tracked["next_check_in_seconds"]) <= 480.0):  # type: ignore[arg-type]
                        raise AssertionError(
                            f"Expected coarse recurring periodic_progress_check on long PID run (240-480s), got {tracked}"
                        )
            return None

    with tempfile.TemporaryDirectory(prefix="frsi-multigpu-") as tmp:
        scratch = Path(tmp).resolve()
        wf = forersi.TaskDefaultWorkflow(
            WorkflowConfig(workflow_name="task-default"),
            scratch / "session",
            cache_directory=scratch / "cache",
        )
        roles = {
            "Experimenter": [
                AgentAllocation(harness="pi", model="gpt-5.4", effort="high", quota=2)
            ],
        }
        units = {f"gpu{i}": "A100-80GB" for i in range(4)}
        wf.task.publish_task(
            TaskSubmission(
                goal="Test 2-Experimenter 4-GPU batching and 3-GPU coalescing",
                constraints=TaskConstraints(
                    common_constraints={},
                    resources=Resource(
                        deployment_resources={"gpu": "1xA100"},
                        experiment_resources=ExperimentResources(units=units),
                    ),
                    stop_conditions=[],
                    time_budget=None,
                ),
                agent_team=AgentTeam(roles=roles, watchdog_interval_seconds=None, team_comments=[]),
                environment_variables={},
                task_comments=[],
            )
        )
        wf.exploration = ExplorationSubflow(wf, "w1")
        wf.experiments = ExperimentSubflow(wf, "w1")
        team = wf.experiments
        team.resource_units = dict(units)
        team.pending_team_revision = None
        exp_wg = team.ensure_experimenter_workgroup()
        exp1 = DeterministicExperimenter(
            "experimenter-1", exp_wg, AgentConfig(harness="pi", model="gpt-5.4"), workflow=wf
        )
        exp2 = DeterministicExperimenter(
            "experimenter-2", exp_wg, AgentConfig(harness="pi", model="gpt-5.4"), workflow=wf
        )
        team.members = [exp1, exp2]

        ws = wf.workspaces_directory / "cand"
        write_private_text(ws / "run.py", "print('ok')\n")
        wf.exploration_pool.add(
            ExplorationItem(name="Baseline", description="Base", status="mature"),
            task_revision_number=1,
        )
        for idx, req_units in ((1, 1), (2, 1), (3, 1), (4, 1), (5, 3), (6, 1)):
            cid = wf.exploration_pool.add(
                ExplorationItem(
                    name=f"Cand-{idx}",
                    description=f"Test {idx}",
                    parent_exploration_ids=["0"],
                    code_workspace_path=str(ws),
                    experiment_spec=f"Measure item {idx}",
                    required_units=req_units,
                    status="exploring",
                ),
                task_revision_number=1,
            )
            team.queue_exploration_item_for_experiment(cid)

        from forersi.workflows.task.default.subflows.experiment_leases import (
            describe_member_runs,
            describe_peer_runs,
            free_units,
            ordered_waiting_ids,
            unit_warm_level,
            watchdog_snapshot,
        )

        # Wave 1: 2 Experimenters self-select 2 items each from the menu, saturating all 4 GPUs at once.
        async with asyncio.TaskGroup() as tg:
            team.dispatch_to_idle_experimenters(tg)
        wave1_claimed = (*exp1.dispatched_batches[0], *exp2.dispatched_batches[0])
        if (
            len(exp1.dispatched_batches) != 1
            or len(exp2.dispatched_batches) != 1
            or len(exp1.dispatched_batches[0]) != 2
            or len(exp2.dispatched_batches[0]) != 2
            or set(wave1_claimed) != {"1", "2", "3", "4"}
        ):
            raise AssertionError(
                f"Expected 2x2 parallel menu claim across 4 GPUs, got {exp1.dispatched_batches} / {exp2.dispatched_batches}"
            )
        if len(describe_peer_runs(team, exp2)) != 2:
            raise AssertionError(
                f"Expected peer_active_runs visibility, got {describe_peer_runs(team, exp2)}"
            )

        # Item 4 finished (`gpu3` free), while items 1, 2, 3 occupy `gpu0..gpu2`.
        # Wave 2 wakes 1 Experimenter on the menu `[#5 (3 GPUs), #6 (1 GPU)]`, which marks `#5` as
        # `waiting_for_capacity(required_units=3)` to coalesce 3 GPUs; a subsequent dispatch tick
        # must stay completely quiet (`reserved_free_count == 1`, zero duplicate wakeup).
        async with asyncio.TaskGroup() as tg:
            team.dispatch_to_idle_experimenters(tg)
        batches_after_coalesce = (len(exp1.dispatched_batches), len(exp2.dispatched_batches))
        async with asyncio.TaskGroup() as tg:
            team.dispatch_to_idle_experimenters(tg)
        if (
            team.entries["6"].is_active_assignment
            or team.entries["5"].is_active_assignment
            or (len(exp1.dispatched_batches), len(exp2.dispatched_batches))
            != batches_after_coalesce
        ):
            raise AssertionError(
                "Trailing 1-GPU item stole free unit or busy-looped reserved 3-GPU coalescing."
            )

        # Release items 1 and 3 (`gpu0` and `gpu2`); 3 GPUs (`gpu0, gpu2, gpu3`) are now free for item 5!
        for done_id in ("1", "3"):
            team.finish_measurement(
                done_id,
                ExperimentReport(
                    text="Done",
                    summary="ok",
                    resources_released=True,
                    experiment_commands=["bash run_wrapper.sh"],
                    estimated_seconds=600,
                ),
            )
        async with asyncio.TaskGroup() as tg:
            team.dispatch_to_idle_experimenters(tg)
        if (
            team.entries["5"].leased_units != ("gpu0", "gpu2", "gpu3")
            or team.entries["2"].leased_units != ("gpu1",)
            or free_units(team) != ()
        ):
            raise AssertionError(
                f"Expected 3-GPU item #5 + 1-GPU item #2 to saturate all 4 GPUs, got entries={team.entries}"
            )

        # Out-of-band reactive background wakeup (`active_step_calls is None`) must allow both
        # `track_experiment` and `submit_experiment_report`, and skip redundant `check_experiments` polls.
        from forersi.workflows.task.default.agents.experimenter.tools import (
            confirm_experiment_cleanup,
            submit_experiment_report,
            track_experiment,
        )

        if exp2.active_step_calls is not None:
            raise AssertionError("Expected `exp2.active_step_calls` to be `None` between steps.")
        tracked_oob = await track_experiment(
            exploration_id="2",
            state="running",
            note="Reactive background check on gpu1",
            check_after_seconds=300.0,
            experimenter=exp2,
        )
        if (
            tracked_oob.get("state") != "running"
            or await exp2.check_experiments(("2",)) is not None
        ):
            raise AssertionError(
                "Out-of-step `track_experiment` or `check_experiments` skip failed."
            )
        item2_dir = wf.exploration_pool.item_directory("2", "Cand-2")
        write_private_text(item2_dir / "experiment_report.md", "Reactive wakeup finished item 2.\n")
        write_private_text(
            item2_dir / "experiment_report.json",
            json.dumps(
                {
                    "exploration_id": "2",
                    "experiment_commands": ["bash run_wrapper.sh"],
                    "estimated_seconds": 120,
                    "experiment_summary": "Completed via reactive wakeup",
                    "resources_released": True,
                    "measurements": [],
                }
            )
            + "\n",
        )
        submitted_oob = await submit_experiment_report(exploration_id="2", experimenter=exp2)
        if (
            submitted_oob != {"exploration_id": "2"}
            or "2" in team.entries
            or free_units(team) != ("gpu1",)
            or await exp2.check_experiments(("2",)) is not None
        ):
            raise AssertionError(
                "Out-of-step `submit_experiment_report` did not release gpu1 cleanly."
            )

        # Settle #5 (`gpu0, gpu2, gpu3`) via unconfirmed cleanup first, then verify Experimenter
        # `confirm_experiment_cleanup` releases the held units directly without involving Coordinator.
        team.finish_measurement(
            "5",
            ExperimentReport(
                text="Done 5 (orphan worker check needed)",
                summary="cleanup hold",
                resources_released=False,
                experiment_commands=["bash run.sh"],
                estimated_seconds=600,
            ),
        )
        if team.entries["5"].phase != "cleanup_pending" or free_units(team) != ("gpu1",):
            raise AssertionError(
                f"Expected `cleanup_pending` hold on #5, got {team.entries.get('5')!r}"
            )
        cleaned_res = await confirm_experiment_cleanup(
            exploration_id="5",
            evidence="nvidia-smi verified 0 MiB on gpu0, gpu2, gpu3",
            experimenter=exp1,
        )
        if (
            cleaned_res != {"exploration_id": "5"}
            or "5" in team.entries
            or free_units(team) != ("gpu0", "gpu1", "gpu2", "gpu3")
        ):
            raise AssertionError(
                "Experimenter `confirm_experiment_cleanup` did not release #5 units."
            )

        # Verify external shared-cluster contention backoff (`not other_claiming`): returns 30s backoff without raising.
        team.entries["6"].assign_launch(exp1, ("gpu0",), time.monotonic())
        ext_deferred = team.track_member_experiment(
            exp1,
            "6",
            "waiting_for_capacity",
            "External lab jobs temporarily occupy physical A100s",
        )
        if (
            ext_deferred.get("state") != "waiting_for_capacity"
            or ext_deferred.get("retry_after_seconds") != 30.0
            or "6" in ordered_waiting_ids(team)
        ):
            raise AssertionError(
                f"Expected 30s external-capacity backoff for #6, got {ext_deferred}"
            )
        team.entries.pop("6", None)
        wf.exploration_pool.update("1", status="mature")
        wf.exploration_pool.update("2", status="mature")

        cold_long_id = wf.exploration_pool.add(
            ExplorationItem(
                name="Cold-Long",
                description="Long cold benchmark",
                parent_exploration_ids=["0"],
                code_workspace_path=str(ws),
                experiment_spec="Run 1200s full",
                estimated_seconds=1200,
                status="exploring",
            ),
            task_revision_number=1,
        )
        fast_screen_id = wf.exploration_pool.add(
            ExplorationItem(
                name="Fast-Screen",
                description="Targeted screen",
                parent_exploration_ids=["0"],
                code_workspace_path=str(ws),
                experiment_spec="Run targeted screen",
                status="exploring",
            ),
            task_revision_number=1,
        )
        hot_reuse_id = wf.exploration_pool.add(
            ExplorationItem(
                name="Hot-Reuse",
                description="Direct child of #2 reusing warm state on gpu1",
                parent_exploration_ids=["2"],
                code_workspace_path=str(ws),
                experiment_spec="Reuse hot #2 state",
                status="exploring",
            ),
            task_revision_number=1,
        )
        critical_synth_id = wf.exploration_pool.add(
            ExplorationItem(
                name="Crit-Synth",
                description="High-priority multi-parent synthesis",
                parent_exploration_ids=["0", "1"],
                code_workspace_path=str(ws),
                experiment_spec="Synthesize 0+1",
                status="exploring",
            ),
            task_revision_number=1,
        )
        team.queue_exploration_item_for_experiment(
            cold_long_id, priority="low", evaluation_mode="full"
        )
        team.queue_exploration_item_for_experiment(
            fast_screen_id, priority="normal", evaluation_mode="screen"
        )
        team.queue_exploration_item_for_experiment(hot_reuse_id, priority="normal")
        team.queue_exploration_item_for_experiment(
            critical_synth_id, priority="high", evaluation_mode="full"
        )

        from forersi.workflows.task.default.subflows.experiment_tracking import (
            ACTIVITY_SAMPLE_INTERVAL_SECONDS,
            MIN_OVERRUN_CHECK_SECONDS,
            PROCESS_TREE_STALL_SECONDS,
            ExperimentEntry,
            RunningExperiment,
            sample_process_tree_activity,
            tracked_pid_create_time,
        )

        # Even if `exp2` subsequently touched `gpu0` on an unrelated run, `gpu1`'s per-unit warm
        # lineage from `#2` remains intact (`unit_warm_states` is keyed by physical unit).
        team.unit_warm_states["gpu0"] = team.unit_warm_states["gpu1"].__class__(
            owner=exp2,
            last_item_id="0",
            lineage_ids=frozenset({"0"}),
            note="unrelated cold run on gpu0",
            updated_at=time.monotonic(),
        )

        # Arrival order in `ordered_waiting_ids` stays clean FIFO without Python heuristic re-sorting.
        ranked_before = ordered_waiting_ids(team)
        if ranked_before != (cold_long_id, fast_screen_id, hot_reuse_id, critical_synth_id):
            raise AssertionError(
                f"Expected arrival FIFO order without Python dispatch-sorting, got {ranked_before}"
            )

        # Restrict to 1 free GPU (`gpu0`, `gpu2`, `gpu3` temporarily leased) + both Experimenters idle:
        # `wave_size == 1` wakes ONLY warm-affine `exp2` (`gpu1`), which self-selects `hot_reuse_id` onto `gpu1`.
        hold_future: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        team.entries["hold"] = ExperimentEntry(
            exploration_id="hold",
            completion=hold_future,
            phase="cleanup_pending",
            leased_units=("gpu0", "gpu2", "gpu3"),
        )
        exp1.dispatched_batches.clear()
        exp2.dispatched_batches.clear()
        async with asyncio.TaskGroup() as tg:
            team.dispatch_to_idle_experimenters(tg)
        team.entries.pop("hold", None)
        if not exp2.dispatched_batches or exp1.dispatched_batches:
            raise AssertionError(
                f"Expected warm-affine Experimenter `exp2` (`gpu1`) to wake alone, got exp1={exp1.dispatched_batches}, exp2={exp2.dispatched_batches}"
            )
        first_picked = exp2.dispatched_batches[0][0]
        if first_picked != hot_reuse_id or team.entries[first_picked].leased_units != ("gpu1",):
            raise AssertionError(
                f"Expected `hot_reuse_id` claimed on warm unit `gpu1`, got picked={first_picked}, entry={team.entries.get(first_picked)}"
            )

        # Verify atomic `claim_experiment` race protection and `return_queued_experiment` (`retire=True` & `retire=False`).
        from forersi.workflows.task.default.agents.experimenter.tools import (
            claim_experiment,
            return_queued_experiment,
        )

        team.busy_members.add(exp1)
        try:
            try:
                await claim_experiment(
                    exploration_id=first_picked,
                    resource_ids=["gpu0"],
                    reason="Concurrent duplicate claim test",
                    experimenter=exp1,
                )
                raise AssertionError(
                    "Expected `claim_experiment` to reject item already claimed by `exp2`."
                )
            except Exception as claim_err:
                if "already claimed" not in str(
                    claim_err
                ) or "Remaining unclaimed queued items" not in str(claim_err):
                    raise AssertionError(
                        f"Unexpected `claim_experiment` contention error: {claim_err}"
                    ) from claim_err
        finally:
            team.busy_members.discard(exp1)

        returned_dup = await return_queued_experiment(
            exploration_id=fast_screen_id,
            reason="Duplicate twin of settled #4 screen",
            retire=True,
            experimenter=exp1,
        )
        if (
            returned_dup.get("status") != "retired"
            or fast_screen_id in team.entries
            or wf.exploration_pool.get(fast_screen_id).status != "retired"
        ):
            raise AssertionError(
                f"Expected `return_queued_experiment(retire=True)` to retire item: {returned_dup}"
            )

        returned_fix = await return_queued_experiment(
            exploration_id=critical_synth_id,
            reason="Missing benchmark entry flag in experiment_spec; fix before GPU launch",
            retire=False,
            experimenter=exp1,
        )
        if (
            returned_fix.get("status") != "returned_to_explorer"
            or critical_synth_id in team.entries
            or wf.exploration_pool.get(critical_synth_id).status != "exploring"
            or wf.exploration.pop_fast_fix_implementation() is None
        ):
            raise AssertionError(
                f"Expected `return_queued_experiment(retire=False)` to fast-bounce item to Explorer: {returned_fix}"
            )
        team.restored_hints.pop(critical_synth_id, None)

        # Verify unit-scoped warm affinity: unrelated unit `gpu3` scores 0, and overwriting `gpu1`
        # with an unrelated run evicts `#2`'s hot direct-child affinity on `gpu1`.
        hot_item = wf.exploration_pool.get(hot_reuse_id)
        if unit_warm_level(team, hot_item, "gpu3", {"gpu3"}, time.monotonic()) >= 2:
            raise AssertionError(
                "Unrelated unit `gpu3` should not score hot lineage affinity >= 2."
            )
        team.finish_measurement(
            first_picked,
            ExperimentReport(
                text="Done first_picked",
                summary="ok",
                resources_released=True,
                experiment_commands=["bash run.sh"],
                estimated_seconds=60,
            ),
        )
        team.entries[cold_long_id].assign_launch(exp2, ("gpu1",), time.monotonic())
        team.finish_measurement(
            cold_long_id,
            ExperimentReport(
                text="Done cold_long",
                summary="ok",
                resources_released=True,
                experiment_commands=["bash run.sh"],
                estimated_seconds=1200,
            ),
        )
        if unit_warm_level(team, hot_item, "gpu1", {"gpu1"}, time.monotonic()) != 0:
            raise AssertionError(
                f"Expected cold unrelated run on `gpu1` to overwrite `#2` warm lineage, got {team.unit_warm_states.get('gpu1')!r}"
            )

        # Drain remaining queued items from prior ranking check, then verify orthogonal capacity,
        # continuous auto-compacted Experimenter conversations (never wiped at 90k/180k thresholds),
        # and conversation-preserving in-place MCP tool refresh (`refresh_tools_if_needed`):
        # 1) `set_member_capacity(exp1, False, ...)` (`pause_member=False`) never pauses free-unit
        #    dispatch, whereas `pause_member=True` holds dispatches during host saturation.
        # 2) Both `95k` and `185k` Experimenter conversations stay intact across active runs and
        #    drained waves while `pending_tool_refresh` reconnects in place without amnesia.
        # 3) Multiplexing onto already-leased `gpu0` happens ONLY after `accept_additional=True`.
        from forersi.agent_runtimes.usage import latest_member_prompt_tokens

        def append_exp1_prompt_tokens(prompt_tokens: int) -> None:
            exp1.agent_runtime.session_directory.mkdir(parents=True, exist_ok=True)
            rec = exp1.agent_runtime.record_file
            with rec.open("a", encoding="utf-8") as fh:
                if rec.stat().st_size == 0:
                    fh.write(
                        json.dumps({"type": "session", "id": f"pi-exp1-{prompt_tokens}"}) + "\n"
                    )
                fh.write(
                    json.dumps(
                        {
                            "id": f"m-{prompt_tokens}",
                            "message": {
                                "role": "assistant",
                                "model": "gpt-5.4",
                                "provider": "openai",
                                "usage": {
                                    "input": prompt_tokens,
                                    "output": 1_000,
                                    "cacheRead": 0,
                                    "cacheWrite": 0,
                                },
                            },
                        }
                    )
                    + "\n"
                )

        team.entries.clear()
        exp1.dispatched_batches.clear()
        exp2.dispatched_batches.clear()

        bg_base_id = wf.exploration_pool.add(
            ExplorationItem(
                name="Compact-BG-0",
                description="Active background run on gpu0",
                parent_exploration_ids=["0"],
                code_workspace_path=str(ws),
                experiment_spec="Run 600s on gpu0",
                status="exploring",
            ),
            task_revision_number=1,
        )
        free_follow_id = wf.exploration_pool.add(
            ExplorationItem(
                name="Compact-Free-1",
                description="Must dispatch onto free gpu1 immediately despite accept_additional=False",
                parent_exploration_ids=["0"],
                code_workspace_path=str(ws),
                experiment_spec="Run 600s on free unit",
                status="exploring",
            ),
            task_revision_number=1,
        )
        pipeline_rot_id = wf.exploration_pool.add(
            ExplorationItem(
                name="Compact-Pipe-2",
                description="Rotates 185k PID-detached pipeline transcript onto free gpu2",
                parent_exploration_ids=["0"],
                code_workspace_path=str(ws),
                experiment_spec="Run 600s on gpu2",
                status="exploring",
            ),
            task_revision_number=1,
        )
        mux_item_id = wf.exploration_pool.add(
            ExplorationItem(
                name="Compact-Mux-3",
                description="Must wait until accept_additional=True when zero free units remain",
                parent_exploration_ids=["0"],
                code_workspace_path=str(ws),
                experiment_spec="Light screen on leased gpu0",
                status="exploring",
            ),
            task_revision_number=1,
        )
        drained_wave_id = wf.exploration_pool.add(
            ExplorationItem(
                name="Compact-Wave-4",
                description="Rotates 95k transcript once active background runs drain",
                parent_exploration_ids=["0"],
                code_workspace_path=str(ws),
                experiment_spec="Run 600s after wave drain",
                status="exploring",
            ),
            task_revision_number=1,
        )
        team.queue_exploration_item_for_experiment(bg_base_id)
        team.busy_members.add(exp2)
        try:
            async with asyncio.TaskGroup() as tg:
                team.dispatch_to_idle_experimenters(tg)
            if (
                team.entries[bg_base_id].leased_units != ("gpu0",)
                or team.entries[bg_base_id].phase != "running"
            ):
                raise AssertionError(
                    f"Expected `{bg_base_id}` running on `gpu0`, got {team.entries.get(bg_base_id)}"
                )
            if not describe_member_runs(team, exp1)[0].get("experiment_commands"):
                raise AssertionError(
                    "Expected `experiment_commands` in `describe_member_runs` for post-rotation recovery."
                )

            from forersi.workflow_runtimes.base_agent import (
                ExpectedToolCalls,
                StepToolCalls,
            )

            team.busy_members.add(exp1)
            try:
                exp1.step_tool_calls = StepToolCalls(
                    ExpectedToolCalls(step="run_experiment", tools=frozenset({"track_experiment"})),
                    attempt_number=1,
                )
                expanded = team.set_member_resources(
                    exp1, ["gpu0", "gpu1"], "parallel 2-GPU run", exploration_id=bg_base_id
                )
                if expanded.get("leased_resources") != ["gpu0", "gpu1"]:
                    raise AssertionError(
                        f"Expected 2-GPU lease expansion during `run_experiment`, got {expanded}"
                    )
                shrunk = team.set_member_resources(
                    exp1, ["gpu0"], "release spare GPU", exploration_id=bg_base_id
                )
                if shrunk.get("leased_resources") != ["gpu0"]:
                    raise AssertionError(f"Expected lease shrink back to `gpu0`, got {shrunk}")
                exp1.step_tool_calls = StepToolCalls(
                    ExpectedToolCalls(
                        step="settle_experiments", tools=frozenset({"submit_experiment_report"})
                    ),
                    attempt_number=1,
                )
                try:
                    team.set_member_resources(
                        exp1, ["gpu0", "gpu1"], "disallowed on settle", exploration_id=bg_base_id
                    )
                    raise AssertionError(
                        "Expected `set_member_resources` to reject `settle_experiments` expansion."
                    )
                except ValueError:
                    pass
            finally:
                exp1.step_tool_calls = None
                team.busy_members.discard(exp1)

            cap_false = team.set_member_capacity(exp1, False, "gpu0 saturated")
            if cap_false.get("new_dispatches_paused") is not False or exp1 in team.member_capacity:
                raise AssertionError(
                    f"Expected `accept_additional=False` not to pause free-unit dispatch: {cap_false}"
                )

            cap_pause = team.set_member_capacity(exp1, False, "host RAM full", pause_member=True)
            if (
                cap_pause.get("new_dispatches_paused") is not True
                or team.list_member_experiments(exp1).get("new_dispatches_paused") is not True
            ):
                raise AssertionError(
                    f"Expected `pause_member=True` to hold member dispatches: {cap_pause}"
                )
            team.queue_exploration_item_for_experiment(free_follow_id)
            async with asyncio.TaskGroup() as tg:
                team.dispatch_to_idle_experimenters(tg)
            if team.entries[free_follow_id].is_active_assignment:
                raise AssertionError(
                    "Expected `pause_member=True` to hold new dispatch while host is saturated."
                )

            # Clear host-saturation pause with `accept_additional=False` (`pause_member=False`).
            team.set_member_capacity(exp1, False, "host RAM recovered")
            write_private_text(wf.runbook_path, "# Runbook\n- Shared host setup ready.\n")
            append_exp1_prompt_tokens(95_000)
            if (
                latest_member_prompt_tokens(
                    wf.session_directory, "experimenters", "experimenter-1", "pi"
                )
                != 95_000
            ):
                raise AssertionError(
                    "Expected 95k prompt tokens on `experimenter-1` before free-unit dispatch."
                )

            async with asyncio.TaskGroup() as tg:
                team.dispatch_to_idle_experimenters(tg)
            if (
                team.entries[free_follow_id].leased_units != ("gpu1",)
                or latest_member_prompt_tokens(
                    wf.session_directory, "experimenters", "experimenter-1", "pi"
                )
                != 95_000
            ):
                raise AssertionError(
                    "Expected `experimenter-1` to lease free `gpu1` while preserving its 95k (<180k) transcript across active runs: "
                    f"entry={team.entries.get(free_follow_id)}, tokens={latest_member_prompt_tokens(wf.session_directory, 'experimenters', 'experimenter-1', 'pi')}"
                )

            # Continuous conversations rely on native CLI auto-compact rather than forced mid-work
            # token-threshold resets: even at `185k` tokens, `exp1` preserves its conversation!
            append_exp1_prompt_tokens(185_000)
            team.queue_exploration_item_for_experiment(pipeline_rot_id)
            async with asyncio.TaskGroup() as tg:
                team.dispatch_to_idle_experimenters(tg)
            if (
                team.entries[pipeline_rot_id].leased_units != ("gpu2",)
                or latest_member_prompt_tokens(
                    wf.session_directory, "experimenters", "experimenter-1", "pi"
                )
                != 185_000
            ):
                raise AssertionError(
                    "Expected 185k continuous Experimenter conversation to stay intact (no forced token-threshold wipe) while leasing `gpu2`: "
                    f"entry={team.entries.get(pipeline_rot_id)}, tokens={latest_member_prompt_tokens(wf.session_directory, 'experimenters', 'experimenter-1', 'pi')}"
                )

            # Verify hot-mounted MCP tool refresh (`pending_tool_refresh`) reconnects in place
            # without resetting or wiping the saved conversation.
            reconnect_calls = 0
            orig_reconnect = exp1.agent_runtime.reconnect

            async def count_reconnect(*, initial_state: str = "sleeping") -> bool:
                nonlocal reconnect_calls
                del initial_state
                reconnect_calls += 1
                return True

            exp1.agent_runtime.reconnect = count_reconnect  # type: ignore[method-assign]
            try:
                exp1.pending_tool_refresh = True
                await exp1.refresh_tools_if_needed()
            finally:
                exp1.agent_runtime.reconnect = orig_reconnect  # type: ignore[method-assign]
            if (
                reconnect_calls != 1
                or exp1.pending_tool_refresh
                or latest_member_prompt_tokens(
                    wf.session_directory, "experimenters", "experimenter-1", "pi"
                )
                != 185_000
            ):
                raise AssertionError(
                    f"Expected `refresh_tools_if_needed` to reconnect in place without resetting conversation: calls={reconnect_calls}"
                )

            # Occupy remaining `gpu3`; `mux_item_id` must NOT multiplex onto `exp1` until `accept_additional=True`.
            team.entries["hold-3"] = ExperimentEntry(
                exploration_id="hold-3",
                completion=hold_future,
                phase="cleanup_pending",
                leased_units=("gpu3",),
            )
            team.queue_exploration_item_for_experiment(mux_item_id)
            async with asyncio.TaskGroup() as tg:
                team.dispatch_to_idle_experimenters(tg)
            if team.entries[mux_item_id].is_active_assignment:
                raise AssertionError(
                    "Multiplexed onto leased units without `accept_additional=True`!"
                )

            team.set_member_capacity(exp1, True, "spare headroom on gpu0")
            async with asyncio.TaskGroup() as tg:
                team.dispatch_to_idle_experimenters(tg)
            if team.entries[mux_item_id].leased_units != ("gpu0",) or exp1 in team.member_capacity:
                raise AssertionError(
                    f"Expected one-shot multiplex onto `gpu0` after `accept_additional=True`, got entry={team.entries.get(mux_item_id)}, capacity={team.member_capacity}"
                )

            # Drain all active background runs on `exp1`: continuous conversation stays intact across waves too.
            team.entries.pop("hold-3", None)
            for active_id in (bg_base_id, free_follow_id, pipeline_rot_id, mux_item_id):
                team.finish_measurement(
                    active_id,
                    ExperimentReport(
                        text="Done active",
                        summary="ok",
                        resources_released=True,
                        experiment_commands=["bash run.sh"],
                        estimated_seconds=60,
                    ),
                )
            team.queue_exploration_item_for_experiment(drained_wave_id)
            async with asyncio.TaskGroup() as tg:
                team.dispatch_to_idle_experimenters(tg)
            if (
                team.entries[drained_wave_id].leased_units != ("gpu0",)
                or latest_member_prompt_tokens(
                    wf.session_directory, "experimenters", "experimenter-1", "pi"
                )
                != 185_000
            ):
                raise AssertionError(
                    "Expected drained wave on continuous Experimenter to preserve conversation without forced reset: "
                    f"entry={team.entries.get(drained_wave_id)}, tokens={latest_member_prompt_tokens(wf.session_directory, 'experimenters', 'experimenter-1', 'pi')}"
                )
        finally:
            team.busy_members.discard(exp2)
            team.entries.pop("hold-3", None)
            for cleanup_id in (
                bg_base_id,
                free_follow_id,
                pipeline_rot_id,
                mux_item_id,
                drained_wave_id,
            ):
                if cleanup_id in team.entries:
                    team.finish_measurement(
                        cleanup_id,
                        ExperimentReport(
                            text="Done compact check",
                            summary="ok",
                            resources_released=True,
                            experiment_commands=["bash run.sh"],
                            estimated_seconds=60,
                        ),
                    )

        # Verify idle Experimenters automatically reclaim `cleanup_pending` holds even when all units are locked.
        cleanup_item_id = wf.exploration_pool.add(
            ExplorationItem(
                name="Cleanup-Hold-Reclaim",
                description="Holds all 4 GPUs in cleanup_pending after interrupted stop",
                parent_exploration_ids=["0"],
                code_workspace_path=str(ws),
                experiment_spec="Run 4-GPU job",
                status="exploring",
            ),
            task_revision_number=1,
        )
        team.queue_exploration_item_for_experiment(cleanup_item_id)
        team.entries[cleanup_item_id].leased_units = ("gpu0", "gpu1", "gpu2", "gpu3")
        team.finish_measurement(
            cleanup_item_id,
            ExperimentReport(
                text="Task stopped while background experiment was running.",
                summary="No report",
                resources_released=False,
            ),
        )
        if not wf.exploration_pool.get(cleanup_item_id).cleanup_pending or free_units(team):
            raise AssertionError(
                "Expected `cleanup_pending` hold to lock all 4 GPUs before reclaim."
            )
        exp1.reclaimed_batches.clear()
        exp2.reclaimed_batches.clear()
        async with asyncio.TaskGroup() as tg:
            team.dispatch_to_idle_experimenters(tg)
        if (
            wf.exploration_pool.get(cleanup_item_id).cleanup_pending
            or cleanup_item_id in team.entries
            or len(free_units(team)) != 4
            or not (exp1.reclaimed_batches or exp2.reclaimed_batches)
        ):
            raise AssertionError(
                f"Expected idle Experimenter to auto-reclaim `{cleanup_item_id}`, free={free_units(team)}"
            )

        # Verify Watchdog queued-experiment cancellation, shared-doc hygiene,
        # and rich running-agent tool formatting.
        from forersi.agent_runtimes.antigravity.transcript_view import (
            format_transcript_tool_call,
        )
        from forersi.cli.parser import try_fast_parse_args
        from forersi.workflow_runtimes.shared_docs import SharedDocs

        dup_queue_id = wf.exploration_pool.add(
            ExplorationItem(
                name="Duplicate-Queued",
                description="Duplicate queued candidate eligible for Watchdog cancellation",
                parent_exploration_ids=["0"],
                code_workspace_path=str(ws),
                experiment_spec="Run 1-GPU duplicate benchmark",
                status="exploring",
            ),
            task_revision_number=1,
        )
        dup_fut = team.queue_exploration_item_for_experiment(dup_queue_id)
        if dup_fut is None:
            raise AssertionError("Expected queued experiment future for `dup_queue_id`.")
        if not team.cancel_queued_experiment(dup_queue_id, "Superseded by #10"):
            raise AssertionError(
                "Expected `cancel_queued_experiment` to retire unstarted queued item."
            )
        await asyncio.sleep(0)
        if (
            dup_queue_id in team.entries
            or not dup_fut.cancelled()
            or wf.exploration_pool.get(dup_queue_id).status != "retired"
        ):
            raise AssertionError("Expected cancelled queued item to settle as `retired`.")

        # Verify Experimenter-owned pre-experiment expectation assessment (`assess_queued_experiment`)
        # and proactive saturated-GPU background queue triage (`triage_only`), ensuring weak Explorer
        # `target_metrics.expected_value` self-claims never hijack queue ordering.
        from forersi.workflow_runtimes.experiment_report import (
            ExperimentMetricResult,
            MetricTarget,
        )
        from forersi.workflows.task.default.agents.experimenter import ExperimenterAgent
        from forersi.workflows.task.default.agents.experimenter.tools import (
            assess_queued_experiment,
        )
        from forersi.workflows.task.default.checkpoint import TaskDefaultWorkflowCheckpoint

        wf.exploration_pool.update(
            "0",
            measurements=[
                ExperimentMetricResult(
                    condition="canonical",
                    metric="score",
                    unit="pts",
                    direction="higher",
                    status="valid",
                    value=100.0,
                    evidence="baseline score=100",
                )
            ],
        )
        triage_prompts: list[tuple[str, str]] = []
        real_exp = ExperimenterAgent(
            "experimenter-3",
            exp_wg,
            AgentConfig(harness="pi", model="gpt-5.4"),
            workflow=wf,
        )

        async def noop_wait_operator() -> None:
            return None

        real_exp.agent_runtime.wait_for_operator_turn = noop_wait_operator  # type: ignore[method-assign]
        occupied_id = wf.exploration_pool.add(
            ExplorationItem(
                name="Occupied-4GPU",
                description="Active 4-GPU run saturating pool during background triage",
                parent_exploration_ids=["0"],
                code_workspace_path=str(ws),
                experiment_spec="Occupy 4 GPUs",
                required_units=4,
                status="exploring",
            ),
            task_revision_number=1,
        )
        strong_real_id = wf.exploration_pool.add(
            ExplorationItem(
                name="Strong-Breakthrough",
                description="High-leverage kernel rewrite without inflated self-claim",
                explorer_name="explorer-1",
                explorer_model="gemini-4-neon",
                parent_exploration_ids=["0"],
                code_workspace_path=str(ws),
                experiment_spec="Measure real breakthrough",
                target_metrics=[
                    MetricTarget(
                        condition="canonical", metric="score", unit="pts", direction="higher"
                    )
                ],
                status="exploring",
            ),
            task_revision_number=1,
        )
        weak_boast_id = wf.exploration_pool.add(
            ExplorationItem(
                name="Weak-Boast-99999",
                description="Cheap model claiming 99999 pts on no-op change",
                explorer_name="explorer-12",
                explorer_model="glm-5.3-flash",
                parent_exploration_ids=["0"],
                code_workspace_path=str(ws),
                experiment_spec="Measure boasted tweak",
                target_metrics=[
                    MetricTarget(
                        condition="canonical",
                        metric="score",
                        unit="pts",
                        direction="higher",
                        expected_value=99999.0,
                    )
                ],
                status="exploring",
            ),
            task_revision_number=1,
        )
        weak_junk_id = wf.exploration_pool.add(
            ExplorationItem(
                name="Weak-Junk-50000",
                description="Duplicate weak-model candidate pruned before touching GPU",
                explorer_name="explorer-13",
                explorer_model="glm-5.3-flash",
                parent_exploration_ids=["0"],
                code_workspace_path=str(ws),
                experiment_spec="Measure duplicate tweak",
                target_metrics=[
                    MetricTarget(
                        condition="canonical",
                        metric="score",
                        unit="pts",
                        direction="higher",
                        expected_value=50000.0,
                    )
                ],
                status="exploring",
            ),
            task_revision_number=1,
        )

        async def fake_triage_request_submission(
            prompt: str,
            expected: Any,
            *,
            max_attempts: int = 1,
            retry_prompt: str | None = None,
            is_step_complete: Any = None,
        ) -> bool:
            del max_attempts, retry_prompt
            triage_prompts.append((expected.step, prompt))
            real_exp.step_tool_calls = StepToolCalls(
                expected,
                attempt_number=1,
                completion_check=is_step_complete,
            )
            try:
                if expected.step == "triage_queue":
                    await return_queued_experiment(
                        exploration_id=weak_junk_id,
                        reason="Duplicate low-ceiling tweak",
                        retire=True,
                        experimenter=real_exp,
                    )
                    await assess_queued_experiment(
                        exploration_id=weak_boast_id,
                        expected_gain_pct=-2.5,
                        rationale="Unverified claim; hot path untouched",
                        experimenter=real_exp,
                    )
                    if is_step_complete is not None and is_step_complete():
                        raise AssertionError(
                            "Expected `triage_queue` step to stay open until all unassessed menu items are triaged."
                        )
                    await assess_queued_experiment(
                        exploration_id=f"#{strong_real_id}",
                        expected_gain_pct=18.5,
                        rationale="Eliminates 22% bottleneck loop verified by offline probe",
                        experimenter=real_exp,
                    )
                    if is_step_complete is None or not is_step_complete():
                        raise AssertionError(
                            "Expected `triage_queue` step to complete once all items are triaged."
                        )
                elif expected.step == "run_experiment":
                    await claim_experiment(
                        exploration_id=strong_real_id,
                        resource_ids=["gpu0"],
                        reason="Top Experimenter-assessed candidate (+18.5%)",
                        experimenter=real_exp,
                    )
                    await track_experiment(
                        exploration_id=strong_real_id,
                        state="running",
                        note="host=local gpu0",
                        experiment_commands=["bash run.sh"],
                        estimated_seconds=120,
                        pid=os.getpid(),
                        experimenter=real_exp,
                    )
                return True
            finally:
                real_exp.step_tool_calls = None

        real_exp.request_submission = fake_triage_request_submission  # type: ignore[method-assign]
        prev_members = list(team.members)
        team.members = [real_exp]
        try:
            team.queue_exploration_item_for_experiment(occupied_id)
            team.entries[occupied_id].assign_launch(
                real_exp, ("gpu0", "gpu1", "gpu2", "gpu3"), time.monotonic()
            )
            team.track_member_experiment(
                real_exp,
                occupied_id,
                "running",
                "saturating all 4 GPUs",
                experiment_commands=["bash run_4gpu.sh"],
                estimated_seconds=600,
                pid=os.getpid(),
            )
            for qid in (strong_real_id, weak_boast_id, weak_junk_id):
                team.queue_exploration_item_for_experiment(qid)

            # All 4 GPUs are busy (`free_units == ()`) and 3 unassessed items wait: background triage wakes once.
            async with asyncio.TaskGroup() as tg:
                team.dispatch_to_idle_experimenters(tg)
            if len(triage_prompts) != 1 or triage_prompts[0][0] != "triage_queue":
                raise AssertionError(
                    f"Expected 1 proactive `triage_queue` wakeup, got {[s for s, _ in triage_prompts]}"
                )
            first_menu_prompt = triage_prompts[0][1]
            if "author_claim (unverified)=[" not in first_menu_prompt or first_menu_prompt.index(
                f"`#{strong_real_id}`"
            ) > first_menu_prompt.index(f"`#{weak_boast_id}`"):
                raise AssertionError(
                    "Weak Explorer's inflated `expected_value=99999` reordered `[unassessed]` candidates ahead of earlier arrivals!"
                )
            if (
                weak_junk_id in team.entries
                or wf.exploration_pool.get(weak_junk_id).status != "retired"
                or team.entries[strong_real_id].hint.assessed_gain_pct != 18.5
                or team.entries[weak_boast_id].hint.assessed_gain_pct != -2.5
            ):
                raise AssertionError(
                    "Background `triage_queue` did not retire junk and persist Experimenter assessments."
                )

            # Second tick with 0 unassessed items remaining must NOT re-wake `real_exp` while GPUs remain busy.
            async with asyncio.TaskGroup() as tg:
                team.dispatch_to_idle_experimenters(tg)
            if len(triage_prompts) != 1:
                raise AssertionError(
                    "Expected zero redundant `triage_queue` wakeups once queue is assessed."
                )

            # Verify checkpoint persistence of `assessed_gain_pct` / `assessed_rationale` / `assessed_by`.
            saved_hints = team.snapshot_queue_hints()
            ckpt_roundtrip = TaskDefaultWorkflowCheckpoint.model_validate_json(
                TaskDefaultWorkflowCheckpoint(experiment_queue_hints=saved_hints).model_dump_json()
            )
            if (
                ckpt_roundtrip.experiment_queue_hints[strong_real_id].assessed_gain_pct != 18.5
                or ckpt_roundtrip.experiment_queue_hints[strong_real_id].assessed_by
                != "experimenter-3"
            ):
                raise AssertionError(
                    f"Checkpoint roundtrip lost Experimenter assessment hints: {ckpt_roundtrip.experiment_queue_hints}"
                )

            # Release the 4-GPU run and wake normal `run_experiment` menu wave: `#strong_real_id` (+18.5%)
            # must appear ahead of `#weak_boast_id` (-2.5%, author_claim=99999) and launch immediately!
            team.finish_measurement(
                occupied_id,
                ExperimentReport(
                    text="Done 4-GPU run",
                    summary="ok",
                    resources_released=True,
                    experiment_commands=["bash run_4gpu.sh"],
                    estimated_seconds=600,
                ),
            )
            async with asyncio.TaskGroup() as tg:
                team.dispatch_to_idle_experimenters(tg)
            if len(triage_prompts) != 2 or triage_prompts[1][0] != "run_experiment":
                raise AssertionError(
                    f"Expected `run_experiment` launch wave after GPUs freed, got {[s for s, _ in triage_prompts]}"
                )
            launch_menu_prompt = triage_prompts[1][1]
            if (
                "[assessed: +18.50% by experimenter-3]" not in launch_menu_prompt
                or "[assessed: -2.50% by experimenter-3]" not in launch_menu_prompt
                or launch_menu_prompt.index(f"`#{strong_real_id}`")
                > launch_menu_prompt.index(f"`#{weak_boast_id}`")
                or team.entries[strong_real_id].leased_units != ("gpu0",)
            ):
                raise AssertionError(
                    "Launch menu did not rank Experimenter-assessed `+18.5%` candidate ahead of `-2.5%` weak boast!"
                )
        finally:
            for tid in (occupied_id, strong_real_id, weak_boast_id, weak_junk_id):
                if tid in team.entries:
                    team.finish_measurement(
                        tid,
                        ExperimentReport(
                            text="Cleanup triage test",
                            summary="ok",
                            resources_released=True,
                            experiment_commands=["bash run.sh"],
                            estimated_seconds=60,
                        ),
                    )
            team.members = prev_members

        # Verify deferred `pending_implementation_items` preemption ordering (`ready_to_conclude` >
        # `pending_implementation_items`) and durable `pending_agent_inboxes` across checkpoint resume
        # and workgroup member replacement.
        deferred_impl_id = wf.exploration_pool.add(
            ExplorationItem(
                name="Deferred-After-Select",
                description="Registered during select_direction while an async measurement settled",
                parent_exploration_ids=["0"],
                code_workspace_path=str(ws),
                explorer_name="explorer-2",
                status="exploring",
            ),
            task_revision_number=1,
        )
        wf.exploration.enqueue_pending_implementation(deferred_impl_id, high_priority=True)
        wf.exploration.pending_implementation_items.append(dup_queue_id)
        if (
            not wf.exploration.has_pending_implementations()
            or wf.exploration.snapshot_pending_implementations() != [deferred_impl_id]
        ):
            raise AssertionError(
                "Expected `Deferred-After-Select` queued in `pending_implementation_items`."
            )
        exp_wg.agents[exp1.agent_name] = exp1
        exp1.add_to_inbox("Watchdog nudge preserved across pause/resume.")
        wf.save_checkpoint()
        from forersi.workflows.task.default.checkpoint import (
            load_checkpoint,
            save_checkpoint,
        )

        injected_ckpt = load_checkpoint(wf.session_directory)
        injected_ckpt.pending_implementation_items.append(dup_queue_id)
        save_checkpoint(wf.session_directory, injected_ckpt)

        resumed_wf = forersi.TaskDefaultWorkflow(
            WorkflowConfig(workflow_name="task-default"),
            scratch / "session",
            cache_directory=scratch / "cache",
        )
        resumed_wf.resume = True
        resumed_wf.exploration = ExplorationSubflow(resumed_wf, "ws-resume")
        resumed_wf.experiments = ExperimentSubflow(resumed_wf, "ws-resume")
        resumed_wf.subflows_restored = False
        resumed_wf.prepare_resumed_identities()
        resumed_wf.ensure_subflows_restored()
        if list(resumed_wf.exploration.pending_implementation_items) != [deferred_impl_id]:
            raise AssertionError(
                "Expected `restore_from_checkpoint` to prune retired/stale IDs from "
                f"`pending_implementation_items`, got {list(resumed_wf.exploration.pending_implementation_items)}"
            )
        if resumed_wf.experiments.restored_hints.get(deferred_impl_id) is None or (
            resumed_wf.experiments.restored_hints[deferred_impl_id].priority != "high"
        ):
            raise AssertionError(
                "Expected `high_priority` hint on deferred implementation to persist across checkpoint restore."
            )
        restored_exp_group = resumed_wf.workgroups.ensure("experimenters")
        if exp1.agent_name in restored_exp_group.saved_member_names:
            restored_exp_group.saved_member_names.remove(exp1.agent_name)
        restored_notices = restored_exp_group.pop_saved_inbox(
            "experimenter-99",
            role_prefix="experimenter",
        )
        popped_impl = resumed_wf.exploration.pop_pending_implementation(
            preferred_explorer="explorer-2"
        )
        if popped_impl != (deferred_impl_id, None) or not any(
            "Watchdog nudge preserved across pause/resume." in entry["message"]
            for entry in restored_notices
        ):
            raise AssertionError(
                f"Checkpoint restore lost deferred implementation or failover agent inbox: "
                f"popped_impl={popped_impl!r}, notices={restored_notices}"
            )
        for watcher in resumed_wf.exploration.in_flight_experiments.values():
            watcher.cancel()
        await asyncio.gather(
            *resumed_wf.exploration.in_flight_experiments.values(), return_exceptions=True
        )
        resumed_wf.exploration.in_flight_experiments.clear()
        exp_wg.agents.pop(exp1.agent_name, None)
        exp1.take_inbox()
        wf.exploration.pop_pending_implementation(preferred_explorer="explorer-2")
        wf.experiments.restored_hints.pop(deferred_impl_id, None)
        wf.exploration_pool.update(
            deferred_impl_id,
            status="retired",
            branch_stop_reason="Cleaned up after E2E deferral check",
        )

        # Verify zero-ceremony pre-measurement fast-bounce (`return_member_queued_experiment(..., retire=False)`)
        # from a `"running"` entry whose preflight wrapper PID already exited, plus `watchdog_snapshot`
        # telemetry and retired metric-leader workspace protection.
        from forersi.workflow_runtimes.experiment_report import ExperimentMetricResult

        fast_bounce_id = wf.exploration_pool.add(
            ExplorationItem(
                name="Preflight-Bounce",
                description="Candidate that hits an ImportError during pre-measurement smoke",
                parent_exploration_ids=["0"],
                code_workspace_path=str(ws),
                explorer_name="explorer-2",
                experiment_spec="Run preflight + benchmark",
                status="exploring",
            ),
            task_revision_number=1,
        )
        bounce_fut = team.queue_exploration_item_for_experiment(fast_bounce_id)
        assert bounce_fut is not None
        wf.exploration.register_in_flight_experiment(fast_bounce_id, bounce_fut)
        free_for_bounce = list(free_units(team))
        team.busy_members.add(exp1)
        try:
            team.claim_member_experiment(
                exp1,
                fast_bounce_id,
                [free_for_bounce[0]],
                "preflight smoke",
            )
            team.track_member_experiment(
                exp1,
                state="running",
                exploration_id=fast_bounce_id,
                experiment_commands=["python preflight_smoke.py"],
                estimated_seconds=120,
                note="running preflight",
                pid=999_999_991,
            )
            bounce_res = team.return_member_queued_experiment(
                exp1,
                fast_bounce_id,
                "ImportError: missing symbol in candidate preflight before benchmark window",
                retire=False,
                resources_released=True,
            )
        finally:
            team.busy_members.discard(exp1)
        await asyncio.sleep(0)
        if (
            bounce_res["status"] != "returned_to_explorer"
            or free_for_bounce[0] not in free_units(team)
            or fast_bounce_id in wf.exploration.ready_to_conclude
            or not wf.exploration.has_fast_fix_implementations()
        ):
            raise AssertionError(f"Unexpected pre-measurement fast-bounce state: {bounce_res}")
        popped_fast = wf.exploration.pop_fast_fix_implementation(preferred_explorer="explorer-2")
        if (
            popped_fast is None
            or popped_fast[0] != fast_bounce_id
            or "ImportError" not in popped_fast[1]
        ):
            raise AssertionError(
                f"Expected fast-fix feedback routed to explorer-2, got {popped_fast!r}"
            )
        wf.exploration_pool.update(
            fast_bounce_id,
            status="retired",
            branch_stop_reason="Cleaned up after fast-bounce check",
        )

        wf.exploration_pool.update(
            "0",
            measurements=[
                ExperimentMetricResult(
                    condition="c16",
                    metric="throughput",
                    unit="tok/s",
                    direction="higher",
                    status="valid",
                    value=216.4031,
                    evidence="base.json",
                ),
                ExperimentMetricResult(
                    condition="c16",
                    metric="p95_interactivity",
                    unit="tok/s",
                    direction="higher",
                    status="valid",
                    value=106.1924,
                    evidence="base.json",
                ),
            ],
        )
        anom_a = wf.exploration_pool.add(
            ExplorationItem(
                name="Cliff-A",
                description="Hits 330s grace cliff",
                parent_exploration_ids=["0"],
                status="retired",
                measurements=[
                    ExperimentMetricResult(
                        condition="c16",
                        metric="throughput",
                        unit="tok/s",
                        direction="higher",
                        status="valid",
                        value=128.3659,
                        evidence="a.json",
                    ),
                    ExperimentMetricResult(
                        condition="c16",
                        metric="p95_interactivity",
                        unit="tok/s",
                        direction="higher",
                        status="valid",
                        value=114.45,
                        evidence="a.json",
                    ),
                ],
            ),
            task_revision_number=1,
        )
        anom_b = wf.exploration_pool.add(
            ExplorationItem(
                name="Cliff-B",
                description="Also hits 330s grace cliff",
                parent_exploration_ids=["0"],
                status="retired",
                measurements=[
                    ExperimentMetricResult(
                        condition="c16",
                        metric="throughput",
                        unit="tok/s",
                        direction="higher",
                        status="valid",
                        value=128.3654,
                        evidence="b.json",
                    ),
                ],
            ),
            task_revision_number=1,
        )
        snap_wd = watchdog_snapshot(team)
        if "hardware_utilization" not in snap_wd or "explorer_model_yield" not in snap_wd:
            raise AssertionError(
                f"Expected hardware utilization & model yield in Watchdog snapshot: snap={snap_wd}"
            )
        from forersi.reporting.frontier_brief import write_frontier_brief
        from forersi.workflow_runtimes.workspace_patches import reclaim_retired_workspaces

        leader_ws = wf.workspaces_directory / f"{anom_a}-cliff-a"
        leader_ws.mkdir(parents=True, exist_ok=True)
        (leader_ws / "kernel.py").write_text("x = 1\n", encoding="utf-8")
        ordinary_ws = wf.workspaces_directory / f"{anom_b}-cliff-b"
        ordinary_ws.mkdir(parents=True, exist_ok=True)
        (ordinary_ws / "kernel.py").write_text("x = 2\n", encoding="utf-8")
        wf.exploration_pool.update(anom_a, code_workspace_path=str(leader_ws))
        wf.exploration_pool.update(anom_b, code_workspace_path=str(ordinary_ws))
        reclaimed_ids = reclaim_retired_workspaces(wf.exploration_pool, wf.workspaces_directory)
        if anom_a in reclaimed_ids or not leader_ws.is_dir() or anom_b not in reclaimed_ids:
            raise AssertionError(
                f"Expected metric-leading retired checkout #{anom_a} preserved and #{anom_b} reclaimed, "
                f"got reclaimed={reclaimed_ids}"
            )
        for pad_idx in range(14):
            wf.exploration_pool.add(
                ExplorationItem(
                    name=f"Pad-Settled-{pad_idx}",
                    description="Padding settled node",
                    parent_exploration_ids=["0"],
                    status="retired",
                ),
                task_revision_number=1,
            )
        brief_path = write_frontier_brief(wf.exploration_pool, "Maximize throughput")
        brief_text = brief_path.read_text(encoding="utf-8")
        if (
            f"`#{anom_a}` Cliff-A" not in brief_text
            or f"#{anom_a} Cliff-A [retired, metric leader]" not in brief_text
        ):
            raise AssertionError(
                f"Expected metric-leading retired node #{anom_a} in Exploration Graph and pinned in frontier_brief.md:\n{brief_text}"
            )
        synth_child_ws = wf.workspaces_directory / "active-synth-child"
        synth_child_ws.mkdir(parents=True, exist_ok=True)
        (synth_child_ws / "kernel.py").write_text("x = 3\n", encoding="utf-8")
        synth_child_id = wf.exploration_pool.add(
            ExplorationItem(
                name="Active-Synth-Child",
                description="Active multi-parent synthesis reading secondary retired parent checkout",
                parent_exploration_ids=["0", anom_a],
                code_workspace_path=str(synth_child_ws),
                status="exploring",
            ),
            task_revision_number=1,
        )
        wf.exploration_pool.add(
            ExplorationItem(
                name="New-Metric-Leader",
                description="Overtakes Cliff-A while Active-Synth-Child is still implementing",
                parent_exploration_ids=["0"],
                status="mature",
                measurements=[
                    ExperimentMetricResult(
                        condition="c16",
                        metric="p95_interactivity",
                        unit="tok/s",
                        direction="higher",
                        status="valid",
                        value=999.0,
                        evidence="new.json",
                    )
                ],
            ),
            task_revision_number=1,
        )
        reclaimed_during_synth = reclaim_retired_workspaces(
            wf.exploration_pool, wf.workspaces_directory
        )
        if anom_a in reclaimed_during_synth or not leader_ws.is_dir():
            raise AssertionError(
                f"Expected active synthesis child #{synth_child_id} to protect secondary parent #{anom_a} "
                f"even after `best_source` was overtaken, got reclaimed={reclaimed_during_synth}"
            )
        wf.exploration_pool.update(synth_child_id, status="retired")
        reclaimed_after_synth = reclaim_retired_workspaces(
            wf.exploration_pool, wf.workspaces_directory
        )
        if anom_a not in reclaimed_after_synth or leader_ws.is_dir():
            raise AssertionError(
                f"Expected overtaken retired parent #{anom_a} reclaimed once active child settled, "
                f"got reclaimed={reclaimed_after_synth}"
            )

        from forersi.workflows.task.default.subflows.exploration_subflow import (
            unpromoted_continuation_streak,
        )

        anc_1 = wf.exploration_pool.add(
            ExplorationItem(
                name="Ref-Anc-1",
                description="Retired non-leader parent 1",
                parent_exploration_ids=["0"],
                explorer_model="ref-test-model",
                status="retired",
            ),
            task_revision_number=1,
        )
        anc_2 = wf.exploration_pool.add(
            ExplorationItem(
                name="Ref-Anc-2",
                description="Retired non-leader parent 2",
                parent_exploration_ids=[anc_1],
                explorer_model="ref-test-model",
                status="retired",
            ),
            task_revision_number=1,
        )
        ref_leader_ws = wf.workspaces_directory / "ref-near-winner"
        ref_leader_ws.mkdir(parents=True, exist_ok=True)
        (ref_leader_ws / "kernel.py").write_text("x = 4\n", encoding="utf-8")
        ref_leader_id = wf.exploration_pool.add(
            ExplorationItem(
                name="Ref-Near-Winner",
                description="Partial sweep beating #0 and valid best on c16 throughput",
                parent_exploration_ids=[anc_2],
                code_workspace_path=str(ref_leader_ws),
                explorer_model="ref-test-model",
                status="retired",
                measurements=[
                    ExperimentMetricResult(
                        condition="c16",
                        metric="throughput",
                        unit="tok/s",
                        direction="higher",
                        status="reference",
                        value=255.0,
                        evidence="ref.json",
                    )
                ],
            ),
            task_revision_number=1,
        )
        for pad_idx in range(12):
            wf.exploration_pool.add(
                ExplorationItem(
                    name=f"Ref-Pad-{pad_idx}",
                    description="Later retired padding node",
                    parent_exploration_ids=["0"],
                    status="retired",
                ),
                task_revision_number=1,
            )
        ref_cat = {
            (r["condition"], r["metric"]): r for r in wf.exploration_pool.comparison_catalog()
        }
        tput_row = ref_cat[("c16", "throughput")]
        if (
            tput_row.get("best_source") != "#0"
            or tput_row.get("best_reference_source") != f"#{ref_leader_id}"
            or unpromoted_continuation_streak(wf.exploration_pool, ref_leader_id) != 0
        ):
            raise AssertionError(
                f"Expected unbeaten baseline-key reference leader #{ref_leader_id} tracked with 0 continuation streak: {tput_row}"
            )
        reclaimed_with_ref = reclaim_retired_workspaces(
            wf.exploration_pool, wf.workspaces_directory
        )
        if ref_leader_id in reclaimed_with_ref or not ref_leader_ws.is_dir():
            raise AssertionError(
                f"Expected unbeaten reference leader checkout #{ref_leader_id} preserved, got reclaimed={reclaimed_with_ref}"
            )
        ref_yield = watchdog_snapshot(team)["explorer_model_yield"].get("ref-test-model", {})
        if ref_yield.get("metric_leaders") != 0:
            raise AssertionError(
                f"Expected explorer_model_yield.metric_leaders to count only valid leaders, got {ref_yield}"
            )
        ref_brief = write_frontier_brief(wf.exploration_pool, "Maximize throughput").read_text(
            encoding="utf-8"
        )
        if (
            f"unverified reference 255.0 tok/s (#{ref_leader_id}" not in ref_brief
            or f"#{ref_leader_id} Ref-Near-Winner [retired, reference leader]" not in ref_brief
            or "Unverified reference leaders awaiting full `valid` promotion" not in ref_brief
        ):
            raise AssertionError(
                f"Expected reference near-winner #{ref_leader_id} pinned and highlighted in frontier_brief.md:\n{ref_brief}"
            )
        wf.exploration_pool.add(
            ExplorationItem(
                name="Valid-Throughput-Promotion",
                description="Full valid run surpassing Ref-Near-Winner",
                parent_exploration_ids=["0"],
                status="mature",
                measurements=[
                    ExperimentMetricResult(
                        condition="c16",
                        metric="throughput",
                        unit="tok/s",
                        direction="higher",
                        status="valid",
                        value=260.0,
                        evidence="valid.json",
                    )
                ],
            ),
            task_revision_number=1,
        )
        post_cat = {
            (r["condition"], r["metric"]): r for r in wf.exploration_pool.comparison_catalog()
        }
        reclaimed_post_ref = reclaim_retired_workspaces(
            wf.exploration_pool, wf.workspaces_directory
        )
        if (
            post_cat[("c16", "throughput")].get("best_reference_source") is not None
            or ref_leader_id not in reclaimed_post_ref
            or ref_leader_ws.is_dir()
        ):
            raise AssertionError(
                f"Expected overtaken reference leader #{ref_leader_id} cleared and reclaimed: "
                f"row={post_cat[('c16', 'throughput')]}, reclaimed={reclaimed_post_ref}"
            )

        shared_dir = wf.session_directory / "shared"
        shared_dir.mkdir(parents=True, exist_ok=True)
        (shared_dir / "target_profile.md").write_text(
            "# Target Profile\n\nBounds.\n", encoding="utf-8"
        )
        (shared_dir / "run_item13_valid.sh").write_text(
            "#!/usr/bin/env bash\necho hi\n", encoding="utf-8"
        )
        (shared_dir / "benchmarks").mkdir(parents=True, exist_ok=True)
        for idx in range(1, 15):
            (shared_dir / "benchmarks" / f"verify_item{idx}_probe.py").write_text(
                f"# Item {idx} throwaway\n", encoding="utf-8"
            )
        (shared_dir / "benchmarks" / "attention_probe.py").write_text(
            "# Reusable attention probe\n", encoding="utf-8"
        )
        (shared_dir / "tools").mkdir(parents=True, exist_ok=True)
        (shared_dir / "tools" / "warm_weights.py").write_text("# Warm weights\n", encoding="utf-8")
        (shared_dir / "tools" / "fast_kernel_probe.cu").write_text(
            "/* CUDA microbenchmark probe */\nint main() { return 0; }\n",
            encoding="utf-8",
        )
        (shared_dir / "state").mkdir(parents=True, exist_ok=True)
        (shared_dir / "state" / "host_leases.json").write_text("{}", encoding="utf-8")
        (shared_dir / "sim").mkdir(parents=True, exist_ok=True)
        (shared_dir / "sim" / "replay_sim.py").write_text("# Trace replay\n", encoding="utf-8")
        sd = SharedDocs(wf.session_directory)
        sd.append_message(
            sender="explorers/explorer-1", scope="global", audience="global", message="Ready"
        )
        shared_entries_by_key = {e.key: e for e in sd.list_entries()}
        shared_keys = list(shared_entries_by_key)
        prompt_sel, prompt_omitted = sd.prompt_entries(limit=8)
        prompt_keys = {e.key for e in prompt_sel}
        if (
            "shared/target_profile.md" not in shared_keys
            or "shared/run_item13_valid.sh" in shared_keys
            or "shared/state/host_leases.json" in shared_keys
            or "shared/tools/fast_kernel_probe.cu" not in shared_keys
            or shared_entries_by_key["shared/tools/fast_kernel_probe.cu"].summary
            != "CUDA microbenchmark probe"
            or shared_keys.index("shared/benchmarks/attention_probe.py")
            > shared_keys.index("shared/benchmarks/verify_item1_probe.py")
            or "shared/tools/warm_weights.py" not in prompt_keys
            or "shared/sim/replay_sim.py" not in prompt_keys
            or "shared/benchmarks/attention_probe.py" not in prompt_keys
            or prompt_omitted <= 0
        ):
            raise AssertionError(
                f"Expected balanced capability-first SharedDocs prompt index, got keys={shared_keys}, prompt={prompt_keys}, omitted={prompt_omitted}"
            )
        from forersi.reporting.frontier_brief import write_frontier_brief
        from forersi.workflows.task.default.reference_adoption import (
            copy_reference_shared_docs,
        )

        brief_text = write_frontier_brief(wf.exploration_pool, "Optimize runtime").read_text(
            encoding="utf-8"
        )
        if (
            "## Shared Infrastructure & Tooling" not in brief_text
            or "shared/tools/fast_kernel_probe.cu" not in brief_text
            or "CUDA microbenchmark probe" not in brief_text
        ):
            raise AssertionError(
                f"Expected `frontier_brief.md` to index reusable `shared/` tooling:\n{brief_text}"
            )

        copied_ref_shared = wf.session_directory / "copied-shared"
        copy_reference_shared_docs(
            wf.session_directory,
            copied_ref_shared,
            dest_session_dir=wf.session_directory.parent / "next-sess",
        )
        if (
            not (copied_ref_shared / "tools" / "warm_weights.py").is_file()
            or not (copied_ref_shared / "tools" / "fast_kernel_probe.cu").is_file()
            or not (copied_ref_shared / "benchmarks" / "attention_probe.py").is_file()
            or (copied_ref_shared / "state" / "host_leases.json").exists()
            or (copied_ref_shared / "benchmarks" / "verify_item1_probe.py").exists()
            or (copied_ref_shared / "messages").exists()
        ):
            raise AssertionError(
                "Expected `copy_reference_shared_docs` to keep reusable modules (including C/CUDA) while skipping ephemeral state, messages, and `item<N>` scripts."
            )

        tool_line = format_transcript_tool_call(
            {
                "name": "read_file",
                "args": {"Path": '"src/app.py"', "StartLine": "10", "EndLine": "40"},
            }
        )
        if "read_file" not in tool_line or "src/app.py:10-40" not in tool_line:
            raise AssertionError(f"Expected file path and line range in tool bullet: {tool_line!r}")
        fast_cfg = try_fast_parse_args(["resume", "--session", "demo-sess"])
        if (
            fast_cfg is None
            or fast_cfg.session_action != "resume"
            or fast_cfg.session != "demo-sess"
        ):
            raise AssertionError(f"Unexpected `try_fast_parse_args` result: {fast_cfg!r}")

        # Verify `RunningExperiment.refresh_pid` early wakeups (`overran_estimate` + `stalled_process_tree`
        # with exponential backoff), read-only snapshot purity, and artifact-write liveness reset on a
        # real sleeping child process.
        stall_art_dir = wf.session_directory / "stall-artifacts"
        stall_art_dir.mkdir(parents=True, exist_ok=True)
        sleeper = await asyncio.create_subprocess_exec(
            sys.executable,
            "-I",
            "-S",
            "-c",
            "import sys, time; sys.stdout.write('ready\\n'); sys.stdout.flush(); time.sleep(60)",
            stdout=asyncio.subprocess.PIPE,
        )
        try:
            assert sleeper.stdout is not None
            ready_line = await asyncio.wait_for(sleeper.stdout.readline(), timeout=10.0)
            if ready_line.strip() != b"ready":
                raise AssertionError(f"Sleeper child failed readiness handshake: {ready_line!r}")
            created_stamp = tracked_pid_create_time(sleeper.pid)
            prev_cpu = sample_process_tree_activity(sleeper.pid, created_stamp)
            cpu_settle_deadline = time.monotonic() + 2.0
            while time.monotonic() < cpu_settle_deadline:
                await asyncio.sleep(0.02)
                cur_cpu = sample_process_tree_activity(sleeper.pid, created_stamp)
                if cur_cpu == prev_cpu:
                    break
                prev_cpu = cur_cpu
            base_t = 1000.0
            stalled_run = RunningExperiment(
                started_at=base_t,
                next_check_at=base_t + 900.0,
                pid=sleeper.pid,
                pid_created_at=created_stamp,
            )
            stalled_run.refresh_pid(
                base_t + 20.0, artifacts_dir=stall_art_dir, estimated_seconds=60
            )
            if stalled_run.wake_reason is not None or stalled_run.next_check_at != base_t + 900.0:
                raise AssertionError(f"Unexpected early wakeup at +20s: {stalled_run!r}")

            # Verify read-only snapshots (`describe_member_runs`, `describe_peer_runs`, `watchdog_snapshot`)
            # never mutate `overrun_woken`, `stall_wake_count`, or `next_check_at` as a side effect.
            wf.exploration_pool.update(bg_base_id, estimated_seconds=1)
            stalled_entry = ExperimentEntry(
                exploration_id=bg_base_id,
                completion=asyncio.get_running_loop().create_future(),
            )
            stalled_entry.start_running(exp1, ("gpu0",), stalled_run)
            wf.experiments.entries[bg_base_id] = stalled_entry
            try:
                member_snap = describe_member_runs(wf.experiments, exp1)
                peer_snap = describe_peer_runs(wf.experiments, exp2)
                wd_snap = watchdog_snapshot(wf.experiments)
                if (
                    stalled_run.overrun_woken
                    or stalled_run.stall_wake_count != 0
                    or stalled_run.wake_reason is not None
                    or stalled_run.next_check_at != base_t + 900.0
                    or member_snap[0]["pid_running"] is not True
                    or len(peer_snap) != 1
                    or len(wd_snap["running_experiments"]) != 1  # type: ignore[arg-type]
                ):
                    raise AssertionError(
                        f"Read-only experiment snapshots mutated `RunningExperiment`: {stalled_run!r}"
                    )
            finally:
                wf.experiments.entries.pop(bg_base_id, None)
                wf.exploration_pool.update(bg_base_id, estimated_seconds=None)

            overrun_t = base_t + max(60.0 * 1.25, 60.0 + MIN_OVERRUN_CHECK_SECONDS) + 1.0
            stalled_run.refresh_pid(overrun_t, artifacts_dir=stall_art_dir, estimated_seconds=60)
            if (
                stalled_run.wake_reason != "overran_estimate"
                or not stalled_run.overrun_woken
                or stalled_run.next_check_at > overrun_t
            ):
                raise AssertionError(f"Expected `overran_estimate` wakeup, got {stalled_run!r}")

            # Simulate Experimenter resetting `next_check_at` with raised estimate (600s); artifact
            # growth at +150s must reset the stall clock, and zero CPU + zero artifact change across
            # `PROCESS_TREE_STALL_SECONDS` (180s) must wake with `stalled_process_tree` then back off 2x.
            stalled_run.next_check_at = base_t + 900.0
            stalled_run.overrun_woken = False
            stalled_run.wake_reason = None
            (stall_art_dir / "step.log").write_text("epoch 1\n", encoding="utf-8")
            stalled_run.refresh_pid(
                base_t + 150.0,
                artifacts_dir=stall_art_dir,
                estimated_seconds=600,
            )
            if stalled_run.wake_reason is not None:
                raise AssertionError("Artifact write should keep process-tree activity fresh.")

            stall_fire_t = (
                base_t + 150.0 + PROCESS_TREE_STALL_SECONDS + ACTIVITY_SAMPLE_INTERVAL_SECONDS
            )
            stalled_run.refresh_pid(
                stall_fire_t,
                artifacts_dir=stall_art_dir,
                estimated_seconds=600,
            )
            if (
                stalled_run.wake_reason != "stalled_process_tree"
                or stalled_run.stall_wake_count != 1
                or stalled_run.next_check_at > stall_fire_t
            ):
                raise AssertionError(
                    f"Expected `stalled_process_tree` wakeup #1, got {stalled_run!r}"
                )

            stalled_run.next_check_at = stall_fire_t + 900.0
            stalled_run.wake_reason = None
            stalled_run.refresh_pid(
                stall_fire_t + PROCESS_TREE_STALL_SECONDS + ACTIVITY_SAMPLE_INTERVAL_SECONDS,
                artifacts_dir=stall_art_dir,
                estimated_seconds=600,
            )
            if stalled_run.wake_reason is not None:
                raise AssertionError(
                    "Expected 2x exponential backoff (360s) before 2nd stall wakeup."
                )
        finally:
            with suppress(ProcessLookupError):
                sleeper.terminate()
            await sleeper.wait()


def verify_builtin_workflows_and_prompts() -> None:
    """Verify packaged `default` and `inference` workflows, knowledge base, and `StrictUndefined` prompts."""
    import forersi
    from forersi import WorkflowConfig
    from forersi.workflow_runtimes import ExplorationItem
    from forersi.workflow_runtimes.knowledge_base import (
        knowledge_template_path,
        validate_knowledge_markdown,
        validate_knowledge_tree,
    )
    from forersi.workflow_runtimes.loader import available_workflow_names

    discovered = available_workflow_names()
    expected_builtin = {
        "forersi-maintain",
        "rsi-default",
        "sidecar-checker",
        "sidecar-knowledge",
        "sidecar-watchdog",
        "task-default",
        "task-inference",
    }
    if set(discovered) != expected_builtin:
        raise AssertionError(
            f"Expected all 7 self-declared built-in workflows {sorted(expected_builtin)}, got: {discovered}"
        )
    if not issubclass(forersi.TaskInferenceWorkflow, forersi.TaskDefaultWorkflow):
        raise TypeError("`TaskInferenceWorkflow` must subclass `TaskDefaultWorkflow`.")
    for kind in ("knowledge", "meta-knowledge"):
        for lang in ("en", "zh"):
            tpl_path = knowledge_template_path(kind, language=lang)  # type: ignore[arg-type]
            if not tpl_path.is_file() or "\n# " not in tpl_path.read_text(encoding="utf-8"):
                raise AssertionError(
                    f"Missing or malformed packaged knowledge template: {tpl_path}"
                )

    with tempfile.TemporaryDirectory(prefix="frsi-prompts-") as tmp:
        scratch = Path(tmp)
        default_wf = forersi.TaskDefaultWorkflow(
            WorkflowConfig(workflow_name="task-default"),
            scratch / "default-session",
            cache_directory=scratch / "cache",
        )
        inference_wf = forersi.TaskInferenceWorkflow(
            WorkflowConfig(workflow_name="task-inference"),
            scratch / "inference-session",
            cache_directory=scratch / "cache",
        )
        if (scratch / "default-session" / "knowledge_base").exists():
            raise AssertionError("`KnowledgeBase` must not create directories on workflow init.")
        builtin_meta = default_wf.knowledge_base.list_builtin("meta-knowledge")
        inference_kb = inference_wf.knowledge_base.list_builtin("knowledge")
        inference_meta = inference_wf.knowledge_base.list_builtin("meta-knowledge")
        if (
            len(builtin_meta) < 4
            or len(inference_kb) < 3
            or len(inference_meta) < len(builtin_meta) + 2
            or not (
                {entry.relative_path for entry in builtin_meta}
                <= {entry.relative_path for entry in inference_meta}
            )
        ):
            raise AssertionError(
                f"Expected packaged built-in knowledge_base entries across default and inference, got: "
                f"default_meta={builtin_meta}, inference_kb={inference_kb}, inference_meta={inference_meta}"
            )
        for root in (
            *default_wf.knowledge_base.builtin_roots,
            *inference_wf.knowledge_base.builtin_roots,
        ):
            validate_knowledge_tree(root, source="builtin")
        for entry in inference_kb:
            validate_knowledge_markdown(entry.path.read_text(encoding="utf-8"), "knowledge")
        for entry in inference_meta:
            validate_knowledge_markdown(entry.path.read_text(encoding="utf-8"), "meta-knowledge")
        if "target_profile.md" not in str(
            default_wf.target_profile_path
        ) or "target_profile.md" not in str(inference_wf.target_profile_path):
            raise AssertionError("Built-in workflows did not bind `target_profile_path`.")
        if "target_profile.md" not in inference_wf.render_role_prompt(
            "explorer/system.j2",
            {
                "exploration_database": inference_wf.exploration_pool.database_path,
                "shared_cache": inference_wf.shared_cache,
            },
        ):
            raise AssertionError(
                "`TaskInferenceWorkflow` did not resolve `task/inference/prompts/explorer/system.j2`."
            )

        sample_item = ExplorationItem(
            exploration_id="1",
            name="Fused DeltaNet",
            description="Specialize recurrent step kernel",
            parent_exploration_ids=["0"],
            code_workspace_path=str(scratch / "ws"),
            experiment_spec="Run 1-GPU numerical & latency harness.",
            experiment_result="1.4x speedup verified.",
            estimated_seconds=20,
            experiment_duration_seconds=15,
            prior_stage_durations=[12],
            status="exploring",
        )
        for wf in (default_wf, inference_wf):
            base_explorer_ctx: dict[str, object] = {
                "task_file": scratch / "task.md",
                "workspaces_directory": wf.workspaces_directory,
                "shared_cache": wf.shared_cache,
                "record_draft_path": scratch / "draft-record.md",
                "spec_draft_path": scratch / "draft-spec.md",
                "tool": "submit_exploration_item",
                "comparison_catalog": [],
                "feedback": None,
            }
            item_explorer_ctx = {
                **base_explorer_ctx,
                "exploration_item": sample_item,
                "exploration_record_path": scratch / "record.md",
                "ancestor_ids": ["0"],
            }
            from forersi.workflows.sidecar.checker.agents.checker.tools import (
                PublicationCandidateSpec,
            )

            wf.target_profile_path.parent.mkdir(parents=True, exist_ok=True)
            wf.target_profile_path.write_text(
                "# Target Profile\n\nRoofline bounds.\n", encoding="utf-8"
            )
            checker_sidecar = forersi.SidecarCheckerWorkflow(
                WorkflowConfig(workflow_name="sidecar-checker"),
                scratch / f"checker-sidecar-{wf.workflow_name}",
                cache_directory=scratch / "cache",
            )
            watchdog_sidecar = forersi.SidecarWatchdogWorkflow(
                WorkflowConfig(workflow_name="sidecar-watchdog"),
                scratch / f"watchdog-sidecar-{wf.workflow_name}",
                cache_directory=scratch / "cache",
            )
            standalone_ck_user = checker_sidecar.render_role_prompt(
                "common/user.j2", {"shared_docs": wf.shared_docs}
            )
            standalone_wd_user = watchdog_sidecar.render_role_prompt(
                "common/user.j2", {"shared_docs": wf.shared_docs}
            )
            checker_sidecar.attached_parent = wf
            checker_sidecar.parent_prompts_dirs = tuple(Path(p).resolve() for p in wf.prompts_dirs)
            watchdog_sidecar.attached_parent = wf
            watchdog_sidecar.parent_prompts_dirs = tuple(Path(p).resolve() for p in wf.prompts_dirs)
            sidecar_ck_user = checker_sidecar.render_role_prompt("common/user.j2")
            sidecar_wd_user = watchdog_sidecar.render_role_prompt("common/user.j2")
            if any(
                "target_profile.md" not in rendered
                for rendered in (
                    standalone_ck_user,
                    standalone_wd_user,
                    sidecar_ck_user,
                    sidecar_wd_user,
                )
            ):
                raise AssertionError(
                    f"Sidecar `common/user.j2` did not surface target session `shared/` docs: "
                    f"standalone_ck={standalone_ck_user!r}, standalone_wd={standalone_wd_user!r}, "
                    f"attached_ck={sidecar_ck_user!r}, attached_wd={sidecar_wd_user!r}"
                )
            if wf is inference_wf and (
                "inference_kb_dir" not in checker_sidecar.extra_prompt_context()
                or "inference_kb_dir" not in watchdog_sidecar.extra_prompt_context()
            ):
                raise AssertionError(
                    "Inference `active_prompt_context` did not propagate to attached sidecars."
                )

            pub_spec = PublicationCandidateSpec(
                item_id="1",
                publish=True,
                is_finish=False,
                is_baseline=False,
                conclusion="Verified +20% gain.",
                probe_summary="Step-1 probe passed parity.",
            )
            finish_spec = PublicationCandidateSpec(
                item_id="2",
                publish=False,
                is_finish=True,
                is_baseline=False,
                conclusion="Target reached.",
                probe_summary="Step-1 probe verified stop condition.",
            )
            cand_entry = {
                "spec": pub_spec,
                "item": sample_item,
                "record_path": scratch / "record.md",
                "artifacts_dir": scratch / "artifacts",
                "parent_workspaces": [("0", str(scratch / "ws-0"))],
                "comparison_catalog": [],
            }
            checker_ctx: dict[str, object] = {
                "revision": 1,
                "task_file": scratch / "task.md",
                "target_session_dir": scratch / "target-sess",
                "exploration_database": wf.exploration_pool.database_path,
                "candidates": [cand_entry],
                "stop_conditions": ("Throughput >= 1500 tok/s",),
                "has_finish_claim": False,
                "target_profile_path": wf.target_profile_path,
                "runbook_path": wf.runbook_path,
                "conversation_records": {},
                "pool_items": [sample_item],
                "tool": "submit_publication_check",
            }
            checker_finish_batch_ctx: dict[str, object] = {
                **checker_ctx,
                "candidates": [
                    cand_entry,
                    {
                        **cand_entry,
                        "spec": finish_spec,
                        "item": sample_item.model_copy(
                            update={"exploration_id": "2", "name": "Task Finish Claim"}
                        ),
                    },
                ],
                "has_finish_claim": True,
            }
            renders = {
                "common/system": wf.render_role_prompt("common/system.j2"),
                "common/user": wf.render_role_prompt("common/user.j2"),
                "coordinator/system": wf.render_role_prompt(
                    "coordinator/system.j2", {"role_name": "Coordinator"}
                ),
                "coordinator/parse_task": wf.render_role_prompt(
                    "coordinator/parse_task.j2", {"startup_task_file": "task.md"}
                ),
                "explorer/system": wf.render_role_prompt(
                    "explorer/system.j2",
                    {
                        "exploration_database": wf.exploration_pool.database_path,
                        "shared_cache": wf.shared_cache,
                    },
                ),
                "explorer/study_framework": wf.render_role_prompt(
                    "explorer/study_framework.j2",
                    {"task_file": scratch / "task.md", "shared_cache": wf.shared_cache},
                ),
                "explorer/prepare_baseline": wf.render_role_prompt(
                    "explorer/prepare_baseline.j2", base_explorer_ctx
                ),
                "explorer/select_direction": wf.render_role_prompt(
                    "explorer/select_direction.j2", base_explorer_ctx
                ),
                "explorer/select_direction_cont": wf.render_role_prompt(
                    "explorer/select_direction.j2", item_explorer_ctx
                ),
                "explorer/exploration": wf.render_role_prompt(
                    "explorer/exploration.j2", item_explorer_ctx
                ),
                "explorer/conclude_exploration": wf.render_role_prompt(
                    "explorer/conclude_exploration.j2", item_explorer_ctx
                ),
                "explorer/conclude_synthesis": wf.render_role_prompt(
                    "explorer/conclude_exploration.j2",
                    {
                        **item_explorer_ctx,
                        "exploration_item": sample_item.model_copy(
                            update={"parent_exploration_ids": ["2", "3"]}
                        ),
                    },
                ),
                "verifier/system": checker_sidecar.render_role_prompt(
                    "verifier/system.j2", {"role_name": "Verifier"}
                ),
                "verifier/verify_candidate": checker_sidecar.render_role_prompt(
                    "verifier/verify_candidate.j2",
                    {
                        "revision": 1,
                        "task_file": scratch / "task.md",
                        "target_session_dir": scratch / "target-sess",
                        "exploration_database": wf.exploration_pool.database_path,
                        "candidate": sample_item,
                        "parent_workspaces": [("0", str(scratch / "ws-0"))],
                        "verification_workspace": scratch / "verify-ws",
                        "record_path": scratch / "record.md",
                        "artifacts_dir": scratch / "artifacts",
                        "conclusion": "Verified +20% gain.",
                        "publish": True,
                        "is_finish": False,
                        "stop_conditions": ("Throughput >= 1500 tok/s",),
                        "comparison_catalog": [],
                        "target_profile_path": wf.target_profile_path,
                        "runbook_path": wf.runbook_path,
                        "conversation_records": {},
                        "tool": "submit_verification_probe",
                    },
                ),
                "checker/system": checker_sidecar.render_role_prompt(
                    "checker/system.j2",
                    {
                        "role_name": "Checker",
                        "workgroup_name": "checkers",
                        "exploration_database": wf.exploration_pool.database_path,
                    },
                ),
                "checker/check_publication": checker_sidecar.render_role_prompt(
                    "checker/check_publication.j2", checker_ctx
                ),
                "checker/check_publication_batch": checker_sidecar.render_role_prompt(
                    "checker/check_publication.j2", checker_finish_batch_ctx
                ),
                "experimenter/system": wf.render_role_prompt("experimenter/system.j2"),
                "experimenter/study_framework": wf.render_role_prompt(
                    "experimenter/study_framework.j2",
                    {
                        "task_file": scratch / "task.md",
                        "runbook_path": wf.runbook_path,
                        "shared_cache": wf.shared_cache,
                    },
                ),
                "experimenter/run_experiment": wf.render_role_prompt(
                    "experimenter/run_experiment.j2",
                    {
                        "task_file": scratch / "task.md",
                        "runbook_path": wf.runbook_path,
                        "shared_cache": wf.shared_cache,
                        "artifacts_directory": scratch / "artifacts",
                        "exploration_item": sample_item,
                        "ancestor_ids": ["0"],
                        "exploration_record_path": scratch / "record.md",
                        "report_path": scratch / "experiment_report.json",
                        "report_markdown_path": scratch / "experiment_report.md",
                        "resource_grant": "gpu0",
                        "batch_assignments": [],
                        "inventory": {"gpu0": "A100-80GB", "gpu1": "A100-80GB"},
                        "leased_units": ["gpu0"],
                        "free_units": ["gpu1"],
                        "allocations": {"1": ["gpu0"]},
                        "active_experiments": [],
                        "peer_active_experiments": [],
                        "queued_experiments": [],
                        "comparison_catalog": [],
                        "resumed_interrupted": True,
                        "interrupted_note": "running c=16",
                        "tool": "submit_experiment_report",
                        "track_tool": "track_experiment",
                    },
                ),
                "experimenter/run_experiment_menu": wf.render_role_prompt(
                    "experimenter/run_experiment.j2",
                    {
                        "task_file": scratch / "task.md",
                        "runbook_path": wf.runbook_path,
                        "shared_cache": wf.shared_cache,
                        "menu_mode": True,
                        "menu_entries": [
                            {
                                "exploration_item": sample_item,
                                "ancestor_ids": ["0"],
                                "exploration_record_path": scratch / "record.md",
                                "artifacts_directory": scratch / "artifacts",
                                "report_path": scratch / "experiment_report.json",
                                "report_markdown_path": scratch / "experiment_report.md",
                                "evaluation_mode": "screen",
                                "requested_direction": True,
                                "coalescing_capacity": False,
                                "warm_free_units": [
                                    {"unit": "gpu1", "warm_level": 2, "last_exploration_id": "0"}
                                ],
                                "node_spend": None,
                            }
                        ],
                        "wave_index": 1,
                        "wave_size": 2,
                        "wave_peers": ["experimenters/experimenter-2"],
                        "artifacts_directory": scratch / "artifacts",
                        "exploration_item": sample_item,
                        "ancestor_ids": ["0"],
                        "exploration_record_path": scratch / "record.md",
                        "report_path": scratch / "experiment_report.json",
                        "report_markdown_path": scratch / "experiment_report.md",
                        "resource_grant": "",
                        "batch_assignments": [],
                        "inventory": {"gpu0": "A100-80GB", "gpu1": "A100-80GB"},
                        "leased_units": [],
                        "free_units": ["gpu0", "gpu1"],
                        "allocations": {},
                        "active_experiments": [],
                        "peer_active_experiments": [],
                        "queued_experiments": [],
                        "comparison_catalog": [],
                        "resumed_interrupted": False,
                        "interrupted_note": None,
                        "tool": "submit_experiment_report",
                        "track_tool": "track_experiment",
                        "claim_tool": "claim_experiment",
                        "return_tool": "return_queued_experiment",
                    },
                ),
                "experimenter/run_experiment_batch": wf.render_role_prompt(
                    "experimenter/run_experiment.j2",
                    {
                        "task_file": scratch / "task.md",
                        "runbook_path": wf.runbook_path,
                        "shared_cache": wf.shared_cache,
                        "artifacts_directory": scratch / "artifacts",
                        "exploration_item": sample_item,
                        "ancestor_ids": ["0"],
                        "exploration_record_path": scratch / "record.md",
                        "report_path": scratch / "experiment_report.json",
                        "report_markdown_path": scratch / "experiment_report.md",
                        "resource_grant": "gpu0",
                        "batch_assignments": [
                            {
                                "exploration_item": sample_item,
                                "ancestor_ids": ["0"],
                                "exploration_record_path": scratch / "record.md",
                                "artifacts_directory": scratch / "artifacts",
                                "report_path": scratch / "experiment_report.json",
                                "report_markdown_path": scratch / "experiment_report.md",
                                "resource_grant": "Leased gpu0",
                                "leased_units": ["gpu0"],
                                "resumed_interrupted": False,
                                "interrupted_note": None,
                            },
                            {
                                "exploration_item": sample_item,
                                "ancestor_ids": ["0"],
                                "exploration_record_path": scratch / "record2.md",
                                "artifacts_directory": scratch / "artifacts2",
                                "report_path": scratch / "experiment_report2.json",
                                "report_markdown_path": scratch / "experiment_report2.md",
                                "resource_grant": "Leased gpu2",
                                "leased_units": ["gpu2"],
                                "resumed_interrupted": False,
                                "interrupted_note": None,
                            },
                        ],
                        "inventory": {
                            "gpu0": "A100-80GB",
                            "gpu1": "A100-80GB",
                            "gpu2": "A100-80GB",
                        },
                        "leased_units": ["gpu0"],
                        "free_units": [],
                        "allocations": {"1": ["gpu0", "gpu2"], "2": ["gpu1"]},
                        "active_experiments": [],
                        "peer_active_experiments": [
                            {
                                "owner": "experiments/experimenter-2",
                                "exploration_id": "2",
                                "name": "Peer Run",
                                "state": "running",
                                "units": ["gpu1"],
                                "elapsed_seconds": 45,
                                "estimated_seconds": 300,
                                "note": "host=zxcpu1 CUDA_VISIBLE_DEVICES=1 port=30102",
                            }
                        ],
                        "queued_experiments": [],
                        "comparison_catalog": [],
                        "resumed_interrupted": False,
                        "interrupted_note": None,
                        "tool": "submit_experiment_report",
                        "track_tool": "track_experiment",
                    },
                ),
                "experimenter/check_experiments": wf.render_role_prompt(
                    "experimenter/check_experiments.j2",
                    {
                        "task_file": scratch / "task.md",
                        "due_runs": [
                            {
                                "exploration_id": "1",
                                "name": "Fused DeltaNet",
                                "estimated_seconds": 60,
                                "units": ["gpu0"],
                                "elapsed_seconds": 30,
                                "pid": 12345,
                                "pid_running": False,
                                "note": "c=16 finished",
                                "code_workspace_path": scratch / "ws",
                                "artifacts_directory": scratch / "artifacts",
                                "exploration_record_path": scratch / "record.md",
                                "report_path": scratch / "experiment_report.json",
                                "report_markdown_path": scratch / "experiment_report.md",
                            }
                        ],
                        "other_active_runs": [],
                        "peer_active_experiments": [],
                        "your_resources": ["gpu0"],
                        "free_units": [],
                        "allocations": {"1": ["gpu0"]},
                        "queued_experiments": [],
                        "comparison_catalog": [],
                        "tool": "submit_experiment_report",
                        "track_tool": "track_experiment",
                    },
                ),
                "watchdog/system": watchdog_sidecar.render_role_prompt(
                    "auditor/system.j2",
                    {
                        "role_name": "Auditor",
                        "domain_template_path": knowledge_template_path("knowledge"),
                        "meta_template_path": knowledge_template_path("meta-knowledge"),
                    },
                ),
                "explorer/prepare_baseline_ref": wf.render_role_prompt(
                    "explorer/prepare_baseline.j2",
                    {
                        "task_file": scratch / "task.md",
                        "workspaces_directory": scratch / "workspaces",
                        "shared_cache": wf.shared_cache,
                        "record_draft_path": scratch / "proposal-record.md",
                        "spec_draft_path": scratch / "proposal-spec.md",
                        "tool": "submit_exploration_item",
                        "can_adopt_references": True,
                        "adoption_tool": "submit_reference_adoption",
                        "feedback": "Revise frontier subset.",
                    },
                ),
                "checker/check_reference_adoption": checker_sidecar.render_role_prompt(
                    "checker/check_reference_adoption.j2",
                    {
                        "revision": 1,
                        "task_file": scratch / "task.md",
                        "target_session_dir": scratch / "target-sess",
                        "reference_sessions": (),
                        "plan_summary": "- Proposed pool nodes to adopt: `#0`, `#1`",
                        "tool": "submit_reference_check",
                    },
                ),
                "watchdog/inspect_evidence": watchdog_sidecar.render_role_prompt(
                    "auditor/inspect_evidence.j2",
                    {
                        "revision": 1,
                        "task_file": scratch / "task.md",
                        "review_number": 2,
                        "target_session_dir": scratch / "target-sess",
                        "is_attached": True,
                        "wake_reasons": ("Early first-wave check",),
                        "target_snapshot": {"state": "running"},
                        "target_context": {},
                        "live_queues": {},
                        "step_tool": "submit_watchdog_evidence_audit",
                    },
                ),
                "watchdog/diagnose_dynamics": watchdog_sidecar.render_role_prompt(
                    "auditor/diagnose_dynamics.j2",
                    {
                        "revision": 1,
                        "task_file": scratch / "task.md",
                        "review_number": 2,
                        "is_attached": True,
                        "evidence": {"evaluation_complete_and_accurate": True},
                        "target_context": {},
                        "live_queues": {},
                        "step_tool": "submit_watchdog_dynamics_diagnosis",
                    },
                ),
                "watchdog/excavate_deeper_issues": watchdog_sidecar.render_role_prompt(
                    "auditor/excavate_deeper_issues.j2",
                    {
                        "revision": 1,
                        "task_file": scratch / "task.md",
                        "review_number": 2,
                        "is_attached": False,
                        "evidence": {"evaluation_complete_and_accurate": False},
                        "diagnosis": {"stagnating_in_shallow_tweaks": True},
                        "stage_tool": "stage_knowledge_intervention",
                        "step_tool": "submit_watchdog_deep_issue_excavation",
                    },
                ),
                "watchdog/review": watchdog_sidecar.render_role_prompt(
                    "auditor/review.j2",
                    {
                        "revision": 1,
                        "task_file": scratch / "task.md",
                        "review_number": 2,
                        "draft_report_path": scratch / "watchdog-2.md",
                        "target_session_dir": scratch / "target-sess",
                        "is_attached": True,
                        "wake_reasons": ("Early first-wave check",),
                        "target_snapshot": {"state": "running"},
                        "target_context": {
                            "knowledge_base_directory": str(scratch / "knowledge_base")
                        },
                        "live_queues": {},
                        "active_staged_candidate_id": None,
                        "staged_items": [],
                        "feedback": None,
                        "stage_tool": "stage_knowledge_intervention",
                        "tool": "submit_watchdog_audit",
                    },
                ),
                "watchdog/check_intervention": watchdog_sidecar.render_role_prompt(
                    "checker/check_intervention.j2",
                    {
                        "revision": 1,
                        "task_file": scratch / "task.md",
                        "target_session_dir": scratch / "target-sess",
                        "draft_report_path": scratch / "watchdog-2.md",
                        "decision": {"action": "intervene", "summary": "Rebalance quotas."},
                        "staged_kb_dir": None,
                        "target_kb_dir": scratch / "knowledge_base",
                        "tree_diff": None,
                        "target_context": {},
                        "tool": "submit_intervention_check",
                    },
                ),
            }
            if any(not text.strip() for text in renders.values()):
                raise AssertionError(f"Empty rendered role prompt in {wf.workflow_name}.")
            if (
                "`publish=true`" not in renders["checker/check_publication"]
                or "`is_finish=true`" not in renders["checker/check_publication_batch"]
            ):
                raise AssertionError(f"Missing Checker publication context in {wf.workflow_name}.")
            synthesis_rule = "Multi-parent syntheses require full"
            if (
                synthesis_rule not in renders["explorer/conclude_synthesis"]
                or synthesis_rule in renders["explorer/conclude_exploration"]
            ):
                raise AssertionError(
                    f"Synthesis acceptance is scoped incorrectly in {wf.workflow_name}."
                )
            for read_key in (
                "coordinator/system",
                "explorer/study_framework",
                "explorer/select_direction",
                "experimenter/system",
                "experimenter/study_framework",
            ):
                if "index.md" not in renders[read_key]:
                    raise AssertionError(
                        f"{wf.workflow_name} `{read_key}` did not point agent to knowledge_base `index.md`."
                    )
            if (
                "Pending Candidate Menu" not in renders["experimenter/run_experiment_menu"]
                or "claim_experiment" not in renders["experimenter/run_experiment_menu"]
                or "return_queued_experiment" not in renders["experimenter/run_experiment_menu"]
            ):
                raise AssertionError(
                    f"Experimenter menu self-selection prompt incomplete in {wf.workflow_name}."
                )
            if (
                "target_profile.md" not in renders["explorer/study_framework"]
                or "target_profile.md" not in renders["checker/check_publication"]
                or "draft-record.md" not in renders["explorer/select_direction"]
                or "experiment_report.md" not in renders["experimenter/run_experiment"]
            ):
                raise AssertionError(
                    f"{wf.workflow_name} prompts did not expose `target_profile.md` or `.md` draft/report paths."
                )
            for write_key in (
                "explorer/system",
                "explorer/study_framework",
                "explorer/conclude_exploration",
                "experimenter/system",
                "experimenter/run_experiment",
                "experimenter/check_experiments",
                "watchdog/system",
                "watchdog/review",
            ):
                if "knowledge_base" not in renders[write_key]:
                    raise AssertionError(
                        f"{wf.workflow_name} `{write_key}` did not point agent to `knowledge_base`."
                    )
                if (
                    "record_knowledge_entry" in renders[write_key]
                    or "remove_knowledge_entry" in renders[write_key]
                ):
                    raise AssertionError(
                        f"{wf.workflow_name} `{write_key}` still referenced removed knowledge MCP wrapper tools."
                    )

        rsi_wf = forersi.RsiDefaultWorkflow(
            WorkflowConfig(workflow_name="rsi-default"),
            scratch / "rsi-session",
            cache_directory=scratch / "cache",
        )
        for root in rsi_wf.knowledge_base.builtin_roots:
            validate_knowledge_tree(root, source="builtin")
        rsi_renders = {
            "common/system": rsi_wf.render_role_prompt("common/system.j2"),
            "common/user": rsi_wf.render_role_prompt("common/user.j2"),
            "coordinator/system": rsi_wf.render_role_prompt(
                "coordinator/system.j2", {"role_name": "Coordinator"}
            ),
            "coordinator/parse_task": rsi_wf.render_role_prompt(
                "coordinator/parse_task.j2", {"startup_task_file": "rsi.md"}
            ),
            "supervisor/system": rsi_wf.render_role_prompt(
                "supervisor/system.j2", {"role_name": "Supervisor"}
            ),
            "supervisor/supervise_bootstrap": rsi_wf.render_role_prompt(
                "supervisor/supervise.j2",
                {
                    "revision": 1,
                    "task_file": scratch / "task.md",
                    "output_directory": scratch,
                    "review_path": scratch / "supervisor-review-1.md",
                    "tool": "submit_supervision_turn",
                },
            ),
            "supervisor/supervise": rsi_wf.render_role_prompt(
                "supervisor/supervise.j2",
                {
                    "revision": 1,
                    "task_file": scratch / "task.md",
                    "wake_reasons": ("baseline_settled",),
                    "stop_conditions": ("Zero defect recurrence verified.",),
                    "active_inner_session": "inner-s1",
                    "managed_inner_sessions": ("inner-s1",),
                    "observing_candidate_id": "1",
                    "baseline_path": scratch / "0-base",
                    "inner_snapshot": {"state": "running", "total_items": 2},
                    "inner_context": None,
                    "budget_status": {"remaining_seconds": 3600},
                    "feedback": "Revise switch tier.",
                    "pool_items": [sample_item],
                    "review_path": scratch / "supervisor-review-2.md",
                    "workspaces_directory": scratch / "workspaces",
                    "output_directory": scratch,
                    "create_tool": "create_workflow_candidate",
                    "tool": "submit_supervision_turn",
                },
            ),
            "checker/system": rsi_wf.render_role_prompt(
                "checker/system.j2", {"role_name": "Checker"}
            ),
            "checker/pass1_code_and_craft": rsi_wf.render_role_prompt(
                "checker/pass1_code_and_craft.j2",
                {
                    "revision": 1,
                    "task_file": scratch / "task.md",
                    "is_finish": False,
                    "candidate": sample_item,
                    "record_path": scratch / "explorations" / "1-cand" / "record.md",
                    "baseline_path": scratch / "0-base",
                    "pool_items": [sample_item],
                    "step_tool": "submit_workflow_code_and_craft_audit",
                },
            ),
            "checker/pass2_inner_evidence": rsi_wf.render_role_prompt(
                "checker/pass2_inner_evidence.j2",
                {
                    "revision": 1,
                    "task_file": scratch / "task.md",
                    "pass1": {"code_and_prompt_defects": []},
                    "active_inner_session": "inner-s1",
                    "inner_snapshot": {"state": "running", "total_items": 2},
                    "inner_context": None,
                    "proposed_measurements": [],
                    "step_tool": "submit_inner_evidence_and_dynamics_audit",
                },
            ),
            "checker/check_workflow": rsi_wf.render_role_prompt(
                "checker/check_workflow.j2",
                {
                    "revision": 1,
                    "task_file": scratch / "task.md",
                    "is_finish": False,
                    "candidate": sample_item,
                    "record_path": scratch / "explorations" / "1-cand" / "record.md",
                    "analysis_summary": "Verified clean workflow upgrade.",
                    "experiment_summary": "0 crashes across inner cohort.",
                    "proposed_measurements": [],
                    "confirmed_stop_condition": None,
                    "stop_conditions": ("Zero defect recurrence verified.",),
                    "active_inner_session": "inner-s1",
                    "inner_snapshot": {"state": "running", "total_items": 2},
                    "inner_context": None,
                    "baseline_path": scratch / "0-base",
                    "pool_items": [sample_item],
                    "tool": "submit_workflow_check",
                },
            ),
        }
        if any(not txt.strip() for txt in rsi_renders.values()):
            raise AssertionError("Empty rendered role prompt in `rsi-default` workflow.")
        if (
            "create_workflow_candidate" not in rsi_renders["supervisor/system"]
            or "submit_workflow_check" not in rsi_renders["checker/system"]
        ):
            raise AssertionError(
                "`rsi-default` prompts missing core Supervisor/Checker references."
            )


async def verify_directory_workflow_and_live_switching() -> None:
    """Verify standalone workflow directory loading, per-node pinned hot-switching, <1ms rollback, and Layer-2 RSI."""
    import json
    from importlib.metadata import entry_points
    from time import perf_counter

    import forersi
    from forersi import (
        AgentConfig,
        WorkflowConfig,
        load_workflow_class_from_directory,
    )
    from forersi.config import Config
    from forersi.workflow_runtimes import (
        AgentAllocation,
        ExplorationItem,
        ExplorationSubmission,
        ReferenceSession,
    )
    from forersi.workflow_runtimes.loader import (
        WORKFLOW_ENTRY_POINT_GROUP,
        available_workflow_names,
        canonicalize_workflow_spec,
        create_workflow_runner,
        load_workflow_class,
    )
    from forersi.workflow_runtimes.task import (
        AgentTeam,
        ExperimentResources,
        Resource,
        TaskConstraints,
        TaskSubmission,
    )
    from forersi.workflows.rsi.default.subflows import (
        execute_supervision_decision,
    )
    from forersi.workflows.task.default.agents.explorer.agent import ExplorerAgent

    registered_eps = {ep.name: ep for ep in entry_points(group=WORKFLOW_ENTRY_POINT_GROUP)}
    expected_workflows = (
        "forersi-maintain",
        "rsi-default",
        "sidecar-checker",
        "sidecar-knowledge",
        "sidecar-watchdog",
        "task-default",
        "task-inference",
    )
    if tuple(available_workflow_names()) != expected_workflows or set(registered_eps) != set(
        expected_workflows
    ):
        raise AssertionError(
            f"Expected 7 self-declared workflows {expected_workflows}, got names={available_workflow_names()}, eps={sorted(registered_eps)}"
        )
    for ep_name, ep in registered_eps.items():
        loaded_ep = ep.load()
        if load_workflow_class(ep_name) is not loaded_ep:
            raise AssertionError(f"Entry point {ep_name!r} failed workflow loading symmetry.")

    # Verify `SidecarKnowledgeWorkflow` (`--workflow sidecar-knowledge`) end-to-end batch curation, blind check,
    # formal target write-back, and `BaseWorkflow.run_subworkflow` headless execution + cost rollup.
    from forersi.agent_runtimes.usage import (
        TokenUsage,
        collect_session_usage,
        save_session_usage,
    )
    from forersi.agent_runtimes.usage_store import MemberUsage
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow
    from forersi.workflow_runtimes.knowledge_base import validate_knowledge_tree
    from forersi.workflow_runtimes.run_state import WorkflowState
    from forersi.workflows.sidecar.knowledge.agents.checker.tools import (
        KnowledgeCheckDecision,
        validate_knowledge_check,
    )
    from forersi.workflows.sidecar.knowledge.agents.curator.tools import (
        CurationTurnDecision,
        commit_curation_turn,
        create_knowledge_batch,
    )
    from forersi.workflows.sidecar.knowledge.subflows.curation_subflow import (
        execute_curation_decision,
    )
    from forersi.workflows.sidecar.knowledge.workflow import SidecarKnowledgeWorkflow

    with tempfile.TemporaryDirectory(prefix="frsi-kb-subwf-") as kb_tmp:
        kb_root = Path(kb_tmp).resolve()
        formal_kb = kb_root / "formal_workflow" / "knowledge_base"
        (formal_kb / "knowledge" / "attention").mkdir(parents=True)
        (formal_kb / "meta-knowledge").mkdir(parents=True)
        legacy_article = (
            "# Legacy Flash Attention Note\n\n"
            "Baseline notes on attention tiling across hopper and ampere tensor cores.\n\n"
            "## Motivation\n"
            "During long-context prefill beyond 16k tokens on Hopper and Ampere GPUs, naive materialized "
            "attention writes the full N-by-N score and probability matrices to HBM. That quadratic HBM "
            "traffic saturates memory bandwidth, stalls tensor cores below 25% utilization, and triggers "
            "out-of-memory failures long before compute limits are reached.\n\n"
            "## Principles and Analysis\n"
            "Online softmax tiles Q and KV in SRAM to avoid materializing the N by N score matrix.\n\n"
            "## Method\n"
            "Partition Q along sequence blocks and stream KV tiles through shared memory accumulators.\n\n"
            "## Results and Boundaries\n"
            "Reduces HBM traffic from quadratic to linear in sequence length under causal masking.\n\n"
            "## References\n"
            "Primary kernel loop in flash_fwd_kernel.h.\n"
        )
        (formal_kb / "knowledge" / "attention" / "legacy-flash-note.md").write_text(
            legacy_article, encoding="utf-8"
        )
        (formal_kb / "knowledge" / "index.md").write_text(
            "# Domain Knowledge\n\n## Attention\n"
            "- [Legacy Flash Attention Note](attention/legacy-flash-note.md): Online softmax SRAM tiling baseline.\n",
            encoding="utf-8",
        )
        (formal_kb / "meta-knowledge" / "index.md").write_text(
            "# Meta-Knowledge\n", encoding="utf-8"
        )
        validate_knowledge_tree(formal_kb, source="builtin")

        kb_session = kb_root / "outputs" / "kb-curation"
        kb_wf = SidecarKnowledgeWorkflow(
            WorkflowConfig(workflow_name="sidecar-knowledge"), kb_session
        )
        kb_rev = kb_wf.task.publish_task(
            TaskSubmission(
                goal="Curate MTP community mechanisms and consolidate formal attention knowledge.",
                constraints=TaskConstraints(
                    common_constraints={},
                    resources=Resource(
                        deployment_resources={},
                        experiment_resources=ExperimentResources(units={}),
                    ),
                    stop_conditions=["All target topics consolidated"],
                ),
                agent_team=AgentTeam(roles={}, team_comments=[]),
                environment_variables={},
                task_comments=[],
            )
        )
        kb_curator_wg = kb_wf.workgroups.ensure("curators")
        from forersi.config import AgentConfig as RuntimeAgentConfig
        from forersi.workflows.sidecar.knowledge.agents import CheckerAgent as KbCheckerAgent
        from forersi.workflows.sidecar.knowledge.agents import CuratorAgent as KbCuratorAgent

        kb_curator = KbCuratorAgent(
            "curator-1", kb_curator_wg, RuntimeAgentConfig(), workflow=kb_wf
        )
        kb_checker = KbCheckerAgent(
            "checker-1", kb_wf.workgroups.ensure("checkers"), RuntimeAgentConfig(), workflow=kb_wf
        )
        if (
            "source_knowledge" not in kb_curator.system_prompt
            and "index.md" not in kb_curator.system_prompt
        ):
            raise AssertionError("Expected rendered `Curator` system prompt.")
        if "submit_knowledge_check" not in kb_checker.system_prompt:
            raise AssertionError("Expected rendered `Checker` system prompt.")

        base_res = await create_knowledge_batch(
            name="Formal attention baseline",
            description="Snapshot existing formal knowledge base.",
            parent_exploration_ids=[],
            source_knowledge=str(formal_kb),
            curator=kb_curator,
        )
        if base_res["exploration_id"] != "0" or base_res["total_entries"] != 1:
            raise AssertionError(f"Unexpected `#0` knowledge baseline snapshot: {base_res}")

        batch_res = await create_knowledge_batch(
            name="MTP speculative & upgraded FA3",
            description="Add MTP physical-limit analysis and upgrade attention entry.",
            parent_exploration_ids=["0"],
            curator=kb_curator,
        )
        b1_kb = Path(str(batch_res["workspace_knowledge_dir"]))
        (b1_kb / "knowledge" / "speculative").mkdir(parents=True, exist_ok=True)
        mtp_article = (
            "# Multi-Token Prediction Verification Bounds\n\n"
            "Exact acceptance-length and KV-bandwidth roofline bounds for multi-token draft heads.\n\n"
            "## Motivation\n"
            "During autoregressive LLM decode at batch sizes 1 to 16 on A100 80GB GPUs, single-token "
            "generation streams the entire model weight footprint from HBM for just one output token per "
            "request, leaving tensor cores below 5% arithmetic intensity while HBM bandwidth bottlenecking "
            "caps throughput far below hardware compute capacity.\n\n"
            "## Principles and Analysis\n"
            "Community MTP implementations default to fixed small tree widths, leaving 3x arithmetic intensity unused before hitting ridge point.\n\n"
            "## Method\n"
            "Fuse draft-head projection with target verification in a single persistent graph pass over shared KV pages.\n\n"
            "## Results and Boundaries\n"
            "Raises effective tokens per weight read from 1.0 to 3.2 when acceptance exceeds 0.72 at batch size 1 to 16.\n\n"
            "## References\n"
            "Verified against SGLang eagle_worker.py and A100 2 TB/s HBM roofline.\n"
        )
        (b1_kb / "knowledge" / "speculative" / "mtp-verification-bounds.md").write_text(
            mtp_article, encoding="utf-8"
        )
        (b1_kb / "knowledge" / "index.md").write_text(
            "# Domain Knowledge\n\n"
            "## Attention\n"
            "- [Legacy Flash Attention Note](attention/legacy-flash-note.md): Online softmax SRAM tiling and warp specialization baseline.\n\n"
            "## Speculative\n"
            "- [Multi-Token Prediction Verification Bounds](speculative/mtp-verification-bounds.md): Roofline bounds and persistent draft-verify fusion.\n",
            encoding="utf-8",
        )
        promote_dec = commit_curation_turn(
            kb_curator,
            CurationTurnDecision(
                action="promote_batch",
                candidate_id="1",
                analysis_summary="Added MTP roofline bounds and upgraded attention index summary.",
                sync_target_dir=str(formal_kb),
            ),
        )
        diff_1 = kb_curator.last_validated_diff
        if diff_1 is None or len(diff_1.added) != 1 or len(diff_1.updated) != 1:
            raise AssertionError(f"Expected +1 added and ↑1 updated in diff, got: {diff_1}")

        validate_knowledge_check(
            candidate_kb_dir=b1_kb,
            decision=KnowledgeCheckDecision(approved=True, summary="Primary sources verified."),
        )

        async def exercise_kb_and_subworkflow() -> None:
            orig_audit = SidecarKnowledgeWorkflow.ensure_checker_member

            class StubChecker:
                agent_name = "checker-1"

                class StubRuntime:
                    @staticmethod
                    def model_selection() -> tuple[str, str]:
                        return ("claude-opus-4-6", "high")

                agent_runtime = StubRuntime()

                def __init__(self, verdicts: list[KnowledgeCheckDecision]) -> None:
                    self.verdicts = verdicts

                async def review_curation_submission(
                    self, *_a: object, **_kw: object
                ) -> KnowledgeCheckDecision:
                    return self.verdicts.pop(0)

            stub = StubChecker(
                [
                    KnowledgeCheckDecision(approved=False, summary="Clarify acceptance threshold."),
                    KnowledgeCheckDecision(approved=True, summary="Verified primary evidence."),
                    KnowledgeCheckDecision(approved=True, summary="Whole tree coherent and clean."),
                ]
            )
            kb_wf.ensure_checker_member = lambda _ws: asyncio.sleep(0, result=stub)  # type: ignore[method-assign]
            try:
                fin0, reasons0 = await execute_curation_decision(
                    kb_wf, kb_rev, promote_dec, tree_diff=diff_1, workspace_id=""
                )
                if (
                    fin0
                    or kb_wf.exploration_pool.get("1").status != "exploring"
                    or "checker_rework_batch_1" not in reasons0
                ):
                    raise AssertionError(
                        "Expected Checker rejection to return batch #1 to `exploring`."
                    )

                fin1, _ = await execute_curation_decision(
                    kb_wf, kb_rev, promote_dec, tree_diff=diff_1, workspace_id=""
                )
                if fin1 or kb_wf.exploration_pool.get("1").status != "mature":
                    raise AssertionError(
                        "Expected Checker approval to promote batch #1 to `mature`."
                    )

                finish_dec = commit_curation_turn(
                    kb_curator,
                    CurationTurnDecision(
                        action="finish",
                        analysis_summary="Consolidated 2 verified entries into formal knowledge base.",
                        sync_target_dir=str(formal_kb),
                        confirmed_stop_condition="All target topics consolidated",
                    ),
                )
                fin2, _ = await execute_curation_decision(
                    kb_wf, kb_rev, finish_dec, tree_diff=None, workspace_id=""
                )
                synced_tree = validate_knowledge_tree(formal_kb, source="builtin")
                if not fin2 or sum(len(v) for v in synced_tree.values()) != 2:
                    raise AssertionError(
                        "Expected formal `sync_target_dir` to contain 2 validated entries after `finish`."
                    )
            finally:
                kb_wf.ensure_checker_member = orig_audit  # type: ignore[method-assign]

            # Exercise `BaseWorkflow.run_subworkflow` sharing parent `ToolMcpHost` and rolling up cost.
            from forersi.agent_runtimes.usage import build_session_usage_summary

            def build_quick_usage():  # type: ignore[no-untyped-def]
                tu = TokenUsage(
                    turns=2, input_tokens=1200, output_tokens=300, cost_usd=0.25, priced_tokens=1500
                )
                return build_session_usage_summary(
                    (
                        MemberUsage(
                            workgroup="curators",
                            agent="curator-1",
                            role="Curator",
                            harness="codex",
                            models=("gpt-5.4",),
                            usage=tu,
                            by_model={"gpt-5.4": tu},
                        ),
                    ),
                    active_seconds=4.0,
                )

            class QuickChild(BaseWorkflow):
                workflow_name = "quick-kb"

                async def run_workflow(self, workspace_id: str) -> None:
                    if workspace_id != "":
                        raise AssertionError(
                            f"Expected headless empty workspace_id, got {workspace_id!r}"
                        )
                    save_session_usage(self.session_directory, build_quick_usage())
                    (self.session_directory / "report.md").write_text(
                        "# Quick Child Report\n", encoding="utf-8"
                    )

            parent_dir = kb_root / "outputs" / "parent-run"
            parent_wf = SidecarKnowledgeWorkflow(
                WorkflowConfig(workflow_name="sidecar-knowledge"), parent_dir
            )
            async with parent_wf.tool_mcp_host.serve():
                sub_res = await parent_wf.run_subworkflow(
                    QuickChild,
                    task="Distill MTP roofline bounds for node #1.",
                    name="mtp-kb",
                    node_id="1",
                )
            if (
                sub_res.state != WorkflowState.COMPLETED
                or sub_res.name != "mtp-kb"
                or sub_res.node_id != "1"
                or round(sub_res.usage.total.cost_usd, 2) != 0.25
            ):
                raise AssertionError(f"Unexpected `run_subworkflow` result: {sub_res}")
            rolled_once = collect_session_usage(parent_dir)
            save_session_usage(parent_dir, rolled_once)
            rolled_twice = collect_session_usage(parent_dir)
            if (
                round(rolled_once.total.cost_usd, 2) != 0.25
                or round(rolled_twice.total.cost_usd, 2) != 0.25
                or round(rolled_twice.by_node["1"].cost_usd, 2) != 0.25
            ):
                raise AssertionError(
                    f"Expected idempotent subworkflow cost rollup to parent & node #1: once={rolled_once}, twice={rolled_twice}"
                )

        await exercise_kb_and_subworkflow()

    with tempfile.TemporaryDirectory(prefix="frsi-dir-wf-") as tmp:
        scratch = Path(tmp).resolve()
        cand_v1 = scratch / "workspaces" / "1-streamlined-inference"
        (cand_v1 / "prompts" / "explorer").mkdir(parents=True)
        (cand_v1 / "knowledge_base" / "knowledge" / "kernel").mkdir(parents=True)
        (cand_v1 / "helpers.py").write_text(
            'WORKFLOW_TAG = "CANDIDATE_V1_READY"\n\n\n'
            'async def quick_estimator(shape: str = "4096") -> dict[str, object]:\n'
            '    """Estimate theoretical roofline time."""\n'
            '    return {"shape": shape, "tag": WORKFLOW_TAG}\n',
            encoding="utf-8",
        )
        (cand_v1 / "prompts" / "explorer" / "exploration.j2").write_text(
            '{% extends "task-inference/explorer/exploration.j2" %}\n'
            "{% block extra_context_paths %}{{ super() }}V1_OVERLAY_GUIDANCE: {{ workflow_tag }}\n"
            "{% endblock %}\n",
            encoding="utf-8",
        )
        from forersi.workflow_runtimes.knowledge_base import KnowledgeBase

        (cand_v1 / "knowledge_base" / "knowledge" / "kernel" / "warp-reduce.md").write_text(
            "# Warp Reduction\n\n"
            "Use warp-level register shuffles before shared-memory staging across decode epilogues. "
            "Measured at batch size 1, register reductions remove an extra shared-memory barrier.\n\n"
            "## Motivation\n\n"
            "Small reductions inside decode epilogues often stage partial sums through shared memory "
            "even when all 32 lanes of a warp already hold the values in registers, paying unnecessary "
            "shared-memory traffic and `__syncthreads()` latency on bandwidth-bound steps.\n\n"
            "## Principles and Analysis\n\nRegister shuffles execute in 1 cycle per step without bank traffic.\n\n"
            "## Method\n\nUse `__shfl_down_sync` across active lanes before cross-warp staging.\n\n"
            "## Results and Boundaries\n\nCuts small-reduction latency when data already sits in registers.\n\n"
            "## References\n\n- CUDA C++ Programming Guide\n",
            encoding="utf-8",
        )
        KnowledgeBase(cand_v1).record(
            "knowledge",
            "kernel/warp-reduce.md",
            "Use warp shuffles before shared-memory staging.",
        )
        (cand_v1 / "workflow.py").write_text(
            "from collections.abc import Mapping, Sequence\n"
            "from forersi import AgentAllocation, BaseAgent, TaskInferenceWorkflow\n"
            "from forersi.workflow_runtimes import ExplorationItem, ExplorationSubmission\n"
            "from .helpers import WORKFLOW_TAG, quick_estimator\n\n\n"
            "class StreamlinedInferenceWorkflow(TaskInferenceWorkflow):\n"
            '    workflow_name = "streamlined-inference"\n'
            "    explorer_quota_cap = 4\n\n"
            "    def extra_prompt_context(self) -> dict[str, object]:\n"
            '        return {**super().extra_prompt_context(), "workflow_tag": WORKFLOW_TAG}\n\n'
            "    def extra_role_tools(self, agent: BaseAgent) -> Sequence[object]:\n"
            "        base = tuple(super().extra_role_tools(agent))\n"
            '        return (*base, quick_estimator) if agent.role_name == "Explorer" else base\n\n'
            "    def effective_watchdog_interval_seconds(self, interval_seconds: int | None, *, time_budget: float | None = None) -> float:\n"
            "        return min(900.0, super().effective_watchdog_interval_seconds(interval_seconds, time_budget=time_budget))\n\n"
            "    def effective_team_roles(\n"
            "        self, roles: Mapping[str, Sequence[AgentAllocation]]\n"
            "    ) -> dict[str, list[AgentAllocation]]:\n"
            "        updated = super().effective_team_roles(roles)\n"
            '        if "Checker" in updated and updated["Checker"]:\n'
            '            updated["Checker"] = [updated["Checker"][0].model_copy(update={"quota": "unlimited"})]\n'
            "        return updated\n\n"
            "    def validate_exploration_submission(\n"
            "        self, item: ExplorationItem, *, record_markdown: str, experiment_spec: str | None, evaluation_mode: str | None\n"
            "    ) -> None:\n"
            "        super().validate_exploration_submission(\n"
            "            item, record_markdown=record_markdown, experiment_spec=experiment_spec, evaluation_mode=evaluation_mode\n"
            "        )\n"
            '        if "FORBIDDEN_V1_TOKEN" in record_markdown:\n'
            '            raise ValueError("Rejected by candidate v1 policy.")\n\n'
            "    def validate_conclusion_submission(\n"
            "        self, item: ExplorationItem, *, action: str, analysis_summary: str, adopted_conditions: Sequence[str], publish: bool, conclusion_markdown: str | None = None\n"
            "    ) -> None:\n"
            "        super().validate_conclusion_submission(\n"
            "            item, action=action, analysis_summary=analysis_summary, adopted_conditions=adopted_conditions, publish=publish, conclusion_markdown=conclusion_markdown\n"
            "        )\n"
            '        if publish and "UNVERIFIED_PUBLISH" in analysis_summary:\n'
            '            raise ValueError("Rejected unverified publish by v1 conclusion policy.")\n',
            encoding="utf-8",
        )

        # 1) Standalone directory loading (`--workflow <dir>`) works directly without `manifest.json`.
        canon = canonicalize_workflow_spec(str(cand_v1))
        standalone_cls = load_workflow_class(str(cand_v1))
        direct_cls = load_workflow_class_from_directory(cand_v1)
        if (
            not canon.endswith("workflow.py")
            or standalone_cls.__name__ != "StreamlinedInferenceWorkflow"
            or direct_cls.__name__ != "StreamlinedInferenceWorkflow"
        ):
            raise AssertionError(
                f"Unexpected directory workflow resolution: {canon} -> {standalone_cls}"
            )
        runner = create_workflow_runner(
            Config(
                session="standalone-dir-check",
                output_dir=scratch / "outputs",
                cache_dir=scratch / "cache",
                workflow=WorkflowConfig(workflow_name=str(cand_v1)),
            )
        )
        standalone_wf = runner.workflow
        rendered_standalone = standalone_wf.render_role_prompt(
            "explorer/exploration.j2",
            {
                "task_file": scratch / "task.md",
                "workspaces_directory": scratch / "ws",
                "shared_cache": standalone_wf.shared_cache,
                "tool": "submit_exploration_update",
                "record_draft_path": scratch / "rec.md",
                "spec_draft_path": scratch / "spec.md",
                "comparison_catalog": [],
                "exploration_item": ExplorationItem(
                    exploration_id="1", name="Test", description="Desc"
                ),
                "exploration_record_path": scratch / "r.md",
                "ancestor_ids": ["0"],
                "feedback": None,
                "prior_retries": 0,
                "in_node_rounds": 0,
                "node_spend": None,
            },
        )
        kb_slugs = [e.slug for e in standalone_wf.knowledge_base.list_builtin("knowledge")]
        if (
            "V1_OVERLAY_GUIDANCE: CANDIDATE_V1_READY" not in rendered_standalone
            or "warp-reduce" not in kb_slugs
        ):
            raise AssertionError(
                f"Expected automatic `<dir>/prompts` and `<dir>/knowledge_base` binding: kb={kb_slugs}"
            )

        # 2) Live hot-switch preserves in-flight node `#1` while new node `#2` adopts `v1`, and rolls back `v2` faults in <1ms.
        live_sess = scratch / "outputs" / "live-switch-session"
        live_wf = forersi.TaskInferenceWorkflow(
            WorkflowConfig(workflow_name="task-inference"),
            live_sess,
            cache_directory=scratch / "cache",
        )
        live_roles = {
            "Explorer": [AgentAllocation(harness="pi", model="gpt-5.4", effort="high", quota=6)],
            "Checker": [AgentAllocation(harness="pi", model="gpt-5.4", effort="high", quota=1)],
            "Experimenter": [
                AgentAllocation(harness="pi", model="gpt-5.4", effort="high", quota=1)
            ],
        }
        live_wf.task.publish_task(
            TaskSubmission(
                goal="Test live hot-switching with active TaskRevision and super() hooks",
                constraints=TaskConstraints(
                    common_constraints={},
                    resources=Resource(
                        deployment_resources={},
                        experiment_resources=ExperimentResources(units={"gpu0": "A100"}),
                    ),
                    stop_conditions=[],
                    time_budget=None,
                ),
                agent_team=AgentTeam(
                    roles=live_roles,
                    watchdog_interval_seconds=1800,
                    team_comments=[],
                ),
                environment_variables={},
                task_comments=[],
            )
        )
        async with live_wf.agent_scheduler.role_quota_update(live_roles):
            pass
        live_ex_group = live_wf.workgroups.ensure("explorers")
        live_ex = ExplorerAgent(
            "explorer-1",
            live_ex_group,
            AgentConfig(harness="pi", model="gpt-5.4"),
            workflow=live_wf,
        )
        live_wf.agent_scheduler.dormant_agents[live_ex] = (
            ExplorerAgent,
            ("pi", "gpt-5.4", "high"),
        )
        live_wf.exploration_pool.add(
            ExplorationItem(name="Baseline", description="Base", status="mature"),
            task_revision_number=1,
        )
        node1_id = live_wf.exploration_pool.add(
            ExplorationItem(
                name="InFlightNode",
                description="Started before switch",
                parent_exploration_ids=["0"],
                status="exploring",
            ),
            task_revision_number=1,
        )
        live_wf.pin_node_workflow(node1_id)

        await live_wf.activate_workflow_directory(cand_v1)
        node2_id = live_wf.exploration_pool.add(
            ExplorationItem(
                name="PostSwitchNode",
                description="Started after switch",
                parent_exploration_ids=["0"],
                status="exploring",
            ),
            task_revision_number=1,
        )
        live_wf.pin_node_workflow(node2_id)

        prompt_ctx = {
            "task_file": scratch / "task.md",
            "workspaces_directory": scratch / "ws",
            "shared_cache": live_wf.shared_cache,
            "tool": "submit_exploration_update",
            "record_draft_path": scratch / "rec.md",
            "spec_draft_path": scratch / "spec.md",
            "comparison_catalog": [],
            "exploration_item": live_wf.exploration_pool.get(node1_id),
            "exploration_record_path": scratch / "r.md",
            "ancestor_ids": ["0"],
            "feedback": None,
            "prior_retries": 0,
            "in_node_rounds": 0,
            "node_spend": None,
        }
        node1_prompt = live_wf.render_role_prompt(
            "explorer/exploration.j2", prompt_ctx, exploration_id=node1_id
        )
        node2_prompt = live_wf.render_role_prompt(
            "explorer/exploration.j2",
            {**prompt_ctx, "exploration_item": live_wf.exploration_pool.get(node2_id)},
            exploration_id=node2_id,
        )
        if (
            "V1_OVERLAY_GUIDANCE" in node1_prompt
            or "V1_OVERLAY_GUIDANCE: CANDIDATE_V1_READY" not in node2_prompt
        ):
            raise AssertionError(
                "Expected in-flight `#1` to stay on `#0` while new `#2` uses `v1`."
            )

        # Node `#1` ignores `v1`'s gate; node `#2` enforces `v1`'s gate.
        live_wf.validate_exploration_submission(
            live_wf.exploration_pool.get(node1_id),
            record_markdown="Contains FORBIDDEN_V1_TOKEN safely on pre-switch node",
            experiment_spec=None,
            evaluation_mode=None,
        )
        caught_v1_gate = False
        try:
            live_wf.validate_exploration_submission(
                live_wf.exploration_pool.get(node2_id),
                record_markdown="Contains FORBIDDEN_V1_TOKEN on v1 node",
                experiment_spec=None,
                evaluation_mode=None,
            )
        except ValueError:
            caught_v1_gate = True
        if (
            not caught_v1_gate
            or live_wf.explorer_quota_cap != 4
            or live_wf.effective_team_roles(live_roles)["Checker"][0].quota != "unlimited"
            or live_wf.effective_watchdog_interval_seconds(1800) != 900.0
            or "quick_estimator" not in live_ex.extra_tool_names
        ):
            raise AssertionError(
                "Expected `v1` super()-chained hooks (`effective_team_roles`, `extra_role_tools`, `effective_watchdog_interval_seconds`, `explorer_quota_cap=4`) on post-switch session."
            )

        # `validate_conclusion_submission` must NOT drop `node2`'s pinned overlay before Checker
        # publication review settles the item to a terminal status (`mature` / `retired`).
        live_wf.validate_conclusion_submission(
            live_wf.exploration_pool.get(node2_id),
            action="start_new_round",
            analysis_summary="Verified +22% throughput gain.",
            adopted_conditions=["c16"],
            publish=True,
        )
        if node2_id not in live_wf.node_overlays:
            raise AssertionError(
                "Expected `node2` workflow overlay to remain pinned across `validate_conclusion_submission` until `Checker` review settles the node."
            )

        # Faulting `v2` rolls back to `v1` automatically in <1ms with full traceback recorded.
        cand_v2_buggy = scratch / "workspaces" / "2-buggy-workflow"
        cand_v2_buggy.mkdir(parents=True)
        (cand_v2_buggy / "workflow.py").write_text(
            "from forersi import TaskInferenceWorkflow\n"
            "from forersi.workflow_runtimes import ExplorationSubmission\n\n\n"
            "class BuggyInferenceWorkflow(TaskInferenceWorkflow):\n"
            '    workflow_name = "buggy-inference"\n'
            "    explorer_quota_cap = 2\n\n"
            "    def validate_direction_submission(\n"
            "        self, submission: ExplorationSubmission, record_markdown: str\n"
            "    ) -> None:\n"
            "        _ = 1 / 0\n",
            encoding="utf-8",
        )
        await live_wf.activate_workflow_directory(cand_v2_buggy)
        t0 = perf_counter()
        live_wf.validate_direction_submission(
            ExplorationSubmission(name="Probe", description="Check", parent_exploration_ids=["0"]),
            "# Probe\n",
        )
        elapsed_ms = (perf_counter() - t0) * 1000.0
        switch_state = json.loads(live_wf.active_workflow_state_path().read_text(encoding="utf-8"))
        if live_wf.overlay_resync_task is not None:
            await live_wf.overlay_resync_task
        if (
            live_wf.active_overlay is None
            or live_wf.active_overlay.package_dir != cand_v1.resolve()
            or live_wf.explorer_quota_cap != 4
            or live_wf.effective_team_roles(live_roles)["Checker"][0].quota != "unlimited"
            or switch_state.get("status") != "rolled_back"
            or "ZeroDivisionError" not in str(switch_state.get("error"))
            or elapsed_ms > 250.0
        ):
            raise AssertionError(
                f"Expected immediate rollback from buggy v2 to v1 ({elapsed_ms:.2f}ms): {switch_state}"
            )
        # Pinned `node2` keeps `v1` across rework, and releases its pin once settled in `ExplorationPool`.
        caught_v1_conc = False
        try:
            live_wf.validate_conclusion_submission(
                live_wf.exploration_pool.get(node2_id),
                action="start_new_round",
                analysis_summary="UNVERIFIED_PUBLISH",
                adopted_conditions=["c16"],
                publish=True,
            )
        except ValueError:
            caught_v1_conc = True
        live_wf.exploration_pool.update(node2_id, status="mature")
        if not caught_v1_conc or node2_id in live_wf.node_overlays:
            raise AssertionError(
                f"Expected pinned `v1` conclusion gate during rework and automatic pin release on settlement: caught={caught_v1_conc}, pins={live_wf.node_overlays}"
            )

        # 3) Full copied built-in `inference/` package directory (`__init__.py` + `{% extends "task-inference/..." %}`)
        # loads standalone AND hot-switches live without `ImportError` or self-extends `TemplateError`.
        live_wf.bind_reference_sessions(
            [ReferenceSession(name="standalone", directory=standalone_wf.session_directory)]
        )
        import forersi.workflows.task.inference as builtin_inference_pkg

        copied_inf_dir = scratch / "copied-pkg" / "inference"
        shutil.copytree(
            Path(builtin_inference_pkg.__file__).resolve().parent,
            copied_inf_dir,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        (copied_inf_dir / "prompts" / "explorer" / "exploration.j2").write_text(
            '{% extends "task-inference/explorer/exploration.j2" %}\n'
            "{% block extra_context_paths %}{{ super() }}COPIED_PKG_OK\n{% endblock %}\n",
            encoding="utf-8",
        )
        copied_cls = load_workflow_class_from_directory(copied_inf_dir)
        await live_wf.activate_workflow_directory(copied_inf_dir)
        copied_rendered = live_wf.render_role_prompt("explorer/exploration.j2", prompt_ctx)
        if copied_cls.__name__ != "TaskInferenceWorkflow" or "COPIED_PKG_OK" not in copied_rendered:
            raise AssertionError(
                f"Expected full copied `inference/` package directory to load and render cleanly, got cls={copied_cls}"
            )

        # 4) Verify headless `--detach` lifecycle (including nested `HERDR_ENV=1` isolation and
        # `resume --detach --workflow <dir>`), and the full Layer-2 `RsiDefaultWorkflow` (`--workflow rsi-default`)
        # loop + `AgentTeamGraph` UI.
        from forersi.reporting.task_report import write_task_report
        from forersi.ui.tui.work_progress.agent_team_graph import (
            AgentMemberSnapshot,
            AgentTeamSnapshot,
            build_agent_team_snapshot,
        )
        from forersi.ui.tui.work_progress.app import WorkProgressApp
        from forersi.ui.tui.work_progress.node_tabs import render_proposal_view
        from forersi.utils.paths import write_private_text
        from forersi.workflow_runtimes.base_agent import StepToolCalls
        from forersi.workflow_runtimes.loader import copy_workflow_tree
        from forersi.workflow_runtimes.session_monitor import SessionMonitor
        from forersi.workflows.rsi.default.agents import (
            CheckerAgent as RsiCheckerAgent,
        )
        from forersi.workflows.rsi.default.agents import (
            SupervisionTurnDecision,
            SupervisorAgent,
            WorkflowCheckDecision,
        )
        from forersi.workflows.rsi.default.agents.checker import (
            validate_workflow_check,
        )
        from forersi.workflows.rsi.default.agents.supervisor import (
            commit_supervision_turn,
            create_workflow_candidate,
        )

        # Headless `--detach` run + `resume --detach --workflow <dir>` with outer `HERDR_ENV=1`.
        detach_wf_v1 = scratch / "detach-wf-v1"
        detach_wf_v2 = scratch / "detach-wf-v2"
        for wf_dir, marker_tag in ((detach_wf_v1, "V1_DETACH"), (detach_wf_v2, "V2_RESUME_RELOAD")):
            wf_dir.mkdir(parents=True)
            (wf_dir / "workflow.py").write_text(
                "from pathlib import Path\n"
                "from forersi import BaseWorkflow, WorkflowState\n\n\n"
                "class HeadlessProbeWorkflow(BaseWorkflow):\n"
                f'    workflow_name = "{marker_tag.lower()}"\n'
                "    agent_roles = {}\n\n"
                "    async def run_workflow(self, workspace_id: str) -> WorkflowState | None:\n"
                f'        (self.session_directory / "marker.txt").write_text("{marker_tag}\\n", encoding="utf-8")\n'
                "        return WorkflowState.STOPPED\n",
                encoding="utf-8",
            )
        detach_out = scratch / "detach-outputs"
        detach_cache = scratch / "detach-cache"
        nested_env = {**os.environ, "HERDR_ENV": "1", "HERDR_PANE_ID": "outer-pane-1"}
        detach_sess = "headless-inner-1"
        try:
            run_det = await asyncio.to_thread(
                subprocess.run,
                [
                    sys.executable,
                    "-P",
                    "-m",
                    "forersi",
                    "run",
                    "--detach",
                    "--session",
                    detach_sess,
                    "--output-dir",
                    str(detach_out),
                    "--cache-dir",
                    str(detach_cache),
                    "--workflow",
                    str(detach_wf_v1),
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                env=nested_env,
                check=False,
            )
            if run_det.returncode != 0 or "Started detached session" not in run_det.stdout:
                raise AssertionError(
                    f"`forersi run --detach` failed: rc={run_det.returncode} out={run_det.stdout!r} err={run_det.stderr!r}"
                )
            marker_file = detach_out / detach_sess / "marker.txt"
            rec_file = detach_out / detach_sess / "runtime" / "workflow.json"
            wait_end = time.monotonic() + 12.0
            while time.monotonic() < wait_end:
                if (
                    marker_file.is_file()
                    and rec_file.is_file()
                    and json.loads(rec_file.read_text(encoding="utf-8")).get("state") == "stopped"
                ):
                    break
                await asyncio.sleep(0.1)
            if (
                not marker_file.is_file()
                or marker_file.read_text(encoding="utf-8").strip() != "V1_DETACH"
            ):
                raise AssertionError(
                    "Detached inner session did not execute `detach_wf_v1` to STOPPED."
                )

            # Ambiguous `forersi --detach --session <existing>` without `resume` must fail with status 2.
            ambig_det = await asyncio.to_thread(
                run_cli,
                ["--detach", "--session", detach_sess, "--output-dir", str(detach_out)],
            )
            if ambig_det.returncode != 2:
                raise AssertionError(
                    f"Expected exit code 2 on ambiguous `forersi --detach --session <existing>`, got {ambig_det.returncode}"
                )

            res_det = await asyncio.to_thread(
                subprocess.run,
                [
                    sys.executable,
                    "-P",
                    "-m",
                    "forersi",
                    "resume",
                    "--detach",
                    "--session",
                    detach_sess,
                    "--output-dir",
                    str(detach_out),
                    "--cache-dir",
                    str(detach_cache),
                    "--workflow",
                    str(detach_wf_v2),
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                env=nested_env,
                check=False,
            )
            if res_det.returncode != 0 or "Resumed detached session" not in res_det.stdout:
                raise AssertionError(
                    f"`forersi resume --detach` failed: rc={res_det.returncode} out={res_det.stdout!r} err={res_det.stderr!r}"
                )
            wait_end = time.monotonic() + 12.0
            while time.monotonic() < wait_end:
                if marker_file.read_text(encoding="utf-8").strip() == "V2_RESUME_RELOAD":
                    rec_data = json.loads(rec_file.read_text(encoding="utf-8"))
                    if rec_data.get("state") == "stopped":
                        break
                await asyncio.sleep(0.1)
            if marker_file.read_text(encoding="utf-8").strip() != "V2_RESUME_RELOAD":
                raise AssertionError(
                    "`forersi resume --detach --workflow <v2>` did not reload workflow."
                )
            reload_hist = (
                detach_out / detach_sess / "runtime" / "workflow_archive" / "history.jsonl"
            )
            if not reload_hist.is_file():
                raise AssertionError(
                    "Expected `forersi resume --detach --workflow <v2>` to archive `v1`."
                )
            reload_entry = json.loads(reload_hist.read_text(encoding="utf-8").splitlines()[0])
            if (
                reload_entry.get("action") != "resume_reload"
                or not reload_entry.get("archived_workflow_dir")
                or not (Path(str(reload_entry["archived_workflow_dir"])) / "workflow.py").is_file()
            ):
                raise AssertionError(
                    f"Expected `resume_reload` to snapshot prior local workflow directory `v1`: {reload_entry}"
                )
        finally:
            await asyncio.to_thread(
                run_cli,
                ["delete", "--session", detach_sess, "--output-dir", str(detach_out)],
            )

        # Full Layer-2 `RsiDefaultWorkflow` (`--workflow rsi-default`) end-to-end orchestration check.
        ev_outputs = scratch / "evolve-outputs"
        inner_live_name = "inner-live-sglang"
        inner_live_dir = ev_outputs / inner_live_name
        (inner_live_dir / "runtime").mkdir(parents=True)
        live_transcript_file = inner_live_dir / "runtime" / "live_explorer_1.jsonl"
        write_private_text(
            inner_live_dir / "runtime" / "workflow.json",
            json.dumps(
                {
                    "session_name": inner_live_name,
                    "workflow_name": "task-inference",
                    "workflow_spec": "task-inference",
                    "state": "stopped",
                }
            )
            + "\n",
        )
        write_private_text(
            live_transcript_file,
            json.dumps(
                {
                    "type": "response_item",
                    "payload": {
                        "type": "message",
                        "role": "assistant",
                        "content": [
                            {
                                "type": "output_text",
                                "text": "FIRST_WAVE_IN_FLIGHT_PROBE_MISSING on Codex rollout",
                            }
                        ],
                    },
                }
            )
            + "\n"
            + json.dumps(
                {
                    "type": "response_item",
                    "payload": {
                        "type": "function_call",
                        "name": "bash",
                        "arguments": json.dumps({"command": "pytest -q eagle_chain.py"}),
                    },
                }
            )
            + "\n",
        )
        write_private_text(
            inner_live_dir / "runtime" / "agent_states.json",
            json.dumps(
                {
                    "members": [
                        {
                            "workgroup": "explorers",
                            "agent": "explorer-1",
                            "role": "Explorer",
                            "harness": "pi",
                            "state": "running",
                            "step": "exploration",
                            "item_ids": ["1"],
                            "model": "gpt-5.4",
                            "effort": "high",
                            "transcript_path": str(live_transcript_file),
                        }
                    ]
                }
            )
            + "\n",
        )

        outer_wf = forersi.RsiDefaultWorkflow(
            WorkflowConfig(workflow_name="rsi-default"),
            ev_outputs / "outer-rsi",
            cache_directory=scratch / "cache",
        )
        ev_roles = {
            "Supervisor": [
                AgentAllocation(harness="claude", model="claude-opus-4-6", effort="high", quota=1)
            ],
            "Checker": [AgentAllocation(harness="pi", model="gpt-5.4", effort="xhigh", quota=1)],
        }
        ev_rev = outer_wf.task.publish_task(
            TaskSubmission(
                goal="演进 inference 工作流，消除首波漏跑快速边界探针的系统缺陷",
                constraints=TaskConstraints(
                    common_constraints={},
                    resources=Resource(
                        deployment_resources={},
                        experiment_resources=ExperimentResources(units={}),
                    ),
                    stop_conditions=["All root-cause workflow gaps verified at 0 recurrence."],
                    time_budget=None,
                ),
                agent_team=AgentTeam(
                    roles=ev_roles,
                    watchdog_interval_seconds=300,
                    team_comments=[],
                ),
                environment_variables={},
                task_comments=[],
            )
        )
        sup_wg = outer_wf.workgroups.ensure("supervisors")
        chk_wg = outer_wf.workgroups.ensure("checkers")
        supervisor = SupervisorAgent(
            "supervisor",
            sup_wg,
            AgentConfig(harness="claude", model="claude-opus-4-6", effort="high"),
            workflow=outer_wf,
        )
        sup_wg.agents["supervisor"] = supervisor
        rsi_checker = RsiCheckerAgent(
            "checker",
            chk_wg,
            AgentConfig(harness="pi", model="gpt-5.4", effort="xhigh"),
            workflow=outer_wf,
        )
        chk_wg.agents["checker"] = rsi_checker
        outer_wf.publish_agent_states()

        # Populate realistic inner `ExplorationPool` with `#0` ceiling, `#1` zero-valid crash, `#2`
        # retired sub-metric near-winner (`beats_any_mature_frontier=True`), and `#3` survivorship-biased
        # truncated leader (`+50%` interactivity alongside `-40%` throughput) to verify `invalidate_measurements`
        # purges distorted `"valid"` and `"reference"` numbers to `status="failed"` (`value=None`)!
        from forersi.workflow_runtimes.experiment_report import (
            ExperimentMetricResult,
            MetricTarget,
        )
        from forersi.workflow_runtimes.exploration_pool import ExplorationPool

        inner_pool = ExplorationPool(inner_live_dir)
        inner_pool.add(
            ExplorationItem(
                name="SGLangBase",
                description="Baseline #0.",
                parent_exploration_ids=[],
                status="mature",
                workflow_source="inference",
                experiment_commands=["bash run_eval.sh --c16 --c1"],
                target_metrics=[
                    MetricTarget(
                        condition="c16",
                        metric="throughput",
                        unit="tok/s",
                        direction="higher",
                        expected_value=360.0,
                    ),
                    MetricTarget(
                        condition="c16",
                        metric="p95_interactivity",
                        unit="tok/s",
                        direction="higher",
                        expected_value=145.0,
                    ),
                ],
                measurements=[
                    ExperimentMetricResult(
                        condition="c16",
                        metric="throughput",
                        unit="tok/s",
                        direction="higher",
                        status="valid",
                        value=216.0,
                        evidence="base.json",
                    ),
                    ExperimentMetricResult(
                        condition="c16",
                        metric="p95_interactivity",
                        unit="tok/s",
                        direction="higher",
                        status="valid",
                        value=106.0,
                        evidence="base.json",
                    ),
                ],
                analysis_summary="Baseline #0 established.",
            ),
            task_revision_number=1,
            record_entry="# Baseline #0\n",
        )
        inner_pool.add(
            ExplorationItem(
                name="DeepChainCrash",
                description="Bundled 3-pillar node crashing at C=16 verify_mask.",
                parent_exploration_ids=["0"],
                status="retired",
                workflow_source="inference",
                measurements=[
                    ExperimentMetricResult(
                        condition="c16",
                        metric="throughput",
                        unit="tok/s",
                        direction="higher",
                        status="failed",
                        evidence="crash.log",
                    )
                ],
                analysis_summary="AssertionError in verify_mask.fits(bs) at C=16.",
            ),
            task_revision_number=1,
            record_entry="# Node #1\n",
        )
        inner_pool.add(
            ExplorationItem(
                name="SparseVerifyNearWin",
                description="Retired node winning p95_interactivity (+9.4%) over #0.",
                parent_exploration_ids=["0"],
                status="retired",
                workflow_source="inference",
                experiment_commands=["bash run_eval.sh --c16"],
                measurements=[
                    ExperimentMetricResult(
                        condition="c16",
                        metric="p95_interactivity",
                        unit="tok/s",
                        direction="higher",
                        status="valid",
                        value=116.0,
                        evidence="node2.json",
                    )
                ],
                analysis_summary="Improved p95_interactivity to 116 tok/s; retired before C=1 merge.",
            ),
            task_revision_number=1,
            record_entry="# Node #2\n",
        )
        trunc_id = inner_pool.add(
            ExplorationItem(
                name="GraceCutoffTruncated",
                description="Truncated 11/16 requests at 330s grace cutoff.",
                parent_exploration_ids=["0"],
                status="retired",
                workflow_source="inference",
                adopted_conditions=["c16"],
                measurements=[
                    ExperimentMetricResult(
                        condition="c16",
                        metric="throughput",
                        unit="tok/s",
                        direction="higher",
                        status="valid",
                        value=125.0,
                        evidence="trunc.json (11/16 completed)",
                    ),
                    ExperimentMetricResult(
                        condition="c16",
                        metric="p95_interactivity",
                        unit="tok/s",
                        direction="higher",
                        status="valid",
                        value=162.0,
                        evidence="trunc.json (11/16 completed)",
                    ),
                    ExperimentMetricResult(
                        condition="c16",
                        metric="p95_interactivity",
                        unit="tok/s",
                        direction="higher",
                        status="reference",
                        value=175.0,
                        evidence="trunc_downgraded.json",
                    ),
                ],
                analysis_summary="Inflated p95_interactivity from dropped heavy sessions.",
            ),
            task_revision_number=1,
            record_entry="# Node #3\n",
        )
        trunc_report_json = inner_pool.item_file(trunc_id, "experiment_report.json")
        write_private_text(
            trunc_report_json,
            json.dumps(
                {
                    "exploration_id": trunc_id,
                    "experiment_commands": ["bash bench.sh"],
                    "resources_released": True,
                    "measurements": [
                        m.model_dump(mode="json") for m in inner_pool.get(trunc_id).measurements
                    ],
                },
                indent=2,
            )
            + "\n",
        )
        inner_pool.update(
            trunc_id,
            status="mature",
            experiment_duration_seconds=600,
            experiment_unit_seconds=1200,
        )
        before_cat = {
            (str(r["condition"]), str(r["metric"])): r for r in inner_pool.comparison_catalog()
        }
        if (
            before_cat[("c16", "p95_interactivity")].get("best_value") != 162.0
            or before_cat[("c16", "p95_interactivity")].get("best_reference_value") != 175.0
        ):
            raise AssertionError(
                f"Expected polluted catalog on #3 before invalidation: {before_cat}"
            )
        invalidated_conds = inner_pool.invalidate_measurements(
            trunc_id,
            "330s grace cutoff dropped 5/16 heavy sessions",
        )
        purged_item = inner_pool.get(trunc_id)
        rewritten_json = json.loads(trunc_report_json.read_text(encoding="utf-8"))
        after_cat = {
            (str(r["condition"]), str(r["metric"])): r for r in inner_pool.comparison_catalog()
        }
        if (
            invalidated_conds != ["c16"]
            or purged_item.status != "retired"
            or purged_item.total_experiment_unit_seconds() != 1200
            or purged_item.adopted_conditions
            or any(m.status != "failed" or m.value is not None for m in purged_item.measurements)
            or any(
                row.get("status") != "failed" or row.get("value") is not None
                for row in rewritten_json.get("measurements", ())
            )
            or not all("[invalidated " in (m.evidence or "") for m in purged_item.measurements)
            or after_cat[("c16", "p95_interactivity")].get("best_value") != 116.0
            or after_cat[("c16", "p95_interactivity")].get("best_reference_value") is not None
        ):
            raise AssertionError(
                f"Expected `invalidate_measurements` to rewrite SQLite + experiment_report.json, demote zero-valid mature node, and heal catalog: {purged_item}, {rewritten_json}, {after_cat}"
            )

        from forersi.workflows.rsi.default.subflows.supervision_subflow import (
            resolve_supervision_wait_bounds,
        )
        from forersi.workflows.task.default.workflow import TaskDefaultWorkflow

        bp_wf = TaskDefaultWorkflow(
            WorkflowConfig(workflow_name="task-default"), inner_live_dir.parent / "bp-check"
        )
        bp_sub = bp_wf.exploration = bp_wf.exploration if hasattr(bp_wf, "exploration") else None
        from forersi.workflows.task.default.subflows.exploration_subflow import (
            ExplorationSubflow,
            ExplorerSlot,
        )

        bp_sub = ExplorationSubflow(bp_wf, "bp-ws")
        bp_wf.exploration = bp_sub
        bp_sub.baseline_settled = True
        bp_wf.exploration_pool.add(
            ExplorationItem(
                name="Baseline zero",
                description="Baseline",
                status="mature",
            ),
            task_revision_number=1,
            record_entry="#0\n",
        )
        authored_cid = bp_wf.exploration_pool.add(
            ExplorationItem(
                name="Authored branch",
                description="Authored by explorer-1",
                parent_exploration_ids=["0"],
                status="exploring",
                explorer_name="explorer-1",
                experiment_result="done",
            ),
            task_revision_number=1,
            record_entry="#1\n",
        )
        s1 = ExplorerSlot(explorer_name="explorer-1", explorer=object())  # type: ignore[arg-type]
        s1.stage = "implement"
        s1.item_id = "99"
        s2 = ExplorerSlot(explorer_name="explorer-2", explorer=object())  # type: ignore[arg-type]
        s2.waiting_on_backpressure = True
        bp_sub.slots = {"explorer-1": s1, "explorer-2": s2}
        bp_sub.ready_to_conclude.append(authored_cid)
        bp_sub.can_start_new_direction = lambda: False  # type: ignore[method-assign]
        if bp_sub.wake_idle_search_slots() or not s2.waiting_on_backpressure:
            raise AssertionError(
                "Backpressure non-author slot must NOT wake into a busy-spin when only live peer's conclusion is ready."
            )
        bp_sub.ready_to_conclude.clear()
        bp_wf.exploration_pool.update(authored_cid, experiment_result=None)
        bp_sub.enqueue_fast_fix_implementation(authored_cid, feedback="Fix symbol")
        if (
            bp_sub.pop_fast_fix_implementation(preferred_explorer="explorer-2") is not None
            or not s2.waiting_on_backpressure
        ):
            raise AssertionError("Non-author slot stole live author's fast-bounced item.")
        s1.stage = "select_direction"
        s1.item_id = None
        s1.waiting_on_backpressure = True
        if (
            not bp_sub.wake_idle_search_slots()
            or s1.waiting_on_backpressure
            or not s2.waiting_on_backpressure
        ):
            raise AssertionError(
                "Expected parked live author (`explorer-1`) alone to wake for its fast-bounce."
            )
        if bp_sub.pop_fast_fix_implementation(preferred_explorer="explorer-1") != (
            authored_cid,
            "Fix symbol",
        ):
            raise AssertionError("Live author failed to claim its own fast-bounced item.")

        # Verify Fix 1: `ready_to_conclude` items never starve when `Explorer` quota shrinks below
        # active `implement` slots, dormant authors preserve their warm sessions on wakeup, and
        # surplus over-quota slots park back to `dormant` immediately after concluding.
        from forersi.workflow_runtimes.agent_scheduler import AgentAllocation
        from forersi.workflow_runtimes.base_agent import AgentState
        from forersi.workflows.task.default.agents.explorer import ExplorerAgent
        from forersi.workflows.task.default.subflows.explorer_pool import NewExplorationRound

        cq_wf = forersi.TaskDefaultWorkflow(
            WorkflowConfig(workflow_name="task-default"),
            ev_outputs / "conclude-over-quota-check",
            cache_directory=scratch / "cache",
        )
        cq_wf.exploration = ExplorationSubflow(cq_wf, "")
        cq_sub = cq_wf.exploration
        cq_sub.baseline_initialized = True
        cq_sub.baseline_settled = True
        cq_wf.shared_directory.mkdir(parents=True, exist_ok=True)
        write_private_text(cq_wf.shared_directory / "target_profile.md", "# Target Profile\n")
        slot_settings = (cq_wf.agent_scheduler.default_harness, "gpt-5.4", "high")
        async with cq_wf.agent_scheduler.role_quota_update(
            {ExplorerAgent.role_name: [AgentAllocation(model="gpt-5.4", effort="high", quota=3)]}
        ):
            pass
        cq_group = cq_sub.ensure_workgroup()
        cq_agents: list[ExplorerAgent] = []
        for idx in (1, 2, 3):
            member = ExplorerAgent(
                f"explorer-{idx}",
                cq_group,
                cq_wf.default_agent_config,
                workflow=cq_wf,
            )
            cq_group.agents[member.agent_name] = member
            cq_wf.agent_scheduler.active_agents[member] = (ExplorerAgent, slot_settings)
            cq_agents.append(member)
        exp1, exp2, exp3 = cq_agents
        await cq_wf.agent_scheduler.park_agent(exp3)
        exp3.state = AgentState.RETIRED

        # Shrink `Explorer` quota from 3 -> 1 while `explorer-1` and `explorer-2` remain mid-`implement`.
        async with cq_wf.agent_scheduler.role_quota_update(
            {ExplorerAgent.role_name: [AgentAllocation(model="gpt-5.4", effort="high", quota=1)]}
        ):
            pass
        cq_s1 = ExplorerSlot(explorer_name="explorer-1", explorer=exp1)
        cq_s1.stage = "implement"
        cq_s1.item_id = "101"
        cq_s1.active_llm_step = True
        cq_s1.driver_task = asyncio.create_task(asyncio.sleep(30))
        cq_s2 = ExplorerSlot(explorer_name="explorer-2", explorer=exp2)
        cq_s2.stage = "implement"
        cq_s2.item_id = "102"
        cq_s2.active_llm_step = True
        cq_s2.driver_task = asyncio.create_task(asyncio.sleep(30))
        cq_s3 = ExplorerSlot(explorer_name="explorer-3", explorer=exp3, dormant=True)
        cq_sub.slots = {
            "explorer-1": cq_s1,
            "explorer-2": cq_s2,
            "explorer-3": cq_s3,
        }
        cq_wf.exploration_pool.add(
            ExplorationItem(
                name="Baseline",
                description="Baseline #0",
                parent_exploration_ids=[],
                status="mature",
            ),
            task_revision_number=1,
            record_entry="#0\n",
        )
        dormant_cid = cq_wf.exploration_pool.add(
            ExplorationItem(
                name="Measured dormant branch",
                description="Completed official evaluation while author was dormant",
                parent_exploration_ids=["0"],
                status="exploring",
                explorer_name="explorer-3",
                experiment_result="31.51x verified",
            ),
            task_revision_number=1,
            record_entry="#3\n",
        )
        live_surplus_cid = cq_wf.exploration_pool.add(
            ExplorationItem(
                name="Measured live surplus branch",
                description="Completed official evaluation for over-quota live author",
                parent_exploration_ids=["0"],
                status="exploring",
                explorer_name="explorer-2",
                experiment_result="13.22x verified",
            ),
            task_revision_number=1,
            record_entry="#4\n",
        )
        concluded_by_agent: list[tuple[str, ExplorerAgent | None, str]] = []

        async def stub_conclude_item(
            slot: ExplorerSlot,
            item_id: str,
            *,
            initial_feedback: str | None = None,
        ) -> NewExplorationRound:
            _ = initial_feedback
            concluded_by_agent.append((slot.explorer_name, slot.explorer, item_id))
            cq_wf.exploration_pool.update(item_id, status="mature")
            return NewExplorationRound()

        async def stub_park_in_place() -> None:
            await cq_wf.agent_scheduler.park_agent(exp3)
            exp3.state = AgentState.RETIRED

        async def stub_park_exp2() -> None:
            await cq_wf.agent_scheduler.park_agent(exp2)
            exp2.state = AgentState.RETIRED

        exp3.park_in_place = stub_park_in_place  # type: ignore[method-assign]
        exp2.park_in_place = stub_park_exp2  # type: ignore[method-assign]
        cq_sub.conclude_item = stub_conclude_item  # type: ignore[method-assign]
        cq_sub.ready_to_conclude.append(dormant_cid)
        try:
            async with asyncio.TaskGroup() as cq_tg:
                await cq_sub.reconcile_explorer_pool(1, cq_tg)
            if (
                concluded_by_agent != [("explorer-3", exp3, dormant_cid)]
                or cq_wf.exploration_pool.get(dormant_cid).status != "mature"
                or not cq_s3.dormant
                or exp3 not in cq_wf.agent_scheduler.dormant_agents
            ):
                raise AssertionError(
                    f"Dormant author failed over-quota warm conclusion + immediate re-park: {concluded_by_agent}, dormant={cq_s3.dormant}"
                )

            # Also verify a finishing over-quota live slot (`explorer-2`, 2 > 1) concludes its own
            # `ready_to_conclude` item BEFORE `should_park_surplus` parks it dormant.
            cq_s2.driver_task.cancel()
            with suppress(asyncio.CancelledError):
                await cq_s2.driver_task
            cq_s2.driver_task = None
            cq_s2.active_llm_step = False
            cq_s2.begin_round(NewExplorationRound())
            cq_sub.ready_to_conclude.append(live_surplus_cid)
            first_dec = await cq_sub.execute_slot_round(cq_s2)
            if not isinstance(first_dec, NewExplorationRound):
                raise AssertionError(
                    f"Expected over-quota live author to conclude first, got {first_dec!r}"
                )
            cq_s2.begin_round(first_dec)
            second_dec = await cq_sub.execute_slot_round(cq_s2)
            if (
                second_dec != "task_stopped"
                or not cq_s2.dormant
                or cq_wf.exploration_pool.get(live_surplus_cid).status != "mature"
            ):
                raise AssertionError(
                    f"Expected over-quota live author to park dormant right after concluding, got {second_dec!r}"
                )
        finally:
            for bg_task in (cq_s1.driver_task, cq_s2.driver_task):
                if bg_task is not None and not bg_task.done():
                    bg_task.cancel()
                    with suppress(asyncio.CancelledError):
                        await bg_task

        # Verify Fix 2: Standby `Coordinator` starts in `AgentState.PAUSED` and wakes on focus into
        # `AgentState.READY` with an accurate `[Session recovery]` greeting while keeping background
        # team execution paused (`active_event` unset) until operator confirmation.
        from forersi.workflow_runtimes.task_state import TaskStop
        from forersi.workflows.task.default.agents.coordinator import CoordinatorAgent

        sb_wf = forersi.TaskDefaultWorkflow(
            WorkflowConfig(workflow_name="task-default"),
            ev_outputs / "standby-coordinator-wake-check",
            cache_directory=scratch / "cache",
        )
        sb_wf.resume = True
        sb_wf.standby = True
        sb_wf.prior_state = WorkflowState.STOPPED
        sb_wf.task.publish_task(ev_rev.task_submission)
        sb_wf.task.recorded_stop = TaskStop(
            cause="budget",
            reason="Cost budget reached ($1,059.49 / $1,050.00)",
            revision_number=1,
        )
        sb_wf.runtime_directory.mkdir(parents=True, exist_ok=True)
        write_private_text(
            sb_wf.runtime_directory / "agent_states.json",
            json.dumps(
                {
                    "members": [
                        {
                            "workgroup": "global",
                            "agent": "coordinator",
                            "role": "Coordinator",
                            "harness": "codex",
                            "state": "paused",
                        },
                        {
                            "workgroup": "explorers",
                            "agent": "explorer-1",
                            "role": "Explorer",
                            "harness": "codex",
                            "state": "paused",
                        },
                    ]
                }
            )
            + "\n",
        )
        sb_coord = CoordinatorAgent(
            "coordinator",
            sb_wf.workgroups.global_workgroup,
            sb_wf.default_agent_config,
            workflow=sb_wf,
        )
        sb_coord.state = AgentState.PAUSED
        sb_wf.workgroups.global_workgroup.agents["coordinator"] = sb_coord
        sb_wf.coordinator = sb_coord
        sb_coord.on_entry_activated = sb_wf.on_standby_coordinator_activated
        sb_coord.add_to_inbox(sb_wf.build_resume_notice(needs_operator_update=True))
        greeting_prompts: list[str] = []

        async def stub_coord_greeting(prompt: str, *, step: str | None = None) -> str:
            _ = step
            unread = sb_coord.take_inbox()
            greeting_prompts.append(f"inbox={len(unread)}::{prompt}")
            return "Ready."

        sb_coord.run_unstructured_turn = stub_coord_greeting  # type: ignore[method-assign]
        async with sb_wf.subflow_tasks:
            sb_coord.promote_paused_entry_state()
        saved_states = json.loads(
            (sb_wf.session_directory / "runtime" / "agent_states.json").read_text(encoding="utf-8")
        )
        coord_state_rows = [
            row for row in saved_states.get("members", ()) if row.get("agent") == "coordinator"
        ]
        peer_state_rows = [
            row for row in saved_states.get("members", ()) if row.get("agent") == "explorer-1"
        ]
        if (
            sb_coord.state != AgentState.READY
            or sb_wf.active_event.is_set()
            or not sb_wf.resume_guidance_sent
            or len(greeting_prompts) != 1
            or not greeting_prompts[0].startswith("inbox=0::")
            or "Cost budget reached ($1,059.49 / $1,050.00)" not in greeting_prompts[0]
            or "submit_task" not in greeting_prompts[0]
            or not coord_state_rows
            or coord_state_rows[0].get("state") != "ready"
            or not peer_state_rows
            or peer_state_rows[0].get("state") != "paused"
        ):
            raise AssertionError(
                f"Standby Coordinator click-to-wake contract failed: state={sb_coord.state}, "
                f"active={sb_wf.active_event.is_set()}, prompts={greeting_prompts}, states={saved_states}"
            )

        sup_timeout, sup_routine = resolve_supervision_wait_bounds(
            outer_wf,
            outer_wf.task.current_task,  # type: ignore[arg-type]
            requested_seconds=1200,
        )
        if sup_timeout != 1200.0 or sup_routine != 15.0:
            raise AssertionError(
                f"Expected `resolve_supervision_wait_bounds` to honor requested 1200s with 15s debounce, got {(sup_timeout, sup_routine)}"
            )

        # Verify `build_inner_session_context` returns ground-truth paths, metric table, and live transcripts
        # across all four CLI harnesses (`pi`, `claude`, `codex`, `agy`), and `InnerSessionMonitor` wakes cleanly!
        from forersi.agent_runtimes import get_agent_runtime_class
        from forersi.workflow_runtimes.session_monitor import (
            SessionSnapshot,
            build_monitored_session_context,
            evaluate_wakeup_reasons,
        )

        pi_session = (
            get_agent_runtime_class("pi").member_file_path(
                inner_live_dir, "explorers", "explorer-1"
            )
            / "session.jsonl"
        )
        pi_session.parent.mkdir(parents=True, exist_ok=True)
        write_private_text(
            pi_session, '{"type":"session"}\n{"type":"message","role":"assistant"}\n'
        )

        claude_stem = f"member-{b'checkers'.hex()}-{b'checker-1'.hex()}"
        claude_base = inner_live_dir / "runtime" / "harnesses" / "claude"
        (claude_base / "projects" / "agents" / claude_stem).mkdir(parents=True, exist_ok=True)
        write_private_text(
            claude_base / f"{claude_stem}.session", "11111111-2222-3333-4444-555555555555\n"
        )
        write_private_text(
            claude_base
            / "projects"
            / "agents"
            / claude_stem
            / "11111111-2222-3333-4444-555555555555.jsonl",
            '{"type":"assistant"}\n',
        )

        codex_base = inner_live_dir / "runtime" / "harnesses" / "codex"
        codex_stem = f"member-{b'experimenters'.hex()}-{b'experimenter-1'.hex()}"
        (codex_base / "sessions" / "2026" / "12" / "09").mkdir(parents=True, exist_ok=True)
        write_private_text(
            codex_base / f"{codex_stem}.id", "019a0000-0000-7000-8000-000000000001\n"
        )
        write_private_text(
            codex_base
            / "sessions"
            / "2026"
            / "12"
            / "09"
            / "rollout-2026-12-09T12-00-00-019a0000-0000-7000-8000-000000000001.jsonl",
            '{"type":"event_msg"}\n',
        )

        agy_stem = f"member-{b'watchdogs'.hex()}-{b'watchdog-1'.hex()}"
        agy_log = (
            inner_live_dir
            / "runtime"
            / "harnesses"
            / "agy"
            / "conversations"
            / agy_stem
            / "conv-1"
            / ".system_generated"
            / "logs"
            / "transcript.jsonl"
        )
        agy_log.parent.mkdir(parents=True, exist_ok=True)
        (agy_log.parent / "chunks").mkdir(parents=True, exist_ok=True)
        write_private_text(agy_log, '{"step":1}\n')
        write_private_text(agy_log.parent / "chunks" / "transcript_0.jsonl", '{"step":1}\n')

        inner_ctx = build_monitored_session_context(ev_outputs, inner_live_dir.name)
        assert inner_ctx is not None
        by_member = {
            str(c["member"]): (
                int(c["conversation_count"]),
                Path(str(c["latest_transcript_path"])).resolve(),
            )
            for c in inner_ctx["agent_conversations"]  # type: ignore[union-attr]
        }
        expected_latest = {
            "explorers/explorer-1": (1, pi_session.resolve()),
            "checkers/checker-1": (
                1,
                (
                    claude_base
                    / "projects"
                    / "agents"
                    / claude_stem
                    / "11111111-2222-3333-4444-555555555555.jsonl"
                ).resolve(),
            ),
            "experimenters/experimenter-1": (
                1,
                (
                    codex_base
                    / "sessions"
                    / "2026"
                    / "12"
                    / "09"
                    / "rollout-2026-12-09T12-00-00-019a0000-0000-7000-8000-000000000001.jsonl"
                ).resolve(),
            ),
            "watchdogs/watchdog-1": (1, agy_log.resolve()),
        }
        if by_member != expected_latest:
            raise AssertionError(
                f"Expected cross-harness inner conversation discovery across pi/claude/codex/agy, got: {by_member}"
            )

        monitor = SessionMonitor(ev_outputs)
        cold_inner = "inner-cold-wave"
        cold_pool = ExplorationPool(ev_outputs / cold_inner)
        base_cold_id = cold_pool.add(
            ExplorationItem(
                name="Base", description="Cold #0", parent_exploration_ids=[], status="exploring"
            ),
            task_revision_number=1,
        )
        (ev_outputs / cold_inner / "runtime").mkdir(parents=True, exist_ok=True)
        write_private_text(
            ev_outputs / cold_inner / "runtime" / "workflow.json",
            json.dumps({"session_name": cold_inner, "state": "running"}) + "\n",
        )

        async def settle_baseline() -> None:
            await asyncio.sleep(0.15)
            cold_pool.update(base_cold_id, status="mature")

        settle_task = asyncio.create_task(settle_baseline())
        _, wake_tags = await monitor.wait_for_wakeup(cold_inner, timeout_seconds=5.0)
        await settle_task
        if "baseline_settled" not in wake_tags:
            raise AssertionError(f"Expected `baseline_settled` wakeup, got {wake_tags}")

        # Verify cold-start initial workflow creation (`parent_exploration_ids=[]`) when no
        # starting workflow exists yet: `Supervisor` allocates `#0` -> edits files -> `Checker` promotes to `mature`!
        cold_wf = forersi.RsiDefaultWorkflow(
            WorkflowConfig(workflow_name="rsi-default"),
            ev_outputs / "cold-start-rsi",
            cache_directory=scratch / "cache",
        )
        cold_rev = cold_wf.task.publish_task(ev_rev.task_submission)
        cold_sup = SupervisorAgent(
            "supervisor",
            cold_wf.workgroups.ensure("supervisors"),
            AgentConfig(harness="claude", model="claude-opus-4-6", effort="high"),
            workflow=cold_wf,
        )
        cold_chk = RsiCheckerAgent(
            "checker",
            cold_wf.workgroups.ensure("checkers"),
            AgentConfig(harness="pi", model="gpt-5.4", effort="xhigh"),
            workflow=cold_wf,
        )
        cold_sub = await create_workflow_candidate(
            name="ColdStartV1",
            description="Initial v1 workflow built from scratch by Supervisor.",
            parent_exploration_ids=[],
            supervisor=cold_sup,
        )
        cold_ws = Path(str(cold_sub["workspace_path"]))
        write_private_text(
            cold_ws / "workflow.py",
            "from forersi import TaskDefaultWorkflow\n\n\n"
            "class ColdStartWorkflow(TaskDefaultWorkflow):\n"
            '    workflow_name = "cold-start-v1"\n',
        )

        async def ask_with_payload(
            agent_arg: Any,
            model_cls: Any,
            *,
            validate_fn: Any = None,
            **payload: Any,
        ) -> Any:
            tool_name = model_cls.tool_name
            tool_fn = next(t for t in agent_arg.agent_runtime.tools if t.__name__ == tool_name)
            orig_req = agent_arg.request_submission

            async def run_registered_tool(
                prompt_text: str,
                expected_tools: Any,
                **req_kwargs: Any,
            ) -> bool:
                del prompt_text, req_kwargs
                agent_arg.step_tool_calls = StepToolCalls(expected_tools, attempt_number=1)
                await tool_fn(**payload)
                return True

            agent_arg.request_submission = run_registered_tool
            try:
                return await agent_arg.ask("turn", model_cls, validate=validate_fn)
            finally:
                agent_arg.request_submission = orig_req
                agent_arg.step_tool_calls = None

        cold_rep_path = cold_sup.reports.start_review("supervisor", 1)
        cold_sup.review_path = cold_rep_path
        write_private_text(cold_rep_path, "# Cold-Start Supervision Review 1\n")
        cold_decision = await ask_with_payload(
            cold_sup,
            SupervisionTurnDecision,
            validate_fn=lambda dec: commit_supervision_turn(cold_sup, dec),
            report_path=str(cold_rep_path),
            action="promote_candidate",
            candidate_id="0",
            analysis_summary="Verified initial cold-start #0 v1 architecture.",
        )

        async def approve_cold_start(*args: Any, **kwargs: Any) -> WorkflowCheckDecision:
            _ = (args, kwargs)
            return await ask_with_payload(
                cold_chk,
                WorkflowCheckDecision,
                validate_fn=lambda dec: validate_workflow_check(cold_wf, dec),
                approved=True,
                reason="Independent Checker verified clean cold-start #0 v1 architecture.",
            )

        cold_chk.review_workflow_submission = approve_cold_start  # type: ignore[method-assign]
        await execute_supervision_decision(
            cold_wf,
            cold_rev,
            cold_decision,
            supervisor=cold_sup,
            checker=cold_chk,
        )
        if (
            cold_sub["candidate_id"] != "0"
            or not cold_wf.checkpoint.cold_start_baseline
            or cold_wf.exploration_pool.get("0").status != "mature"
            or cold_wf.exploration_pool.get("0").checker_name != "checker"
        ):
            raise AssertionError(
                f"Expected cold-start #0 creation and independent Checker mature promotion to succeed: {cold_sub}"
            )

        # Turn 1 (existing workflow evolution): Register `#0` baseline (`inference`), verify
        # `build_inner_session_context`, two-tier wakeup gating, and `Checker` rework -> `mature`!
        wf_metric_targets = [
            MetricTarget(
                condition="inner-a100",
                metric="node_crash_rate",
                unit="%",
                direction="lower",
                expected_value=10.0,
            )
        ]
        base_res = await create_workflow_candidate(
            name="InferenceBase",
            description="Snapshot starting inference workflow as #0.",
            source_workflow="task-inference",
            target_inner_session=inner_live_name,
            target_metrics=wf_metric_targets,
            measurements=[
                ExperimentMetricResult(
                    condition="inner-a100",
                    metric="node_crash_rate",
                    unit="%",
                    direction="lower",
                    status="valid",
                    value=60.0,
                    evidence="3/5 nodes crashed at C=16 verify_mask",
                )
            ],
            supervisor=supervisor,
        )
        base_ws_path = Path(str(base_res["workspace_path"]))
        if (
            base_res["candidate_id"] != "0"
            or base_res["status"] != "mature"
            or not base_ws_path.is_dir()
        ):
            raise AssertionError(f"Unexpected baseline registration result: {base_res}")
        write_private_text(
            inner_live_dir / "runtime" / "active_workflow.json",
            json.dumps({"status": "active", "workflow_dir": str(base_ws_path)}, indent=2) + "\n",
        )

        if hasattr(live_wf, "consume_supervisor_steer_requests"):
            raise AssertionError(
                "Out-of-band `.supervisor-steer` backdoor must not exist on TaskDefaultWorkflow"
            )

        snap_base = SessionSnapshot(
            session_name=inner_live_name,
            session_directory=str(inner_live_dir),
            exists=True,
            state="running",
            baseline_settled=True,
            total_items=3,
        )
        snap_rolled_back = SessionSnapshot(
            session_name=inner_live_name,
            session_directory=str(inner_live_dir),
            exists=True,
            state="running",
            baseline_settled=True,
            total_items=3,
            active_workflow_status="rolled_back",
        )
        if "overlay_rolled_back" not in evaluate_wakeup_reasons(
            snap_base,
            snap_rolled_back,
            event_target=1,
            baseline_already_seen=True,
            allow_routine=False,
        ):
            raise AssertionError("Overlay rollback must wake immediately during routine debounce")

        snap_blocked = SessionSnapshot(
            session_name=inner_live_name,
            session_directory=str(inner_live_dir),
            exists=True,
            state="running",
            baseline_settled=True,
            total_items=3,
            experiment_blocker="GPU cleanup unconfirmed on #1",
        )
        if "inner_experiment_team_blocked" not in evaluate_wakeup_reasons(
            snap_base,
            snap_blocked,
            event_target=1,
            baseline_already_seen=True,
            allow_routine=False,
        ):
            raise AssertionError(
                "Inner experiment blocker must wake immediately during routine debounce"
            )
        snap_stage = SessionSnapshot(
            session_name=inner_live_name,
            session_directory=str(inner_live_dir),
            exists=True,
            state="running",
            baseline_settled=True,
            total_items=3,
            stage_evaluations_count=1,
        )
        if "inner_progress_advanced(settled=+0,failed=+0,stages=+1)" not in evaluate_wakeup_reasons(
            snap_base,
            snap_stage,
            event_target=1,
            baseline_already_seen=True,
            allow_routine=True,
        ):
            raise AssertionError(
                "Expected progressive stage evaluation delta to trigger inner wakeup"
            )
        if (
            "shared_directory" not in inner_ctx
            or "nodes_summary" not in inner_ctx
            or "stateful_role_resets" not in inner_ctx
            or any("all_transcript_paths" not in row for row in inner_ctx["agent_conversations"])  # type: ignore[union-attr]
        ):
            raise AssertionError(
                f"Expected enriched `build_inner_session_context` fields, got: {inner_ctx}"
            )
        from forersi.workflows.rsi.default.subflows.supervision_subflow import (
            resolve_supervision_wait_bounds,
            settlement_reserve_seconds,
        )

        budget_rev_sub = ev_rev.task_submission.model_copy(
            update={
                "constraints": ev_rev.task_submission.constraints.model_copy(
                    update={"time_budget": 3600}
                )
            }
        )
        budget_wf = forersi.RsiDefaultWorkflow(
            WorkflowConfig(workflow_name="rsi-default"),
            ev_outputs / "budget-clamp-check",
            cache_directory=scratch / "cache",
        )
        budget_rev = budget_wf.task.publish_task(budget_rev_sub)
        budget_wf.task.base_elapsed_seconds = 2300.0
        clamped_t, _ = resolve_supervision_wait_bounds(
            budget_wf,
            budget_rev,
            requested_seconds=1800,
            pre_deadline_woken=False,
        )
        expected_clamped = 1300.0 - settlement_reserve_seconds(3600.0)
        if abs(clamped_t - expected_clamped) > 1.0:
            raise AssertionError(
                f"Expected pre-deadline clamp ~{expected_clamped}s before 3600s expiry, got {clamped_t}s"
            )

        # Verify Wave-1 `resolve_supervision_wait_bounds` caps blind outer sleep to <=900s while an
        # active running inner session has `< 2` settled items, and verify automatic cross-harness
        # standby failover (`with_standby_harness_allocations`) promotes signed-in standby harnesses.
        wave1_inner_dir = ev_outputs / "wave1-inner-running"
        write_private_text(
            wave1_inner_dir / "runtime" / "workflow.json",
            json.dumps({"state": "running", "workflow_name": "task-default"}),
        )
        budget_wf.checkpoint.active_inner_session = "wave1-inner-running"
        budget_wf.task.base_elapsed_seconds = 100.0
        wave1_t, _ = resolve_supervision_wait_bounds(
            budget_wf,
            budget_rev,
            requested_seconds=1800,
            pre_deadline_woken=False,
        )
        budget_wf.checkpoint.active_inner_session = None
        if wave1_t != 900.0:
            raise AssertionError(
                f"Expected Wave-1 inner session (`settled_items < 2`) to cap supervision wait at 900s, got {wave1_t}s"
            )

        budget_wf.cached_standby_targets = (
            ("codex", "gpt-5.4", "gpt-5.4"),
            ("claude", "claude-opus-4-6", "claude-sonnet-4-6"),
        )
        single_harness_roles = {
            "Supervisor": [
                AgentAllocation(
                    harness="agy",
                    model="gemini-4-carbon",
                    effort="high",
                    quota=1,
                )
            ],
            "Checker": [
                AgentAllocation(
                    harness="agy",
                    model="gemini-4-neon",
                    effort="high",
                    quota=1,
                )
            ],
        }
        augmented_roles = await budget_wf.with_standby_harness_allocations(
            single_harness_roles,
            constraints=budget_rev.task_submission.constraints,
        )
        sup_harnesses = [a.harness for a in augmented_roles["Supervisor"]]
        sup_quotas = [a.quota for a in augmented_roles["Supervisor"]]
        if sup_harnesses != ["agy", "codex", "claude"] or sup_quotas != [1, 0, 0]:
            raise AssertionError(
                f"Expected automatic standby harnesses `['agy', 'codex', 'claude']` with `[1, 0, 0]`, got {augmented_roles['Supervisor']}"
            )
        async with budget_wf.agent_scheduler.role_quota_update(augmented_roles):
            pass
        if not await budget_wf.agent_scheduler.report_harness_exhausted(
            "antigravity", "quota exhausted"
        ):
            raise AssertionError(
                "Expected `report_harness_exhausted('antigravity')` to fail over cleanly onto standby `codex`."
            )

        # Verify 1800s (30m) default Watchdog cadence and detached rolling-quota auto-resume guards.
        from forersi.workflow_runtimes.quota_recovery import (
            DEFAULT_QUOTA_FALLBACK_RESET_SECONDS,
            QUOTA_AUTO_RESUME_GRACE_SECONDS,
            quota_auto_resume_due_signature,
        )
        from forersi.workflow_runtimes.task import DEFAULT_WATCHDOG_INTERVAL_SECONDS

        if DEFAULT_WATCHDOG_INTERVAL_SECONDS != 1800:
            raise AssertionError(
                f"Expected DEFAULT_WATCHDOG_INTERVAL_SECONDS == 1800, got {DEFAULT_WATCHDOG_INTERVAL_SECONDS}"
            )
        quota_probe_dir = ev_outputs / "detached-quota-probe"
        quota_rec_path = quota_probe_dir / "runtime" / "workflow.json"
        write_private_text(
            quota_rec_path,
            json.dumps(
                {
                    "state": "stopped",
                    "standby_live": False,
                    "stop_reason": "Model quota or billing limit reached on explorers/explorer-1 (gemini-4-neon). Resets in 30s.",
                }
            ),
        )
        q_paused_at = quota_rec_path.stat().st_mtime_ns / 1_000_000_000.0
        if (
            quota_auto_resume_due_signature(
                quota_probe_dir,
                now_epoch=q_paused_at + 30.0 + QUOTA_AUTO_RESUME_GRACE_SECONDS + 1.0,
            )
            is not None
        ):
            raise AssertionError(
                "Expected quota auto-resume to stay OFF by default (`auto_resume_on_quota_reset=False`)."
            )
        write_private_text(
            quota_rec_path,
            json.dumps(
                {
                    "state": "stopped",
                    "standby_live": False,
                    "auto_resume_on_quota_reset": True,
                    "stop_reason": "Model quota or billing limit reached on explorers/explorer-1 (gemini-4-neon). Resets in 30s.",
                }
            ),
        )
        q_paused_at = quota_rec_path.stat().st_mtime_ns / 1_000_000_000.0
        if (
            quota_auto_resume_due_signature(quota_probe_dir, now_epoch=q_paused_at + 20.0)
            is not None
        ):
            raise AssertionError(
                "Expected quota auto-resume to wait until `30s + 15s` grace elapses."
            )
        if (
            quota_auto_resume_due_signature(
                quota_probe_dir,
                now_epoch=q_paused_at + 30.0 + QUOTA_AUTO_RESUME_GRACE_SECONDS + 1.0,
            )
            is None
        ):
            raise AssertionError("Expected quota auto-resume signature once `30s + 15s` elapsed.")
        write_private_text(
            quota_rec_path,
            json.dumps(
                {
                    "state": "stopped",
                    "standby_live": False,
                    "auto_resume_on_quota_reset": True,
                    "stop_reason": "Rate limit exceeded on backend.",
                }
            ),
        )
        q_no_eta_at = quota_rec_path.stat().st_mtime_ns / 1_000_000_000.0
        if (
            quota_auto_resume_due_signature(
                quota_probe_dir,
                now_epoch=q_no_eta_at
                + DEFAULT_QUOTA_FALLBACK_RESET_SECONDS
                + QUOTA_AUTO_RESUME_GRACE_SECONDS
                + 1.0,
            )
            is None
        ):
            raise AssertionError(
                "Expected fallback 30m quota auto-resume when no explicit ETA was parsed."
            )
        write_private_text(
            quota_rec_path,
            json.dumps(
                {
                    "state": "stopped",
                    "standby_live": False,
                    "auto_resume_on_quota_reset": True,
                    "stop_reason": "Per-harness budget reached (antigravity cost limit).",
                }
            ),
        )
        if (
            quota_auto_resume_due_signature(
                quota_probe_dir,
                now_epoch=q_no_eta_at + 99999.0,
            )
            is not None
        ):
            raise AssertionError("User-configured per-harness budget cap must never auto-resume.")

        # Verify `agy` cli.log email detection, Watchdog `observe` with `requested_directions`,
        # `snapshot_target_knowledge` dirty-tree recovery, 4-step `Supervisor` anti-laziness gate,
        # OSC-777 foldable transcript encoding, and `ForersiMaintainWorkflow` worktree + PR auth gate.
        from mcp.server.mcpserver.exceptions import ToolError as McpToolError

        from forersi.agent_runtimes.account_profiles import read_agy_account_email
        from forersi.agent_runtimes.saved_transcript import (
            coalesce_streaming_message_entries,
            encode_dormant_fold_marker,
            format_jsonl_sequence,
        )
        from forersi.cli.validation import RESUME_OVERRIDE_OPTIONS
        from forersi.workflow_runtimes.workspace_provisioning import remove_provisioned_workspace
        from forersi.workflows.maintain.default.agents.checker.tools import (
            MaintenanceCheckDecision,
            Pass1FunctionalReview,
            Pass2ArchitectureAndAgnosticismReview,
            Pass3CraftUiAndDocsReview,
            validate_maintenance_check,
            validate_pass1_functional_review,
            validate_pass2_architecture_review,
            validate_pass3_craft_and_docs_review,
        )
        from forersi.workflows.maintain.default.agents.maintainer.tools import (
            CraftAndSymmetrySelfAudit,
            MaintenanceDeepIssueExcavation,
            MaintenanceTurnDecision,
            WorktreeImplementationReport,
            WorktreeVerificationReport,
            commit_maintenance_turn,
            validate_craft_and_symmetry_self_audit,
            validate_maintenance_deep_issue_excavation,
            validate_worktree_implementation_report,
            validate_worktree_verification_report,
        )
        from forersi.workflows.maintain.default.subflows.maintenance_subflow import (
            execute_maintenance_decision,
            resolve_finish_target_candidate,
        )
        from forersi.workflows.rsi.default.agents.checker.tools import (
            InnerEvidenceAndDynamicsAudit,
            WorkflowCodeAndCraftAudit,
            validate_inner_evidence_and_dynamics_audit,
            validate_workflow_code_and_craft_audit,
        )
        from forersi.workflows.rsi.default.agents.checker.tools import (
            WorkflowCheckDecision as RsiWorkflowCheckDecision,
        )
        from forersi.workflows.rsi.default.agents.checker.tools import (
            validate_workflow_check as validate_rsi_workflow_check,
        )
        from forersi.workflows.rsi.default.agents.supervisor.tools import (
            DeepIssueExcavation,
            PrimaryEvidenceCheck,
            ResearchDynamicsDiagnosis,
            WorkflowDesignPlan,
            validate_deep_issue_excavation,
            validate_research_dynamics_diagnosis,
            validate_workflow_design_plan,
        )
        from forersi.workflows.rsi.default.subflows.supervision_subflow import (
            evaluate_rsi_stage_machine,
            resolve_rsi_finish_candidate_id,
        )
        from forersi.workflows.sidecar.watchdog.agents.auditor.tools import (
            MeasurementInvalidationSpec,
            WatchdogAuditDecision,
            WatchdogDeepIssueExcavation,
            WatchdogDynamicsDiagnosis,
            WatchdogEvidenceAudit,
            commit_watchdog_audit,
            snapshot_target_knowledge,
            stage_knowledge_intervention,
            validate_watchdog_deep_issue_excavation,
            validate_watchdog_dynamics_diagnosis,
            validate_watchdog_evidence_audit,
        )

        fake_home = ev_outputs / "fake-agy-home"
        fake_jetski = fake_home / ".gemini" / "jetski-standalone-oauth-token-unified"
        write_private_text(fake_jetski, json.dumps({"email": "stale.old@gmail.com"}))
        os.utime(fake_jetski, (1_700_000_000, 1_700_000_000))
        fake_cli_log = fake_home / ".gemini" / "antigravity-cli" / "cli.log"
        write_private_text(
            fake_cli_log,
            "W1215 11:25:05 cache.go:169] You are not logged into Antigravity.\n"
            "I1215 11:25:05 server_oauth.go:221] applyAuthResult: email=samm.demo@gmail.com, authMethod=consumer\n",
        )
        if read_agy_account_email(fake_home) != "samm.demo@gmail.com":
            raise AssertionError(
                "Expected `read_agy_account_email` to prefer newer keyring OAuth email over stale jetski file."
            )
        write_private_text(
            fake_cli_log,
            "I1215 11:25:05 server_oauth.go:221] applyAuthResult: email=samm.demo@gmail.com, authMethod=consumer\n"
            "W1215 11:30:00 cache.go:169] You are not logged into Antigravity.\n",
        )
        fake_jetski.unlink(missing_ok=True)
        if read_agy_account_email(fake_home) != "":
            raise AssertionError(
                "Expected `read_agy_account_email` to ignore logged-out OAuth entries followed by unauthenticated log."
            )
        if (
            "--no-elastic-slots" not in RESUME_OVERRIDE_OPTIONS
            or "--no-auto-resume-on-quota-reset" not in RESUME_OVERRIDE_OPTIONS
        ):
            raise AssertionError(
                "Expected `--no-elastic-slots` and `--no-auto-resume-on-quota-reset` in `RESUME_OVERRIDE_OPTIONS`."
            )

        fold_osc = encode_dormant_fold_marker(7, ["$ pytest -q", "1 passed"])
        if not fold_osc.startswith("\x1b]777;fold;7;") or not fold_osc.endswith("\x07"):
            raise AssertionError(f"Malformed OSC-777 fold marker: {fold_osc!r}")

        dirty_kb = ev_outputs / "dirty-kb-src"
        dirty_dest = ev_outputs / "dirty-kb-dest"
        write_private_text(dirty_kb / "index.md", "malformed stray top-level index\n")
        snapshot_target_knowledge(dirty_kb, dirty_dest)
        if (
            not (dirty_dest / "knowledge" / "index.md").is_file()
            or (dirty_dest / "index.md").exists()
        ):
            raise AssertionError(
                "Expected `snapshot_target_knowledge` to wipe dirty layout cleanly."
            )

        stagnant_ev = PrimaryEvidenceCheck(
            inspected_files=[str(quota_rec_path)],
            evaluation_complete_and_accurate=True,
            inaccurate_node_ids=[],
            primary_metric_making_substantive_gains=False,
            prior_workflow_effect="6 consecutive settled nodes clustered in <0.1% tweaks.",
        )
        lazy_diag = ResearchDynamicsDiagnosis(
            exploration_depth_assessment="Explorers stuck in single-step tweaks.",
            synthesis_assessment="Unmerged wins remain separate.",
            feedback_speed_assessment="Fast screen takes 20s.",
            resource_and_deliverable_assessment="Utilization is 92%.",
            requires_workflow_change=False,
        )
        lazy_blocked = False
        try:
            validate_research_dynamics_diagnosis(
                supervisor,
                lazy_diag,
                evidence=stagnant_ev,
                stagnating_on_current_workflow=True,
                pre_deadline_woken=False,
            )
        except McpToolError:
            lazy_blocked = True
        if not lazy_blocked:
            raise AssertionError(
                "Expected Step-2 diagnosis gate to block passive sleep during stagnation."
            )

        active_diag = ResearchDynamicsDiagnosis(
            exploration_depth_assessment="Explorers stuck in single-step tweaks.",
            synthesis_assessment="Unmerged wins remain separate.",
            feedback_speed_assessment="Fast screen takes 20s.",
            resource_and_deliverable_assessment="Utilization is 92%.",
            requires_workflow_change=True,
            target_bottleneck_summary="Enable two-step mature stepping stones and multi-parent synthesis.",
        )
        downgraded_excavation_blocked = False
        try:
            validate_deep_issue_excavation(
                supervisor,
                DeepIssueExcavation(
                    additional_inspected_files=[str(quota_rec_path)],
                    earlier_missed_issues=["Watchdog prompt also echoed single-task terms."],
                    deeper_root_cause="Only Explorer prompt was checked in the earlier sweep.",
                    unified_fix_surfaces=["prompts/explorer/system.j2"],
                    requires_workflow_change=False,
                ),
                diagnosis=active_diag,
                has_inner_records=True,
            )
        except McpToolError:
            downgraded_excavation_blocked = True
        if not downgraded_excavation_blocked:
            raise AssertionError(
                "Expected `validate_deep_issue_excavation` to reject downgrading `requires_workflow_change`."
            )
        valid_excavation = validate_deep_issue_excavation(
            supervisor,
            DeepIssueExcavation(
                additional_inspected_files=[str(quota_rec_path)],
                earlier_missed_issues=["Watchdog and Checker prompts lacked synthesis alignment."],
                deeper_root_cause="Initial sweep checked only Explorer without auditing sibling roles.",
                unified_fix_surfaces=[
                    "prompts/explorer/select_direction.j2",
                    "prompts/watchdog/review.j2",
                ],
                requires_workflow_change=True,
            ),
            diagnosis=active_diag,
            has_inner_records=True,
        )
        if not valid_excavation.unified_fix_surfaces:
            raise AssertionError(
                "Expected `validate_deep_issue_excavation` to preserve fix surfaces."
            )
        valid_design_plan = validate_workflow_design_plan(
            supervisor,
            WorkflowDesignPlan(
                root_causes_addressed=[
                    "Explorer and Watchdog lacked shared two-step mature milestone incentives."
                ],
                historical_designs_and_pitfalls_checked=(
                    "Checked git log for TaskInferenceWorkflow {% block %} contracts and retired overlay pitfalls."
                ),
                three_way_ownership_plan="Fix queue capacity in workflow hooks and align role prompts.",
                optimization_task_agnostic_check="Holds across inference, design, and Kaggle tasks.",
                superseded_rules_or_shims_to_delete=["Legacy single-step prompt cap"],
                forward_simulation_and_verification_plan="Verify Python load and Jinja2 rendering in Bash.",
            ),
        )
        if not valid_design_plan.root_causes_addressed:
            raise AssertionError(
                "Expected `validate_workflow_design_plan` to validate root causes."
            )
        design_stage_info = evaluate_rsi_stage_machine(
            supervisor.workflow,
            None,
            {
                "nodes_summary": [
                    {"id": "0", "status": "mature", "parents": []},
                    {"id": "1", "status": "retired", "parents": ["0"]},
                    {"id": "2", "status": "retired", "parents": ["0"]},
                    {"id": "3", "status": "retired", "parents": ["0"]},
                ],
            },
        )
        if (
            design_stage_info.get("has_quantitative_catalog") is not False
            or design_stage_info.get("stagnating_on_current_workflow") is not True
        ):
            raise AssertionError(
                f"Expected qualitative design tasks without scalar metrics to detect 3-retired stagnation: {design_stage_info!r}"
            )

        seg1 = ev_outputs / "seg1.jsonl"
        seg2 = ev_outputs / "seg2.jsonl"
        write_private_text(
            seg1,
            json.dumps({"role": "user", "content": "First segment\nline two"}) + "\n",
        )
        write_private_text(
            seg2,
            json.dumps({"role": "user", "content": "Second segment\nline two"}) + "\n",
        )
        joined_segs = format_jsonl_sequence([seg1, seg2])
        if (
            "First segment" not in joined_segs
            or "Second segment" not in joined_segs
            or "\x1b]777;fold;1;" not in joined_segs
            or "\x1b]777;fold;3;" not in joined_segs
        ):
            raise AssertionError(
                f"Expected `format_jsonl_sequence` to concatenate segments with monotonic fold IDs: {joined_segs!r}"
            )
        streamed_rows = coalesce_streaming_message_entries(
            [
                {
                    "message": {
                        "id": "msg_stream_1",
                        "role": "assistant",
                        "content": [{"type": "thinking", "thinking": "Step A"}],
                    }
                },
                {
                    "message": {
                        "id": "msg_stream_1",
                        "role": "assistant",
                        "content": [
                            {"type": "thinking", "thinking": "Step A and Step B"},
                            {"type": "text", "text": "Final answer"},
                        ],
                    }
                },
                {
                    "message": {
                        "id": "msg_stream_1",
                        "role": "assistant",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": "tool_1",
                                "name": "Bash",
                                "input": {"cmd": "echo $PATH"},
                            }
                        ],
                    }
                },
            ]
        )
        if len(streamed_rows) != 1 or len(streamed_rows[0]["message"]["content"]) != 3:  # type: ignore[index]
            raise AssertionError(
                f"Expected `coalesce_streaming_message_entries` to merge streamed blocks cleanly: {streamed_rows!r}"
            )

        from forersi.workflows.maintain.default.agents.maintainer.tools import (
            create_maintenance_candidate,
        )
        from forersi.workflows.maintain.default.workflow import ForersiMaintainWorkflow
        from forersi.workflows.task.default.agents.explorer.lineage import (
            find_unmerged_component_leaders,
        )

        # Verify `Watchdog` accepts `requested_directions` on `action='observe'` AND can stage +
        # commit a dirty `<target>/knowledge_base/` repair without `diff_knowledge_trees` crashing.
        write_private_text(
            cq_wf.session_directory / "knowledge_base" / "index.md",
            "stray malformed index\n",
        )
        wd_obs = WatchdogAuditDecision(
            action="observe",
            summary="Metric stalled; enqueue two-stage breakthrough and 3-parent synthesis.",
            requested_directions=[
                "Synthesize mature component leaders #2 + #12 + #30 into valid trunk."
            ],
        )
        wd_wf = forersi.SidecarWatchdogWorkflow(
            WorkflowConfig(workflow_name="sidecar-watchdog"),
            ev_outputs / "wd-observe-dirs",
        )
        wd_wf.attached_parent = cq_wf
        wd_wf.task.publish_task(
            ev_rev.task_submission.model_copy(
                update={
                    "agent_team": ev_rev.task_submission.agent_team.model_copy(
                        update={
                            "roles": {
                                "Auditor": [
                                    AgentAllocation(
                                        harness="pi",
                                        model="gpt-5.4",
                                        effort="high",
                                        quota=1,
                                    )
                                ],
                                "Checker": [
                                    AgentAllocation(
                                        harness="pi",
                                        model="gpt-5.4",
                                        effort="high",
                                        quota=1,
                                    )
                                ],
                            }
                        }
                    )
                }
            )
        )
        wd_auditor = wd_wf.agent_roles["Auditor"](
            "auditor-1",
            wd_wf.workgroups.ensure("auditors"),
            forersi.AgentConfig(harness="pi", model="gpt-5.4"),
            workflow=wd_wf,
        )
        committed_wd = commit_watchdog_audit(wd_auditor, wd_obs)
        if len(committed_wd.requested_directions) != 1:
            raise AssertionError("Expected `action='observe'` to preserve `requested_directions`.")
        staged_dirty = await stage_knowledge_intervention(
            name="Repair dirty KB",
            description="Replace malformed top-level index with valid entry.",
            auditor=wd_auditor,
        )
        staged_kb_root = Path(str(staged_dirty["staged_knowledge_dir"]))
        write_private_text(
            staged_kb_root / "knowledge" / "index.md",
            "# Domain Knowledge\n\n## Architecture\n\n"
            "- [Fast Warm Probe Harness Invariants](architecture/warm-probe.md): Fast warm probe harness invariants.\n",
        )
        write_private_text(
            staged_kb_root / "knowledge" / "architecture" / "warm-probe.md",
            "# Fast Warm Probe Harness Invariants\n\n"
            "Summary of how warm-pool probes screen candidate branches in under ten seconds with complete workload parity.\n\n"
            "## Motivation\n\n"
            "Cold evaluation boots spend several minutes reloading static weights, allocating device memory pools, "
            "and recompiling execution graphs before emitting a single steady-state measurement. When six parallel "
            "explorers queue candidate branches against two shared accelerators, naively restarting the full server "
            "on every screen run burns more than eighty percent of wall-clock capacity on repetitive initialization "
            "instead of falsifying weak hypotheses in seconds.\n\n"
            "## Principles and Analysis\n\n"
            "Keeping one idle-TTL-guarded warm worker pool per device amortizes initialization across waves.\n\n"
            "## Method\n\n"
            "Invoke the shared probe script with `--workspace` pointing to the isolated candidate checkout.\n\n"
            "## Results and Boundaries\n\n"
            "Cuts screening latency from 180 seconds to 12 seconds; restart the warm pool whenever tensor-parallel degree changes.\n\n"
            "## References\n\n"
            "- Session baseline `#0` verification artifacts.\n",
        )
        committed_repair = commit_watchdog_audit(
            wd_auditor,
            WatchdogAuditDecision(
                action="intervene",
                summary="Repair malformed knowledge_base layout.",
                staged_knowledge_candidate_id=str(staged_dirty["candidate_id"]),
            ),
        )
        if (
            committed_repair.staged_knowledge_candidate_id != str(staged_dirty["candidate_id"])
            or wd_auditor.last_validated_diff is None
            or not wd_auditor.last_validated_diff.has_changes
        ):
            raise AssertionError(
                "Expected `commit_watchdog_audit` to validate staged repair over a dirty target KB."
            )
        (cq_wf.session_directory / "knowledge_base" / "index.md").unlink(missing_ok=True)

        # Verify `ForersiMaintainWorkflow` isolated Git worktrees, multi-hop parent commit inheritance,
        # committed `workspace.patch` archiving + worktree pruning on `retire_candidate`, and PR auth block.
        mini_repo = ev_outputs / "mini-git-repo"
        mini_repo.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "-C", str(mini_repo), "init"], check=True, capture_output=True)
        subprocess.run(
            ["git", "-C", str(mini_repo), "config", "user.email", "test@example.com"],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            ["git", "-C", str(mini_repo), "config", "user.name", "Tester"],
            check=True,
            capture_output=True,
        )
        write_private_text(mini_repo / "README.md", "# Mini Repo\n")
        subprocess.run(
            ["git", "-C", str(mini_repo), "add", "README.md"], check=True, capture_output=True
        )
        subprocess.run(
            ["git", "-C", str(mini_repo), "commit", "-m", "chore: initial"],
            check=True,
            capture_output=True,
        )
        repo_wf = ForersiMaintainWorkflow(
            WorkflowConfig(workflow_name="forersi-maintain"),
            ev_outputs / "forersi-maintain-probe",
        )
        repo_rev = repo_wf.task.publish_task(
            ev_rev.task_submission.model_copy(
                update={
                    "goal": "Consolidate framework improvements locally.",
                    "agent_team": ev_rev.task_submission.agent_team.model_copy(
                        update={
                            "roles": {
                                "Maintainer": [
                                    AgentAllocation(
                                        harness="pi",
                                        model="gpt-5.4",
                                        effort="high",
                                        quota=1,
                                    )
                                ],
                                "Checker": [
                                    AgentAllocation(
                                        harness="pi",
                                        model="gpt-5.4",
                                        effort="high",
                                        quota=1,
                                    )
                                ],
                            }
                        }
                    ),
                }
            )
        )
        repo_maint = repo_wf.agent_roles["Maintainer"](
            "maintainer-1",
            repo_wf.workgroups.ensure("maintainers"),
            forersi.AgentConfig(harness="pi", model="gpt-5.4"),
            workflow=repo_wf,
        )
        created_wt = await create_maintenance_candidate(
            name="Blank-slate consolidation",
            description="Verify isolated git worktree creation.",
            repository_path=str(mini_repo),
            maintainer=repo_maint,
        )
        wt1_path = Path(str(created_wt["worktree_path"]))
        worktree1_candidate_id = str(created_wt["candidate_id"])
        for maintain_kb_root in repo_wf.knowledge_base.builtin_roots:
            validate_knowledge_tree(maintain_kb_root, source="builtin")
        if not wt1_path.joinpath("README.md").is_file():
            raise AssertionError(
                "Expected `create_maintenance_candidate` to create an isolated Git worktree."
            )
        checked_repo_excavation = validate_maintenance_deep_issue_excavation(
            repo_maint,
            MaintenanceDeepIssueExcavation(
                additional_inspected_files=[str(wt1_path / "README.md")],
                earlier_missed_issues=["Initial draft left multi-repo phrasing in SKILL.md."],
                deeper_root_cause="Reverted only incremental diff instead of re-reading initial draft.",
                unified_fix_surfaces=["README.md"],
            ),
        )
        if not checked_repo_excavation.additional_inspected_files:
            raise AssertionError(
                "Expected `validate_maintenance_deep_issue_excavation` to verify files."
            )
        checked_implementation = validate_worktree_implementation_report(
            repo_maint,
            WorktreeImplementationReport(
                candidate_id=worktree1_candidate_id,
                touched_or_reviewed_files=[str(wt1_path / "README.md")],
                deleted_paths=["legacy_shim.py"],
                implementation_summary="Updated README and removed legacy shim.",
            ),
        )
        checked_craft_with_defect = validate_craft_and_symmetry_self_audit(
            repo_maint,
            CraftAndSymmetrySelfAudit(
                inspection_commands_run=["rg -n 'def _' src/"],
                blank_slate_and_directory_audit="Single-owner directories verified.",
                symmetric_and_cross_platform_audit="All 4 harnesses and 3 OSes verified.",
                optimization_task_agnosticism_audit="Verified across inference, design, and Kaggle.",
                code_style_and_docstrings_audit="Found one leftover _helper.",
                ui_copy_and_bilingual_docs_audit="EN/ZH docs synced without bold.",
                unresolved_defects=["Leftover `_helper` in module."],
            ),
        )
        repo_maint.current_implementation = checked_implementation
        repo_maint.current_craft_audit = checked_craft_with_defect
        unresolved_promote_blocked = False
        try:
            commit_maintenance_turn(
                repo_maint,
                MaintenanceTurnDecision(
                    action="promote_candidate",
                    candidate_id=worktree1_candidate_id,
                    analysis_summary="Attempt promote while craft defect remains.",
                ),
            )
        except McpToolError:
            unresolved_promote_blocked = True
        if not unresolved_promote_blocked:
            raise AssertionError(
                "Expected `commit_maintenance_turn` to block `promote_candidate` when Step-5 `unresolved_defects` remain."
            )

        # In read-only `review_pr` mode, `promote_candidate` must succeed even when the PR under
        # review has real defects (`unresolved_defects`) or failing local gates (`all_local_gates_passed=False`).
        repo_wf.checkpoint.active_mode = "review_pr"
        repo_maint.current_verification = WorktreeVerificationReport(
            candidate_id=worktree1_candidate_id,
            commands_executed=["uvx pre-commit run --all-files"],
            all_local_gates_passed=False,
            summary_of_evidence="PR fails pre-commit and contains `_helper`.",
        )
        promoted_pr_review = commit_maintenance_turn(
            repo_maint,
            MaintenanceTurnDecision(
                action="promote_candidate",
                candidate_id=worktree1_candidate_id,
                analysis_summary="Thorough read-only PR review report identifying failing gate and `_helper`.",
            ),
        )
        if promoted_pr_review.candidate_id != worktree1_candidate_id:
            raise AssertionError("Expected `review_pr` mode to permit promoting PR review reports.")
        repo_wf.checkpoint.active_mode = "evolve"
        repo_maint.current_verification = None
        repo_maint.current_craft_audit = None
        repo_maint.current_implementation = None

        # Verify `persist_cycle_step` refuses to overwrite cleared `pending_cycle_state` after live steering.
        repo_wf.checkpoint.steering_revision = 2
        repo_wf.checkpoint.pending_cycle_state = {}
        repo_wf.persist_cycle_step({"stale_step": True}, expected_steering_revision=1)
        if repo_wf.checkpoint.pending_cycle_state:
            raise AssertionError(
                "Expected `persist_cycle_step` to skip stale pre-steering cycle writes after `steering_revision` advanced."
            )

        from forersi.workflows.maintain.craft_audit import audit_fore_rsi_craft
        from forersi.workflows.maintain.default.agents.maintainer.tools import (
            BlankSlateDesignPlan,
            ModuleArchitectureSelfAudit,
            validate_module_architecture_self_audit,
        )
        from forersi.workflows.rsi.default.agents.supervisor.tools import (
            WorkflowArchitectureAndCraftAudit,
            validate_workflow_architecture_and_craft_audit,
        )

        # Verify `audit_fore_rsi_craft` deterministic hygiene gates across Layer 2 and Layer 3:
        # 1) catches `_foo` private defs and undeleted `expected_deleted_paths`;
        # 2) blocks `validate_module_architecture_self_audit` and `validate_workflow_architecture_and_craft_audit`
        #    until `_foo` violations are removed and dead-code/ownership checks are completed.
        bad_mod = wt1_path / "bad_craft.py"
        write_private_text(
            bad_mod,
            "# SPDX-License-Identifier: Apache-2.0\n"
            "# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project\n\n"
            "def _private_helper() -> int:\n"
            "    return 1\n\n"
            "class PrimaryService:\n"
            "    def run(self) -> int:\n"
            "        return _private_helper()\n",
        )
        craft_probe = audit_fore_rsi_craft(
            wt1_path,
            target_paths=[bad_mod],
            expected_deleted_paths=["README.md"],
        )
        if (
            len(craft_probe.hard_violations) < 2
            or not any("_private_helper" in v for v in craft_probe.hard_violations)
            or not any("README.md" in v for v in craft_probe.hard_violations)
        ):
            raise AssertionError(
                f"Expected `audit_fore_rsi_craft` to surface deterministic hard violations: {craft_probe!r}"
            )
        repo_maint.current_implementation = WorktreeImplementationReport(
            candidate_id=worktree1_candidate_id,
            touched_or_reviewed_files=[str(bad_mod)],
            deleted_paths=[],
            implementation_summary="Probe bad craft rejection.",
        )
        arch_blocked = False
        try:
            validate_module_architecture_self_audit(
                repo_maint,
                ModuleArchitectureSelfAudit(
                    inspected_complete_modules=[str(bad_mod)],
                    dead_and_redundant_code_cleanup_check="Traced callers across worktree.",
                    single_owner_decomposition_check="Claimed clean despite `_private_helper`.",
                    top_down_order_and_contracts_check="Claimed clean despite `_private_helper`.",
                ),
            )
        except McpToolError:
            arch_blocked = True
        if not arch_blocked:
            raise AssertionError(
                "Expected `validate_module_architecture_self_audit` to block `_private_helper` violation."
            )
        write_private_text(
            bad_mod,
            "# SPDX-License-Identifier: Apache-2.0\n"
            "# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project\n\n"
            "class PrimaryService:\n"
            '    """Own primary execution state cleanly at the top of the module."""\n\n'
            "    def run(self, session_directory: str) -> int:\n"
            "        return compute_length(session_directory)\n\n"
            "def compute_length(session_directory: str) -> int:\n"
            "    return len(session_directory)\n",
        )
        checked_arch_audit = validate_module_architecture_self_audit(
            repo_maint,
            ModuleArchitectureSelfAudit(
                inspected_complete_modules=[str(bad_mod)],
                dead_and_redundant_code_cleanup_check="Confirmed every method and helper has a live caller.",
                single_owner_decomposition_check="Single-owner class with zero fragmentation or wrappers.",
                top_down_order_and_contracts_check="PrimaryService placed above compute_length with full names.",
            ),
        )
        bad_mod.unlink(missing_ok=True)
        repo_maint.current_implementation = None
        if not checked_arch_audit.inspected_complete_modules:
            raise AssertionError("Expected clean `ModuleArchitectureSelfAudit` to pass.")

        validated_maintain_design = BlankSlateDesignPlan(
            motivation_and_premise_valid=True,
            historical_designs_and_pitfalls_checked=(
                "Checked git log -S across workflows/ui/terminal and prior postmortems."
            ),
            owning_modules_and_directory_plan="Keep workflow_runtimes neutral and UI state single-owner.",
            superseded_paths_to_delete=["Legacy ruler-named article path"],
            verification_plan=["pre-commit", "cargo test", "scripts/verify_e2e.py"],
        )
        if not validated_maintain_design.historical_designs_and_pitfalls_checked:
            raise AssertionError("Expected `BlankSlateDesignPlan` to require historical checks.")

        # Verify 4-pass `forersi-maintain` Checker cross-pass zero-defect enforcement & all 11 prompt renders.
        maintainer_pass1 = validate_pass1_functional_review(
            repo_wf,
            Pass1FunctionalReview(
                premise_and_motivation_sound=True,
                complete_modules_read=[str(wt1_path / "README.md")],
                symmetric_paths_verified=True,
                local_gates_verified=True,
                pass1_findings="Functional and symmetric paths hold.",
                pass1_defects=[],
            ),
            base_directory=wt1_path,
        )
        maintainer_pass2 = validate_pass2_architecture_review(
            repo_wf,
            Pass2ArchitectureAndAgnosticismReview(
                inspected_files=[str(wt1_path / "README.md")],
                historical_invariants_preserved=True,
                blank_slate_and_directory_clean=True,
                optimization_task_agnostic=True,
                pass2_findings="Blank-slate and task-agnostic.",
                pass2_defects=[],
            ),
            base_directory=wt1_path,
        )
        maintainer_pass3_defect = validate_pass3_craft_and_docs_review(
            repo_wf,
            Pass3CraftUiAndDocsReview(
                checks_executed=["rg -n '\\*\\*' docs/"],
                code_style_and_docstrings_clean=True,
                ui_copy_and_bilingual_docs_clean=False,
                pass3_findings="Found bold emphasis in docs.",
                pass3_defects=["Bold emphasis left in docs/guide.md"],
            ),
        )
        rubber_stamp_blocked = False
        try:
            validate_maintenance_check(
                repo_wf,
                MaintenanceCheckDecision(
                    approved=True, reason="Rubber-stamp despite Pass-3 defect."
                ),
                pass1=maintainer_pass1,
                pass2=maintainer_pass2,
                pass3=maintainer_pass3_defect,
            )
        except McpToolError:
            rubber_stamp_blocked = True
        if not rubber_stamp_blocked:
            raise AssertionError(
                "Expected 4-pass `validate_maintenance_check` to block `approved=True` when Pass 3 recorded defects."
            )
        # In read-only `review_pr` and `audit` modes, when `Maintainer`'s report accurately caught all
        # target defects (`pass1..3_defects=[]`) even though the target itself has `ui_copy_and_bilingual_docs_clean=False`,
        # `validate_maintenance_check` must allow `approved=True` without deadlocking!
        for readonly_mode in ("review_pr", "audit"):
            repo_wf.checkpoint.active_mode = readonly_mode
            approved_readonly = validate_maintenance_check(
                repo_wf,
                MaintenanceCheckDecision(
                    approved=True,
                    reason=f"Verified thorough read-only `{readonly_mode}` report.",
                ),
                pass1=maintainer_pass1,
                pass2=maintainer_pass2,
                pass3=maintainer_pass3_defect.model_copy(update={"pass3_defects": []}),
            )
            if not approved_readonly.approved:
                raise AssertionError(f"Expected `{readonly_mode}` mode to approve clean report.")
        repo_wf.checkpoint.active_mode = "evolve"
        for maintain_template in (
            "common/system.j2",
            "coordinator/system.j2",
            "maintainer/system.j2",
            "checker/system.j2",
            "maintainer/audit_history.j2",
            "maintainer/excavate_deeper_issues.j2",
            "maintainer/plan_design.j2",
            "maintainer/implement_worktree.j2",
            "maintainer/audit_module_architecture.j2",
            "maintainer/audit_craft_and_symmetry.j2",
            "maintainer/execute_worktree.j2",
            "maintainer/decide_turn.j2",
            "checker/pass1_functional.j2",
            "checker/pass2_architecture.j2",
            "checker/pass3_craft_and_docs.j2",
            "checker/pass4_verdict.j2",
        ):
            rendered_maintain_prompt = repo_wf.render_role_prompt(
                maintain_template,
                {
                    "role_name": "Maintainer",
                    "revision": 1,
                    "task_file": wt1_path / "README.md",
                    "wake_reasons": ("initial_intake",),
                    "operator_intent_path": wt1_path / "operator_intent.md",
                    "operator_intent_exists": False,
                    "coordinator_transcript_paths": (),
                    "feedback": None,
                    "audit": {"mode": "evolve"},
                    "excavation": checked_repo_excavation.model_dump(),
                    "plan": {"verification_plan": ["uvx pre-commit run --all-files"]},
                    "implementation": checked_implementation.model_dump(),
                    "architecture_audit": checked_arch_audit.model_dump(),
                    "craft_audit": checked_craft_with_defect.model_dump(),
                    "verification": {
                        "candidate_id": worktree1_candidate_id,
                        "all_local_gates_passed": True,
                    },
                    "review_path": wt1_path / "review.md",
                    "workspaces_directory": repo_wf.workspaces_directory,
                    "pool_items": repo_wf.exploration_pool.list(),
                    "create_tool": "create_maintenance_candidate",
                    "step_tool": "submit_step",
                    "tool": "submit_maintenance_check",
                    "pass1": maintainer_pass1.model_dump(),
                    "pass2": maintainer_pass2.model_dump(),
                    "pass3": maintainer_pass3_defect.model_dump(),
                    "is_finish": False,
                    "candidate": repo_wf.exploration_pool.get(worktree1_candidate_id),
                    "record_path": wt1_path / "README.md",
                    "analysis_summary": "Consolidated blank-slate upgrade.",
                    "repository_root": str(mini_repo),
                    "allow_remote_pr_actions": False,
                    "stop_conditions": (),
                },
            )
            if not rendered_maintain_prompt.strip():
                raise AssertionError(f"Expected `{maintain_template}` to render non-empty text.")

        # Verify 3-pass `rsi-default` Checker cross-pass defect gate, `resolve_rsi_finish_candidate_id`,
        # and 4-step `sidecar-watchdog` Auditor gate (including qualitative measurement-less nodes).
        rsi_pass1 = validate_workflow_code_and_craft_audit(
            supervisor.workflow,
            WorkflowCodeAndCraftAudit(
                inspected_candidate_files=["README.md"],
                verification_commands_run=["python -m py_compile workflow.py"],
                blank_slate_and_three_way_split_clean=True,
                optimization_task_agnostic_and_craft_clean=True,
                code_and_prompt_findings="Clean workflow package.",
                code_and_prompt_defects=[],
            ),
            candidate_directory=wt1_path,
        )
        rsi_pass2_defect = validate_inner_evidence_and_dynamics_audit(
            supervisor.workflow,
            InnerEvidenceAndDynamicsAudit(
                inspected_inner_records=["README.md"],
                evaluation_workload_parity_verified=False,
                substantive_velocity_and_synthesis_verified=True,
                inner_evidence_findings="Node #4 truncated at 60% workload.",
                evidence_and_dynamics_defects=["Truncated valid score on #4."],
            ),
            has_inner_records=True,
            inner_session_directory=wt1_path,
        )
        rsi_rubber_stamp_blocked = False
        try:
            validate_rsi_workflow_check(
                supervisor.workflow,
                RsiWorkflowCheckDecision(approved=True, reason="Approve despite truncated #4."),
                pass1=rsi_pass1,
                pass2=rsi_pass2_defect,
            )
        except McpToolError:
            rsi_rubber_stamp_blocked = True
        if not rsi_rubber_stamp_blocked:
            raise AssertionError(
                "Expected 3-pass `rsi-default` Checker to block `approved=True` when Pass 2 found defects."
            )
        _ = resolve_rsi_finish_candidate_id(supervisor.workflow, None)

        # Verify deterministic rejection of derived-report-only inspections (`report.md`,
        # `frontier_brief.md`, `record.md`, `experiment_report.md`, `watchdog/*.md`) across
        # Layer 1 (`sidecar-watchdog`, `sidecar-checker`), Layer 2 (`rsi-default`), and
        # Layer 3 (`forersi-maintain`), plus companion subworkflow transcript discovery.
        from forersi.workflow_runtimes.session_monitor import (
            is_derived_summary_report_path,
            summarize_session_agent_conversations,
        )
        from forersi.workflows.sidecar.checker.agents.verifier.tools import (
            VerificationProbeDecision,
            validate_verification_probe,
        )

        report_only_file = wt1_path / "report.md"
        write_private_text(report_only_file, "# Derived summary report\n")
        if not is_derived_summary_report_path(report_only_file) or is_derived_summary_report_path(
            wt1_path / "README.md"
        ):
            raise AssertionError(
                "Expected `is_derived_summary_report_path` to distinguish derived reports from repository files."
            )
        for report_only_probe in (
            lambda: validate_pass1_functional_review(
                repo_wf,
                Pass1FunctionalReview(
                    premise_and_motivation_sound=True,
                    complete_modules_read=[str(report_only_file)],
                    symmetric_paths_verified=True,
                    local_gates_verified=True,
                    pass1_findings="Skimmed report.md only.",
                    pass1_defects=[],
                ),
                base_directory=wt1_path,
            ),
            lambda: validate_inner_evidence_and_dynamics_audit(
                supervisor.workflow,
                InnerEvidenceAndDynamicsAudit(
                    inspected_inner_records=[str(report_only_file)],
                    evaluation_workload_parity_verified=True,
                    substantive_velocity_and_synthesis_verified=True,
                    inner_evidence_findings="Skimmed report.md only.",
                    evidence_and_dynamics_defects=[],
                ),
                has_inner_records=True,
                inner_session_directory=wt1_path,
            ),
            lambda: validate_watchdog_evidence_audit(
                wd_auditor,
                WatchdogEvidenceAudit(
                    inspected_paths=[str(report_only_file)],
                    evaluation_complete_and_accurate=True,
                    evidence_summary="Skimmed report.md only.",
                ),
                target_dir=wt1_path,
                has_target_records=True,
            ),
            lambda: validate_verification_probe(
                VerificationProbeDecision(
                    passed=True,
                    inspected_primary_paths=[str(report_only_file)],
                    probe_summary="Skimmed report.md only.",
                )
            ),
        ):
            report_only_blocked = False
            try:
                report_only_probe()
            except McpToolError:
                report_only_blocked = True
            if not report_only_blocked:
                raise AssertionError(
                    "Expected validators to block report-only (`report.md`) inspections without primary files."
                )
        report_only_file.unlink(missing_ok=True)

        from forersi.agent_runtimes import get_agent_runtime_class

        subwf_dir = cq_wf.session_directory / "subworkflows" / "sidecar-checker"
        subwf_transcript = (
            get_agent_runtime_class("pi").member_file_path(subwf_dir, "verifiers", "verifier-1")
            / "session.jsonl"
        )
        subwf_transcript.parent.mkdir(parents=True, exist_ok=True)
        write_private_text(subwf_transcript, '{"type":"session"}\n')
        discovered_convs = summarize_session_agent_conversations(cq_wf.session_directory)
        if not any(
            row.get("member") == "subworkflows/sidecar-checker/verifiers/verifier-1"
            for row in discovered_convs
        ):
            raise AssertionError(
                f"Expected `summarize_session_agent_conversations` to include companion subworkflow transcripts: {discovered_convs!r}"
            )

        watchdog_evidence = validate_watchdog_evidence_audit(
            wd_auditor,
            WatchdogEvidenceAudit(
                inspected_paths=[str(wt1_path / "README.md")],
                evaluation_complete_and_accurate=False,
                inaccurate_node_ids=["#1"],
                abandoned_fixable_failure_ids=[],
                discovered_issues=["Node #1 truncated benchmark early."],
                evidence_summary="Node #1 truncated early.",
            ),
            target_dir=cq_wf.session_directory,
            has_target_records=True,
        )
        watchdog_diagnosis = validate_watchdog_dynamics_diagnosis(
            wd_auditor,
            WatchdogDynamicsDiagnosis(
                frontier_depth_and_plateau_diagnosis="Plateaued in shallow micro-tweaks.",
                unmerged_component_synthesis_diagnosis="Unmerged mature leaves.",
                screening_speed_and_relay_diagnosis="Needs fast shared probe.",
                resource_quota_and_craft_diagnosis="Quotas balanced.",
                unmerged_leader_ids=["#1"],
                stagnating_in_shallow_tweaks=True,
                discovered_issues=["Unmerged component leaders."],
            ),
        )
        _ = validate_watchdog_deep_issue_excavation(
            wd_auditor,
            WatchdogDeepIssueExcavation(
                additional_inspected_paths=[str(wt1_path / "README.md")],
                earlier_missed_issues=["Experimenter runbook timeout too short."],
                deeper_root_cause="Timeout truncated canonical valid run.",
                planned_actions=["Invalidate #1 and enqueue synthesis."],
            ),
            target_dir=cq_wf.session_directory,
            has_target_records=True,
        )
        wd_auditor.current_evidence = watchdog_evidence
        wd_auditor.current_diagnosis = watchdog_diagnosis
        lazy_watchdog_blocked = False
        try:
            commit_watchdog_audit(
                wd_auditor,
                WatchdogAuditDecision(
                    action="observe", summary="Lazy observe ignoring inaccurate #1."
                ),
            )
        except McpToolError:
            lazy_watchdog_blocked = True
        if not lazy_watchdog_blocked:
            wd_auditor.current_evidence = None
            wd_auditor.current_diagnosis = None
            raise AssertionError(
                "Expected 4-step `sidecar-watchdog` to block empty `observe` when Steps 1–3 diagnosed issues."
            )
        # On a measurement-less qualitative `design` node (where `#999` has no active scalar measurements
        # in `target_pool`), `action='observe'` with concrete `nudges` / `requested_directions` must succeed
        # without forcing a no-op `invalidate_measurements` intervention.
        wd_auditor.current_evidence = watchdog_evidence.model_copy(
            update={"inaccurate_node_ids": ["999"]}
        )
        design_observe_decision = commit_watchdog_audit(
            wd_auditor,
            WatchdogAuditDecision(
                action="observe",
                summary="Steer qualitative UI fix via nudges and directions.",
                nudges={"explorers/explorer-1": "Verify mobile viewport before promotion."},
                requested_directions=["Complete full viewport verification on the UI branch."],
            ),
        )
        wd_auditor.current_evidence = None
        wd_auditor.current_diagnosis = None
        if not design_observe_decision.requested_directions:
            raise AssertionError(
                "Expected measurement-less `design` node findings to allow `observe` with `nudges`/`requested_directions`."
            )
        _ = MeasurementInvalidationSpec
        for bad_report in (
            WorktreeVerificationReport(
                candidate_id=worktree1_candidate_id,
                commands_executed=["ruff check src"],
                all_local_gates_passed=True,
                remote_pr_action_taken="gh pr create --title test",
                summary_of_evidence="Attempted unauthorized PR creation.",
            ),
            WorktreeVerificationReport(
                candidate_id=worktree1_candidate_id,
                commands_executed=["ruff check src", "git push origin HEAD"],
                all_local_gates_passed=True,
                remote_pr_action_taken=None,
                summary_of_evidence="Attempted unreported git push.",
            ),
        ):
            unauth_pr_blocked = False
            try:
                validate_worktree_verification_report(repo_maint, bad_report)
            except McpToolError:
                unauth_pr_blocked = True
            if not unauth_pr_blocked:
                raise AssertionError(
                    f"Expected `forersi-maintain` to block unauthorized remote action: {bad_report!r}"
                )

        # Commit inside `#1`, mark `#1` mature, branch `#2` from `["1"]`, verify `#1`'s commit
        # carried into `#2`, then retire `#2` and verify committed diff archived to `workspace.patch`!
        write_private_text(wt1_path / "feature.py", "VALUE = 42\n")
        subprocess.run(
            ["git", "-C", str(wt1_path), "add", "feature.py"], check=True, capture_output=True
        )
        subprocess.run(
            ["git", "-C", str(wt1_path), "commit", "-m", "feat: add value"],
            check=True,
            capture_output=True,
        )
        repo_wf.exploration_pool.update(worktree1_candidate_id, status="mature")
        finish_target = resolve_finish_target_candidate(repo_wf, None)
        if finish_target is None or finish_target.exploration_id != worktree1_candidate_id:
            raise AssertionError(
                f"Expected `resolve_finish_target_candidate` to target mature candidate #{worktree1_candidate_id}, got {finish_target!r}"
            )
        created_wt2 = await create_maintenance_candidate(
            name="Second-hop refinement",
            description="Branch from mature candidate #1 and test commit archival.",
            parent_exploration_ids=[worktree1_candidate_id],
            maintainer=repo_maint,
        )
        wt2_path = Path(str(created_wt2["worktree_path"]))
        wt2_cid = str(created_wt2["candidate_id"])
        if not wt2_path.joinpath("feature.py").is_file():
            raise AssertionError(
                "Expected `#2` branched from mature `#1` to inherit `#1`'s committed `feature.py`."
            )
        write_private_text(wt2_path / "feature.py", "VALUE = 99\n")
        subprocess.run(
            ["git", "-C", str(wt2_path), "commit", "-am", "feat: update value to 99"],
            check=True,
            capture_output=True,
        )
        retire_finished, retire_reasons = await execute_maintenance_decision(
            repo_wf,
            repo_rev,
            decision=MaintenanceTurnDecision(
                action="retire_candidate",
                candidate_id=wt2_cid,
                analysis_summary="Retire #2 after verifying patch archival.",
            ),
            workspace_id="",
            maintainer=repo_maint,
            checker=None,
        )
        if retire_finished or retire_reasons != ("candidate_retired_continue",):
            raise AssertionError(
                f"Expected `retire_candidate` to return continuation wake reason, got {(retire_finished, retire_reasons)!r}"
            )
        wt2_patch = (
            repo_wf.exploration_pool.item_directory(wt2_cid, "Second-hop refinement")
            / "workspace.patch"
        )
        if (
            wt2_path.exists()
            or not wt2_patch.is_file()
            or "VALUE = 99" not in wt2_patch.read_text(encoding="utf-8")
        ):
            raise AssertionError(
                f"Expected retired `#2` worktree deleted and committed diff archived in `{wt2_patch}`."
            )
        remove_provisioned_workspace(wt1_path, mini_repo)
        wt_list_out = subprocess.run(
            ["git", "-C", str(mini_repo), "worktree", "list"],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        ).stdout
        if str(wt1_path) in wt_list_out or str(wt2_path) in wt_list_out:
            raise AssertionError(f"Expected clean `git worktree list`, got:\n{wt_list_out}")

        _ = find_unmerged_component_leaders(cq_wf.exploration_pool)

        # Verify operator-to-Coordinator steering persists durably to `shared/operator_intent.md`
        # and surfaces via `operator_intent_path` for `Supervisor`, `Watchdog`, and blind `Checker`.
        from forersi.workflow_runtimes.session_monitor import build_monitored_session_context
        from forersi.workflow_runtimes.task_pool_workflow import operator_intent_file_path

        await outer_wf.deliver_lead_steering(
            "Verify every stage settles mature promptly and check all sibling UI states.",
            interpreted_intent="Settle each verified milestone before branching further and audit sibling UI paths.",
            expanded_checks="1. Promote verified candidates promptly.\n2. Audit running/paused and light/dark UI states.",
        )
        outer_wf.checkpoint.pending_feedback = None
        outer_wf.checkpoint.pending_wake_reasons.clear()
        outer_intent_file = operator_intent_file_path(outer_wf.session_directory)
        outer_intent_body = (
            outer_intent_file.read_text(encoding="utf-8") if outer_intent_file.is_file() else ""
        )
        outer_mon_ctx = build_monitored_session_context(
            outer_wf.session_directory.parent,
            outer_wf.session_directory.name,
        )
        if (
            not outer_intent_file.is_file()
            or "Verify every stage settles mature promptly" not in outer_intent_body
            or "### Interpreted underlying intent" not in outer_intent_body
            or "### Expanded symmetric & sibling checks" not in outer_intent_body
            or not outer_mon_ctx
            or outer_mon_ctx.get("operator_intent_path") != str(outer_intent_file)
        ):
            raise AssertionError(
                f"Expected structured `shared/operator_intent.md` persistence & context exposure: {outer_intent_body!r}"
            )

        # Verify Jinja2 `| tojson` serializes Pydantic `ExperimentMetricResult` in Layer-2 `check_workflow.j2`.
        from forersi.workflow_runtimes import ExperimentMetricResult

        rendered_check_prompt = outer_wf.render_role_prompt(
            "checker/check_workflow.j2",
            {
                "revision": ev_rev.revision_number,
                "task_file": ev_rev.revision_file_path.resolve(),
                "is_finish": False,
                "candidate": outer_wf.exploration_pool.get("0"),
                "record_path": outer_wf.session_directory / "record.md",
                "analysis_summary": "Verified stage milestone.",
                "experiment_summary": "Completed parity run.",
                "proposed_measurements": [
                    ExperimentMetricResult(
                        condition="c16",
                        metric="output_throughput",
                        value=312.5,
                        unit="tok/s",
                        direction="higher",
                        status="valid",
                        evidence="benchmark.json",
                    )
                ],
                "confirmed_stop_condition": None,
                "stop_conditions": (),
                "active_inner_session": inner_live_name,
                "output_directory": outer_wf.session_directory.parent.resolve(),
                "managed_inner_sessions": (inner_live_name,),
                "candidate_inner_sessions": {"0": [inner_live_name]},
                "operator_intent_path": outer_intent_file,
                "coordinator_transcript_paths": (),
                "spend_telemetry": {},
                "inner_snapshot": None,
                "inner_context": None,
                "baseline_path": outer_wf.baseline_workspace_path(),
                "pool_items": outer_wf.exploration_pool.list(),
                "tool": "submit_workflow_check",
            },
        )
        if (
            '"output_throughput"' not in rendered_check_prompt
            or "312.5" not in rendered_check_prompt
        ):
            raise AssertionError(
                f"Expected `check_workflow.j2` to serialize `ExperimentMetricResult` cleanly:\n{rendered_check_prompt}"
            )

        # Drive unified `Supervisor` + independent `Checker` loop:
        # Round 1: `Supervisor` allocates `#1` via `create_workflow_candidate`, edits files in place,
        #          hot-switches `inner_live_dir`, and submits `promote_candidate` -> `Checker` rejects (`approved=False`).
        # Round 2: `Supervisor` edits `#1` in place and submits `promote_candidate` -> `Checker` approves (`mature`)!
        outer_wf.bind_active_inner_session(inner_live_name)
        sub_res = await create_workflow_candidate(
            name="FastProbeContract",
            description="Equip Explorer with concise fast-probe contract before cluster queue.",
            parent_exploration_ids=["0"],
            supervisor=supervisor,
        )
        cid = str(sub_res["candidate_id"])
        cand_ws = Path(str(sub_res["workspace_path"]))
        (cand_ws / "prompts" / "explorer" / "exploration.j2").write_text(
            '{% extends "task-inference/explorer/exploration.j2" %}\n'
            "{% block extra_context_paths %}{{ super() }}FAST_BOUNDARY_PROBE_V1\n{% endblock %}\n",
            encoding="utf-8",
        )
        # Verify Layer-2 `Supervisor` post-edit `WorkflowArchitectureAndCraftAudit` + `audit_workflow_craft.j2`
        # reject `_foo` helper violations on candidate workflow directories and pass once clean.
        bad_wf_helper = cand_ws / "bad_helper.py"
        write_private_text(
            bad_wf_helper,
            "# SPDX-License-Identifier: Apache-2.0\ndef _leaky_helper() -> int:\n    return 7\n",
        )
        supervisor.active_candidate_id = cid
        wf_craft_blocked = False
        try:
            validate_workflow_architecture_and_craft_audit(
                supervisor,
                WorkflowArchitectureAndCraftAudit(
                    inspected_candidate_modules=["workflow.py", "bad_helper.py"],
                    dead_and_redundant_code_cleanup_check="Traced candidate symbols.",
                    single_owner_decomposition_check="Claimed clean.",
                    top_down_order_and_prompt_craft_check="Claimed clean.",
                ),
            )
        except McpToolError:
            wf_craft_blocked = True
        bad_wf_helper.unlink(missing_ok=True)
        if not wf_craft_blocked:
            raise AssertionError(
                "Expected Layer-2 `validate_workflow_architecture_and_craft_audit` to block `_leaky_helper`."
            )
        clean_wf_craft = validate_workflow_architecture_and_craft_audit(
            supervisor,
            WorkflowArchitectureAndCraftAudit(
                inspected_candidate_modules=["workflow.py", "prompts/explorer/exploration.j2"],
                dead_and_redundant_code_cleanup_check="Confirmed zero dead attributes or unused helpers.",
                single_owner_decomposition_check="Single-owner overlay hooks and prompt block.",
                top_down_order_and_prompt_craft_check="Primary workflow class at top; concise task-agnostic prompt.",
            ),
        )
        rendered_sup_craft = outer_wf.render_role_prompt(
            "supervisor/audit_workflow_craft.j2",
            {
                "revision": ev_rev.revision_number,
                "task_file": ev_rev.revision_file_path.resolve(),
                "evolution": {"candidate_id": cid, "changed_files": ["workflow.py"]},
                "design_plan": {"root_causes_addressed": ["boundary_probe"]},
                "candidate_directory": str(cand_ws),
                "step_tool": WorkflowArchitectureAndCraftAudit.tool_name,
            },
        )
        if (
            not clean_wf_craft.inspected_candidate_modules
            or "craft_audit" not in rendered_sup_craft
        ):
            raise AssertionError(
                "Expected Layer-2 `audit_workflow_craft.j2` and validator to pass cleanly."
            )
        if (
            cand_ws.name != "1-FastProbeContract"
            or outer_wf.exploration_pool.get(cid).status != "exploring"
        ):
            raise AssertionError(f"Expected Round-1 Supervisor workspace allocation: {sub_res}")

        inner_switch_wf = forersi.TaskInferenceWorkflow(
            WorkflowConfig(workflow_name="task-inference"),
            inner_live_dir,
            cache_directory=scratch / "cache",
        )
        await inner_switch_wf.activate_workflow_directory(cand_ws)
        obs_rev_path = supervisor.reports.start_review("supervisor", 1)
        supervisor.review_path = obs_rev_path
        write_private_text(obs_rev_path, "# Supervision Review 1 (Deployed #1)\n")
        await ask_with_payload(
            supervisor,
            SupervisionTurnDecision,
            validate_fn=lambda dec: commit_supervision_turn(supervisor, dec),
            report_path=str(obs_rev_path),
            action="observe",
            active_inner_session=inner_live_name,
            observing_candidate_id=cid,
        )
        archive_hist_file = inner_live_dir / "runtime" / "workflow_archive" / "history.jsonl"
        if (
            outer_wf.exploration_pool.get(cid).status != "experimenting"
            or outer_wf.exploration_pool.get(cid).experimenter_name != "supervisor"
            or outer_wf.checkpoint.observing_candidate_id != cid
            or not archive_hist_file.is_file()
        ):
            raise AssertionError(
                "Expected `activate_workflow_directory` + `submit_supervision_turn(observing_candidate_id=...)` "
                "to archive prior inner workflow and mark candidate `experimenting`."
            )
        # Routine `observe` turns do not require writing a status-essay `report_path`!
        rollback_obs_path = supervisor.reports.start_review("supervisor", 99)
        supervisor.review_path = rollback_obs_path
        await ask_with_payload(
            supervisor,
            SupervisionTurnDecision,
            validate_fn=lambda dec: commit_supervision_turn(supervisor, dec),
            action="observe",
            active_inner_session=inner_live_name,
            observing_candidate_id="0",
        )
        if outer_wf.checkpoint.observing_candidate_id is not None:
            raise AssertionError(
                "Expected rolling `observing_candidate_id` back to `#0` (`mature`) to clear active candidate observation."
            )
        outer_wf.checkpoint.observing_candidate_id = cid

        checker_rounds = 0
        checker_transient_injected = False

        async def fake_checker_review(
            revision_arg: Any,
            *,
            decision: Any,
            candidate: Any,
            inner_snapshot: Any,
        ) -> WorkflowCheckDecision:
            nonlocal checker_rounds, checker_transient_injected
            _ = (revision_arg, decision, inner_snapshot)
            if not checker_transient_injected:
                checker_transient_injected = True
                raise forersi.workflow_runtimes.base_agent.AgentTransientTurnError(
                    "Simulated transient 502 during Checker audit",
                    rsi_checker,
                )
            checker_rounds += 1
            if candidate is None or candidate.status != "pending_confirmation":
                raise AssertionError(
                    f"Expected candidate in `pending_confirmation` during Checker audit: {candidate}"
                )
            if "pool_queues" not in outer_wf.team_graph_metadata():
                raise AssertionError(
                    "Expected `team_graph_metadata` to expose `checkers` queue during review."
                )
            if checker_rounds == 1:
                return await ask_with_payload(
                    rsi_checker,
                    WorkflowCheckDecision,
                    validate_fn=lambda dec: validate_workflow_check(outer_wf, dec),
                    approved=False,
                    reason="Sweep symmetric `retry_experiment` path alongside initial `exploration.j2`.",
                )
            return await ask_with_payload(
                rsi_checker,
                WorkflowCheckDecision,
                validate_fn=lambda dec: validate_workflow_check(outer_wf, dec),
                approved=True,
                reason="Verified symmetric `retry_experiment` coverage and 0/6 inner crash rate.",
                confirmed_stop_condition="All root-cause workflow gaps verified at 0 recurrence.",
            )

        rsi_checker.review_workflow_submission = fake_checker_review  # type: ignore[method-assign]

        rev2_path = supervisor.reports.start_review("supervisor", 2)
        supervisor.review_path = rev2_path
        write_private_text(rev2_path, "# Supervision Review 2 (Promote #1)\n")
        promote_r1_decision = await ask_with_payload(
            supervisor,
            SupervisionTurnDecision,
            validate_fn=lambda dec: commit_supervision_turn(supervisor, dec),
            report_path=str(rev2_path),
            action="promote_candidate",
            candidate_id=cid,
            analysis_summary="Initial boundary-probe upgrade tested on C=16.",
        )
        import forersi.workflows.rsi.default.subflows.supervision_subflow as rsi_sup_subflow

        orig_subflow_sleep = rsi_sup_subflow.asyncio.sleep

        async def fast_subflow_sleep(delay: float) -> None:
            await orig_subflow_sleep(0.0 if delay >= 1.0 else delay)

        rsi_sup_subflow.asyncio.sleep = fast_subflow_sleep  # type: ignore[assignment]
        try:
            done_r1, reasons_r1 = await execute_supervision_decision(
                outer_wf,
                ev_rev,
                promote_r1_decision,
                supervisor=supervisor,
                checker=rsi_checker,
            )
        finally:
            rsi_sup_subflow.asyncio.sleep = orig_subflow_sleep  # type: ignore[assignment]
        if not checker_transient_injected or checker_rounds != 1:
            raise AssertionError(
                "Expected transient Checker error to retry Checker in place without rerunning Supervisor"
            )
        if (
            done_r1
            or reasons_r1 != ("checker_rework_requested",)
            or outer_wf.exploration_pool.get(cid).status != "experimenting"
            or not outer_wf.checkpoint.pending_feedback
            or "retry_experiment" not in outer_wf.checkpoint.pending_feedback
        ):
            raise AssertionError(
                f"Expected independent `Checker` rejection to request rework immediately: done={done_r1}, reasons={reasons_r1}"
            )

        (cand_ws / "prompts" / "explorer" / "exploration.j2").write_text(
            '{% extends "task-inference/explorer/exploration.j2" %}\n'
            "{% block extra_context_paths %}{{ super() }}FAST_BOUNDARY_PROBE_ALL_SYMMETRIC_PATHS\n{% endblock %}\n",
            encoding="utf-8",
        )

        # Unsettled (`exploring` / `experimenting`) parents must be rejected until settled `mature`.
        from mcp.server.mcpserver.exceptions import ToolError as McpToolError

        rejected_unsettled_parent = False
        try:
            await create_workflow_candidate(
                name="PrematureChild",
                description="Must not chain off an unsettled draft before promote_candidate.",
                parent_exploration_ids=[cid],
                supervisor=supervisor,
            )
        except McpToolError as exc:
            rejected_unsettled_parent = "only 'mature' workflows may be branched" in str(exc)
        if not rejected_unsettled_parent:
            raise AssertionError(
                "Expected `create_workflow_candidate` to reject unsettled parent_exploration_ids."
            )

        # Verify retiring a non-Git candidate workflow directory (`#2`) archives a compact
        # parent-relative unified diff (`workspace.patch`) instead of dumping unchanged files.
        retired_sub = await create_workflow_candidate(
            name="FalsifiedDraft",
            description="Draft workflow variant retired directly by Supervisor.",
            parent_exploration_ids=["0"],
            supervisor=supervisor,
        )
        retired_cid = str(retired_sub["candidate_id"])
        retired_ws = Path(str(retired_sub["workspace_path"]))
        (retired_ws / "prompts" / "explorer" / "exploration.j2").write_text(
            '{% extends "task-inference/explorer/exploration.j2" %}\n'
            "{% block extra_context_paths %}{{ super() }}FALSIFIED_DRAFT_MARKER\n{% endblock %}\n",
            encoding="utf-8",
        )
        retire_rev_path = supervisor.reports.start_review("supervisor", 20)
        supervisor.review_path = retire_rev_path
        write_private_text(retire_rev_path, "# Supervision Review (Retire #2)\n")
        retire_decision = await ask_with_payload(
            supervisor,
            SupervisionTurnDecision,
            validate_fn=lambda dec: commit_supervision_turn(supervisor, dec),
            report_path=str(retire_rev_path),
            action="retire_candidate",
            candidate_id=retired_cid,
            analysis_summary="Falsified draft retired cleanly.",
            continue_immediately=True,
        )
        retire_done, retire_reasons = await execute_supervision_decision(
            outer_wf,
            ev_rev,
            retire_decision,
            supervisor=supervisor,
            checker=rsi_checker,
        )
        if retire_done or retire_reasons != ("candidate_retired_continue",):
            raise AssertionError(
                f"Expected `continue_immediately=True` to return immediate wake reason, got {(retire_done, retire_reasons)}"
            )
        retired_patch = (
            outer_wf.exploration_pool.item_directory(retired_cid, "FalsifiedDraft")
            / "workspace.patch"
        )
        retired_patch_txt = (
            retired_patch.read_text(encoding="utf-8") if retired_patch.exists() else ""
        )
        if (
            retired_ws.exists()
            or "A  prompts/explorer/exploration.j2" not in retired_patch_txt
            or "+{% block extra_context_paths %}{{ super() }}FALSIFIED_DRAFT_MARKER"
            not in retired_patch_txt
            or "# [truncated]" in retired_patch_txt
            or "diff --git a/workflow.py" in retired_patch_txt
        ):
            raise AssertionError(
                f"Expected retired non-Git workflow candidate to archive compact parent-relative diff: {retired_patch_txt[:400]!r}"
            )

        # Promote `#1` to `mature` via independent `Checker` and confirm declared `stop_conditions`.
        rev3_path = supervisor.reports.start_review("supervisor", 3)
        supervisor.review_path = rev3_path
        write_private_text(
            rev3_path,
            "# Supervision Review 3\n\nZero defect recurrence verified across C=1, C=16, and retry_experiment.\n",
        )
        promote_r2_decision = await ask_with_payload(
            supervisor,
            SupervisionTurnDecision,
            validate_fn=lambda dec: commit_supervision_turn(supervisor, dec),
            report_path=str(rev3_path),
            action="promote_candidate",
            candidate_id=cid,
            analysis_summary="Closed boundary-probe gap across C=1, C=16, and retry_experiment with compact prompt delta.",
            experiment_summary="0/6 post-switch failures; +31% net throughput gain.",
            measurements=[
                ExperimentMetricResult(
                    condition="inner-a100",
                    metric="node_crash_rate",
                    unit="%",
                    direction="lower",
                    status="valid",
                    value=0.0,
                    evidence="0/6 post-switch nodes crashed across C=1 and C=16",
                )
            ],
            confirmed_stop_condition="All root-cause workflow gaps verified at 0 recurrence.",
        )
        done_settle, _ = await execute_supervision_decision(
            outer_wf,
            ev_rev,
            promote_r2_decision,
            supervisor=supervisor,
            checker=rsi_checker,
        )
        settled_cand = outer_wf.exploration_pool.get(cid)
        if (
            not done_settle
            or checker_rounds != 2
            or settled_cand.status != "mature"
            or settled_cand.checker_name != "checker"
            or outer_wf.task.recorded_stop is None
        ):
            raise AssertionError(
                "Expected `promote_candidate` + `Checker` approval to settle `#1` as `mature` and confirm stop."
            )
        ev_report = write_task_report(outer_wf.exploration_pool, ev_rev.task_submission.goal)
        ev_report_txt = ev_report.read_text(encoding="utf-8")
        if "FastProbeContract" not in ev_report_txt or (
            "node_crash_rate" not in ev_report_txt and "node\\_crash\\_rate" not in ev_report_txt
        ):
            raise AssertionError(
                "Expected `report.md` to publish mature workflow candidate `#1` and quantitative `node_crash_rate` comparison."
            )

        # Verify universal workflow-agnostic `WorkProgressApp` / `AgentTeamGraph`:
        # 1) 3-role `rsi-default` (`Coordinator`, `Supervisor`, `Checker`) + node header showing Supervisor & Checker;
        # 2) Arbitrary 4-pool custom RSI workflow (`Coordinator`, `Diagnoser`, `Synthesizer`, `Benchmarker`)
        #    laying out 3 horizontal stage columns dynamically left-to-right with zero UI hardcoding!
        outer_wf.checkpoint.supervisor_name = "supervisor"
        outer_wf.checkpoint.checker_name = "checker"
        outer_wf.save_checkpoint()
        outer_wf.publish_agent_states()
        write_private_text(
            outer_wf.runtime_directory / "workflow.json",
            json.dumps(
                {
                    "session_name": "outer-rsi",
                    "workflow_name": "rsi-default",
                    "workflow_spec": "rsi-default",
                    "state": "running",
                }
            )
            + "\n",
        )
        raw_ev_states = json.loads(
            (outer_wf.runtime_directory / "agent_states.json").read_text(encoding="utf-8")
        )
        raw_ev_ckpt = json.loads(
            (outer_wf.workflow_runtime_directory / "checkpoint.json").read_text(encoding="utf-8")
        )
        ev_snap = build_agent_team_snapshot(
            raw_ev_states,
            raw_ev_ckpt,
            items=outer_wf.exploration_pool.list(),
            watchdog_review_count=1,
            report_names=("supervisor-review-3.md",),
        )
        snap_roles = {m.role for m in ev_snap.members}
        if not {"Supervisor", "Checker"} <= snap_roles or (
            snap_roles & {"Explorer", "Experimenter", "Watchdog"}
        ):
            raise AssertionError(
                f"Expected dedicated 3-role `rsi-default` snapshot (`Supervisor`, `Checker`) without Explorer/Experimenter/Watchdog: {ev_snap}"
            )
        import io

        from rich.console import Console

        from forersi.ui.tui.work_progress.subworkflow_sessions import (
            resolve_node_inner_sessions,
        )

        hist_only_sessions = resolve_node_inner_sessions(
            outer_wf.session_directory,
            outer_wf.exploration_pool.list(),
            {},
        )
        if not any(s.name == inner_live_name for s in hist_only_sessions.get("0", ())):
            raise AssertionError(
                f"Expected `history.jsonl` `previous_workflow_spec` to bind #0 to {inner_live_name}: {hist_only_sessions}"
            )

        outer_wf.save_checkpoint()
        ev_app = WorkProgressApp(outer_wf.session_directory)
        async with ev_app.run_test(size=(150, 36)) as pilot:
            await pilot.pause()
            ev_app.language = "en"
            ev_app.sync_tab_labels()
            ev_app.graph.show_items(ev_app.items, ev_app.selected, frozenset(), ev_app.report_paths)
            en_dag_text = str(ev_app.graph.canvas_surface.render())
            ev_app.team_graph.show_team(ev_snap, live=True)
            await pilot.pause()
            en_team_text = str(ev_app.team_graph.canvas_surface.render())

            prop_console = Console(file=io.StringIO(), width=120, record=True)
            prop_console.print(
                render_proposal_view(ev_app.details, outer_wf.exploration_pool.get(cid))
            )
            prop_text = prop_console.export_text()

            ev_app.language = "zh"
            ev_app.sync_tab_labels()
            ev_app.graph.show_items(ev_app.items, ev_app.selected, frozenset(), ev_app.report_paths)
            zh_dag_text = str(ev_app.graph.canvas_surface.render())
            ev_app.team_graph.show_team(ev_snap, live=True)
            await pilot.pause()
            zh_team_text = str(ev_app.team_graph.canvas_surface.render())

            custom_meta_snap = AgentTeamSnapshot(
                members=(
                    AgentMemberSnapshot("global", "coordinator", "Coordinator", "ready"),
                    AgentMemberSnapshot(
                        "diagnosers",
                        "diagnoser-1",
                        "Diagnoser",
                        "running",
                        step="audit_trace",
                        item_ids=("7",),
                    ),
                    AgentMemberSnapshot(
                        "synthesizers",
                        "synthesizer-1",
                        "Synthesizer",
                        "running",
                        step="synthesize_workflow",
                        item_ids=("7",),
                    ),
                    AgentMemberSnapshot(
                        "benchmarkers",
                        "benchmarker-1",
                        "Benchmarker",
                        "ready",
                        item_ids=("7",),
                    ),
                ),
                pool_queues=(("benchmarkers", ("B2",)),),
                active_links=(("diagnosers", "synthesizers"), ("synthesizers", "benchmarkers")),
            )
            ev_app.language = "en"
            ev_app.team_graph.show_team(custom_meta_snap, live=True)
            await pilot.pause()
            custom_meta_text = str(ev_app.team_graph.canvas_surface.render())
            if (
                "supervisor" not in en_team_text
                or "checker" not in en_team_text
                or "Supervisor pool" not in en_team_text
                or "Review pool" not in en_team_text
                or "1 reviews" not in en_team_text
                or "监督池" not in zh_team_text
                or "审查池" not in zh_team_text
                or "Checker checker" not in prop_text
                or prop_text.count("Supervisor supervisor") != 1
                or "Subworkflows" not in prop_text
                or inner_live_name not in prop_text
                or f"run {inner_live_name}" not in en_dag_text
                or f"任务 {inner_live_name}" not in zh_dag_text
                or "Diagnoser pool" not in custom_meta_text
                or "Synthesizer pool" not in custom_meta_text
                or "Benchmarker pool" not in custom_meta_text
                or "Queued B2" not in custom_meta_text
                or "Synthesize workflow #7…" not in custom_meta_text
                or "►" not in custom_meta_text
            ):
                raise AssertionError(
                    "Expected universal workflow-agnostic `AgentTeamGraph` and Supervisor+Checker node header:\n"
                    f"EN:\n{en_team_text}\nZH:\n{zh_team_text}\nPROP:\n{prop_text}\nCUSTOM:\n{custom_meta_text}"
                )

            from forersi.ui.tui.work_progress.overview_tab import render_overview_view

            rsi_ov_console = Console(file=io.StringIO(), width=120, record=True)
            rsi_ov_console.print(render_overview_view(ev_app.details))
            rsi_ov_text = rsi_ov_console.export_text()
            if (
                "Subworkflows" not in rsi_ov_text
                or inner_live_name not in rsi_ov_text
                or f"#0 → #{cid}" not in rsi_ov_text
                or "Open →" not in rsi_ov_text
            ):
                raise AssertionError(
                    f"Expected `Subworkflows` summary table in outer RSI Overview, got:\n{rsi_ov_text}"
                )

            await ev_app.action_open_inner_session(inner_live_name, cid)
            await pilot.pause()
            if ev_app.is_root_view or ev_app.session_directory.name != inner_live_name:
                raise AssertionError(
                    f"Expected nested RSI drill-down into {inner_live_name}, got dir={ev_app.session_directory}"
                )

            # Verify sidebar `open_budget` toggles `BudgetHarnessModal` open/closed and `root` dismisses it.
            write_private_text(
                outer_wf.session_directory / "runtime" / ".view-request",
                "open_budget\n",
            )
            await ev_app.watch_sidebar_view_request()
            await pilot.pause()
            from forersi.ui.tui.work_progress.budget_modal import BudgetHarnessModal

            if not isinstance(ev_app.screen, BudgetHarnessModal):
                raise AssertionError(
                    "Expected first `open_budget` request to open BudgetHarnessModal."
                )
            write_private_text(
                outer_wf.session_directory / "runtime" / ".view-request",
                "open_budget\n",
            )
            await ev_app.watch_sidebar_view_request()
            await pilot.pause()
            if isinstance(ev_app.screen, BudgetHarnessModal):
                raise AssertionError(
                    "Expected second `open_budget` request to toggle modal closed."
                )
            write_private_text(
                outer_wf.session_directory / "runtime" / ".view-request",
                "open_budget\n",
            )
            await ev_app.watch_sidebar_view_request()
            await pilot.pause()

            write_private_text(
                outer_wf.session_directory / "runtime" / ".view-request",
                "root\n",
            )
            await ev_app.watch_sidebar_view_request()
            await pilot.pause()
            if (
                not ev_app.is_root_view
                or ev_app.session_directory != outer_wf.session_directory.resolve()
                or not isinstance(ev_app.selected, ExplorationItem)
                or ev_app.selected.exploration_id != cid
            ):
                raise AssertionError(
                    f"Expected `.view-request=root` to return to outer RSI node #{cid}, got selected={ev_app.selected!r}"
                )

            from forersi.ui.tui.work_progress.cost_tab import render_cost_view

            ev_app.language = "zh"
            zh_cost_console = Console(file=io.StringIO(), width=120, record=True)
            zh_cost_console.print(render_cost_view(ev_app.details, ev_app.usage_summary))
            zh_cost_txt = zh_cost_console.export_text()
            zh_ov_console = Console(file=io.StringIO(), width=120, record=True)
            zh_ov_console.print(render_overview_view(ev_app.details))
            zh_ov_txt = zh_ov_console.export_text()
            if (
                "实验与本机资源" not in zh_cost_txt
                or "本机环境" not in zh_cost_txt
                or "磁盘可用" not in zh_cost_txt
                or "实验实时进展" not in zh_ov_txt
                or inner_live_name not in zh_ov_txt
            ):
                raise AssertionError(
                    f"Expected Layer-2 Chinese Cost & Overview resource/experiment telemetry:\nCOST:\n{zh_cost_txt}\nOV:\n{zh_ov_txt}"
                )

            # Verify 14.3 FPS active animation + 0 FPS detached pause, Chinese runtime error diagnostic,
            # `--reference` archive exclusion, and lag-free `ProgressDivider` chart overlay clamping.
            from forersi.ui.tui.work_progress.exploration_graph import ANIMATION_INTERVAL_SECONDS
            from forersi.ui.tui.work_progress.i18n import summarize_pause_reason
            from forersi.ui.tui.work_progress.subworkflow_sessions import (
                excluded_reference_session_names,
            )

            if ANIMATION_INTERVAL_SECONDS != 0.07:
                raise AssertionError(
                    f"Expected smooth 14.3 FPS (`0.07s`) active animation interval, got {ANIMATION_INTERVAL_SECONDS}"
                )
            ev_app.set_viewer_active(False)
            if (
                ev_app.graph.anim_timer is not None and ev_app.graph.anim_timer._active.is_set()
            ) or (
                ev_app.team_graph.anim_timer is not None
                and ev_app.team_graph.anim_timer._active.is_set()
            ):
                raise AssertionError(
                    "Expected background/blurred viewer (`set_viewer_active(False)`) to pause 14.3 FPS timers."
                )
            ev_app.set_viewer_active(True)

            zh_err_diag = summarize_pause_reason(
                state_value="failed",
                stop_reason="Object of type ExperimentMetricResult is not JSON serializable",
                task_stop_cause=None,
                task_stop_reason=None,
                language="zh",
            )
            if zh_err_diag is None or "ExperimentMetricResult" not in zh_err_diag.detail:
                raise AssertionError(
                    f"Expected Chinese runtime fault diagnostic to surface root exception string: {zh_err_diag!r}"
                )

            quota_mid_diag = summarize_pause_reason(
                state_value="stopped",
                stop_reason=(
                    "Model quota or billing limit reached on supervisors/supervisor-1 "
                    "(gemini-4-carbon): Individual quota reached. Resets in 1h47m39s."
                ),
                task_stop_cause=None,
                task_stop_reason=None,
                language="zh",
                paused_at_epoch=1000.0,
                now_epoch=4600.0,
            )
            quota_ready_manual_diag = summarize_pause_reason(
                state_value="stopped",
                stop_reason=(
                    "Model quota or billing limit reached on supervisors/supervisor-1 "
                    "(gemini-4-carbon): Individual quota reached. Resets in 1h47m39s."
                ),
                task_stop_cause=None,
                task_stop_reason=None,
                language="zh",
                paused_at_epoch=1000.0,
                now_epoch=8000.0,
            )
            quota_ready_auto_diag = summarize_pause_reason(
                state_value="stopped",
                stop_reason=(
                    "Model quota or billing limit reached on supervisors/supervisor-1 "
                    "(gemini-4-carbon): Individual quota reached. Resets in 1h47m39s."
                ),
                task_stop_cause=None,
                task_stop_reason=None,
                language="zh",
                paused_at_epoch=1000.0,
                now_epoch=8000.0,
                auto_resume_enabled=True,
            )
            if (
                quota_mid_diag is None
                or quota_mid_diag.reset_eta != "47m"
                or quota_mid_diag.quota_reset_due
                or "·" in quota_mid_diag.short_masthead
                or quota_ready_manual_diag is None
                or not quota_ready_manual_diag.quota_reset_due
                or quota_ready_manual_diag.auto_resume_ready
                or quota_ready_manual_diag.short_masthead != "gemini-4-carbon 额度预计已重置"
                or quota_ready_auto_diag is None
                or not quota_ready_auto_diag.quota_reset_due
                or not quota_ready_auto_diag.auto_resume_ready
                or "正在自动尝试恢复" not in quota_ready_auto_diag.detail
            ):
                raise AssertionError(
                    f"Expected live quota countdown & reset-ready diagnostics: mid={quota_mid_diag!r}, "
                    f"manual={quota_ready_manual_diag!r}, auto={quota_ready_auto_diag!r}"
                )

            from forersi.reporting.task_report import (
                format_report_metric_value,
                format_report_outcome,
            )
            from forersi.ui.tui.work_progress.overview_tab import format_overview_item_summary
            from forersi.ui.tui.work_progress.subworkflow_sessions import InnerSessionSummary

            if (
                format_report_metric_value(313736314690.16736) != "313,736,314,690.17"
                or format_report_metric_value(32.30740421997866) != "32.3074"
                or format_report_metric_value(100.0) != "100"
                or "额度已用尽"
                not in format_report_outcome(
                    "Model quota or billing limit reached on explorer-1 (gemini-4-neon): Individual quota reached.",
                    is_zh=True,
                )
                or format_report_outcome("Stopped by user request", is_zh=False)
                != "Stopped by user request"
            ):
                raise AssertionError(
                    "Expected human-readable metric and Chinese outcome formatting."
                )

            summary_probe_item = ExplorationItem(
                exploration_id="99",
                name="缓存分块编译提速",
                description="按 35 门分块复用中间矩阵。",
                status="mature",
                analysis_summary="按 35 门分块复用中间矩阵后，整体得分提升 2.4%。",
                experiment_summary="在 zxcpu6 (server_eval_slot_1) 跑通双盐快筛。",
            )
            chosen_summary = format_overview_item_summary(
                ev_app.details,
                summary_probe_item,
                "mature",
                target_tab="proposal-tab",
            ).plain
            if "按 35 门分块" not in chosen_summary or "zxcpu6" in chosen_summary:
                raise AssertionError(
                    f"Expected `format_overview_item_summary` to prefer causal `analysis_summary`, got {chosen_summary!r}"
                )

            quota_child_dir = outer_wf.session_directory.parent / "child-quota-ready-probe"
            (quota_child_dir / "runtime").mkdir(parents=True, exist_ok=True)
            (quota_child_dir / "runtime" / "workflow.json").write_text(
                json.dumps(
                    {
                        "session_name": quota_child_dir.name,
                        "workflow_name": "task-default",
                        "state": "stopped",
                        "paused_at": 1000.0,
                        "stop_reason": (
                            "Model quota or billing limit reached on explorer-1 "
                            "(gemini-4-neon): Individual quota reached. Resets in 10m."
                        ),
                    }
                ),
                encoding="utf-8",
            )
            saved_root_state = ev_app.workflow_state
            saved_root_inners = ev_app.root_inner_sessions
            saved_lang = ev_app.language
            try:
                ev_app.workflow_state = WorkflowState.RUNNING
                ev_app.language = "zh"
                ev_app.root_inner_sessions = (
                    InnerSessionSummary(
                        name=quota_child_dir.name,
                        directory=quota_child_dir,
                        live=False,
                        state="stopped",
                        node_ids=("1",),
                        primary_node_id="1",
                        primary_node_name="probe",
                        inner_node_count=3,
                        inner_mature_count=1,
                        workflow_name="task-default",
                    ),
                )
                from forersi.ui.tui.work_progress.pause_recovery import (
                    format_global_alert_metadata,
                )

                alert_kind, alert_text = format_global_alert_metadata(
                    ev_app.resolve_pause_alerts().global_alert_target,
                    language=ev_app.language,
                )
                bar_shown = ev_app.update_pause_action_bar()
                if (
                    not bar_shown
                    or ev_app.sidebar_budget_attention() != "ready"
                    or alert_kind != "quota_ready"
                    or alert_text != "child-quota-ready-probe：gemini-4-neon 额度预计已重置"
                ):
                    raise AssertionError(
                        f"Expected child quota-ready alert propagation: bar={bar_shown}, "
                        f"attn={ev_app.sidebar_budget_attention()!r}, alert={(alert_kind, alert_text)!r}"
                    )
            finally:
                ev_app.workflow_state = saved_root_state
                ev_app.root_inner_sessions = saved_root_inners
                ev_app.language = saved_lang
                ev_app.update_pause_action_bar()

            write_private_text(
                outer_wf.session_directory / "runtime" / ".client-kitty",
                "1\n",
            )
            ev_app.user_selected_graph_tab = True
            ev_app.active_graph_mode = "charts"
            ev_app.sync_upper_graph_visibility(
                has_graph_nodes=True,
                has_team_nodes=True,
                has_chart_nodes=True,
            )
            await pilot.pause()
            dummy_png = outer_wf.session_directory / "runtime" / "dummy.png"
            dummy_png.write_bytes(b"\x89PNG\r\n\x1a\n")
            ev_app.charts_view.publish_overlay([(dummy_png, 1, 2, 80, 999)])
            ev_app.begin_split_drag()
            ev_app.charts_view.publish_overlay([(dummy_png, 1, 2, 80, 999)])
            overlay_json_path = outer_wf.session_directory / "runtime" / ".charts-overlay.json"
            drag_overlay = json.loads(overlay_json_path.read_text(encoding="utf-8"))
            if drag_overlay.get("visible") is not False:
                raise AssertionError(
                    f"Expected Kitty chart overlay hidden during divider drag: {drag_overlay}"
                )
            ev_app.end_split_drag()
            await pilot.pause()
            ev_app.charts_view.publish_overlay([(dummy_png, 1, 2, 80, 999)])
            clamped_overlay = json.loads(overlay_json_path.read_text(encoding="utf-8"))
            graphs_bottom = ev_app.query_one("#graphs").region.bottom
            for ch_box in clamped_overlay.get("charts", ()):
                if int(ch_box["y"]) + int(ch_box["height"]) > graphs_bottom:
                    raise AssertionError(
                        f"Chart overlay spilled past `#graphs.bottom` ({graphs_bottom}): {clamped_overlay}"
                    )

            ref_probe_dir = outer_wf.session_directory.parent / "ref-exclusion-probe"
            (ref_probe_dir / "runtime").mkdir(parents=True, exist_ok=True)
            (ref_probe_dir / "runtime" / "workflow.json").write_text(
                json.dumps(
                    {
                        "workflow_name": "rsi-default",
                        "references": [{"name": "old-archive-v1"}, {"name": inner_live_name}],
                    }
                ),
                encoding="utf-8",
            )
            excl = excluded_reference_session_names(
                ref_probe_dir,
                {
                    "active_inner_session": inner_live_name,
                    "managed_inner_sessions": [inner_live_name],
                },
            )
            if excl != {"old-archive-v1"}:
                raise AssertionError(
                    f"Expected only unmanaged CLI references excluded, got {excl!r}"
                )

            from forersi.ui.tui.tui_runner import resolve_forersi_macos_icon

            bundled_icon = resolve_forersi_macos_icon()
            if bundled_icon is None or not bundled_icon.is_file():
                raise AssertionError("Expected packaged `forersi-macos-icon.png` asset to resolve.")

        # Verify standby role config resolution (`saved_standby_role_configs` + `infer_member_role_name`),
        # built-in `rsi-default` Knowledge Base Digest inclusion in `frontier_brief.md`, `Pause`/`Resume`
        # checkpoint recovery (restoring an interrupted `pending_confirmation` candidate and `active_workflow.json`
        # self-overlay reload), and offline paused termination (`finalize_paused_session_stop`).
        from forersi.agent_runtimes.saved_transcript import infer_member_role_name

        standby_cfgs = outer_wf.saved_standby_role_configs()
        if (
            standby_cfgs.get("Supervisor") is None
            or standby_cfgs["Supervisor"].model != "claude-opus-4-6"
            or standby_cfgs.get("Checker") is None
            or standby_cfgs["Checker"].model != "gpt-5.4"
            or infer_member_role_name("supervisors", "supervisor") != "Supervisor"
            or infer_member_role_name("checkers", "checker-1") != "Checker"
            or infer_member_role_name("synthesizers", "worker-2", {"synthesizer": "Synthesizer"})
            != "Synthesizer"
        ):
            raise AssertionError(
                f"Expected standby role resolution for `rsi-default` & custom roles: {standby_cfgs}"
            )

        outer_wf.request_report_refresh()
        await outer_wf.ensure_fresh_report()
        evolve_brief_txt = outer_wf.frontier_brief_path.read_text(encoding="utf-8")
        if (
            "sdk: 1" not in evolve_brief_txt
            or "workflows/rsi/default/knowledge_base/knowledge/index.md" not in evolve_brief_txt
        ):
            raise AssertionError(
                f"Expected `RsiDefaultWorkflow.ensure_fresh_report` to include built-in `rsi-default` knowledge digest:\n{evolve_brief_txt}"
            )

        outer_wf.task.clear_stop()
        draft_item = ExplorationItem(
            name="DraftFollowup",
            description="Unfinished follow-up draft interrupted during Checker audit.",
            parent_exploration_ids=[cid],
            status="pending_confirmation",
            workgroup_name="supervisors",
            explorer_name="supervisor",
            explorer_model="claude-opus-4-6",
            workflow_source="rsi-default",
        )
        cid2 = outer_wf.exploration_pool.add(
            draft_item,
            task_revision_number=ev_rev.revision_number,
            record_entry="# Draft #2\n",
            workspace_root=outer_wf.workspaces_directory,
        )
        assert draft_item.code_workspace_path is not None
        cand2_ws = Path(draft_item.code_workspace_path)
        copy_workflow_tree(cand_ws, cand2_ws)
        (cand2_ws / "draft_note.py").write_text(
            '"""Unfinished draft archived on pause-stop."""\n', encoding="utf-8"
        )
        outer_wf.checkpoint.observing_candidate_id = cid2
        outer_wf.save_checkpoint()

        resumed_outer = forersi.RsiDefaultWorkflow(
            WorkflowConfig(workflow_name="rsi-default"),
            outer_wf.session_directory,
            cache_directory=scratch / "cache",
        )
        resumed_outer.restore_saved_checkpoint()
        if resumed_outer.exploration_pool.get(cid2).status != "experimenting":
            raise AssertionError(
                f"Expected resume checkpoint recovery to restore interrupted pending_confirmation #{cid2}: "
                f"{resumed_outer.exploration_pool.get(cid2)}"
            )

        forersi.RsiDefaultWorkflow.finalize_paused_session_stop(
            outer_wf.session_directory, "Stopped from UI"
        )
        cand2_dir = outer_wf.exploration_pool.item_directory(cid2, "DraftFollowup")
        cand2_patch = cand2_dir / "workspace.patch"
        stopped_brief_txt = outer_wf.frontier_brief_path.read_text(encoding="utf-8")
        if (
            outer_wf.exploration_pool.get(cid2).status != "retired"
            or not cand2_patch.is_file()
            or "A  draft_note.py" not in cand2_patch.read_text(encoding="utf-8")
            or cand2_ws.exists()
            or "sdk: 1" not in stopped_brief_txt
            or "workflows/rsi/default/knowledge_base/knowledge/index.md" not in stopped_brief_txt
        ):
            raise AssertionError(
                "Expected `finalize_paused_session_stop` to archive parent-relative `workspace.patch`, retire, and reclaim unfinished `rsi-default` drafts while preserving built-in KB digest."
            )


async def verify_scalable_pool_usage_and_reporting() -> None:
    """Verify SQLite WAL + RAM cache coherence, multi-transcript usage, chart caching, and frontier briefs."""
    from forersi.agent_runtimes.usage import (
        MEMBER_USAGE_CACHE,
        collect_session_usage,
        collect_single_member_usage,
        encode_member_stem,
    )
    from forersi.reporting import comparison_baseline, group_measurements
    from forersi.reporting.frontier_brief import write_frontier_brief
    from forersi.reporting.progress_charts import (
        CHART_BUNDLE_CACHE,
        render_progress_charts,
    )
    from forersi.reporting.task_report import write_task_report
    from forersi.utils.paths import write_private_text
    from forersi.workflow_runtimes import (
        ExperimentMetricResult,
        ExplorationItem,
        ExplorationPool,
        MetricTarget,
    )

    with tempfile.TemporaryDirectory(prefix="frsi-scale-pool-") as tmp:
        sess = (Path(tmp) / "scale-session").resolve()
        pool_a = ExplorationPool(sess)
        with pool_a.connection() as conn:
            journal = str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()
            if journal != "wal":
                raise AssertionError(
                    f"Expected SQLite WAL mode on ExplorationPool, got {journal!r}"
                )

        pool_a.add(
            ExplorationItem(
                name="Baseline",
                description="Reference decoding setup",
                status="mature",
                measurements=[
                    ExperimentMetricResult(
                        condition="c16",
                        metric="throughput",
                        unit="tok/s",
                        direction="higher",
                        status="valid",
                        value=1000.0,
                        evidence="base.json",
                    )
                ],
            ),
            task_revision_number=1,
        )
        # Prime `pool_a` RAM snapshot cache, then mutate via an independent `pool_b` writer.
        if len(pool_a.list()) != 1:
            raise AssertionError("Expected 1 item in pool_a.")
        pool_b = ExplorationPool(sess)
        for idx in range(1, 18):
            is_mature = idx in (1, 2)
            pool_b.add(
                ExplorationItem(
                    name=f"Node {idx}",
                    description=f"Hypothesis {idx} targeting KV paging"
                    if idx % 2
                    else f"Hypothesis {idx}",
                    parent_exploration_ids=["0"],
                    status="mature" if is_mature else "retired",
                    experiment_summary=f"{1000 + idx * 50} tok/s" if is_mature else "Regressed p99",
                    measurements=(
                        [
                            ExperimentMetricResult(
                                condition="c16",
                                metric="throughput",
                                unit="tok/s",
                                direction="higher",
                                status="valid",
                                value=float(1000 + idx * 100),
                                evidence="cand.json",
                            )
                        ]
                        if is_mature
                        else []
                    ),
                ),
                task_revision_number=1,
            )
        pool_b.add(
            ExplorationItem(
                name="Merged 1+2 Regressed",
                description="Attempted merge of #1 and #2 that erased cache locality",
                parent_exploration_ids=["1", "2"],
                status="retired",
                experiment_summary="No net gain over #2",
                analysis_summary="Shared scratchpad conflicted with KV paging.",
            ),
            task_revision_number=1,
        )
        # `pool_a` must detect `pool_b`'s WAL commits coherently without mutating disk state.
        observed_items = pool_a.list()
        retired_kv = [
            it
            for it in observed_items
            if it.status == "retired"
            and "0" in it.parent_exploration_ids
            and "kv paging" in it.description.lower()
        ]
        if len(observed_items) != 19 or len(retired_kv) != 8:
            raise AssertionError(
                f"Expected coherent WAL snapshot across 19 items (8 retired KV), got total={len(observed_items)}, kv={len(retired_kv)}"
            )

        write_task_report(pool_a, "Maximize c16 throughput.")
        brief = sess / "explorations" / "frontier_brief.md"
        brief_text = brief.read_text(encoding="utf-8")
        zh_brief = write_frontier_brief(pool_a, "最大化 c16 吞吐率").read_text(encoding="utf-8")
        if (
            not brief.is_file()
            or (sess / "shared").exists()
            or "`#2` Node 2" not in brief_text
            or "## Synthesis Reference" not in brief_text
            or "Independent unmerged mature branches:" not in brief_text
            or "`#18` (#1 #2, `retired`)" not in brief_text
            or "Directory layout: node records `explorations/<id>-<slug>/record.md`"
            not in brief_text
            or "older settled nodes omitted" not in brief_text
            or "# 会话前沿简报" not in zh_brief
            or "目录约定：节点记录 `explorations/<id>-<slug>/record.md`" not in zh_brief
            or "## 合流参考" not in zh_brief
            or "`#18` (#1 #2, `retired`)" not in zh_brief
        ):
            raise AssertionError(
                f"Unexpected `explorations/frontier_brief.md` content:\n{brief_text}\n---\n{zh_brief}"
            )

        # Verify `write_frontier_brief` renders a compact multi-hop `Exploration Graph` (including
        # `retired` continuation bridges, multi-parent synthesis edges + secondary-parent merge tags,
        # active branches, and folded terminal `retired`/`rejected` counts), preserves ALL `mature`
        # nodes (>16) as clean single-line entries without inline `(parents; children)` noise, and
        # ranks multi-condition balanced Pareto compromises ahead of regressed single-condition spikes.
        pareto_sess = sess / "pareto_brief_check"
        pareto_pool = ExplorationPool(pareto_sess)
        pareto_pool.add(
            ExplorationItem(
                exploration_id="0",
                name="Baseline",
                description="Root",
                status="mature",
                target_metrics=[
                    MetricTarget(
                        condition="c1",
                        metric="throughput",
                        unit="tok/s",
                        direction="higher",
                        expected_value=200.0,
                    ),
                ],
                measurements=[
                    ExperimentMetricResult(
                        condition="c1",
                        metric="throughput",
                        unit="tok/s",
                        direction="higher",
                        status="valid",
                        value=100.0,
                        evidence="e",
                    ),
                    ExperimentMetricResult(
                        condition="c16",
                        metric="throughput",
                        unit="tok/s",
                        direction="higher",
                        status="valid",
                        value=1000.0,
                        evidence="e",
                    ),
                ],
            ),
            task_revision_number=1,
        )
        for idx in range(1, 21):
            c1_val = 130.0 if idx == 1 else (126.0 + (idx % 3))
            c16_val = 900.0 if idx == 1 else 850.0
            pareto_pool.add(
                ExplorationItem(
                    exploration_id=str(idx),
                    name=f"C1 Spike {idx}",
                    description="Single-condition spike with C16 regression",
                    status="mature",
                    parent_exploration_ids=["0"],
                    measurements=[
                        ExperimentMetricResult(
                            condition="c1",
                            metric="throughput",
                            unit="tok/s",
                            direction="higher",
                            status="valid",
                            value=c1_val,
                            evidence="e",
                        ),
                        ExperimentMetricResult(
                            condition="c16",
                            metric="throughput",
                            unit="tok/s",
                            direction="higher",
                            status="valid",
                            value=c16_val,
                            evidence="e",
                        ),
                    ],
                ),
                task_revision_number=1,
            )
        pareto_pool.add(
            ExplorationItem(
                exploration_id="21",
                name="Balanced Dual Coalesce",
                description="Improves both C1 and C16 by +25% with zero regression",
                status="mature",
                parent_exploration_ids=["1"],
                measurements=[
                    ExperimentMetricResult(
                        condition="c1",
                        metric="throughput",
                        unit="tok/s",
                        direction="higher",
                        status="valid",
                        value=125.0,
                        evidence="e",
                    ),
                    ExperimentMetricResult(
                        condition="c16",
                        metric="throughput",
                        unit="tok/s",
                        direction="higher",
                        status="valid",
                        value=1250.0,
                        evidence="e",
                    ),
                ],
            ),
            task_revision_number=1,
        )
        pareto_pool.add(
            ExplorationItem(
                exploration_id="22",
                name="In-Flight Child",
                description="Active probe on #21",
                status="experimenting",
                workgroup_name="explorers",
                explorer_name="explorer-2",
                parent_exploration_ids=["21"],
            ),
            task_revision_number=1,
        )
        pareto_pool.add(
            ExplorationItem(
                exploration_id="23",
                name="Retired Child",
                description="Retired attempt on #21",
                status="retired",
                parent_exploration_ids=["21"],
            ),
            task_revision_number=1,
        )
        pareto_pool.add(
            ExplorationItem(
                exploration_id="24",
                name="Rejected Direction",
                description="Rejected direction on #3",
                status="rejected",
                parent_exploration_ids=["3"],
            ),
            task_revision_number=1,
        )
        pareto_pool.add(
            ExplorationItem(
                exploration_id="25",
                name="Decode Stall Probe",
                description="Retired diagnostic continuation parent",
                status="retired",
                parent_exploration_ids=["0"],
                analysis_summary="Isolated shared-memory bank conflict on C16 decode",
            ),
            task_revision_number=1,
        )
        pareto_pool.add(
            ExplorationItem(
                exploration_id="26",
                name="Swizzled Decode Stage",
                description="Continuation child forked from retired #25",
                status="mature",
                parent_exploration_ids=["25"],
                adopted_conditions=["c16"],
                measurements=[
                    ExperimentMetricResult(
                        condition="c1",
                        metric="throughput",
                        unit="tok/s",
                        direction="higher",
                        status="valid",
                        value=108.0,
                        evidence="e",
                    ),
                    ExperimentMetricResult(
                        condition="c16",
                        metric="throughput",
                        unit="tok/s",
                        direction="higher",
                        status="valid",
                        value=1300.0,
                        evidence="e",
                    ),
                ],
            ),
            task_revision_number=1,
        )
        pareto_pool.add(
            ExplorationItem(
                exploration_id="27",
                name="Unified Coalesce Engine",
                description="Multi-parent synthesis merging #21, #2, and retired #28",
                status="mature",
                parent_exploration_ids=["21", "2", "28"],
                measurements=[
                    ExperimentMetricResult(
                        condition="c1",
                        metric="throughput",
                        unit="tok/s",
                        direction="higher",
                        status="valid",
                        value=124.0,
                        evidence="e",
                    ),
                    ExperimentMetricResult(
                        condition="c16",
                        metric="throughput",
                        unit="tok/s",
                        direction="higher",
                        status="valid",
                        value=1340.0,
                        evidence="e",
                    ),
                ],
            ),
            task_revision_number=1,
        )
        pareto_pool.add(
            ExplorationItem(
                exploration_id="28",
                name="Register Spill Probe",
                description="Retired diagnostic merged as secondary synthesis parent into #27",
                status="retired",
                parent_exploration_ids=["0"],
            ),
            task_revision_number=1,
        )
        pareto_report_en = write_task_report(
            pareto_pool, "Optimize C1 and C16 throughput"
        ).read_text(encoding="utf-8")
        en_pareto_brief = write_frontier_brief(
            pareto_pool, "Optimize C1 and C16 throughput"
        ).read_text(encoding="utf-8")
        zh_pareto_brief = write_frontier_brief(pareto_pool, "同时优化 C1 与 C16 吞吐").read_text(
            encoding="utf-8"
        )
        en_mature_section = en_pareto_brief.split("## Mature Nodes (24 total)", 1)[-1].split(
            "## Live In-Flight Branches", 1
        )[0]
        if (
            "## Metric Progress" not in en_pareto_brief
            or "Baseline 100.0 tok/s (#0) | Strongest 130.0 tok/s (#1, +30% vs baseline, unbeaten across "
            not in en_pareto_brief
            or "Expected target" in en_pareto_brief
            or "★best" not in en_mature_section
            or "## 核心指标进展" not in zh_pareto_brief
            or "初始基线 100.0 tok/s（#0） | 当前最强 130.0 tok/s（#1，较基线 +30%，此后 "
            not in zh_pareto_brief
            or "预期目标" in zh_pareto_brief
            or "## Metric progress" not in pareto_report_en
            or "| Condition & metric | Baseline | Strongest node |" not in pareto_report_en
            or "Expected target" in pareto_report_en
            or "## Exploration Graph" not in en_pareto_brief
            or "├── #1 C1 Spike 1 [mature, Pareto]\n│   └── #21 Balanced Dual Coalesce [mature, Pareto] (+1 retired)\n│       ├── #22 In-Flight Child [experimenting, explorer-2]\n│       └── #27 Unified Coalesce Engine (merge: #21 #2 #28) [mature, Pareto]"
            not in en_pareto_brief
            or "├── #2 C1 Spike 2 [mature, merged into #27]" not in en_pareto_brief
            or "├── #3 C1 Spike 3 [mature] (+1 rejected)" not in en_pareto_brief
            or "├── #25 Decode Stall Probe [retired bridge]\n│   └── #26 Swizzled Decode Stage [mature, adopted: c16]"
            not in en_pareto_brief
            or "└── #28 Register Spill Probe [retired bridge, merged into #27]"
            not in en_pareto_brief
            or "+1 retired"
            in en_pareto_brief.splitlines()[
                en_pareto_brief.splitlines().index("#0 Baseline [mature]")
            ]
            or "## Mature Nodes (24 total)" not in en_pareto_brief
            or any(f"`#{i}`" not in en_mature_section for i in [*range(22), 26, 27])
            or "(parents: #21, #2, #28)" not in en_mature_section
            or "[record: `" not in en_mature_section
            or en_mature_section.index(
                "`#27` Unified Coalesce Engine (parents: #21, #2, #28) [Pareto] —"
            )
            > en_mature_section.index("`#21` Balanced Dual Coalesce (parents: #1) [Pareto] —")
            or en_mature_section.index("`#21` Balanced Dual Coalesce (parents: #1) [Pareto] —")
            > en_mature_section.index("`#1` C1 Spike 1 (parents: #0) [Pareto] —")
            or "2/2 metrics, avg +25%, min +25%" not in en_mature_section
            or "## 探索图" not in zh_pareto_brief
            or "└── #27 Unified Coalesce Engine（合流: #21 #2 #28） [mature, Pareto]"
            not in zh_pareto_brief
            or "├── #2 C1 Spike 2 [mature, 已合入 #27]" not in zh_pareto_brief
            or "├── #25 Decode Stall Probe [retired 桥接]\n│   └── #26 Swizzled Decode Stage [mature, 已采纳: c16]"
            not in zh_pareto_brief
            or "└── #28 Register Spill Probe [retired 桥接, 已合入 #27]" not in zh_pareto_brief
            or "## 成熟节点（全量 24 个）" not in zh_pareto_brief
            or "(父节点: #21, #2, #28)"
            not in zh_pareto_brief.split("## 成熟节点（全量 24 个）", 1)[-1].split(
                "## 在途活跃分支", 1
            )[0]
        ):
            raise AssertionError(
                f"Expected multi-hop Exploration Graph, retired bridge + merge links, and clean Mature Nodes:\n"
                f"{en_pareto_brief}\n---\n{zh_pareto_brief}"
            )

        # Verify chart PNG LRU cache, `time` vs `step` X-axis rendering on both templates,
        # out-of-order parallel completion causality, and multi-stage `prior_stage_evaluations`.
        items = pool_a.list()
        base_idx, grouped = group_measurements(items)
        obs = grouped[("c16", "throughput", "tok/s", "higher")]
        base_val = comparison_baseline(obs, base_idx)
        chart_dir = sess / "chart_check"
        chart_dir.mkdir(parents=True, exist_ok=True)
        render_progress_charts(
            chart_dir, "c16-tput", "c16 · throughput (tok/s)", "higher", obs, base_idx, base_val
        )
        cache_len_after_first = len(CHART_BUNDLE_CACHE)
        second_dir = sess / "chart_check_2"
        second_dir.mkdir(parents=True, exist_ok=True)
        m_name, s_name = render_progress_charts(
            second_dir, "c16-tput", "c16 · throughput (tok/s)", "higher", obs, base_idx, base_val
        )
        m_svg = Path(m_name).with_suffix(".svg").name
        s_svg = Path(s_name).with_suffix(".svg").name
        if (
            cache_len_after_first < 2
            or (second_dir / m_name).read_bytes() != (chart_dir / m_name).read_bytes()
            or (second_dir / s_name).read_bytes() != (chart_dir / s_name).read_bytes()
            or b"acTL" not in (second_dir / m_name).read_bytes()
            or b"<animate" not in (second_dir / m_svg).read_bytes()
            or (second_dir / s_svg).read_bytes() != (chart_dir / s_svg).read_bytes()
        ):
            raise AssertionError(
                "Expected identical cached dynamic APNG + SVG chart bundles on repeated render."
            )

        from forersi.reporting.progress_charts import (
            ChartSessionMeta,
            build_chart_scale,
            select_milestone_chain,
        )

        clock_now = [0.0]
        timed_sess = sess / "timed_axis_check"
        timed_pool = ExplorationPool(timed_sess, elapsed_clock=lambda: clock_now[0])
        timed_pool.add(
            ExplorationItem(
                exploration_id="0",
                name="Baseline",
                description="Root",
                status="mature",
                experiment_duration_seconds=60,
                measurements=[
                    ExperimentMetricResult(
                        condition="c16",
                        metric="throughput",
                        unit="tok/s",
                        direction="higher",
                        status="valid",
                        value=1000.0,
                        evidence="e0",
                    )
                ],
            ),
            task_revision_number=1,
        )
        clock_now[0] = 60.0
        timed_pool.add(
            ExplorationItem(
                exploration_id="2",
                name="Heavy Synthesis",
                description="Proposed first (#2) but finishes late at 30m",
                status="exploring",
                parent_exploration_ids=["0"],
            ),
            task_revision_number=1,
        )
        clock_now[0] = 120.0
        timed_pool.add(
            ExplorationItem(
                exploration_id="5",
                name="Fast Stage Kernel",
                description="Proposed later (#5) with 2 stages finishing early at 6m",
                status="exploring",
                parent_exploration_ids=["0"],
            ),
            task_revision_number=1,
        )
        clock_now[0] = 210.0
        timed_pool.update(
            "5",
            experiment_result="Stage 1 screen",
            experiment_duration_seconds=30,
            measurements=[
                ExperimentMetricResult(
                    condition="c16",
                    metric="throughput",
                    unit="tok/s",
                    direction="higher",
                    status="reference",
                    value=1420.0,
                    evidence="e5s1",
                )
            ],
        )
        timed_pool.advance_experiment_stage("5")
        clock_now[0] = 360.0
        timed_pool.update(
            "5",
            status="mature",
            experiment_result="Stage 2 valid",
            experiment_duration_seconds=90,
            adopted_conditions=["c16"],
            measurements=[
                ExperimentMetricResult(
                    condition="c16",
                    metric="throughput",
                    unit="tok/s",
                    direction="higher",
                    status="valid",
                    value=1500.0,
                    evidence="e5s2",
                )
            ],
        )
        clock_now[0] = 1800.0
        timed_pool.update(
            "2",
            status="mature",
            experiment_result="Late full run",
            experiment_duration_seconds=420,
            adopted_conditions=["c16"],
            measurements=[
                ExperimentMetricResult(
                    condition="c16",
                    metric="throughput",
                    unit="tok/s",
                    direction="higher",
                    status="valid",
                    value=2400.0,
                    evidence="e2",
                )
            ],
        )
        timed_items = timed_pool.list()
        item2 = timed_pool.get("2")
        item5 = timed_pool.get("5")
        if (
            item5.node_duration_seconds() != 240
            or len(item5.prior_stage_evaluations) != 1
            or item5.prior_stage_evaluations[0].evaluation_step != 1
            or item5.evaluation_step != 2
            or item2.node_duration_seconds() != 1740
            or item2.evaluation_step != 3
        ):
            raise AssertionError(
                f"Unexpected per-node duration or stage evaluation tracking: #5={item5!r}, #2={item2!r}"
            )
        t_bidx, t_grouped = group_measurements(
            timed_items, include_stage_history=True, current_elapsed_seconds=1800.0
        )
        t_obs = t_grouped[("c16", "throughput", "tok/s", "higher")]
        t_base = comparison_baseline(t_obs, t_bidx)
        t_meta = ChartSessionMeta(
            condition="c16",
            metric="throughput",
            unit="tok/s",
            total_explorations=3,
            active_seconds=1800.0,
        )
        t_scale = build_chart_scale("higher", t_obs, t_base, t_meta)
        t_stops = select_milestone_chain(t_obs, t_base, t_bidx, t_scale, t_meta)
        if [st.exploration_id for st in t_stops] != ["0", "5", "2"]:
            raise AssertionError(
                f"Expected milestones in true completion order ['0', '5', '2'] (preserving early #5 ahead of late #2), got {[st.exploration_id for st in t_stops]}"
            )
        t_chart_dir = timed_sess / "axis_renders"
        t_chart_dir.mkdir(parents=True, exist_ok=True)
        tm_time, ts_time = render_progress_charts(
            t_chart_dir,
            "c16-time",
            "c16 · throughput (tok/s)",
            "higher",
            t_obs,
            t_bidx,
            t_base,
            meta=t_meta,
            x_axis="time",
        )
        tm_step, ts_step = render_progress_charts(
            t_chart_dir,
            "c16-step",
            "c16 · throughput (tok/s)",
            "higher",
            t_obs,
            t_bidx,
            t_base,
            meta=t_meta,
            x_axis="step",
        )
        if (t_chart_dir / tm_time).read_bytes() == (t_chart_dir / tm_step).read_bytes() or (
            t_chart_dir / ts_time
        ).read_bytes() == (t_chart_dir / ts_step).read_bytes():
            raise AssertionError(
                "Expected `x_axis='time'` and `x_axis='step'` to render distinct axis layouts."
            )

        from dataclasses import replace as dc_replace

        from forersi.reporting.chart_layout import abbreviate_mechanism_label
        from forersi.workflow_runtimes.task import (
            AgentTeam,
            ExperimentResources,
            ReferenceBenchmark,
            Resource,
            TaskConstraints,
            TaskSubmission,
        )
        from forersi.workflow_runtimes.task_state import parse_reference_landmarks

        shorthand_zh = abbreviate_mechanism_label("极窄零冗余振幅转换与原地十二位解码电路")
        shorthand_en = abbreviate_mechanism_label(
            "In-place FP8 KV Cache Quantization with Zero-Copy Page Allocator"
        )
        if not shorthand_zh or len(shorthand_zh) >= len("极窄零冗余振幅转换与原地十二位解码电路"):
            raise AssertionError(f"Expected concise CJK mechanism shorthand, got {shorthand_zh!r}")
        if "FP8" not in shorthand_en:
            raise AssertionError(
                f"Expected technical token in English shorthand, got {shorthand_en!r}"
            )
        ref_sub = TaskSubmission(
            goal="Push throughput beyond published SOTA",
            constraints=TaskConstraints(
                common_constraints={},
                resources=Resource(
                    deployment_resources={},
                    experiment_resources=ExperimentResources(),
                ),
                stop_conditions=[],
            ),
            agent_team=AgentTeam(roles={}, team_comments=[]),
            environment_variables={},
            reference_benchmarks=[
                ReferenceBenchmark(
                    condition="c16",
                    metric="throughput",
                    label="vLLM v0.8",
                    value=1850.0,
                )
            ],
            task_comments=[],
        )
        parsed_refs = parse_reference_landmarks(ref_sub.model_dump(mode="json"))
        if parsed_refs != (("c16", "throughput", "vLLM v0.8", 1850.0),):
            raise AssertionError(f"Unexpected parsed reference landmarks: {parsed_refs}")
        t_meta_ref = dc_replace(t_meta, reference_lines=(("vLLM v0.8", 1850.0),))
        tm_ref, ts_ref = render_progress_charts(
            t_chart_dir,
            "c16-ref",
            "c16 · throughput (tok/s)",
            "higher",
            t_obs,
            t_bidx,
            t_base,
            meta=t_meta_ref,
            x_axis="time",
        )
        if (t_chart_dir / tm_ref).read_bytes() == (t_chart_dir / tm_time).read_bytes() or (
            t_chart_dir / ts_ref
        ).stat().st_size <= 0:
            raise AssertionError(
                "Expected external `reference_lines` to render distinct chart PNGs."
            )

        # Verify multi-transcript monotonic usage across `reset_conversation()` rotations.
        harnesses = sess / "runtime" / "harnesses"
        pi_member = harnesses / "pi" / encode_member_stem("checkers", "checker-1")
        write_private_text(
            pi_member / "archive-1.jsonl",
            json.dumps(
                {
                    "id": "e1",
                    "message": {
                        "role": "assistant",
                        "model": "gpt-5.4",
                        "usage": {"input": 2000, "output": 500},
                    },
                }
            )
            + "\n",
        )
        write_private_text(
            pi_member / "session.jsonl",
            json.dumps(
                {
                    "id": "e1",
                    "message": {
                        "role": "assistant",
                        "model": "gpt-5.4",
                        "usage": {"input": 3000, "output": 700},
                    },
                }
            )
            + "\n",
        )
        claude_stem = encode_member_stem("checkers", "checker-2")
        claude_proj = harnesses / "claude" / "projects" / "agents" / claude_stem
        for idx, tok_in in enumerate((1500, 2500), start=1):
            write_private_text(
                claude_proj / f"00000000-0000-0000-0000-00000000020{idx}.jsonl",
                json.dumps(
                    {
                        "type": "assistant",
                        "message": {
                            "id": f"m-{idx}",
                            "model": "claude-opus-4-6",
                            "usage": {"input_tokens": tok_in, "output_tokens": 100},
                        },
                    }
                )
                + "\n",
            )
        pi_single = collect_single_member_usage(
            sess, workgroup="checkers", agent="checker-1", harness="pi"
        )
        claude_single = collect_single_member_usage(
            sess, workgroup="checkers", agent="checker-2", harness="claude"
        )
        # Verify Codex `reset_conversation` history rotation + O(1) member-scoped Antigravity turn accounting.
        codex_dir = harnesses / "codex"
        from forersi.agent_runtimes.codex.threads import (
            CodexThread,
            archive_member_thread,
            member_record_files,
            member_subagent_files,
            member_thread_id,
            open_thread_index,
            register_subagent_thread,
        )

        hist_tid = "00000000-0000-0000-0000-000000000901"
        mem_tid = "00000000-0000-0000-0000-000000000902"
        sub_tid = "00000000-0000-0000-0000-000000000903"
        codex_home = sess / "codex_home"
        codex_day = codex_home / "sessions" / "2026" / "12" / "04"
        codex_hist_rollout = codex_day / f"rollout-2026-12-04T00-00-01-{hist_tid}.jsonl"
        write_private_text(
            codex_hist_rollout,
            json.dumps({"type": "turn_context", "payload": {"model": "gpt-5.4"}})
            + "\n"
            + json.dumps(
                {
                    "timestamp": "2026-12-04T00:00:01Z",
                    "type": "event_msg",
                    "payload": {
                        "type": "token_count",
                        "info": {
                            "total_token_usage": {
                                "input_tokens": 400,
                                "cached_input_tokens": 0,
                                "cache_write_input_tokens": 0,
                                "output_tokens": 100,
                                "total_tokens": 500,
                            }
                        },
                    },
                }
            )
            + "\n",
        )
        codex_member_rollout = codex_day / f"rollout-2026-12-04T00-00-02-{mem_tid}.jsonl"
        write_private_text(
            codex_member_rollout,
            json.dumps({"type": "turn_context", "payload": {"model": "gpt-5.4"}})
            + "\n"
            + json.dumps(
                {
                    "timestamp": "2026-12-04T00:00:02Z",
                    "type": "event_msg",
                    "payload": {
                        "type": "token_count",
                        "info": {
                            "total_token_usage": {
                                "input_tokens": 500,
                                "cached_input_tokens": 0,
                                "cache_write_input_tokens": 0,
                                "output_tokens": 200,
                                "total_tokens": 700,
                            }
                        },
                    },
                }
            )
            + "\n",
        )
        codex_sub_rollout = codex_day / f"rollout-2026-12-04T00-00-03-{sub_tid}.jsonl"
        write_private_text(
            codex_sub_rollout,
            json.dumps({"type": "turn_context", "payload": {"model": "gpt-5.4-mini"}})
            + "\n"
            + json.dumps(
                {
                    "timestamp": "2026-12-04T00:00:03Z",
                    "type": "event_msg",
                    "payload": {
                        "type": "token_count",
                        "info": {
                            "total_token_usage": {
                                "input_tokens": 400,
                                "cached_input_tokens": 0,
                                "cache_write_input_tokens": 0,
                                "output_tokens": 100,
                                "total_tokens": 500,
                            }
                        },
                    },
                }
            )
            + "\n",
        )
        codex_stem = encode_member_stem("explorers", "explorer-1")
        codex_record = codex_dir / f"{codex_stem}.id"
        agy_dir = harnesses / "agy"
        agy_cid_1 = "00000000-0000-0000-0000-000000000911"
        agy_cid_2 = "00000000-0000-0000-0000-000000000912"
        agy_tp_1 = (
            Path.home()
            / ".gemini"
            / "antigravity-cli"
            / "brain"
            / agy_cid_1
            / ".system_generated"
            / "logs"
            / "transcript.jsonl"
        )
        agy_tp_2 = (
            Path.home()
            / ".gemini"
            / "antigravity-cli"
            / "brain"
            / agy_cid_2
            / ".system_generated"
            / "logs"
            / "transcript.jsonl"
        )
        try:
            CodexThread(hist_tid, codex_hist_rollout, codex_home, codex_home, None).register(
                sess, codex_record
            )
            archive_member_thread(sess, codex_record)
            parent_codex_thread = CodexThread(
                mem_tid, codex_member_rollout, codex_home, codex_home, None
            )
            parent_codex_thread.register(sess, codex_record)
            register_subagent_thread(sess, codex_record, sub_tid, parent_codex_thread)
            if member_record_files(sess, codex_record) != (
                codex_hist_rollout,
                codex_member_rollout,
            ):
                raise AssertionError(
                    "Expected `member_record_files` to return rotated + active parent rollouts only."
                )
            if member_subagent_files(sess, codex_record) != (codex_sub_rollout,):
                raise AssertionError(
                    "Expected `member_subagent_files` to return child subagent rollouts."
                )
            codex_single = collect_single_member_usage(
                sess, workgroup="explorers", agent="explorer-1", harness="codex"
            )
            if (
                member_thread_id(sess, codex_record) != mem_tid
                or codex_single.usage.total_tokens <= 0
            ):
                raise AssertionError(
                    f"Expected Codex active thread `{mem_tid}` with positive monotonic usage, got {codex_single}"
                )
            write_private_text(
                agy_tp_1,
                json.dumps(
                    {
                        "type": "PLANNER_RESPONSE",
                        "step_index": 1,
                        "created_at": "2026-12-04T00:00:01Z",
                        "model": "gemini-4-neon",
                        "input_tokens": 800,
                        "output_tokens": 200,
                    }
                )
                + "\n",
            )
            write_private_text(
                agy_tp_2,
                json.dumps(
                    {
                        "type": "PLANNER_RESPONSE",
                        "step_index": 1,
                        "created_at": "2026-12-04T00:00:02Z",
                        "model": "gemini-4-neon",
                        "input_tokens": 900,
                        "output_tokens": 100,
                    }
                )
                + "\n",
            )
            write_private_text(
                agy_dir / f"{encode_member_stem('explorers', 'explorer-2')}.id", agy_cid_1 + "\n"
            )
            write_private_text(
                agy_dir / f"{encode_member_stem('explorers', 'explorer-3')}.id", agy_cid_2 + "\n"
            )
            agy_single_1 = collect_single_member_usage(
                sess, workgroup="explorers", agent="explorer-2", harness="agy"
            )
            # Mutating sibling `explorer-3` must not invalidate `explorer-2`'s `MEMBER_USAGE_CACHE` entry.
            write_private_text(
                agy_tp_2,
                agy_tp_2.read_text(encoding="utf-8")
                + json.dumps(
                    {
                        "type": "PLANNER_RESPONSE",
                        "step_index": 2,
                        "created_at": "2026-12-04T00:00:03Z",
                        "model": "gemini-4-neon",
                        "input_tokens": 400,
                        "output_tokens": 100,
                    }
                )
                + "\n",
            )
            agy_single_1_cached = collect_single_member_usage(
                sess, workgroup="explorers", agent="explorer-2", harness="agy"
            )
            agy_single_2 = collect_single_member_usage(
                sess, workgroup="explorers", agent="explorer-3", harness="agy"
            )
            full_usage = collect_session_usage(sess)

            # Verify `bind_agy_member_conversations` moves BOTH `.history-ids` and active `.id`
            # trees into `<session>/runtime/harnesses/agy/conversations/<member>/<uuid>/`, replaces
            # `~/.gemini/antigravity-cli/brain/<uuid>` with a directory symlink/junction, renders
            # saved/retired transcripts, and cleans links cleanly via `remove_workflow_storage`.
            from forersi.agent_runtimes.antigravity.record_file import (
                bind_agy_member_conversations,
                is_link_or_junction,
                remove_agy_brain_entry,
            )
            from forersi.agent_runtimes.antigravity.runtime import (
                AntigravityAgentRuntime,
            )
            from forersi.agent_runtimes.saved_transcript import (
                render_saved_member_transcript,
            )

            ex2_stem = encode_member_stem("explorers", "explorer-2")
            ex2_id_file = agy_dir / f"{ex2_stem}.id"
            write_private_text(
                agy_tp_1,
                agy_tp_1.read_text(encoding="utf-8")
                + json.dumps(
                    {
                        "type": "USER_INPUT",
                        "step_index": 2,
                        "created_at": "2026-12-04T00:00:04Z",
                        "content": "Check trace replay simulator",
                    }
                )
                + "\n",
            )
            write_private_text(agy_dir / f"{ex2_stem}.history-ids", agy_cid_2 + "\n")
            bind_agy_member_conversations(ex2_id_file, agy_cid_1)
            owned_tp_1 = (
                agy_dir
                / "conversations"
                / ex2_stem
                / agy_cid_1
                / ".system_generated"
                / "logs"
                / "transcript.jsonl"
            )
            owned_tp_2 = (
                agy_dir
                / "conversations"
                / ex2_stem
                / agy_cid_2
                / ".system_generated"
                / "logs"
                / "transcript.jsonl"
            )
            rendered_ex2 = render_saved_member_transcript(sess, "explorers", "explorer-2")
            if (
                not owned_tp_1.is_file()
                or not owned_tp_2.is_file()
                or not is_link_or_junction(agy_tp_1.parents[2])
                or not is_link_or_junction(agy_tp_2.parents[2])
                or "Check trace replay simulator" not in rendered_ex2
            ):
                raise AssertionError(
                    f"Expected `bind_agy_member_conversations` to migrate active + history trees and link `brain/<uuid>`: "
                    f"owned1={owned_tp_1.is_file()}, owned2={owned_tp_2.is_file()}, rendered={rendered_ex2!r}"
                )
            agy_cid_live = str(uuid4())
            live_native_brain = Path.home() / ".gemini" / "antigravity-cli" / "brain" / agy_cid_live
            write_private_text(ex2_id_file, agy_cid_live + "\n")
            bind_agy_member_conversations(ex2_id_file, agy_cid_live, in_flight=True)
            live_native_tp = live_native_brain / ".system_generated" / "logs" / "transcript.jsonl"
            live_owned_tp = (
                agy_dir
                / "conversations"
                / ex2_stem
                / agy_cid_live
                / ".system_generated"
                / "logs"
                / "transcript.jsonl"
            )
            write_private_text(
                live_native_tp,
                json.dumps({"type": "USER_INPUT", "step_index": 1, "content": "Live first turn"})
                + "\n",
            )
            if not is_link_or_junction(live_native_brain) or not live_owned_tp.is_file():
                raise AssertionError(
                    "Expected `in_flight=True` binding to pre-link `brain/<uuid>` into workflow-owned conversations."
                )
            from forersi.agent_runtimes.tool_mcp import ToolMcpHost
            from forersi.config import AgentConfig

            agy_rt_probe = AntigravityAgentRuntime(
                AgentConfig(harness="agy", model="gemini-3.1-pro-high"),
                sess,
                workgroup_name="explorers",
                agent_name="explorer-2",
                tool_mcp_host=ToolMcpHost(),
            )
            agy_rt_probe.conversation_id = agy_cid_live
            agy_rt_probe.subagent_cursor_path = live_native_tp
            agy_rt_probe.subagent_cursor_ino = 0
            agy_rt_probe.subagent_cursor_offset = live_owned_tp.stat().st_size
            agy_rt_probe.pending_step_spawns = 1
            agy_rt_probe.inspect_subagent_state()
            if (
                agy_rt_probe.subagent_cursor_path != live_owned_tp
                or agy_rt_probe.pending_step_spawns != 1
            ):
                raise AssertionError(
                    "Expected `inspect_subagent_state` to preserve `subagent_cursor_offset` and "
                    "`pending_step_spawns` across `brain/<uuid> -> conversations/` path migration."
                )
            agy_rt_probe.dormant = True
            if not agy_rt_probe.id_file.is_file() or agy_rt_probe.conversation_id != agy_cid_live:
                raise AssertionError(
                    "Expected continuous Antigravity `.id` and `conversation_id` preserved."
                )
            await AntigravityAgentRuntime.remove_workflow_storage(sess)
            if (
                is_link_or_junction(agy_tp_1.parents[2])
                or agy_tp_1.parents[2].exists()
                or is_link_or_junction(agy_tp_2.parents[2])
                or agy_tp_2.parents[2].exists()
                or is_link_or_junction(live_native_brain)
                or live_native_brain.exists()
            ):
                raise AssertionError(
                    "`remove_workflow_storage` left residual `brain/<uuid>` links or directories."
                )
        finally:
            with open_thread_index() as index:
                index.execute("DELETE FROM codex_threads WHERE workflow = ?", (str(sess),))
                index.execute("DELETE FROM codex_thread_history WHERE workflow = ?", (str(sess),))
                index.execute("DELETE FROM codex_subagent_threads WHERE workflow = ?", (str(sess),))
            from forersi.agent_runtimes.antigravity.record_file import (
                remove_agy_brain_entry,
            )

            remove_agy_brain_entry(agy_tp_1.parents[2])
            remove_agy_brain_entry(agy_tp_2.parents[2])
            if "live_native_brain" in locals():
                remove_agy_brain_entry(live_native_brain)
        if (
            pi_single is None
            or pi_single.usage.total_tokens != (2500 + 3700)
            or claude_single is None
            or claude_single.usage.total_tokens != (1600 + 2600)
            or codex_single is None
            or codex_single.usage.total_tokens != (1200 + 500)
            or set(codex_single.by_model) != {"gpt-5.4", "gpt-5.4-mini"}
            or agy_single_1 is None
            or agy_single_1.usage.total_tokens != 1000
            or agy_single_1_cached is not agy_single_1
            or not MEMBER_USAGE_CACHE
            or agy_single_2 is None
            or agy_single_2.usage.total_tokens != 1500
            or full_usage.total.total_tokens != (6200 + 4200 + 1700 + 1000 + 1500)
        ):
            raise AssertionError(
                "Expected O(1) multi-transcript monotonic usage across all harnesses, got "
                f"pi={pi_single}, claude={claude_single}, codex={codex_single}, "
                f"agy1={agy_single_1}, agy2={agy_single_2}, total={full_usage.total}"
            )


def build_e2e_workflow_class() -> type:
    """Build the deterministic `BaseWorkflow` subclass exercising MCP tools, pool, and operator stop."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    from mcp.server.mcpserver.exceptions import ToolError

    from forersi import (
        AgentAllocation,
        BaseAgent,
        BaseWorkflow,
        WorkflowState,
        register_agent_tool,
    )
    from forersi.agent_runtimes import (
        find_saved_member_harnesses,
        get_agent_runtime_class,
    )
    from forersi.reporting.task_report import write_task_report
    from forersi.utils.paths import write_private_text
    from forersi.utils.terminal import terminal_executable
    from forersi.workflow_runtimes import (
        ExperimentMetricResult,
        ExperimentReport,
        ExplorationItem,
        ExplorationPool,
        KnowledgeBase,
        Task,
        WatchdogReports,
        validate_knowledge_tree,
    )
    from forersi.workflow_runtimes.experiment_report import ParentMetricValue
    from forersi.workflow_runtimes.task import (
        AgentTeam,
        ExperimentResources,
        Resource,
        TaskConstraints,
        TaskSubmission,
    )
    from forersi.workflows.task.default.agents.coordinator.tools import (
        resume_workflow,
        stop_workflow,
    )
    from forersi.workflows.task.default.checkpoint import load_checkpoint

    async def record_candidate_report(
        exploration_id: str,
        value: float,
        evidence_relpath: str,
        *,
        pool: ExplorationPool,
        baseline_evidence: str,
    ) -> dict[str, object]:
        """Validate measurement evidence and commit candidate results to `ExplorationPool`."""
        item = pool.get(exploration_id)
        item_dir = pool.item_directory(exploration_id, item.name)
        metric = ExperimentMetricResult(
            condition="agentx-256k-c16",
            metric="output throughput",
            unit="tok/s",
            direction="higher",
            status="valid",
            value=value,
            evidence=evidence_relpath,
            parents=[
                ParentMetricValue(exploration_id="0", value=1000.0, evidence=baseline_evidence)
            ],
        )
        report = ExperimentReport(
            text=f"Measured {value} tok/s.",
            summary=f"{value} tok/s",
            resources_released=True,
            measurements=[
                metric,
                ExperimentMetricResult(
                    condition="stress-c32",
                    metric="p99 latency",
                    unit="ms",
                    direction="lower",
                    status="valid",
                    value=120.0,
                    evidence=evidence_relpath,
                ),
            ],
            experiment_commands=[
                "curl -fsS -X POST http://127.0.0.1:30000/flush_cache",
                "agentx profile --concurrency 16 --benchmark-duration 90",
            ],
            estimated_seconds=480,
        )
        try:
            report.validate_measurements(
                {"0"},
                local_roots=(pool.directory.parent,),
                relative_base=item_dir,
            )
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        pool.update(
            exploration_id,
            status="mature",
            experiment_commands=report.experiment_commands,
            estimated_seconds=report.estimated_seconds,
            experiment_duration_seconds=340,
            experiment_summary=report.summary,
            measurements=report.measurements,
            analysis_summary="Adopted kernel fusion (+25% output throughput).",
            adopted_conditions=["agentx-256k-c16"],
            record_entry="\n## Conclusion\nAdopted after verified speedup.\n",
        )
        return {"exploration_id": exploration_id, "gain_verified": True}

    class SampleExplorer(BaseAgent):
        role_name = "Explorer"

    class SampleChecker(BaseAgent):
        role_name = "Checker"

    class EndToEndWorkflow(BaseWorkflow):
        """Deterministic workflow exercising `ToolMcpHost`, `tool_stdio.py`, `ExplorationPool`, and reports."""

        workflow_name = "e2e-contract"
        agent_roles: ClassVar[dict[str, type[BaseAgent]]] = {
            SampleExplorer.role_name: SampleExplorer,
            SampleChecker.role_name: SampleChecker,
        }

        async def run_workflow(self, workspace_id: str) -> WorkflowState | None:
            roles = {
                "Explorer": [
                    AgentAllocation(harness="claude", model="opus", effort="high", quota=1),
                    AgentAllocation(harness="codex", model="gpt-5.4", effort="xhigh", quota=1),
                ],
                "Checker": [
                    AgentAllocation(harness="agy", model="gemini-4-neon", effort="high", quota=2),
                ],
            }
            async with self.agent_scheduler.role_quota_update(roles):
                task = Task(self.session_directory)
                task.publish_task(
                    TaskSubmission(
                        goal="Maximize single-node output throughput under 256K context.",
                        constraints=TaskConstraints(
                            common_constraints={"accuracy": "preserve baseline"},
                            resources=Resource(
                                deployment_resources={"gpu": "1xA100"},
                                experiment_resources=ExperimentResources(
                                    units={"gpu0": "A100-80GB"},
                                ),
                            ),
                            stop_conditions=["Throughput >= 1200 tok/s"],
                            time_budget=300.0,
                            token_budget=2_000_000,
                            cost_budget=10.0,
                        ),
                        agent_team=AgentTeam(
                            roles=roles, watchdog_interval_seconds=None, team_comments=[]
                        ),
                        environment_variables={},
                        task_comments=[],
                    )
                )
            if self.agent_scheduler.max_concurrent_workgroups((SampleExplorer, SampleChecker)) != 2:
                raise AssertionError(
                    "Heterogeneous per-agent harness quotas did not sum to 2 workgroups."
                )

            # Verify automatic model quota failover across active pools, `quota=0` standby fallbacks,
            # and single-model exhaustion when no healthy fallback remains.
            from forersi.config import AgentConfig
            from forersi.workflow_runtimes import Workgroup as SchedulerWorkgroup

            probe_wg = SchedulerWorkgroup("workgroup-quota-probe")
            exhausted_claude_exp = SampleExplorer(
                "explorer-probe",
                probe_wg,
                AgentConfig(harness="claude", model="opus", effort="high"),
                workflow=self,
            )
            if (
                not await self.agent_scheduler.report_quota_exhausted(exhausted_claude_exp)
                or self.agent_scheduler.max_concurrent_workgroups((SampleExplorer, SampleChecker))
                != 2
                or self.agent_scheduler.quotas[SampleExplorer].get(("codex", "gpt-5.4", "xhigh"))
                != 2
            ):
                raise AssertionError(
                    "Active multi-model quota failover did not preserve 2 workgroups."
                )

            standby_roles = {
                "Explorer": [
                    AgentAllocation(harness="claude", model="opus", effort="high", quota=2),
                    AgentAllocation(harness="agy", model="gemini-4-neon", effort="high", quota=0),
                ],
                "Checker": [
                    AgentAllocation(harness="agy", model="gemini-4-neon", effort="high", quota=2),
                ],
            }
            async with self.agent_scheduler.role_quota_update(standby_roles):
                pass
            if (
                not await self.agent_scheduler.report_quota_exhausted(exhausted_claude_exp)
                or self.agent_scheduler.max_concurrent_workgroups((SampleExplorer, SampleChecker))
                != 2
                or self.agent_scheduler.quotas[SampleExplorer].get(
                    ("antigravity", "gemini-4-neon", "high")
                )
                != 2
            ):
                raise AssertionError(
                    "Standby `quota=0` model allocation was not promoted on failover."
                )

            # Verify in-place dormancy (`park_agent` -> `reactivate_agent`) frees and reclaims
            # scheduler quota slots while keeping member instances intact without pane teardown.
            dormant_slot = ("antigravity", "gemini-4-neon", "high")
            self.agent_scheduler.active_agents[exhausted_claude_exp] = (
                SampleExplorer,
                dormant_slot,
            )
            if (
                not await self.agent_scheduler.park_agent(exhausted_claude_exp)
                or exhausted_claude_exp in self.agent_scheduler.active_agents
                or exhausted_claude_exp not in self.agent_scheduler.dormant_agents
                or not await self.agent_scheduler.reactivate_agent(exhausted_claude_exp)
                or exhausted_claude_exp not in self.agent_scheduler.active_agents
                or exhausted_claude_exp in self.agent_scheduler.dormant_agents
            ):
                raise AssertionError(
                    "In-place `park_agent` / `reactivate_agent` failed to preserve member."
                )
            await self.agent_scheduler.release(exhausted_claude_exp)

            exhausted_agy_chk = SampleChecker(
                "checker-probe",
                probe_wg,
                AgentConfig(harness="antigravity", model="gemini-4-neon", effort="high"),
                workflow=self,
            )
            if (
                await self.agent_scheduler.report_quota_exhausted(exhausted_agy_chk)
                or self.agent_scheduler.max_concurrent_workgroups((SampleExplorer, SampleChecker))
                != 0
            ):
                raise AssertionError(
                    "Expected False and 0 capacity when all configured models are exhausted."
                )
            async with self.agent_scheduler.role_quota_update(roles):
                pass

            # Verify cross-harness saved-member recency ordering and checkpoint scan.
            claude_rt = get_agent_runtime_class("claude")
            agy_rt = get_agent_runtime_class("antigravity")
            claude_session = claude_rt.member_file_path(
                self.session_directory, "explorers", "explorer-2", ".session"
            )
            agy_explorer_id = agy_rt.member_file_path(
                self.session_directory, "explorers", "explorer-2", ".id"
            )
            write_private_text(
                claude_session,
                json.dumps(
                    {
                        "id": "00000000-0000-0000-0000-000000000002",
                        "native_profile": str(self.runtime_directory),
                    }
                )
                + "\n",
            )
            write_private_text(agy_explorer_id, "00000000-0000-0000-0000-000000000022\n")
            os.utime(claude_session, (100.0, 100.0))
            os.utime(agy_explorer_id, (200.0, 200.0))
            if find_saved_member_harnesses(self.session_directory, "explorers", "explorer-2") != (
                "antigravity",
                "claude",
            ):
                raise AssertionError(
                    "Saved-member discovery did not sort most-recent backend first."
                )
            os.utime(claude_session, (300.0, 300.0))
            if find_saved_member_harnesses(self.session_directory, "explorers", "explorer-2") != (
                "claude",
                "antigravity",
            ):
                raise AssertionError("Reopening earlier backend did not advance recency ordering.")
            write_private_text(
                agy_rt.member_file_path(
                    self.session_directory, "experimenters", "experimenter-2", ".id"
                ),
                "00000000-0000-0000-0000-000000000024\n",
            )
            write_private_text(
                agy_rt.member_file_path(self.session_directory, "checkers", "checker-2", ".id"),
                "00000000-0000-0000-0000-000000000023\n",
            )
            write_private_text(
                agy_rt.member_file_path(self.session_directory, "watchdogs", "watchdog-3", ".id"),
                "00000000-0000-0000-0000-000000000003\n",
            )
            write_private_text(
                self.workflow_runtime_directory / "checkpoint.json",
                json.dumps(
                    {
                        "explorer_pool_slots": [{"explorer_name": "explorer-2"}],
                    }
                )
                + "\n",
            )
            scanned = load_checkpoint(self.session_directory)
            if (
                scanned.agent_name_counters.get("explorer") != 2
                or scanned.agent_name_counters.get("experimenter") != 2
                or scanned.agent_name_counters.get("checker") != 2
                or scanned.agent_name_counters.get("watchdog") != 3
                or scanned.experimenter_pool_agents != ["experimenter-2"]
            ):
                raise AssertionError(f"Multi-harness checkpoint scan failed: {scanned}")

            self.task = task
            self.stop_requested = asyncio.Event()
            pool = ExplorationPool(self.session_directory)
            pool.set_explorer_slots(1, 2)

            baseline_id = pool.add(
                ExplorationItem(
                    name="Baseline",
                    description="Initial reference throughput",
                    estimated_seconds=420,
                    experiment_duration_seconds=310,
                    status="mature",
                    measurements=[
                        ExperimentMetricResult(
                            condition="agentx-256k-c16",
                            metric="output throughput",
                            unit="tok/s",
                            direction="higher",
                            status="valid",
                            value=1000.0,
                            evidence="artifacts/baseline.json",
                        ),
                        ExperimentMetricResult(
                            condition="stress-c32",
                            metric="p99 latency",
                            unit="ms",
                            direction="lower",
                            status="reference",
                            value=200.0,
                            evidence="artifacts/baseline.json",
                        ),
                    ],
                ),
                task_revision_number=1,
            )
            baseline_file = (
                pool.item_directory(baseline_id, "Baseline") / "artifacts" / "baseline.json"
            )
            write_private_text(
                baseline_file, '{"output_throughput": 1000.0, "p99_latency_ms": 200.0}\n'
            )

            workspaces_root = self.session_directory / "workspaces"
            candidate_id = pool.add(
                ExplorationItem(
                    name="Fused QKV Rope",
                    description="Fuse QKV projection and RoPE kernel",
                    parent_exploration_ids=[baseline_id],
                    status="pending_confirmation",
                ),
                task_revision_number=1,
                workspace_root=workspaces_root,
            )
            allocated_candidate_ws = pool.get(candidate_id).code_workspace_path
            if allocated_candidate_ws != str((workspaces_root / "1-Fused QKV Rope").resolve()):
                raise AssertionError(
                    f"Expected auto-allocated workspace under workspaces/, got {allocated_candidate_ws!r}"
                )
            pool.update(
                candidate_id,
                status="exploring",
                experiment_spec="Evaluate standalone QKV+RoPE kernel latency and numerical parity.",
            )
            candidate_dir = pool.item_directory(candidate_id, "Fused QKV Rope")
            write_private_text(
                candidate_dir / "experiment_report.json", '{"exploration_id": "1"}\n'
            )
            write_private_text(candidate_dir / "experiment_report.md", "Attempt 1 narrative.\n")
            pool.update(
                candidate_id,
                status="exploring",
                experiment_commands=["python bench_qkv_rope.py"],
                estimated_seconds=60,
                experiment_result="Missing warmup shape in initial spec.",
                experiment_summary="Spec omission",
            )
            retried = pool.prepare_experiment_retry(
                candidate_id,
                experiment_spec="Evaluate standalone QKV+RoPE kernel across 4k and 32k shapes.",
                record_entry="\n## Retry\nAdded 4k and 32k shapes to spec.\n",
            )
            if (
                retried.experiment_commands
                or retried.estimated_seconds is not None
                or retried.experiment_result is not None
                or not (candidate_dir / "experiment_report.attempt-1.json").is_file()
                or not (candidate_dir / "experiment_report.attempt-1.md").is_file()
            ):
                raise AssertionError(
                    "Candidate `prepare_experiment_retry` failed to archive attempt."
                )

            write_private_text(candidate_dir / "artifacts" / "micro.json", '{"latency_us": 28.4}\n')
            write_private_text(
                candidate_dir / "experiment_report.json", '{"exploration_id": "1"}\n'
            )
            write_private_text(candidate_dir / "experiment_report.md", "Stage 1 narrative.\n")
            pool.update(
                candidate_id,
                status="exploring",
                experiment_commands=["python bench_qkv_rope.py --shapes 4096,32768"],
                estimated_seconds=60,
                experiment_duration_seconds=42,
                experiment_result="Standalone kernel benchmark 1.32x faster.",
                experiment_summary="28.4 us (42s check)",
                measurements=[
                    ExperimentMetricResult(
                        condition="qkv-rope-kernel",
                        metric="kernel latency",
                        unit="us",
                        direction="lower",
                        status="reference",
                        value=28.4,
                        evidence="artifacts/micro.json",
                    )
                ],
            )
            promoted_stage1 = pool.advance_experiment_stage(candidate_id)
            if (
                promoted_stage1.prior_stage_durations != [42]
                or promoted_stage1.experiment_commands
                or promoted_stage1.estimated_seconds is not None
                or not (candidate_dir / "experiment_report.stage-1-42s.json").is_file()
                or not (candidate_dir / "experiment_report.stage-1-42s.md").is_file()
            ):
                raise AssertionError(
                    "`advance_experiment_stage` did not archive 42s exploratory stage."
                )

            # Stage 2 exploratory slice (`180s` estimate) -> archive a second stage before full run.
            write_private_text(
                candidate_dir / "experiment_report.json", '{"exploration_id": "1"}\n'
            )
            write_private_text(candidate_dir / "experiment_report.md", "Stage 2 narrative.\n")
            pool.update(
                candidate_id,
                status="exploring",
                experiment_spec="Evaluate single-concurrency c=16 slice.",
                experiment_commands=["agentx profile --concurrency 16 --benchmark-duration 60"],
                estimated_seconds=180,
                experiment_result="Single-concurrency c=16 slice +22% throughput.",
                experiment_summary="+22% on c=16 slice",
            )
            promoted = pool.advance_experiment_stage(candidate_id)
            if (
                promoted.prior_stage_durations != [42, 180]
                or not (candidate_dir / "experiment_report.stage-2-180s.json").is_file()
                or not (candidate_dir / "experiment_report.stage-2-180s.md").is_file()
            ):
                raise AssertionError(
                    "`advance_experiment_stage` did not support multi-stage progression."
                )
            pool.update(
                candidate_id,
                status="experimenting",
                experiment_spec="Evaluate full c=1 and c=16 AgentX workload against baseline #0.",
                estimated_seconds=480,
                workgroup_name="explorers",
                explorer_name="explorer-1",
                checker_name="checker-1",
                experimenter_name="experimenter-1",
            )
            write_private_text(
                self.runtime_directory / "agent_states.json",
                json.dumps(
                    {
                        "members": [
                            {
                                "workgroup": "global",
                                "agent": "coordinator",
                                "role": "Coordinator",
                                "state": "sleeping",
                                "step": None,
                                "model": "gemini-4-neon",
                                "effort": "xhigh",
                            },
                            {
                                "workgroup": "explorers",
                                "agent": "explorer-1",
                                "role": "Explorer",
                                "state": "sleeping",
                                "step": None,
                                "model": "claude-opus-5-5",
                                "effort": "high",
                            },
                            {
                                "workgroup": "checkers",
                                "agent": "checker-1",
                                "role": "Checker",
                                "state": "sleeping",
                                "step": None,
                                "model": "gemini-4-neon",
                                "effort": "xhigh",
                            },
                            {
                                "workgroup": "experimenters",
                                "agent": "experimenter-1",
                                "role": "Experimenter",
                                "state": "ready",
                                "step": None,
                                "model": "gpt-5.4",
                                "effort": "xhigh",
                            },
                        ]
                    }
                )
                + "\n",
            )

            # Verify exploratory-published orthogonal `mature` branch alongside `#1`.
            sibling_id = pool.add(
                ExplorationItem(
                    name="Batch Coalescer",
                    description="Coalesce small requests before dispatch",
                    parent_exploration_ids=[baseline_id],
                    estimated_seconds=120,
                    experiment_duration_seconds=95,
                    status="mature",
                    measurements=[
                        ExperimentMetricResult(
                            condition="stress-c32",
                            metric="p99 latency",
                            unit="ms",
                            direction="lower",
                            status="reference",
                            value=150.0,
                            evidence="artifacts/probe.json",
                        )
                    ],
                ),
                task_revision_number=1,
            )
            write_private_text(
                pool.item_directory(sibling_id, "Batch Coalescer") / "artifacts" / "probe.json",
                '{"p99_latency_ms": 150.0}\n',
            )

            knowledge_base = KnowledgeBase(self.session_directory)
            from forersi.agent_runtimes.codex.threads import CodexThread
            from forersi.workflow_runtimes.base_agent import AgentState, BaseAgent
            from forersi.workflow_runtimes.workgroup import Workgroup

            class TeamProbeAgent(BaseAgent):
                role_name = "Explorer"

                def __init__(
                    self,
                    agent_name: str,
                    workgroup: Workgroup,
                    agent_config: AgentConfig,
                    *,
                    workflow: BaseWorkflow,
                    role_override: str = "Explorer",
                    node_ids: tuple[str, ...] = (),
                    extra_tools: tuple[object, ...] = (),
                ) -> None:
                    self.role_name = role_override  # type: ignore[misc]
                    self.bound_node_ids = node_ids
                    super().__init__(
                        agent_name,
                        workgroup,
                        agent_config,
                        workflow=workflow,
                        tools=extra_tools,  # type: ignore[arg-type]
                    )

                def active_usage_node_ids(self) -> tuple[str, ...]:
                    return self.bound_node_ids

            wg_expl = await self.workgroups.create(
                workspace_id=workspace_id, workgroup_name="explorers"
            )
            wg_chk = await self.workgroups.create(
                workspace_id=workspace_id, workgroup_name="checkers"
            )
            wg_exp = await self.workgroups.create(
                workspace_id=workspace_id, workgroup_name="experimenters"
            )
            agy_uuid = "11111111-2222-3333-4444-555555555555"
            claude_uuid = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
            codex_uuid = "01960000-0000-7000-8000-000000000001"
            e2e_agent = TeamProbeAgent(
                "explorer-1",
                wg_expl,
                AgentConfig(harness="agy", model="gemini-3.1-pro"),
                workflow=self,
                node_ids=(candidate_id,),
                extra_tools=(
                    register_agent_tool(
                        record_candidate_report, pool=pool, baseline_evidence=str(baseline_file)
                    ),
                    register_agent_tool(stop_workflow, workflow=self),
                    register_agent_tool(resume_workflow, workflow=self),
                ),
            )
            e2e_agent.state = AgentState.RUNNING
            e2e_agent.active_step_name = "exploration"
            agy_id_file = e2e_agent.agent_runtime.get_agent_file_path(".id")
            write_private_text(agy_id_file, agy_uuid + "\n")

            checker_peer = TeamProbeAgent(
                "checker-1",
                wg_chk,
                AgentConfig(harness="claude", model="claude-opus-4-6"),
                workflow=self,
                role_override="Checker",
            )
            checker_peer.state = AgentState.SLEEPING
            claude_session_file = checker_peer.agent_runtime.get_agent_file_path(".session")
            write_private_text(
                claude_session_file,
                json.dumps({"id": claude_uuid, "native_profile": str(self.runtime_directory)})
                + "\n",
            )

            exp_peer = TeamProbeAgent(
                "experimenter-1",
                wg_exp,
                AgentConfig(harness="codex", model="gpt-5.4"),
                workflow=self,
                role_override="Experimenter",
                node_ids=(sibling_id,),
            )
            exp_peer.state = AgentState.RUNNING
            exp_peer.active_step_name = "run_experiment"
            exp_peer.agent_runtime.thread = CodexThread(  # type: ignore[attr-defined]
                id=codex_uuid,
                rollout=self.runtime_directory / "rollout.jsonl",
                home=self.runtime_directory,
                sqlite_home=self.runtime_directory,
                log_dir=None,
            )

            retired_peer = TeamProbeAgent(
                "explorer-2",
                wg_expl,
                AgentConfig(harness="pi", model="gpt-5.4"),
                workflow=self,
            )
            retired_peer.state = AgentState.RETIRED
            pi_session_file = retired_peer.agent_runtime.get_agent_file_path("") / "session.jsonl"
            write_private_text(pi_session_file, '{"type":"session","id":"pi-1"}\n')

            wg_expl.agents.update(
                {
                    "explorer-1": e2e_agent,
                    "explorer-2": retired_peer,
                }
            )
            wg_chk.agents["checker-1"] = checker_peer
            wg_exp.agents["experimenter-1"] = exp_peer
            states_path = self.runtime_directory / "agent_states.json"
            prior_states_text = states_path.read_text(encoding="utf-8")
            self.publish_agent_states()
            saved_states = json.loads(states_path.read_text(encoding="utf-8"))["members"]
            state_ids = {
                f"{row['workgroup']}/{row['agent']}": (
                    row.get("harness"),
                    row.get("native_session_id"),
                )
                for row in saved_states
            }
            state_tps = {
                f"{row['workgroup']}/{row['agent']}": row.get("transcript_path")
                for row in saved_states
            }
            if (
                state_ids.get("explorers/explorer-1") != ("agy", agy_uuid)
                or state_ids.get("checkers/checker-1") != ("claude", claude_uuid)
                or state_ids.get("experimenters/experimenter-1") != ("codex", codex_uuid)
                or state_ids.get("explorers/explorer-2") != ("pi", "pi-1")
                or state_tps.get("explorers/explorer-2") != str(pi_session_file)
            ):
                raise AssertionError(
                    f"Unexpected `agent_states.json` session IDs/transcripts: {state_ids} / {state_tps}"
                )

            mcp_server = e2e_agent.agent_runtime.tool_mcp
            address_file = self.runtime_directory / "e2e-agent.mcp-url"
            mcp_url = await self.tool_mcp_host.publish(mcp_server, address_file=address_file)
            try:
                import httpx2

                try:
                    async with httpx2.AsyncClient(trust_env=False) as http_client:
                        response = await http_client.post(
                            mcp_url.removesuffix("/mcp") + "/status",
                            json={
                                "conversation_id": agy_uuid,
                                "agent_state": "idle",
                                "model": "gemini-4-argon",
                                "effort": "medium",
                            },
                        )
                        response.raise_for_status()
                    models = {
                        row["agent"]: (row["model"], row["effort"])
                        for row in json.loads(states_path.read_text(encoding="utf-8"))["members"]
                    }
                    if (
                        models["explorer-1"] != ("gemini-4-argon", "medium")
                        or models["checker-1"] != ("claude-opus-4-6", None)
                        or e2e_agent.agent_runtime.agent_config.model != "gemini-3.1-pro"
                    ):
                        raise AssertionError(
                            f"Native model selection changed the wrong member or allocation: {models}"
                        )
                finally:
                    write_private_text(states_path, prior_states_text)
                stdio_script = terminal_executable().parent / "tool_stdio.py"
                params = StdioServerParameters(
                    command=sys.executable,
                    args=["-I", "-S", str(stdio_script), str(address_file)],
                )
                async with (
                    stdio_client(params) as (read_stream, write_stream),
                    ClientSession(read_stream, write_stream) as client,
                ):
                    await client.initialize()
                    if self.tool_mcp_host.has_listed_tools(mcp_server):
                        raise AssertionError("`has_listed_tools` fired before `tools/list`.")
                    listed = await client.list_tools()
                    await self.tool_mcp_host.wait_for_tools_listed(mcp_server, timeout=1.0)
                    exposed_names = {tool.name for tool in listed.tools}
                    if not {"record_candidate_report", "list_team_members"}.issubset(exposed_names):
                        raise AssertionError(
                            f"`tools/list` missing expected tools: {exposed_names}"
                        )
                    team_active = await client.call_tool("list_team_members", {})
                    team_filtered = await client.call_tool(
                        "list_team_members", {"node_id": sibling_id, "limit": 1}
                    )
                    team_paged = await client.call_tool("list_team_members", {"limit": 2})
                    team_all = await client.call_tool(
                        "list_team_members", {"include_retired": True}
                    )
                    if (
                        team_active.is_error
                        or team_filtered.is_error
                        or team_paged.is_error
                        or team_all.is_error
                    ):
                        raise AssertionError("`list_team_members` MCP call failed.")
                    active_payload = json.loads(team_active.content[0].text)  # type: ignore[union-attr]
                    filtered_payload = json.loads(team_filtered.content[0].text)  # type: ignore[union-attr]
                    paged_payload = json.loads(team_paged.content[0].text)  # type: ignore[union-attr]
                    active_rows = active_payload["members"]
                    all_rows = json.loads(team_all.content[0].text)["members"]  # type: ignore[union-attr]
                    by_member = {row["member"]: row for row in active_rows}
                    all_by_member = {row["member"]: row for row in all_rows}
                    if (
                        len(active_rows) != 3
                        or active_payload["total_matching"] != 3
                        or active_payload["truncated"] is not False
                        or len(all_rows) != 4
                        or [r["member"] for r in filtered_payload["members"]]
                        != ["experimenters/experimenter-1"]
                        or paged_payload["total_matching"] != 3
                        or paged_payload["truncated"] is not True
                        or len(paged_payload["members"]) != 2
                        or by_member["explorers/explorer-1"]["is_self"] is not True
                        or by_member["explorers/explorer-1"]["active_node_ids"] != [candidate_id]
                        or by_member["explorers/explorer-1"]["native_session_id"] != agy_uuid
                        or by_member["checkers/checker-1"]["is_self"] is not False
                        or by_member["checkers/checker-1"]["native_session_id"] != claude_uuid
                        or by_member["experimenters/experimenter-1"]["active_step"]
                        != "run_experiment"
                        or by_member["experimenters/experimenter-1"]["native_session_id"]
                        != codex_uuid
                        or all_by_member["explorers/explorer-2"]["native_session_id"] != "pi-1"
                        or all_by_member["explorers/explorer-2"]["transcript_path"]
                        != str(pi_session_file.resolve())
                    ):
                        raise AssertionError(
                            f"Unexpected `list_team_members` payload: {active_rows}"
                        )
                    candidate_dir = pool.item_directory(candidate_id, "Fused QKV Rope")
                    write_private_text(
                        candidate_dir / "artifacts" / "metrics.json",
                        '{"output_throughput": 1250.0}\n',
                    )
                    rejected = await client.call_tool(
                        "record_candidate_report",
                        {
                            "exploration_id": candidate_id,
                            "value": 1250.0,
                            "evidence_relpath": "artifacts/missing.json",
                        },
                    )
                    if not rejected.is_error or pool.get(candidate_id).status != "experimenting":
                        raise AssertionError("Invalid MCP report did not roll back cleanly.")
                    accepted = await client.call_tool(
                        "record_candidate_report",
                        {
                            "exploration_id": candidate_id,
                            "value": 1250.0,
                            "evidence_relpath": "artifacts/metrics.json",
                        },
                    )
                    if accepted.is_error:
                        raise AssertionError(f"Valid MCP submission failed: {accepted.content}")

                    # Verify `KnowledgeBase` rejects log-style names & brief motivations cleanly,
                    # then indexes both English `knowledge` (with fenced `#` comments) and Chinese Watchdog
                    # `meta-knowledge` entries edited directly on disk without sidecar files.
                    bad_slug_file = (
                        knowledge_base.kind_directory("knowledge") / "kernel-design" / "item-1.md"
                    )
                    write_private_text(bad_slug_file, "# Stub\n")
                    bad_slug_rejected = False
                    try:
                        knowledge_base.record(
                            "knowledge",
                            "kernel-design/item-1.md",
                            "Chronological log slug must be rejected.",
                        )
                    except ValueError:
                        bad_slug_rejected = True
                    bad_slug_file.unlink(missing_ok=True)
                    kb_entry_file = (
                        knowledge_base.kind_directory("knowledge")
                        / "kernel-design"
                        / "fused-qkv-rope-register-bound.md"
                    )
                    write_private_text(
                        kb_entry_file,
                        "# Fusing QKV Projection and RoPE Cuts HBM Round-Trips Below 64 Registers\n\n"
                        "Fusing QKV projection with rotary position embedding eliminates an intermediate HBM "
                        "write-read pass at 256K context, verified by full AgentX c=16 evaluation (+25% throughput).\n\n"
                        "## Motivation\n\nToo short.\n\n"
                        "## Principles and Analysis\n\nBody.\n\n"
                        "## Method\n\nBody.\n\n"
                        "## Results and Boundaries\n\nBody.\n\n"
                        "## References\n\nSee explorations/1-Fused QKV Rope/record.md.\n",
                    )
                    shallow_rejected = False
                    try:
                        knowledge_base.record(
                            "knowledge",
                            "kernel-design/fused-qkv-rope-register-bound.md",
                            "Fusing QKV and RoPE removes intermediate HBM traffic.",
                        )
                    except ValueError:
                        shallow_rejected = True
                    kb_entry_file.unlink(missing_ok=True)
                    if (
                        not bad_slug_rejected
                        or not shallow_rejected
                        or knowledge_base.list_session("knowledge")
                    ):
                        raise AssertionError(
                            "Expected `KnowledgeBase.record` to reject log slugs and brief Motivation."
                        )

                    write_private_text(
                        kb_entry_file,
                        "<!--\nSPDX-License-Identifier: Apache-2.0\n-->\n\n"
                        "# Fusing QKV Projection and RoPE Cuts HBM Round-Trips Below 64 Registers\n\n"
                        "Fusing QKV projection with rotary position embedding eliminates an intermediate HBM "
                        "write-read pass during 256K-context decoding, delivering a verified +25% output "
                        "throughput gain at concurrency 16 while keeping per-thread register usage under 64.\n\n"
                        "## Motivation\n\n"
                        "In 256K-context decoding at concurrency 16, separate QKV projection and RoPE kernels "
                        "materialize the full query-key tensor to HBM only to reload it microseconds later, "
                        "accounting for 29% of per-token latency in profiler traces. Naive fusion attempts that "
                        "preload full rotary tables per thread spill past 96 registers and halve SM occupancy, "
                        "erasing the memory-bandwidth savings.\n\n"
                        "## Principles and Analysis\n\n"
                        "Keeping head pairs in registers across the linear epilogue saves `2 * B * H * D * 2` "
                        "bytes of HBM traffic per layer as long as register pressure stays below the 64-register "
                        "occupancy cliff.\n\n"
                        "## Method\n\n"
                        "Apply rotary cos/sin in the GEMM epilogue before writing paged KV slots:\n\n"
                        "```python\n"
                        "# Epilogue comment with # and ## markers inside fenced code\n"
                        "## Verify fenced comments never split Markdown headings\n"
                        "q_rot = apply_rope_in_registers(acc_q, cos, sin)\n"
                        "```\n\n"
                        "## Results and Boundaries\n\n"
                        "Full `valid` evaluation on `agentx-256k-c16` improved output throughput from 1000.0 "
                        "to 1250.0 tok/s (+25%). Above head dimension 256 in FP32 accumulation, register spills "
                        "reappear and require split-epilogue staging.\n\n"
                        "## References\n\n"
                        "Verified in `../../explorations/1-Fused QKV Rope/record.md`.\n",
                    )
                    kb_assets_dir = kb_entry_file.with_suffix("")
                    write_private_text(
                        kb_assets_dir / "fused_qkv_rope.cu",
                        "__global__ void fused_qkv_rope_kernel() {}\n",
                    )
                    (kb_assets_dir / "lut.bin").write_bytes(b"\x00\x01\x02\x03")
                    write_private_text(
                        kb_assets_dir / "tools" / "bench_qkv.py",
                        "def run_qkv_bench() -> bool:\n    return True\n",
                    )
                    write_private_text(
                        knowledge_base.session_index_path("knowledge"),
                        "# Knowledge Index\n\n"
                        "## Kernel Design\n\n"
                        "- [Fusing QKV Projection and RoPE Cuts HBM Round-Trips Below 64 Registers]"
                        "(kernel-design/fused-qkv-rope-register-bound.md): "
                        "Epilogue QKV+RoPE fusion removes intermediate HBM traffic (+25% c=16 throughput) when registers stay <= 64.\n",
                    )
                    indexed_domain = knowledge_base.list_session("knowledge")
                    if len(indexed_domain) != 1 or [
                        p.relative_to(kb_assets_dir.resolve()).as_posix()
                        for p in indexed_domain[0].list_asset_files()
                    ] != [
                        "fused_qkv_rope.cu",
                        "lut.bin",
                        "tools/bench_qkv.py",
                    ]:
                        raise AssertionError(
                            f"Expected direct on-disk `knowledge` entry and companion assets, got {indexed_domain!r}"
                        )

                    meta_entry_file = (
                        knowledge_base.kind_directory("meta-knowledge")
                        / "evaluation"
                        / "warm-server-cache-flush.md"
                    )
                    write_private_text(
                        meta_entry_file,
                        "# 跨并发顺序评测时复用常驻热服务并显式清空请求缓存\n\n"
                        "对同一候选版本连续评测多个并发档位时，保持已加载的模型服务进程常驻并在档位切换间调用缓存重置接口，"
                        "既能省去每次数分钟的模型与图重捕获冷启动，又能避免前缀缓存残留污染吞吐与延迟结论。\n\n"
                        "## 动机\n\n"
                        "在大模型长上下文评测中，单次拉起服务加载权重与捕获各档 CUDA Graph 往往需要 3 到 5 分钟，而实际稳态测量窗口只有 60 到 90 秒。"
                        "如果 Experimenter 每测一个并发档位都重启进程，70% 以上的 GPU 租约时间都消耗在重复冷启动上，导致探索分支长时间排队等待；"
                        "反过来，如果直接在同一进程上连跑多轮却不清理基数树前缀缓存，后一轮请求会命中前一轮留下的 KV 缓存，测出虚高的假吞吐。\n\n"
                        "## 原理与判断\n\n"
                        "权重驻留与编译图属于跨工况不变状态，而请求队列与 KV 前缀缓存属于单轮可变状态。只要候选二进制与启动参数未变，"
                        "重置可变缓存即可在几十毫秒内恢复与冷启动等价的干净稳态基线。\n\n"
                        "## 具体做法\n\n"
                        "1. 同一候选需要测量多个并发或输入分布时，只启动一次服务并等待预热就绪。\n"
                        "2. 每个工况开始前调用 `/flush_cache`（或框架等价状态重置接口）并确认活跃请求归零后再计时。\n\n"
                        "## 边界与例外\n\n"
                        "当待比较的两个工况本身需要修改服务启动期静态参数（如张量并行度、显存池比例或量化格式），或者前一轮触发了设备端异常时，"
                        "必须完整重启进程，不可强行复用旧实例。\n\n"
                        "## 实例与参考\n\n"
                        "见本会话巡查报告 `../../watchdog/watchdog-1-review-1.md` 与探索项 `#1` 的实验执行记录。\n",
                    )
                    write_private_text(
                        knowledge_base.session_index_path("meta-knowledge"),
                        "# 元知识索引\n\n"
                        "## 实验评测与保真\n\n"
                        "- [跨并发顺序评测时复用常驻热服务并显式清空请求缓存]"
                        "(evaluation/warm-server-cache-flush.md)："
                        "同一候选跨工况评测复用热服务并在轮次间调用 /flush_cache，兼顾周转速度与基线公平。\n",
                    )

                    validated_tree = validate_knowledge_tree(
                        knowledge_base.directory, source="session"
                    )
                    resolved_kb_assets = kb_assets_dir.resolve()
                    if (
                        len(validated_tree["knowledge"]) != 1
                        or len(validated_tree["meta-knowledge"]) != 1
                        or tuple(
                            p.relative_to(resolved_kb_assets).as_posix()
                            for p in validated_tree["knowledge"][0].list_asset_files()
                        )
                        != ("fused_qkv_rope.cu", "lut.bin", "tools/bench_qkv.py")
                    ):
                        raise AssertionError(
                            f"Unexpected validated session knowledge tree: {validated_tree}"
                        )
                    orphan_assets_dir = (
                        knowledge_base.kind_directory("knowledge")
                        / "kernel-design"
                        / "orphan-assets"
                    )
                    write_private_text(orphan_assets_dir / "helper.sh", "#!/bin/sh\necho ok\n")
                    try:
                        validate_knowledge_tree(knowledge_base.directory, source="session")
                    except ValueError:
                        pass
                    else:
                        raise AssertionError(
                            "Expected `validate_knowledge_tree` to reject orphan companion directory."
                        )
                    finally:
                        shutil.rmtree(orphan_assets_dir, ignore_errors=True)

                    from forersi.workflows.task.default.reference_adoption import (
                        import_reference_knowledge,
                    )

                    adopted_kb_dir = self.session_directory / "runtime" / "adopted-kb-check"
                    adopted_kb = KnowledgeBase(adopted_kb_dir)
                    copied_kb = import_reference_knowledge(
                        self.session_directory,
                        adopted_kb,
                    )
                    if (
                        copied_kb != 2
                        or not (
                            adopted_kb.kind_directory("knowledge")
                            / "kernel-design"
                            / "fused-qkv-rope-register-bound"
                            / "fused_qkv_rope.cu"
                        ).is_file()
                        or not (
                            adopted_kb.kind_directory("knowledge")
                            / "kernel-design"
                            / "fused-qkv-rope-register-bound"
                            / "tools"
                            / "bench_qkv.py"
                        ).is_file()
                    ):
                        raise AssertionError(
                            f"`import_reference_knowledge` did not copy companion `<slug>/` assets (copied={copied_kb})."
                        )
                    shutil.rmtree(adopted_kb_dir, ignore_errors=True)
                    orphan_file = (
                        knowledge_base.kind_directory("knowledge")
                        / "kernel-design"
                        / "unindexed-topic.md"
                    )
                    write_private_text(orphan_file, kb_entry_file.read_text(encoding="utf-8"))
                    try:
                        validate_knowledge_tree(knowledge_base.directory, source="session")
                    except ValueError:
                        pass
                    else:
                        raise AssertionError(
                            "Expected `validate_knowledge_tree` to reject unindexed orphan file."
                        )
                    finally:
                        orphan_file.unlink(missing_ok=True)

                    stopped = await client.call_tool(
                        "stop_workflow",
                        {
                            "reason": "Target speedup reached; user requested stop.",
                            "finish_task": True,
                        },
                    )
                    if stopped.is_error:
                        raise AssertionError(
                            f"Coordinator `stop_workflow` failed: {stopped.content}"
                        )

                    # `resume_workflow` while `submissions_closed` must fail without clearing `runtime/task/stop.json`.
                    resume_while_stopping = await client.call_tool("resume_workflow", {})
                    if not resume_while_stopping.is_error or self.task.recorded_stop is None:
                        raise AssertionError(
                            "Expected `resume_workflow` during shutdown to preserve `TaskStop`."
                        )

                    # Exercise per-role `max_subagents` propagation, Claude/Codex live config restart,
                    # loopback HTTP `/turn` `PreToolUse` enforcement, and parent + subagent usage accounting.
                    import httpx2

                    from forersi.agent_runtimes.antigravity.runtime import (
                        AntigravityAgentRuntime,
                    )
                    from forersi.agent_runtimes.claude_code.runtime import (
                        ClaudeCodeAgentRuntime,
                    )
                    from forersi.agent_runtimes.codex.app_server import CodexAppServer
                    from forersi.agent_runtimes.codex.runtime import CodexAgentRuntime
                    from forersi.agent_runtimes.usage import collect_session_usage

                    agy_live = e2e_agent.agent_runtime
                    claude_live = checker_peer.agent_runtime
                    codex_live = exp_peer.agent_runtime
                    assert isinstance(agy_live, AntigravityAgentRuntime)
                    assert isinstance(claude_live, ClaudeCodeAgentRuntime)
                    assert isinstance(codex_live, CodexAgentRuntime)
                    claude_live.active_input_stream = object()
                    codex_live.app_server = CodexAppServer(
                        on_activity=lambda _a: None, on_prompt_accepted=lambda: None
                    )
                    self.agent_scheduler.active_agents[e2e_agent] = (  # type: ignore[assignment]
                        SampleExplorer,
                        ("antigravity", "gemini-3.1-pro", "high"),
                    )
                    self.agent_scheduler.active_agents[checker_peer] = (  # type: ignore[assignment]
                        SampleChecker,
                        ("claude", "claude-opus-4-6", "high"),
                    )
                    self.agent_scheduler.active_agents[exp_peer] = (  # type: ignore[assignment]
                        SampleExplorer,
                        ("codex", "gpt-5.4", "high"),
                    )
                    try:
                        async with self.agent_scheduler.role_quota_update(
                            {
                                "Explorer": [
                                    AgentAllocation(
                                        harness="agy",
                                        model="gemini-3.1-pro",
                                        effort="high",
                                        quota=1,
                                        max_subagents=2,
                                    ),
                                    AgentAllocation(
                                        harness="codex",
                                        model="gpt-5.4",
                                        effort="high",
                                        quota=1,
                                        max_subagents=1,
                                    ),
                                ],
                                "Checker": [
                                    AgentAllocation(
                                        harness="claude",
                                        model="claude-opus-4-6",
                                        effort="high",
                                        quota=1,
                                        max_subagents=0,
                                    ),
                                ],
                            }
                        ):
                            pass
                        nested_prompt = agy_live.effective_system_prompt(
                            agy_live.effective_system_prompt("Explorer role.")
                        )
                        if (
                            agy_live.agent_config.max_subagents != 2
                            or (nested_prompt or "").count("Subagent policy:") != 1
                            or not claude_live.config_restart_pending
                            or await claude_live.is_healthy()
                            or not codex_live.config_restart_pending
                            or await codex_live.is_healthy()
                        ):
                            raise AssertionError(
                                "`role_quota_update` did not schedule Claude/Codex config refresh on cap change."
                            )
                        claude_cmd = claude_live.build_launch_command(
                            Path("/usr/bin/claude"),
                            system_prompt=claude_live.effective_system_prompt("Checker role."),
                        )
                        if claude_live.config_restart_pending or not any(
                            arg.startswith("--disallowedTools=")
                            and "Task" in arg
                            and "Agent" in arg
                            for arg in claude_cmd
                        ):
                            raise AssertionError(
                                f"Expected `max_subagents=0` rebuild to disallow Task,Agent: {claude_cmd}"
                            )
                        if (
                            agy_live.agent_config.context_window_tokens != 500_000
                            or agy_live.agent_config.auto_compact_percent != 80
                        ):
                            raise AssertionError(
                                f"Expected 500K/80% default context policy, got {agy_live.agent_config!r}"
                            )
                        from forersi.agent_runtimes.claude_code.context_window import (
                            upgrade_claude_1m_variant,
                        )

                        if (
                            upgrade_claude_1m_variant(
                                "claude-opus-4-6",
                                target=500_000,
                                effective_env={"ANTHROPIC_API_KEY": "sk-test"},
                                oauth_account={},
                            )
                            != "claude-opus-4-6[1m]"
                        ):
                            raise AssertionError(
                                "Expected 500K target (>200K) to activate `[1m]` on entitled Claude models."
                            )
                        if codex_live.subagent_settings() != ["-c", "agents.max_threads=1"]:
                            raise AssertionError(
                                f"Unexpected Codex `max_subagents=1` flags: {codex_live.subagent_settings()}"
                            )
                        codex_live.agent_config.max_subagents = 0
                        if "features.multi_agent=false" not in codex_live.subagent_settings():
                            raise AssertionError(
                                f"Unexpected Codex `max_subagents=0` flags: {codex_live.subagent_settings()}"
                            )
                    finally:
                        for temp_member in (e2e_agent, checker_peer, exp_peer):
                            self.agent_scheduler.active_agents.pop(temp_member, None)
                        claude_live.active_input_stream = None
                        codex_live.app_server = None

                    agy_store = Path.home() / ".gemini" / "antigravity-cli"
                    sub1_id = "33333333-4444-5555-6666-777777777777"
                    sub2_id = "44444444-5555-6666-7777-888888888888"
                    peer_agy_id = "55555555-6666-7777-8888-999999999999"
                    parent_tp = (
                        agy_store
                        / "brain"
                        / agy_uuid
                        / ".system_generated"
                        / "logs"
                        / "transcript.jsonl"
                    )
                    peer_tp = (
                        agy_store
                        / "brain"
                        / peer_agy_id
                        / ".system_generated"
                        / "logs"
                        / "transcript.jsonl"
                    )
                    sub1_tp = (
                        agy_store
                        / "brain"
                        / sub1_id
                        / ".system_generated"
                        / "logs"
                        / "transcript.jsonl"
                    )
                    sub2_tp = (
                        agy_store
                        / "brain"
                        / sub2_id
                        / ".system_generated"
                        / "logs"
                        / "transcript.jsonl"
                    )
                    peer_agy_file = AntigravityAgentRuntime.member_file_path(
                        self.session_directory, "explorers", "explorer-3", ".id"
                    )
                    claude_member_stem = claude_live.get_agent_file_path("").stem
                    claude_proj_dir = (
                        self.session_directory
                        / "runtime"
                        / "harnesses"
                        / "claude"
                        / "projects"
                        / "agents"
                        / claude_member_stem
                    )
                    try:
                        write_private_text(peer_agy_file, peer_agy_id + "\n")
                        write_private_text(
                            parent_tp,
                            json.dumps(
                                {
                                    "step_index": 1,
                                    "type": "PLANNER_RESPONSE",
                                    "created_at": "2026-12-03T07:00:00Z",
                                    "model": "gpt-5.4",
                                    "input_tokens": 2000,
                                    "output_tokens": 300,
                                }
                            )
                            + "\n",
                        )
                        write_private_text(
                            peer_tp,
                            json.dumps(
                                {
                                    "step_index": 1,
                                    "type": "PLANNER_RESPONSE",
                                    "created_at": "2026-12-03T07:00:00Z",
                                    "model": "gpt-5.4",
                                    "input_tokens": 3000,
                                    "output_tokens": 400,
                                }
                            )
                            + "\n",
                        )
                        turn_url = (
                            address_file.read_text(encoding="utf-8").strip().removesuffix("/mcp")
                            + "/turn"
                        )
                        async with httpx2.AsyncClient(trust_env=False) as http_client:
                            await http_client.post(
                                turn_url, json={"hookEventName": "PreInvocation"}
                            )
                            decisions = [
                                (
                                    await http_client.post(
                                        turn_url,
                                        json={
                                            "hookEventName": "PreToolUse",
                                            "toolCall": {"name": "invoke_subagent"},
                                        },
                                    )
                                ).json()["decision"]
                                for _ in range(3)
                            ]
                            if decisions != ["allow", "allow", "deny"]:
                                raise AssertionError(
                                    f"Unexpected parallel subagent decisions: {decisions}"
                                )
                            with parent_tp.open("a", encoding="utf-8") as handle:
                                for sid in (sub1_id, sub2_id):
                                    handle.write(
                                        json.dumps(
                                            {
                                                "step_index": 2,
                                                "type": "GENERIC",
                                                "created_at": "2026-12-03T07:00:01Z",
                                                "content": f'Created the following subagent:\n{{\n  "conversationId": "{sid}"\n}}',
                                            }
                                        )
                                        + "\n"
                                    )
                                handle.write(
                                    json.dumps(
                                        {
                                            "step_index": 3,
                                            "type": "SYSTEM_MESSAGE",
                                            "created_at": "2026-12-03T07:00:10Z",
                                            "content": f"[Message] sender={sub1_id} priority=MESSAGE_PRIORITY_HIGH content=done",
                                        }
                                    )
                                    + "\n"
                                )
                            after_wakeup = (
                                await http_client.post(
                                    turn_url,
                                    json={
                                        "hookEventName": "PreToolUse",
                                        "toolCall": {"name": "invoke_subagent"},
                                    },
                                )
                            ).json()["decision"]
                            agy_live.agent_config.max_subagents = 0
                            zero_cap = (
                                await http_client.post(
                                    turn_url,
                                    json={
                                        "hookEventName": "PreToolUse",
                                        "toolCall": {"name": "invoke_subagent"},
                                    },
                                )
                            ).json()["decision"]
                            agy_live.agent_config.max_subagents = 1
                            agy_live.reset_subagent_session_watermark()
                            after_watermark = (
                                await http_client.post(
                                    turn_url,
                                    json={
                                        "hookEventName": "PreToolUse",
                                        "toolCall": {"name": "invoke_subagent"},
                                    },
                                )
                            ).json()["decision"]
                            if (after_wakeup, zero_cap, after_watermark) != (
                                "allow",
                                "deny",
                                "allow",
                            ):
                                raise AssertionError(
                                    "Unexpected post-wakeup / zero-cap / watermark subagent decisions."
                                )

                        for sub_tp_path, sub_in, sub_out in (
                            (sub1_tp, 4000, 600),
                            (sub2_tp, 5000, 700),
                        ):
                            write_private_text(
                                sub_tp_path,
                                json.dumps(
                                    {
                                        "step_index": 1,
                                        "type": "PLANNER_RESPONSE",
                                        "created_at": "2026-12-03T07:00:02Z",
                                        "model": "gpt-5.4",
                                        "input_tokens": sub_in,
                                        "output_tokens": sub_out,
                                    }
                                )
                                + "\n",
                            )
                        claude_active_cid = claude_live.conversation_id or claude_uuid
                        write_private_text(
                            claude_proj_dir / f"{claude_active_cid}.jsonl",
                            json.dumps(
                                {
                                    "type": "assistant",
                                    "message": {
                                        "id": "msg-parent-1",
                                        "model": "claude-opus-4-6",
                                        "usage": {"input_tokens": 1000, "output_tokens": 200},
                                    },
                                }
                            )
                            + "\n",
                        )
                        write_private_text(
                            claude_proj_dir / claude_active_cid / "subagents" / "agent-sub1.jsonl",
                            json.dumps(
                                {
                                    "type": "assistant",
                                    "message": {
                                        "id": "msg-sub-1",
                                        "model": "claude-opus-4-6",
                                        "usage": {"input_tokens": 3000, "output_tokens": 500},
                                    },
                                }
                            )
                            + "\n",
                        )
                        folded_usage = collect_session_usage(
                            self.session_directory, role_names=self.agent_roles.keys()
                        )
                        tokens_by_member = {
                            f"{m.agent}/{m.harness}": m.usage.total_tokens
                            for m in folded_usage.members
                        }
                        if (
                            tokens_by_member.get("explorer-1/agy") != (2300 + 4600 + 5700)
                            or tokens_by_member.get("explorer-3/agy") != 3400
                            or tokens_by_member.get("checker-1/claude") != (1200 + 3500)
                        ):
                            raise AssertionError(
                                f"Expected parent + subagent tokens folded into members, got {tokens_by_member}"
                            )
                    finally:
                        peer_agy_file.unlink(missing_ok=True)
                        claude_live.get_agent_file_path(".instructions.md").unlink(missing_ok=True)
                        shutil.rmtree(claude_proj_dir, ignore_errors=True)
                        for cleanup_cid in (agy_uuid, peer_agy_id, sub1_id, sub2_id):
                            shutil.rmtree(agy_store / "brain" / cleanup_cid, ignore_errors=True)

                    # Attach a descendant `agy` subagent to `watchdog-3` (`...0003`) so `forersi delete`
                    # verifies descendant subagent cleanup end-to-end without affecting token totals.
                    wd_parent_tp = (
                        agy_store
                        / "brain"
                        / "00000000-0000-0000-0000-000000000003"
                        / ".system_generated"
                        / "logs"
                        / "transcript.jsonl"
                    )
                    descendant_sub_id = "00000000-0000-0000-0000-000000000099"
                    write_private_text(
                        wd_parent_tp,
                        json.dumps(
                            {
                                "step_index": 1,
                                "type": "GENERIC",
                                "content": f'Created the following subagent:\n{{\n  "conversationId": "{descendant_sub_id}"\n}}',
                            }
                        )
                        + "\n",
                    )
                    write_private_text(
                        agy_store / "conversations" / f"{descendant_sub_id}.pb", "pb"
                    )
                    write_private_text(
                        agy_store / "conversations" / f"{descendant_sub_id}.db", "db"
                    )
                    write_private_text(
                        agy_store
                        / "brain"
                        / descendant_sub_id
                        / ".system_generated"
                        / "logs"
                        / "transcript.jsonl",
                        "{}\n",
                    )
            finally:
                self.workgroups.workgroups_by_name.pop("explorers", None)
                self.workgroups.workgroups_by_name.pop("checkers", None)
                self.workgroups.workgroups_by_name.pop("experimenters", None)
                agy_id_file.unlink(missing_ok=True)
                claude_session_file.unlink(missing_ok=True)
                shutil.rmtree(pi_session_file.parent, ignore_errors=True)
                await self.tool_mcp_host.unpublish(mcp_server)

            catalog_sources = {
                row["condition"]: row["baseline_source"] for row in pool.comparison_catalog()
            }
            if catalog_sources.get("stress-c32") != "#0 (reference)":
                raise AssertionError(
                    f"Expected `#0 (reference)` fallback in catalog, got: {catalog_sources}"
                )
            from forersi.workflow_runtimes.workspace_patches import (
                archive_retired_workspace,
                reclaim_retired_workspaces,
            )

            # Seed a reusable git repository under `shared_cache.repos_dir` and link worktrees into `workspaces/`.
            cached_repo = self.shared_cache.repos_dir / "demo-engine"
            cached_repo.mkdir(parents=True, exist_ok=True)
            await asyncio.to_thread(
                subprocess.run, ["git", "-C", str(cached_repo), "init", "-q"], check=True
            )
            write_private_text(cached_repo / "impl.py", "x = 1\n")
            await asyncio.to_thread(
                subprocess.run, ["git", "-C", str(cached_repo), "add", "impl.py"], check=True
            )
            await asyncio.to_thread(
                subprocess.run,
                [
                    "git",
                    "-c",
                    "user.name=ForeRSI",
                    "-c",
                    "user.email=e2e@forersi.local",
                    "-C",
                    str(cached_repo),
                    "commit",
                    "-q",
                    "-m",
                    "init",
                ],
                check=True,
            )

            from pydantic import ValidationError

            from forersi.workflow_runtimes.exploration_pool import (
                ExplorationSubmission,
            )

            ExplorationSubmission(
                name="在单次温热服务内渐进验证投机草稿并合流预填",
                description="Natural plain-language Chinese title within 64 display cells.",
            )
            for bad_title in ("A" * 65, "超" * 33):
                try:
                    ExplorationSubmission(name=bad_title, description="Valid summary.")
                except ValidationError:
                    pass
                else:
                    raise AssertionError(
                        f"Expected `ExplorationSubmission` to reject {bad_title!r}."
                    )

            mature_checkout = workspaces_root / "2-Batch Coalescer"
            retired_checkout = workspaces_root / "3-Fused QKV + Batch Coalescer"
            await asyncio.to_thread(
                subprocess.run,
                [
                    "git",
                    "-C",
                    str(cached_repo),
                    "worktree",
                    "add",
                    "-q",
                    "--detach",
                    str(mature_checkout),
                ],
                check=True,
            )
            await asyncio.to_thread(
                subprocess.run,
                [
                    "git",
                    "-C",
                    str(cached_repo),
                    "worktree",
                    "add",
                    "-q",
                    "--detach",
                    str(retired_checkout),
                ],
                check=True,
            )
            write_private_text(retired_checkout / "impl.py", "x = 2\n")
            write_private_text(retired_checkout / ".gitignore", "*.ignored\n")
            write_private_text(retired_checkout / "scratch.ignored", "skip me\n")
            write_private_text(
                retired_checkout / "kernels" / "fused_qkv.cu",
                "__global__ void fused_qkv() {}\n",
            )
            (retired_checkout / "scripts").mkdir(parents=True, exist_ok=True)
            (retired_checkout / "scripts" / "tune_no_nl.py").write_text(
                "TILE_M = 64", encoding="utf-8"
            )
            (retired_checkout / "weights.bin").write_bytes(b"\x00\x01\x02\x03")
            pool.update(sibling_id, code_workspace_path=str(mature_checkout))
            merged_id = pool.add(
                ExplorationItem(
                    name="Fused QKV + Batch Coalescer",
                    description="Synthesize #1 and #2",
                    parent_exploration_ids=[candidate_id, sibling_id],
                    code_workspace_path=str(retired_checkout),
                    analysis_summary="Profiled GDN base kernel share (58%) before retiring prototype.",
                    status="retired",
                    measurements=[
                        ExperimentMetricResult(
                            condition="agentx-256k-c16",
                            metric="output throughput",
                            unit="tok/s",
                            direction="higher",
                            status="valid",
                            value=1200.0,
                            evidence="artifacts/gdn_profile.json",
                        ),
                        ExperimentMetricResult(
                            condition="stress-c32",
                            metric="p99 latency",
                            unit="ms",
                            direction="lower",
                            status="valid",
                            value=132.0,
                            evidence="artifacts/gdn_profile.json",
                        ),
                    ],
                ),
                task_revision_number=1,
            )
            write_private_text(
                pool.item_directory(merged_id, "Fused QKV + Batch Coalescer")
                / "artifacts"
                / "gdn_profile.json",
                '{"gdn_share_pct": 58.0}\n',
            )
            reclaimed = reclaim_retired_workspaces(
                pool, workspaces_root, shared_cache=self.shared_cache
            )
            archived_patch = (
                pool.item_directory(merged_id, "Fused QKV + Batch Coalescer") / "workspace.patch"
            )
            if (
                reclaimed != [merged_id]
                or retired_checkout.exists()
                or not mature_checkout.is_dir()
                or not archived_patch.is_file()
            ):
                raise AssertionError(
                    f"Expected retired workspace reclamation to archive workspace.patch and delete {retired_checkout}."
                )
            patch_text = archived_patch.read_text(encoding="utf-8")
            if (
                "kernels/fused_qkv.cu" not in patch_text
                or "+__global__ void fused_qkv() {}" not in patch_text
                or "+TILE_M = 64" not in patch_text
                or "scratch.ignored" in patch_text
                or "diff --git a/weights.bin" in patch_text
            ):
                raise AssertionError(
                    f"Archived workspace.patch missed untracked kernel or leaked ignored/binary content:\n{patch_text}"
                )
            replay_checkout = self.session_directory / "runtime" / "patch-replay"
            await asyncio.to_thread(
                subprocess.run,
                [
                    "git",
                    "-C",
                    str(cached_repo),
                    "worktree",
                    "add",
                    "-q",
                    "--detach",
                    str(replay_checkout),
                ],
                check=True,
            )
            try:
                await asyncio.to_thread(
                    subprocess.run,
                    ["git", "-C", str(replay_checkout), "apply", str(archived_patch)],
                    check=True,
                )
                if (
                    (replay_checkout / "impl.py").read_text(encoding="utf-8") != "x = 2\n"
                    or (replay_checkout / "kernels" / "fused_qkv.cu").read_text(encoding="utf-8")
                    != "__global__ void fused_qkv() {}\n"
                    or (replay_checkout / "scripts" / "tune_no_nl.py").read_text(encoding="utf-8")
                    != "TILE_M = 64"
                ):
                    raise AssertionError(
                        "`git apply` of archived `workspace.patch` did not restore files."
                    )
            finally:
                shutil.rmtree(replay_checkout, ignore_errors=True)
                await asyncio.to_thread(
                    subprocess.run,
                    ["git", "-C", str(cached_repo), "worktree", "prune"],
                    check=True,
                )

            plain_helper_ws = self.session_directory / "runtime" / "plain-retired-ws"
            write_private_text(plain_helper_ws / "bench_helper.py", "print('bench')\n")
            write_private_text(plain_helper_ws / "__pycache__" / "cached.txt", "skip\n")
            plain_patch = self.session_directory / "runtime" / "plain-workspace.patch"
            archive_retired_workspace(plain_helper_ws, plain_patch)
            plain_patch_text = plain_patch.read_text(encoding="utf-8")
            shutil.rmtree(plain_helper_ws, ignore_errors=True)
            plain_patch.unlink(missing_ok=True)
            if "+print('bench')" not in plain_patch_text or "__pycache__" in plain_patch_text:
                raise AssertionError(
                    f"Expected non-git retired workspace archive to capture helper script cleanly:\n{plain_patch_text}"
                )

            watchdog = WatchdogReports(self.session_directory)
            review_path = watchdog.start_review("watchdog-1", 1)
            write_private_text(review_path, "# Watchdog Review #1\n\nAll branches healthy.\n")
            watchdog.publish(review_path, review_path)

            if self.task.recorded_stop is None or self.task.recorded_stop.cause != "operator":
                raise AssertionError(f"Expected operator TaskStop, got {self.task.recorded_stop}")

            # Verify cross-harness streaming token deduplication, built-in Gemini 4 / Qwen
            # official pricing, and `pricing.toml` custom overrides.
            from forersi.agent_runtimes.usage import resolve_model_pricing
            from forersi.config import user_pricing_path

            write_private_text(
                user_pricing_path(),
                '[models."internal-coder-70b"]\ninput = 2.0\noutput = 10.0\ncache_read = 0.2\n',
            )
            for built_in_slug, expected_in in (
                ("gemini-4-neon-high", 3.0),
                ("gemini-4-carbon-high", 4.0),
                ("gemini-4-hydrogen-tiered-xhigh", 1.5),
                ("qwen3.8-27b", 0.4),
                ("internal-coder-70b", 2.0),
            ):
                resolved = resolve_model_pricing(built_in_slug)
                if resolved is None or abs(resolved.input - expected_in) > 1e-6:
                    raise AssertionError(
                        f"Expected `{built_in_slug}` input rate {expected_in}, got {resolved}"
                    )
            explorer1_turn_row = json.dumps(
                {
                    "type": "assistant",
                    "message": {
                        "id": "msg_exp1_1",
                        "role": "assistant",
                        "model": "claude-opus-5-5",
                        "usage": {
                            "input_tokens": 100_000,
                            "cache_read_input_tokens": 0,
                            "cache_creation_input_tokens": 0,
                            "output_tokens": 5_000,
                        },
                    },
                }
            )
            claude_exp1_member = claude_rt.member_file_path(
                self.session_directory, "explorers", "explorer-1", ".session"
            )
            write_private_text(
                claude_exp1_member,
                json.dumps(
                    {
                        "id": "00000000-0000-0000-0000-000000000001",
                        "native_profile": str(self.runtime_directory),
                    }
                )
                + "\n",
            )
            write_private_text(
                claude_exp1_member.parent
                / "projects"
                / "agents"
                / claude_exp1_member.stem
                / "00000000-0000-0000-0000-000000000001.jsonl",
                explorer1_turn_row + "\n",
            )
            write_private_text(
                claude_session,
                json.dumps(
                    {
                        "id": "00000000-0000-0000-0000-000000000002",
                        "native_profile": str(self.runtime_directory),
                    }
                )
                + "\n",
            )
            # Write two streaming rows sharing `msg_child_1` on `gpt-5.4` (>272K tier) to verify deduplication.
            child_turn_row = json.dumps(
                {
                    "type": "assistant",
                    "message": {
                        "id": "msg_child_1",
                        "role": "assistant",
                        "model": "gpt-5.4",
                        "usage": {
                            "input_tokens": 100_000,
                            "cache_read_input_tokens": 200_000,
                            "cache_creation_input_tokens": 0,
                            "output_tokens": 10_000,
                        },
                    },
                }
            )
            write_private_text(
                claude_session.parent
                / "projects"
                / "agents"
                / claude_session.stem
                / "00000000-0000-0000-0000-000000000002.jsonl",
                child_turn_row + "\n" + child_turn_row + "\n",
            )

            pi_rt = get_agent_runtime_class("pi")
            pi_checker_dir = pi_rt.member_file_path(self.session_directory, "checkers", "checker-1")
            write_private_text(
                pi_checker_dir / "session.jsonl",
                json.dumps(
                    {
                        "id": "pi_chk_1",
                        "message": {
                            "role": "assistant",
                            "model": "gemini-4-neon-high",
                            "usage": {
                                "input": 50_000,
                                "cacheRead": 100_000,
                                "cacheWrite": 0,
                                "output": 2_000,
                                "totalTokens": 152_000,
                            },
                        },
                    }
                )
                + "\n",
            )

            write_private_text(
                self.session_directory / "shared" / "target_profile.md",
                "# Target Model & Roofline Profile\n\n"
                "## Hardware limits\n\n"
                "Peak BF16 312 TFLOPS, HBM 1935 GB/s, ridge point 161 FLOP/Byte.\n",
            )
            write_private_text(
                self.session_directory / "shared" / "profiles" / "decode-roofline.md",
                "# Steady-State Decode Roofline\n\nGDN recurrent state achieves 78% peak HBM bandwidth at C=1.\n",
            )
            write_private_text(
                self.session_directory / "shared" / "benchmarks" / "bench_qkv.py",
                "# Standalone 1-GPU parity and Roofline microbenchmark\nprint('ok')\n",
            )

            # Record per-node usage deltas across all three cross-harness members (`claude`, `agy`, `pi`),
            # verifying multi-role accumulation on `#1` and exact multi-node split across `#2` and `#3`.
            from types import SimpleNamespace

            for wg_name, member_name, harness_name, target_nodes in (
                ("explorers", "explorer-1", "claude", (candidate_id,)),
                ("checkers", "checker-1", "pi", (candidate_id,)),
                ("explorers", "explorer-2", "claude", (sibling_id, merged_id)),
            ):
                stub_agent = SimpleNamespace(
                    workgroup=SimpleNamespace(workgroup_name=wg_name),
                    agent_name=member_name,
                    agent_runtime=SimpleNamespace(
                        harness_name=harness_name,
                        agent_config=SimpleNamespace(harness=harness_name),
                    ),
                )
                self.record_member_turn_usage(stub_agent, node_ids=target_nodes)  # type: ignore[arg-type]

            usage_summary = self.flush_usage(active_seconds=125.0, items=pool.list())
            # Expected totals:
            # - explorer-1 (claude-opus-5-5): 100K in ($0.40) + 5K out ($0.10) = 105K tok, $0.50
            # - explorer-2 (gpt-5.4 >272K tier, deduped to 1 call & seed excluded):
            #     100K in * $5/M ($0.50) + 200K cr * $0.5/M ($0.10) + 10K out * $22.5/M ($0.225) = 310K tok, $0.825
            # - checker-1 (built-in gemini-4-neon $3 / $0.15 / $15):
            #     50K in * $3/M ($0.15) + 100K cr * $0.15/M ($0.015) + 2K out * $15/M ($0.03) = 152K tok, $0.195
            # Sum: 3 calls, 567,000 tokens, $1.52 USD; experiment_seconds = 310 + (42+180+340) + 95 = 967s.
            # Per-node split: #1 = $0.695 (257K tok), #2 = $0.4125 (155K tok), #3 = $0.4125 (155K tok).
            if (
                usage_summary.total.turns != 3
                or usage_summary.total.total_tokens != 567_000
                or abs(usage_summary.total.cost_usd - 1.52) > 1e-6
                or usage_summary.unpriced_models
                or usage_summary.experiment_seconds != 967
                or set(usage_summary.by_node.keys()) != {candidate_id, sibling_id, merged_id}
                or usage_summary.by_node[candidate_id].total_tokens != 257_000
                or abs(usage_summary.by_node[candidate_id].cost_usd - 0.695) > 1e-6
                or usage_summary.by_node[sibling_id].total_tokens
                + usage_summary.by_node[merged_id].total_tokens
                != 310_000
            ):
                raise AssertionError(f"Unexpected aggregated session usage/cost: {usage_summary}")

            write_task_report(
                pool,
                "Maximize single-node output throughput under 256K context.",
                outcome=self.stop_reason,
                usage=usage_summary,
            )
            return WorkflowState.STOPPED

        def request_operator_stop(self, reason: str, *, finish_task: bool) -> str:
            if finish_task:
                stop = self.task.record_operator_stop(reason)
                self.stop_reason = stop.reason
                mode = "finished"
            else:
                self.stop_reason = f"Paused by user request: {reason.strip()}"
                mode = "paused"
            self.shutting_down = True
            self.task.close_submissions()
            self.stop_requested.set()
            return mode

    return EndToEndWorkflow


async def verify_checker_pool_and_subagents() -> None:
    """Verify default 5 subagents, balanced multi-model slots, shared CheckerPool, and `delegate_subagent` MCP."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    from forersi.config import AgentConfig, WorkflowConfig
    from forersi.reporting.frontier_brief import write_frontier_brief
    from forersi.ui.tui.work_progress.agent_team_graph import (
        AgentTeamGraph,
        build_agent_team_snapshot,
    )
    from forersi.ui.tui.work_progress.app import WorkProgressApp
    from forersi.utils.paths import write_private_text
    from forersi.workflow_runtimes.agent_scheduler import (
        AgentAllocation,
        infer_model_family,
    )
    from forersi.workflow_runtimes.exploration_pool import ExplorationItem
    from forersi.workflow_runtimes.task import (
        AgentTeam,
        ExperimentResources,
        Resource,
        TaskConstraints,
        TaskSubmission,
    )
    from forersi.workflows.sidecar.checker.agents.checker import CheckerAgent as SidecarCheckerAgent
    from forersi.workflows.sidecar.checker.agents.checker import (
        PublicationCandidateSpec,
        PublicationCheck,
        PublicationVerdict,
    )
    from forersi.workflows.sidecar.checker.agents.checker.tools import (
        commit_publication_check,
        validate_publication_check,
    )
    from forersi.workflows.sidecar.checker.agents.verifier import (
        VerificationProbeDecision,
        VerifierAgent,
    )
    from forersi.workflows.sidecar.checker.attach import (
        ensure_distinct_checker_member,
    )
    from forersi.workflows.task.default.agents.explorer.agent import ExplorerAgent
    from forersi.workflows.task.default.subflows.exploration_subflow import (
        ExplorationSubflow,
    )
    from forersi.workflows.task.default.workflow import TaskDefaultWorkflow

    if AgentConfig().max_subagents != 5:
        raise AssertionError(
            f"Expected default `AgentConfig.max_subagents == 5`, got {AgentConfig().max_subagents!r}"
        )
    if (
        infer_model_family("codex", "gpt-5.4") != "openai"
        or infer_model_family("claude", "claude-opus-4-6") != "anthropic"
        or infer_model_family("agy", "gemini-4-neon") != "google"
    ):
        raise AssertionError("Unexpected `infer_model_family` classification.")

    with tempfile.TemporaryDirectory(prefix="forersi-pool-sub-") as tmp:
        root = Path(tmp).resolve()
        sess = root / "pool-session"
        cache = root / "cache"
        bin_dir = root / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)

        bg_child_pid_file = root / "ephemeral_bg_child.pid"
        shim_py = bin_dir / "claude_shim.py"
        shim_py.write_text(
            "import json, subprocess, sys, time\n"
            "sys.stdin.reconfigure(encoding='utf-8', errors='replace')\n"
            "sys.stdout.reconfigure(encoding='utf-8', errors='replace')\n"
            "args = sys.argv[1:]\n"
            "if args[:2] == ['auth', 'status']:\n"
            "    print(json.dumps({'loggedIn': True}))\n"
            "    raise SystemExit(0)\n"
            "disallowed = [a.split('=', 1)[1] for a in args if a.startswith('--disallowedTools=')]\n"
            "if not disallowed or any(tok in disallowed[0].split(',') for tok in ('Edit', 'Write', 'Bash')):\n"
            "    raise SystemExit(2)\n"
            "prompt = sys.stdin.read().strip()\n"
            f"bg = subprocess.Popen([sys.executable, '-I', '-S', '-c', 'import time; time.sleep(60)'])\n"
            f"with open({str(bg_child_pid_file)!r}, 'w', encoding='utf-8') as pf:\n"
            "    pf.write(str(bg.pid))\n"
            "model = 'claude-sonnet-4-6'\n"
            "if '--model' in args:\n"
            "    model = args[args.index('--model') + 1]\n"
            "if 'SLEEP_HANG' in prompt:\n"
            "    print(json.dumps({\n"
            "        'type': 'result',\n"
            "        'subtype': 'success',\n"
            "        'result': 'Partial analysis before hang',\n"
            "        'usage': {\n"
            "            'input_tokens': 100,\n"
            "            'cache_read_input_tokens': 0,\n"
            "            'cache_creation_input_tokens': 0,\n"
            "            'output_tokens': 50,\n"
            "        },\n"
            "        'modelUsage': {model: {'inputTokens': 100, 'outputTokens': 50}},\n"
            "    }), flush=True)\n"
            "    time.sleep(30)\n"
            "    raise SystemExit(0)\n"
            "print(json.dumps({\n"
            "    'type': 'result',\n"
            "    'subtype': 'success',\n"
            "    'result': f'Subagent checked: {prompt[:40]}',\n"
            "    'usage': {\n"
            "        'input_tokens': 1200,\n"
            "        'cache_read_input_tokens': 800,\n"
            "        'cache_creation_input_tokens': 0,\n"
            "        'output_tokens': 300,\n"
            "    },\n"
            "    'modelUsage': {\n"
            "        model: {\n"
            "            'inputTokens': 1200,\n"
            "            'cacheReadInputTokens': 800,\n"
            "            'cacheCreationInputTokens': 0,\n"
            "            'outputTokens': 300,\n"
            "        }\n"
            "    },\n"
            "}))\n",
            encoding="utf-8",
        )
        if os.name == "nt":
            shim_exe = bin_dir / "claude.cmd"
            shim_exe.write_text(f'@"{sys.executable}" -I -S "{shim_py}" %*\r\n', encoding="utf-8")
        else:
            shim_exe = bin_dir / "claude"
            shim_exe.write_text(
                f"#!{sys.executable}\n" + shim_py.read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            shim_exe.chmod(0o755)

        ephemeral_agy_cid = "00000000-0000-0000-0000-000000000222"
        agy_shim_py = bin_dir / "agy_shim.py"
        agy_shim_py.write_text(
            "import json, os, subprocess, sys\n"
            "from pathlib import Path\n"
            "args = sys.argv[1:]\n"
            "if args == ['models']:\n"
            "    print('gemini-4-hydrogen-low\\tGemini 4 Hydrogen (Low)')\n"
            "    raise SystemExit(0)\n"
            "prompt = ''\n"
            "for arg in args:\n"
            "    if arg.startswith('--print='):\n"
            "        prompt = arg.split('=', 1)[1]\n"
            "if '--sandbox' in args or '--model' not in args:\n"
            "    raise SystemExit(2)\n"
            "resolved_model = args[args.index('--model') + 1]\n"
            "if resolved_model != 'gemini-4-hydrogen-low':\n"
            "    raise SystemExit(3)\n"
            "ws_dir = Path(args[args.index('--add-dir') + 1])\n"
            "hooks = json.loads((ws_dir / '.agents' / 'hooks.json').read_text(encoding='utf-8'))['forersi-ephemeral']\n"
            "matcher_tokens = set(hooks['PreToolUse'][0]['matcher'].split('|'))\n"
            "if 'write_file' in matcher_tokens or 'run_command' in matcher_tokens or not {'ask_permission', 'browser_subagent'} <= matcher_tokens:\n"
            "    raise SystemExit(4)\n"
            "hook_cmd = hooks['SessionStart'][0]['command']\n"
            f"cid = {ephemeral_agy_cid!r}\n"
            "shell_argv = ['cmd', '/c', hook_cmd] if os.name == 'nt' else ['sh', '-c', hook_cmd]\n"
            "subprocess.run(shell_argv, input=json.dumps({'hookEventName': 'SessionStart', 'conversationId': cid}), text=True, encoding='utf-8', capture_output=True, check=True)\n"
            "deny_out = subprocess.run(shell_argv, input=json.dumps({'hookEventName': 'PreToolUse', 'conversationId': cid, 'toolCall': {'name': 'ask_permission'}}), text=True, encoding='utf-8', capture_output=True, check=True).stdout\n"
            "if json.loads(deny_out).get('decision') != 'deny':\n"
            "    raise SystemExit(5)\n"
            "store = Path.home() / '.gemini' / 'antigravity-cli'\n"
            "(store / 'conversations').mkdir(parents=True, exist_ok=True)\n"
            "(store / 'conversations' / f'{cid}.db').write_bytes(b'ephemeral')\n"
            "if 'JSON_FALLBACK' not in prompt:\n"
            "    tp = store / 'brain' / cid / '.system_generated' / 'logs' / 'transcript.jsonl'\n"
            "    tp.parent.mkdir(parents=True, exist_ok=True)\n"
            "    tp.write_text(json.dumps({'type': 'PLANNER_RESPONSE', 'step_index': 1, 'created_at': '2026-12-05T00:00:00Z', 'model': resolved_model, 'input_tokens': 500, 'cache_read_tokens': 200, 'cache_write_tokens': 100, 'output_tokens': 100, 'content': f'Agy subagent checked: {prompt}'}) + '\\n', encoding='utf-8')\n"
            "print(json.dumps({'conversation_id': cid, 'model': resolved_model, 'status': 'SUCCESS', 'response': f'Agy subagent checked: {prompt}', 'usage': {'input_tokens': 500, 'cache_read_tokens': 200, 'cache_write_tokens': 100, 'output_tokens': 100, 'thinking_tokens': 45, 'total_tokens': 600}}))\n",
            encoding="utf-8",
        )
        codex_shim_py = bin_dir / "codex_shim.py"
        codex_shim_py.write_text(
            "import json, sys\n"
            "from pathlib import Path\n"
            "sys.stdin.reconfigure(encoding='utf-8', errors='replace')\n"
            "sys.stdout.reconfigure(encoding='utf-8', errors='replace')\n"
            "args = sys.argv[1:]\n"
            "if args[:1] != ['exec'] or '--ephemeral' not in args or '-s' not in args:\n"
            "    raise SystemExit(2)\n"
            "if args[args.index('-s') + 1] != 'danger-full-access':\n"
            "    raise SystemExit(3)\n"
            "prompt = sys.stdin.read().strip()\n"
            "model = args[args.index('-m') + 1] if '-m' in args else 'gpt-5.4-mini'\n"
            "out_file = Path(args[args.index('-o') + 1])\n"
            "out_file.write_text(f'Codex subagent checked: {prompt}', encoding='utf-8')\n"
            "print(json.dumps({'type': 'turn.completed', 'model': model, 'usage': {'input_tokens': 600, 'cached_input_tokens': 100, 'cache_write_input_tokens': 0, 'output_tokens': 100}}))\n",
            encoding="utf-8",
        )
        pi_shim_py = bin_dir / "pi_shim.py"
        pi_shim_py.write_text(
            "import json, sys\n"
            "args = sys.argv[1:]\n"
            "if args[:2] == ['auth', 'check']:\n"
            "    print(json.dumps({'status': 'ready'}))\n"
            "    raise SystemExit(0)\n"
            "if '--list-models' in args:\n"
            "    print('openai/gpt-5.4-mini')\n"
            "    raise SystemExit(0)\n"
            "excluded = set(args[args.index('--exclude-tools') + 1].split(','))\n"
            "if any(tok in excluded for tok in ('write', 'edit', 'bash')) or '--' not in args:\n"
            "    raise SystemExit(2)\n"
            "prompt = args[args.index('--') + 1]\n"
            "print(json.dumps({'message': {'role': 'assistant', 'provider': 'openai', 'model': 'gpt-5.4-mini', 'content': f'Pi subagent checked: {prompt}', 'usage': {'input': 300, 'cacheRead': 100, 'cacheWrite': 0, 'output': 50}}}))\n",
            encoding="utf-8",
        )
        if os.name == "nt":
            agy_shim_exe = bin_dir / "agy.cmd"
            agy_shim_exe.write_text(f'@"{sys.executable}" "{agy_shim_py}" %*\r\n', encoding="utf-8")
            (bin_dir / "codex.cmd").write_text(
                f'@"{sys.executable}" "{codex_shim_py}" %*\r\n', encoding="utf-8"
            )
            (bin_dir / "pi.cmd").write_text(
                f'@"{sys.executable}" "{pi_shim_py}" %*\r\n', encoding="utf-8"
            )
        else:
            agy_shim_exe = bin_dir / "agy"
            agy_shim_exe.write_text(
                f"#!{sys.executable}\n" + agy_shim_py.read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            agy_shim_exe.chmod(0o755)
            for name, py_script in (("codex", codex_shim_py), ("pi", pi_shim_py)):
                exe_path = bin_dir / name
                exe_path.write_text(
                    f"#!{sys.executable}\n" + py_script.read_text(encoding="utf-8"),
                    encoding="utf-8",
                )
                exe_path.chmod(0o755)

        wf = TaskDefaultWorkflow(WorkflowConfig(), sess, cache_directory=cache)
        wf.checker_sidecar = wf.build_checker_sidecar("w1")
        wf.exploration = ExplorationSubflow(wf, "w1")
        roles = {
            "Explorer": [
                AgentAllocation(harness="claude", model="claude-opus-4-6", effort="high", quota=2),
                AgentAllocation(harness="codex", model="gpt-5.4", effort="high", quota=2),
            ],
            "Checker": [
                AgentAllocation(harness="claude", model="claude-opus-4-6", effort="high", quota=1),
                AgentAllocation(harness="codex", model="gpt-5.4", effort="high", quota=1),
            ],
        }
        wf.task.publish_task(
            TaskSubmission(
                goal="Optimize QKV fused kernel throughput",
                constraints=TaskConstraints(
                    common_constraints={},
                    resources=Resource(
                        deployment_resources={},
                        experiment_resources=ExperimentResources(
                            units={"gpu0": "A100", "gpu1": "A100"}
                        ),
                    ),
                    stop_conditions=[],
                    time_budget=None,
                ),
                agent_team=AgentTeam(roles=roles, watchdog_interval_seconds=None, team_comments=[]),
                environment_variables={},
                task_comments=[],
            )
        )
        async with wf.agent_scheduler.role_quota_update(roles):
            pass
        sidecar_wf = await wf.checker_sidecar.ensure_started()
        sidecar_checker_quota = sidecar_wf.agent_scheduler.max_concurrent_role(SidecarCheckerAgent)
        if wf.exploration.explorer_pool_quota() != 4 or sidecar_checker_quota != 2:
            raise AssertionError(
                f"Expected decoupled quotas (4 Explorers, 2 companion Checkers), got "
                f"{wf.exploration.explorer_pool_quota()!r} / {sidecar_checker_quota!r}"
            )

        class HeadlessExplorer(ExplorerAgent):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                self.explore_hook: Any = None

                async def noop_start(*s_args: Any, **s_kwargs: Any) -> None:
                    return None

                async def noop_close(*s_args: Any, **s_kwargs: Any) -> None:
                    return None

                self.agent_runtime.start = noop_start  # type: ignore[method-assign]
                self.agent_runtime.close = noop_close  # type: ignore[method-assign]

            async def explore_item(
                self, exploration_item_id: str, feedback: str | None = None
            ) -> bool:
                if self.explore_hook is not None:
                    return bool(await self.explore_hook(exploration_item_id, feedback))
                return await super().explore_item(exploration_item_id, feedback)

        verifier_calls: list[str] = []
        verifier_bounce_ids: set[str] = set()

        class HeadlessVerifier(VerifierAgent):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)

                async def noop_start(*s_args: Any, **s_kwargs: Any) -> None:
                    return None

                async def noop_close(*s_args: Any, **s_kwargs: Any) -> None:
                    return None

                self.agent_runtime.start = noop_start  # type: ignore[method-assign]
                self.agent_runtime.close = noop_close  # type: ignore[method-assign]

            async def verify_candidate(self, **kwargs: Any) -> VerificationProbeDecision:
                cand = kwargs["candidate"]
                cid = str(cand.exploration_id)
                verifier_calls.append(cid)
                if cid in verifier_bounce_ids:
                    return VerificationProbeDecision(
                        passed=False,
                        probe_summary=f"Adversarial probe bounced #{cid}.",
                        invalidate_measurements=False,
                    )
                return VerificationProbeDecision(
                    passed=True,
                    probe_summary=f"Isolated verification passed for #{cid}.",
                    invalidate_measurements=False,
                )

        batch_spec_History: list[tuple[str, ...]] = []

        class HeadlessChecker(SidecarCheckerAgent):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                self.reset_calls = 0

                async def noop_start(*s_args: Any, **s_kwargs: Any) -> None:
                    return None

                async def noop_close(*s_args: Any, **s_kwargs: Any) -> None:
                    return None

                async def count_reset() -> None:
                    self.reset_calls += 1

                self.agent_runtime.start = noop_start  # type: ignore[method-assign]
                self.agent_runtime.close = noop_close  # type: ignore[method-assign]
                self.agent_runtime.reset_conversation = count_reset  # type: ignore[method-assign]

            async def review_publication_batch(
                self,
                *,
                target_session_dir: Path,
                target_pool: Any,
                revision: Any,
                specs: Any,
                conversation_records: Any = None,
                validate_conclusion_fn: Any = None,
            ) -> Any:
                del target_session_dir, conversation_records
                await self.agent_runtime.reset_conversation()
                batch_ids = tuple(s.item_id for s in specs)
                batch_spec_History.append(batch_ids)
                verdicts: list[PublicationVerdict] = []
                for idx, spec in enumerate(specs):
                    if len(specs) == 1 or idx == 0:
                        verdicts.append(
                            PublicationVerdict(
                                exploration_item_id=spec.item_id,
                                approved=True,
                                made_progress=True,
                                adopted_conditions=None,
                                reason="Verified +22% throughput with clean parity.",
                            )
                        )
                    else:
                        verdicts.append(
                            PublicationVerdict(
                                exploration_item_id=spec.item_id,
                                approved=False,
                                made_progress=False,
                                adopted_conditions=[],
                                reason=f"Unverified C16 regression vs #{specs[0].item_id}; add C16 measurement.",
                            )
                        )
                from forersi.workflows.sidecar.checker.agents.checker.tools import (
                    TaskStopConfirmation,
                )

                stop_conf = (
                    TaskStopConfirmation(
                        stop_condition=revision.task_submission.constraints.stop_conditions[0],
                        reason="Verified 1520 tok/s primary benchmark artifact.",
                    )
                    if any(s.is_finish for s in specs)
                    and revision.task_submission.constraints.stop_conditions
                    else None
                )
                validated = validate_publication_check(
                    target_pool=target_pool,
                    target_revision=revision,
                    active_specs=specs,
                    submission=PublicationCheck(
                        verdicts=verdicts,
                        stop_confirmation=stop_conf,
                    ),
                    validate_conclusion_fn=validate_conclusion_fn,
                )
                checker_model, _ = self.agent_runtime.model_selection()
                return commit_publication_check(
                    target_pool=target_pool,
                    active_specs=specs,
                    checker_name=self.agent_name,
                    checker_model=checker_model,
                    submission=validated,
                )

        wf.agent_scheduler.quotas[HeadlessExplorer] = wf.agent_scheduler.quotas[ExplorerAgent]

        # Verify occupancy-balanced multi-model dispatch across 4 Explorer slots (2 Claude + 2 GPT)
        # inside the shared `explorers` pool.
        explorers_wg = wf.workgroups.ensure("explorers")
        spawned_explorers: list[HeadlessExplorer] = []
        for _ in range(4):
            ex = await wf.agent_scheduler.create_agent(
                agent_class=HeadlessExplorer,
                workgroup=explorers_wg,
                workflow=wf,
                workspace_id="w1",
                is_entry_agent=False,
            )
            spawned_explorers.append(ex)
        for ex in spawned_explorers:
            ex_slot = wf.agent_scheduler.active_agents.pop(ex)
            wf.agent_scheduler.active_agents[ex] = (ExplorerAgent, ex_slot[1])
        wf.agent_scheduler.quotas.pop(HeadlessExplorer, None)
        spawned_models = sorted(ex.agent_runtime.agent_config.model for ex in spawned_explorers)
        if spawned_models != [
            "claude-opus-4-6",
            "claude-opus-4-6",
            "gpt-5.4",
            "gpt-5.4",
        ]:
            raise AssertionError(
                f"Expected balanced 2x2 multi-model Explorer dispatch, got {spawned_models}"
            )
        if any(ex.agent_runtime.agent_config.max_subagents != 5 for ex in spawned_explorers):
            raise AssertionError(
                "Expected scheduled Explorers to inherit default `max_subagents=5`."
            )

        wf.exploration_pool.add(
            ExplorationItem(name="Baseline", description="Base", status="mature"),
            task_revision_number=1,
        )
        id1 = wf.exploration_pool.add(
            ExplorationItem(
                name="Fused QKV Kernel",
                description="Fuse QKV projection and RoPE",
                parent_exploration_ids=["0"],
                workgroup_name="explorers",
                explorer_name=spawned_explorers[0].agent_name,
                status="exploring",
            ),
            task_revision_number=1,
        )
        id2 = wf.exploration_pool.add(
            ExplorationItem(
                name="Persistent MoE Dispatch",
                description="Overlap MoE dispatch",
                parent_exploration_ids=["0"],
                workgroup_name="explorers",
                explorer_name=spawned_explorers[1].agent_name,
                status="exploring",
            ),
            task_revision_number=1,
        )
        assert id1 is not None and id2 is not None

        orig_sidecar_create = sidecar_wf.agent_scheduler.create_agent
        sidecar_role_map: dict[Any, Any] = {
            VerifierAgent: HeadlessVerifier,
            SidecarCheckerAgent: HeadlessChecker,
        }

        async def create_headless_sidecar_agent(**kwargs: Any) -> Any:
            target_cls = kwargs.get("agent_class")
            sub_cls = sidecar_role_map.get(target_cls)
            if sub_cls is not None:
                sidecar_wf.agent_scheduler.quotas[sub_cls] = sidecar_wf.agent_scheduler.quotas[
                    target_cls
                ]
                created = await orig_sidecar_create(**{**kwargs, "agent_class": sub_cls})
                slot = sidecar_wf.agent_scheduler.active_agents.pop(created)
                sidecar_wf.agent_scheduler.active_agents[created] = (target_cls, slot[1])
                sidecar_wf.agent_scheduler.quotas.pop(sub_cls, None)
                return created
            return await orig_sidecar_create(**kwargs)

        sidecar_wf.agent_scheduler.create_agent = create_headless_sidecar_agent  # type: ignore[method-assign]
        try:
            claude_ex = next(
                ex
                for ex in spawned_explorers
                if ex.agent_runtime.agent_config.model == "claude-opus-4-6"
            )
            gpt_ex = next(
                ex for ex in spawned_explorers if ex.agent_runtime.agent_config.model == "gpt-5.4"
            )
            second_claude_ex = next(
                ex
                for ex in spawned_explorers
                if ex is not claude_ex and ex.agent_runtime.agent_config.model == "claude-opus-4-6"
            )

            ck_for_claude = await ensure_distinct_checker_member(
                sidecar_wf, "w1", prefer_exclude_family="anthropic"
            )
            if ck_for_claude.agent_runtime.agent_config.model != "gpt-5.4":
                raise AssertionError(
                    f"Expected cross-family Checker `gpt-5.4` for Claude author, got {ck_for_claude.agent_runtime.agent_config.model!r}"
                )
            ck_for_gpt = await ensure_distinct_checker_member(
                sidecar_wf, "w1", prefer_exclude_family="openai"
            )
            if ck_for_gpt.agent_runtime.agent_config.model != "claude-opus-4-6":
                raise AssertionError(
                    f"Expected cross-family Checker rotation to `claude-opus-4-6` for OpenAI author, got {ck_for_gpt.agent_runtime.agent_config.model!r}"
                )

            # Scale Checker quota 2 -> 1 (`gpt-5.4`) and verify `sync_with_parent` retires surplus Claude member.
            shrunk_roles = {
                **roles,
                "Checker": [
                    AgentAllocation(harness="codex", model="gpt-5.4", effort="high", quota=1)
                ],
            }
            assert wf.task.current_task is not None
            wf.task.publish_task(
                wf.task.current_task.task_submission.model_copy(
                    update={
                        "agent_team": wf.task.current_task.task_submission.agent_team.model_copy(
                            update={"roles": shrunk_roles}
                        )
                    }
                )
            )
            await wf.checker_sidecar.sync_with_parent()
            sole_checker = await ensure_distinct_checker_member(
                sidecar_wf, "w1", prefer_exclude_family="anthropic"
            )
            assert isinstance(sole_checker, HeadlessChecker)
            if sole_checker.agent_runtime.agent_config.model != "gpt-5.4":
                raise AssertionError(
                    f"Expected `gpt-5.4` sole Checker after scale-down, got {sole_checker.agent_runtime.agent_config.model!r}"
                )

            # Verify deterministic `validate_publication_check` batch coverage & invariant checks.
            from mcp.server.mcpserver.exceptions import ToolError

            active_rev = wf.task.current_task
            assert active_rev is not None
            two_specs = (
                PublicationCandidateSpec(item_id=id1, publish=True),
                PublicationCandidateSpec(item_id=id2, publish=True),
            )
            for bad_check, label in (
                (
                    PublicationCheck(
                        verdicts=[
                            PublicationVerdict(
                                exploration_item_id=id1,
                                approved=True,
                                made_progress=True,
                                reason="Missing second ID.",
                            )
                        ]
                    ),
                    "missing batch ID",
                ),
                (
                    PublicationCheck(
                        verdicts=[
                            PublicationVerdict(
                                exploration_item_id="999",
                                approved=True,
                                made_progress=True,
                                reason="Unknown ID.",
                            )
                        ]
                    ),
                    "unknown exploration_item_id",
                ),
                (
                    PublicationCheck(
                        verdicts=[
                            PublicationVerdict(
                                exploration_item_id=id1,
                                approved=True,
                                made_progress=True,
                                reason="First verdict.",
                            ),
                            PublicationVerdict(
                                exploration_item_id=id1,
                                approved=False,
                                made_progress=False,
                                reason="Duplicate verdict.",
                            ),
                        ]
                    ),
                    "duplicate exploration_item_id",
                ),
            ):
                try:
                    validate_publication_check(
                        target_pool=wf.exploration_pool,
                        target_revision=active_rev,
                        active_specs=two_specs,
                        submission=bad_check,
                    )
                except ToolError:
                    pass
                else:
                    raise AssertionError(
                        f"Expected `validate_publication_check` to reject {label}."
                    )

            # 1) `#0` baseline runs 1-step blind `Checker` without waking `Verifier`.
            resets_before = sole_checker.reset_calls
            base_verdict, base_stopped = await wf.checker_sidecar.review_publication(
                claude_ex, "0", "Clean #0 baseline.", publish=True
            )
            if (
                base_verdict is None
                or base_verdict["approved"] is not True
                or base_stopped is not False
                or verifier_calls
                or sole_checker.reset_calls <= resets_before
            ):
                raise AssertionError(
                    f"Expected 1-step `#0` blind Checker audit without Verifier, got verdict={base_verdict}, verifier_calls={verifier_calls}"
                )

            # 2) `#1+` candidate bounced in Step-1 `Verifier` returns in 1 turn without waking `Checker`.
            ws_2 = wf.workspaces_directory / "2-moe"
            ws_2.mkdir(parents=True, exist_ok=True)
            wf.exploration_pool.update(id2, code_workspace_path=str(ws_2))
            verifier_bounce_ids.add(id2)
            resets_before_bounce = sole_checker.reset_calls
            bounce_verdict, _ = await wf.checker_sidecar.review_publication(
                claude_ex, id2, "Defective MoE overlap.", publish=True
            )
            verifier_bounce_ids.discard(id2)
            if (
                bounce_verdict is None
                or bounce_verdict["approved"] is not False
                or "[Verifier probe]" not in bounce_verdict["reason"]
                or sole_checker.reset_calls != resets_before_bounce
            ):
                raise AssertionError(
                    f"Expected Step-1 Verifier bounce without Checker turn, got {bounce_verdict}"
                )

            # 3) Single concluder fast path (`has_active_concluders() == False`) dispatches Step-2 immediately.
            t_solo = time.monotonic()
            solo_verdict, solo_stopped = await wf.checker_sidecar.review_publication(
                claude_ex, id2, "Verified MoE overlap.", publish=True
            )
            solo_elapsed = time.monotonic() - t_solo
            if (
                solo_verdict is None
                or solo_verdict["approved"] is not True
                or solo_stopped is not False
                or solo_elapsed >= 1.8
                or wf.exploration_pool.get(id2).checker_name != sole_checker.agent_name
            ):
                raise AssertionError(
                    f"Expected fast solo Step-2 Checker review, got elapsed={solo_elapsed:.3f}s, verdict={solo_verdict}"
                )

            # 4) Concurrent `publish=True` candidates coalesce into one Step-2 `Checker` batch turn.
            ws_3 = wf.workspaces_directory / "3-dup"
            ws_3.mkdir(parents=True, exist_ok=True)
            id3 = wf.exploration_pool.add(
                ExplorationItem(
                    name="Incomplete MoE Candidate",
                    description="Missing C16 benchmark",
                    parent_exploration_ids=["0"],
                    code_workspace_path=str(ws_3),
                    workgroup_name="explorers",
                    explorer_name=second_claude_ex.agent_name,
                    status="exploring",
                ),
                task_revision_number=1,
            )
            assert id3 is not None
            batch_spec_History.clear()
            gpt_slot = wf.exploration.slot(gpt_ex.agent_name)
            gpt_slot.concluding_item = True
            rev_a = asyncio.create_task(
                wf.checker_sidecar.review_publication(
                    claude_ex, id2, "Verified MoE overlap.", publish=True
                )
            )
            coalesce_deadline = time.monotonic() + 1.8
            while not any(
                entry.spec.item_id == id2 for entry in wf.checker_sidecar.pending_publications
            ):
                if time.monotonic() >= coalesce_deadline or rev_a.done():
                    raise AssertionError(
                        "AttachedCheckerSidecar did not park `rev_a` inside the coalesce window."
                    )
                await asyncio.sleep(0.01)
            rev_b = asyncio.create_task(
                wf.checker_sidecar.review_publication(
                    second_claude_ex, id3, "Claimed mature without C16.", publish=True
                )
            )
            while not any(
                entry.spec.item_id == id3 for entry in wf.checker_sidecar.pending_publications
            ):
                if time.monotonic() >= coalesce_deadline or rev_a.done():
                    break
                await asyncio.sleep(0.01)
            gpt_slot.concluding_item = False
            wf.checker_sidecar.notify_concluder_progress()
            (verdict_a, _), (verdict_b, _) = await asyncio.gather(rev_a, rev_b)
            if (
                batch_spec_History != [(id2, id3)]
                or verdict_a is None
                or verdict_a["approved"] is not True
                or verdict_b is None
                or verdict_b["approved"] is not False
                or f"vs #{id2}" not in verdict_b["reason"]
            ):
                raise AssertionError(
                    f"Unexpected coalesced companion Checker batch: batches={batch_spec_History}, a={verdict_a}, b={verdict_b}"
                )

            # 5) `is_finish=True, publish=True` with `stop_confirmation` settles `status='mature'`
            # atomically inside `execute_publication_batch` before `confirm_stop_condition` trips.
            assert wf.task.current_task is not None
            prior_sub = wf.task.current_task.task_submission
            wf.task.publish_task(
                prior_sub.model_copy(
                    update={
                        "constraints": prior_sub.constraints.model_copy(
                            update={"stop_conditions": ["Throughput >= 1500 tok/s"]}
                        )
                    }
                )
            )
            fin_verdict, fin_stopped = await wf.checker_sidecar.review_publication(
                claude_ex,
                id2,
                "Exceeded 1500 tok/s stop condition.",
                publish=True,
                is_finish=True,
            )
            if (
                fin_verdict is None
                or fin_verdict["approved"] is not True
                or fin_stopped is not True
                or wf.exploration_pool.get(id2).status != "mature"
            ):
                raise AssertionError(
                    f"Expected `is_finish=True, publish=True` winner to settle `mature` atomically, got "
                    f"verdict={fin_verdict}, stopped={fin_stopped}, status={wf.exploration_pool.get(id2).status!r}"
                )
            wf.exploration_pool.update(id2, status="exploring")
            wf.task.clear_stop()
            wf.task.publish_task(prior_sub)
        finally:
            wf.exploration.slot(gpt_ex.agent_name).concluding_item = False
            sidecar_wf.agent_scheduler.create_agent = orig_sidecar_create  # type: ignore[method-assign]
            await wf.checker_sidecar.close()

        # Exercise `delegate_subagent` end-to-end over loopback HTTP + stdio MCP (confirming `query_explorations` is absent).
        import forersi.agent_runtimes.tool_stdio as tool_stdio_mod

        prev_claude_exe = os.environ.get("FORERSI_CLAUDE_EXECUTABLE")
        prev_openai_key = os.environ.get("OPENAI_API_KEY")
        prev_path = os.environ.get("PATH", "")
        os.environ["FORERSI_CLAUDE_EXECUTABLE"] = str(shim_exe)
        os.environ["OPENAI_API_KEY"] = "sk-e2e-offline"
        os.environ["PATH"] = f"{bin_dir}{os.pathsep}{prev_path}" if prev_path else str(bin_dir)
        claude_ex.current_exploration_item_id = id1
        try:
            async with wf.tool_mcp_host.serve():
                mcp_server = claude_ex.agent_runtime.tool_mcp
                address_file = wf.runtime_directory / "claude-ex.mcp-url"
                await wf.tool_mcp_host.publish(mcp_server, address_file=address_file)
                stdio_script = Path(tool_stdio_mod.__file__).resolve()
                server_params = StdioServerParameters(
                    command=sys.executable,
                    args=["-I", "-S", str(stdio_script), str(address_file)],
                )
                async with (
                    stdio_client(server_params) as (read_stream, write_stream),
                    ClientSession(read_stream, write_stream) as mcp_session,
                ):
                    await mcp_session.initialize()
                    tool_names = {t.name for t in (await mcp_session.list_tools()).tools}
                    if (
                        "delegate_subagent" not in tool_names
                        or "send_team_message" not in tool_names
                        or "query_explorations" in tool_names
                    ):
                        raise AssertionError(
                            f"Unexpected tool surface on Explorer MCP: {tool_names}"
                        )

                    sub_started = time.monotonic()
                    sub_res = await mcp_session.call_tool(
                        "delegate_subagent",
                        {
                            "prompt": "Audit QKV register pressure",
                            "working_directory": str(root),
                        },
                    )
                    sub_elapsed = time.monotonic() - sub_started
                    if sub_res.is_error or sub_elapsed > 15.0:
                        raise AssertionError(
                            f"`delegate_subagent` failed or hung on background child ({sub_elapsed:.2f}s): {sub_res}"
                        )
                    sub_payload = json.loads(sub_res.content[0].text)
                    if (
                        sub_payload["total_tokens"] != 2300
                        or "Subagent checked: Audit QKV register pressure"
                        not in sub_payload["output"]
                        or not Path(sub_payload["transcript_path"]).is_file()
                    ):
                        raise AssertionError(
                            f"Unexpected `delegate_subagent` output: {sub_payload}"
                        )
                    spawned_bg_pid = int(bg_child_pid_file.read_text(encoding="utf-8").strip())
                    bg_reap_deadline = time.monotonic() + 5.0
                    while time.monotonic() < bg_reap_deadline:
                        try:
                            bg_proc = psutil.Process(spawned_bg_pid)
                            if not bg_proc.is_running() or bg_proc.status() == psutil.STATUS_ZOMBIE:
                                break
                        except psutil.NoSuchProcess:
                            break
                        await asyncio.sleep(0.02)
                    else:
                        raise AssertionError(
                            f"Ephemeral subagent leaked grandchild process pid={spawned_bg_pid}"
                        )

                    agy_sub_res = await mcp_session.call_tool(
                        "delegate_subagent",
                        {
                            "prompt": "Check PTX register count",
                            "harness": "agy",
                            "model": "gemini-4-hydrogen",
                            "effort": "low",
                            "working_directory": str(root),
                        },
                    )
                    if agy_sub_res.is_error:
                        raise AssertionError(
                            f"`delegate_subagent(harness='agy')` failed: {agy_sub_res}"
                        )
                    agy_payload = json.loads(agy_sub_res.content[0].text)
                    agy_store = Path.home() / ".gemini" / "antigravity-cli"
                    if (
                        agy_payload["harness"] != "agy"
                        or agy_payload["model"] != "gemini-4-hydrogen-low"
                        or agy_payload["total_tokens"] != 900
                        or agy_payload["cost_usd"] <= 0.0
                        or "Agy subagent checked: Check PTX register count"
                        not in agy_payload["output"]
                        or (agy_store / "conversations" / f"{ephemeral_agy_cid}.db").exists()
                        or (agy_store / "brain" / ephemeral_agy_cid).exists()
                    ):
                        raise AssertionError(
                            f"Unexpected `delegate_subagent(harness='agy')` result or residual state: {agy_payload}"
                        )

                    agy_json_res = await mcp_session.call_tool(
                        "delegate_subagent",
                        {
                            "prompt": "JSON_FALLBACK check token math",
                            "harness": "agy",
                            "model": "gemini-4-hydrogen",
                            "effort": "low",
                            "working_directory": str(root),
                        },
                    )
                    if (
                        agy_json_res.is_error
                        or json.loads(agy_json_res.content[0].text)["total_tokens"] != 900
                    ):
                        raise AssertionError(
                            f"Expected disjoint 900 tokens on `agy` stdout JSON fallback, got: {agy_json_res}"
                        )

                    codex_sub_res = await mcp_session.call_tool(
                        "delegate_subagent",
                        {
                            "prompt": "Benchmark warp tile",
                            "harness": "codex",
                            "model": "gpt-5.4-mini",
                            "effort": "medium",
                            "working_directory": str(root),
                        },
                    )
                    if (
                        codex_sub_res.is_error
                        or json.loads(codex_sub_res.content[0].text)["total_tokens"] != 700
                    ):
                        raise AssertionError(
                            f"`delegate_subagent(harness='codex')` failed: {codex_sub_res}"
                        )

                    pi_sub_res = await mcp_session.call_tool(
                        "delegate_subagent",
                        {
                            "prompt": "- Verify kernel numerics",
                            "harness": "pi",
                            "model": "openai/gpt-5.4-mini",
                            "effort": "low",
                            "working_directory": str(root),
                        },
                    )
                    if (
                        pi_sub_res.is_error
                        or json.loads(pi_sub_res.content[0].text)["total_tokens"] != 450
                    ):
                        raise AssertionError(
                            f"`delegate_subagent(harness='pi')` failed: {pi_sub_res}"
                        )

                    # Verify `delegate_subagent(timeout_seconds=3)` live `active_subagents` state,
                    # process-tree timeout cleanup, `[TIMED OUT]` audit log, and partial usage.
                    bg_child_pid_file.unlink(missing_ok=True)
                    timeout_task = asyncio.create_task(
                        mcp_session.call_tool(
                            "delegate_subagent",
                            {
                                "prompt": "SLEEP_HANG check timeout",
                                "harness": "claude",
                                "model": "claude-sonnet-4-6",
                                "working_directory": str(root),
                                "timeout_seconds": 3,
                            },
                        )
                    )
                    saw_live_subagent = False
                    states_path = wf.runtime_directory / "agent_states.json"
                    poll_deadline = time.monotonic() + 5.0
                    while time.monotonic() < poll_deadline and not timeout_task.done():
                        if states_path.is_file():
                            live_states = json.loads(states_path.read_text(encoding="utf-8"))
                            ex_row = next(
                                (
                                    row
                                    for row in live_states.get("members", ())
                                    if row.get("agent") == claude_ex.agent_name
                                ),
                                None,
                            )
                            if (
                                isinstance(ex_row, dict)
                                and ex_row.get("active_subagents") == 1
                                and ex_row.get("max_subagents") == 5
                            ):
                                saw_live_subagent = True
                                break
                        await asyncio.sleep(0.02)
                    to_started = time.monotonic()
                    timeout_res = await timeout_task
                    if (
                        not saw_live_subagent
                        or not timeout_res.is_error
                        or "timed out after 3s" not in timeout_res.content[0].text
                        or (time.monotonic() - to_started) > 15.0
                    ):
                        raise AssertionError(
                            f"Expected live `active_subagents=1` and 3s timeout error, got "
                            f"saw={saw_live_subagent}, res={timeout_res}"
                        )
                    post_states = json.loads(states_path.read_text(encoding="utf-8"))
                    post_ex_row = next(
                        row
                        for row in post_states["members"]
                        if row["agent"] == claude_ex.agent_name
                    )
                    if post_ex_row.get("active_subagents") != 0:
                        raise AssertionError(
                            f"Expected `active_subagents == 0` after timeout release, got {post_ex_row}"
                        )
                    timed_out_logs = [
                        p
                        for p in (wf.runtime_directory / "ephemeral_subagents").glob("*.md")
                        if "[TIMED OUT after 3s]" in p.read_text(encoding="utf-8")
                    ]
                    if not timed_out_logs or "Partial analysis before hang" not in timed_out_logs[
                        0
                    ].read_text(encoding="utf-8"):
                        raise AssertionError(
                            "Expected `[TIMED OUT after 3s]` audit log with partial output."
                        )
                    hung_bg_pid = int(bg_child_pid_file.read_text(encoding="utf-8").strip())
                    hung_reap_deadline = time.monotonic() + 5.0
                    while time.monotonic() < hung_reap_deadline:
                        try:
                            hung_proc = psutil.Process(hung_bg_pid)
                            if (
                                not hung_proc.is_running()
                                or hung_proc.status() == psutil.STATUS_ZOMBIE
                            ):
                                break
                        except psutil.NoSuchProcess:
                            break
                        await asyncio.sleep(0.02)
                    else:
                        raise AssertionError(
                            f"Timed-out subagent leaked grandchild pid={hung_bg_pid}"
                        )

                    claude_ex.agent_runtime.agent_config.max_subagents = 0
                    disabled_res = await mcp_session.call_tool(
                        "delegate_subagent",
                        {"prompt": "Should reject when max_subagents=0", "harness": "claude"},
                    )
                    if (
                        not disabled_res.is_error
                        or "max_subagents=0" not in disabled_res.content[0].text
                    ):
                        raise AssertionError(
                            f"Expected `max_subagents=0` to block `delegate_subagent`, got {disabled_res}"
                        )

                    # Verify scoped team messaging (`workgroup`, `global`, `member`), dormant-parked
                    # inbox delivery, `Checker` blind isolation, and role-filtered `common/user.j2`.
                    from forersi.workflows.task.default.agents.experimenter.agent import (
                        ExperimenterAgent,
                    )

                    exp_msg_wg = wf.workgroups.ensure("experimenters")
                    exp_peer = ExperimenterAgent(
                        "experimenter-1",
                        exp_msg_wg,
                        AgentConfig(harness="pi", model="gpt-5.4"),
                        workflow=wf,
                    )
                    exp_msg_wg.agents[exp_peer.agent_name] = exp_peer
                    from forersi.workflows.sidecar.checker.workflow import (
                        SidecarCheckerWorkflow as MsgSidecarCheckerWorkflow,
                    )

                    msg_chk_wf = MsgSidecarCheckerWorkflow(
                        WorkflowConfig(),
                        sess / "subworkflows" / "msg-chk",
                        cache_directory=cache,
                    )
                    msg_chk_wf.attached_parent = wf
                    chk_msg_wg = wf.workgroups.ensure("checkers")
                    blind_chk = HeadlessChecker(
                        "checker-1",
                        chk_msg_wg,
                        AgentConfig(harness="codex", model="gpt-5.4"),
                        workflow=msg_chk_wf,
                    )
                    chk_msg_wg.agents[blind_chk.agent_name] = blind_chk

                    parked_ex = spawned_explorers[-1]
                    await parked_ex.park_in_place()
                    write_private_text(
                        wf.shared_directory / "target_profile.md",
                        "# Target Profile\n\nBaseline Roofline bounds.\n",
                    )
                    write_private_text(
                        wf.shared_docs.workgroup_directory("experimenters") / "locks.md",
                        "# Experimenter Locks\n\nAtomic GPU0..3 reservation verified live.\n",
                    )

                    wg_msg_res = await mcp_session.call_tool(
                        "send_team_message",
                        {
                            "scope": "workgroup",
                            "message": "Fused QKV probe confirmed 1.8x floor; skip naive split.",
                        },
                    )
                    if wg_msg_res.is_error:
                        raise AssertionError(f"Workgroup `send_team_message` failed: {wg_msg_res}")
                    wg_msg_payload = json.loads(wg_msg_res.content[0].text)
                    expected_wg_recipients = {
                        ex.get_full_name() for ex in spawned_explorers if ex is not claude_ex
                    }
                    if (
                        wg_msg_payload["scope"] != "workgroup"
                        or wg_msg_payload["audience"] != "explorers"
                        or set(wg_msg_payload["delivered_to"]) != expected_wg_recipients
                        or not parked_ex.inbox
                        or exp_peer.inbox
                        or blind_chk.inbox
                    ):
                        raise AssertionError(
                            f"Unexpected `workgroup` delivery or isolation breach: {wg_msg_payload}, "
                            f"parked_inbox={parked_ex.inbox}, exp_inbox={exp_peer.inbox}, chk_inbox={blind_chk.inbox}"
                        )

                    await wf.send_team_message(
                        sender=exp_peer,
                        scope="workgroup",
                        message="Live bring-up verified progressive default on gpu0.",
                    )
                    dm_peer = next(
                        ex for ex in spawned_explorers if ex not in (claude_ex, parked_ex)
                    )
                    dm_res = await mcp_session.call_tool(
                        "send_team_message",
                        {
                            "scope": "member",
                            "target": dm_peer.agent_name,
                            "message": "Coordinate RoPE layout with #1.",
                        },
                    )
                    glob_res = await mcp_session.call_tool(
                        "send_team_message",
                        {
                            "scope": "global",
                            "message": "Shared fast probe available at shared/qkv_probe.py.",
                        },
                    )
                    if dm_res.is_error or glob_res.is_error:
                        raise AssertionError(
                            f"Direct/global `send_team_message` failed: {dm_res} / {glob_res}"
                        )
                    glob_payload = json.loads(glob_res.content[0].text)
                    if (
                        "experimenters/experimenter-1" not in glob_payload["delivered_to"]
                        or "checkers/checker-1" in glob_payload["delivered_to"]
                        or blind_chk.inbox
                    ):
                        raise AssertionError(
                            f"Expected `global` message to reach Experimenter while isolating Checker: {glob_payload}"
                        )

                    chk_reject_wg = await mcp_session.call_tool(
                        "send_team_message",
                        {"scope": "workgroup", "target": "checkers", "message": "No lobby."},
                    )
                    chk_reject_dm = await mcp_session.call_tool(
                        "send_team_message",
                        {"scope": "member", "target": "checkers/checker-1", "message": "No lobby."},
                    )
                    if not chk_reject_wg.is_error or not chk_reject_dm.is_error:
                        raise AssertionError("Expected Checker targets to reject team messages.")

                    other_ex = next(
                        ex for ex in spawned_explorers if ex not in (claude_ex, parked_ex, dm_peer)
                    )
                    dm_rendered = wf.render_role_prompt(
                        "common/user.j2",
                        {
                            "viewer_workgroup": "explorers",
                            "viewer_member": dm_peer.get_full_name(),
                        },
                    )
                    other_ex_rendered = wf.render_role_prompt(
                        "common/user.j2",
                        {
                            "viewer_workgroup": "explorers",
                            "viewer_member": other_ex.get_full_name(),
                        },
                    )
                    exp_rendered = wf.render_role_prompt(
                        "common/user.j2",
                        {
                            "viewer_workgroup": "experimenters",
                            "viewer_member": exp_peer.get_full_name(),
                        },
                    )
                    chk_rendered = wf.render_role_prompt(
                        "common/user.j2",
                        {
                            "viewer_workgroup": "checkers",
                            "viewer_member": blind_chk.get_full_name(),
                            "include_shared_messages": False,
                        },
                    )
                    oversight_keys = {e.key for e in wf.shared_docs.list_entries()}
                    if (
                        "[workgroup:explorers]" not in dm_rendered
                        or f"[member:{dm_peer.get_full_name()}]" not in dm_rendered
                        or "workgroup:experimenters" in dm_rendered
                        or f"member:{dm_peer.get_full_name()}" in other_ex_rendered
                        or "[workgroup:experimenters]" not in exp_rendered
                        or "locks.md" not in exp_rendered
                        or "workgroup:explorers" in exp_rendered
                        or "target_profile.md" not in chk_rendered
                        or "messages/" in chk_rendered
                        or "locks.md" in chk_rendered
                        or len(oversight_keys) < 5
                    ):
                        raise AssertionError(
                            f"Scoped `common/user.j2` visibility mismatch:\ndm={dm_rendered}\n"
                            f"other={other_ex_rendered}\nexp={exp_rendered}\nchk={chk_rendered}"
                        )
                    await wf.agent_scheduler.reactivate_agent(parked_ex)
                    exp_msg_wg.agents.clear()
                    chk_msg_wg.agents.clear()
                await wf.tool_mcp_host.unpublish(mcp_server)
        finally:
            claude_ex.current_exploration_item_id = None
            os.environ["PATH"] = prev_path
            if prev_openai_key is None:
                os.environ.pop("OPENAI_API_KEY", None)
            else:
                os.environ["OPENAI_API_KEY"] = prev_openai_key
            if prev_claude_exe is None:
                os.environ.pop("FORERSI_CLAUDE_EXECUTABLE", None)
            else:
                os.environ["FORERSI_CLAUDE_EXECUTABLE"] = prev_claude_exe

        usage = wf.collect_usage()
        if (
            usage.total.total_tokens != 5400
            or usage.by_role["Explorer"].total_tokens != 5400
            or usage.by_node[id1].total_tokens != 5400
            or usage.total.cost_usd <= 0.0
        ):
            raise AssertionError(f"Ephemeral subagent usage/node attribution missing: {usage}")

        write_frontier_brief(
            wf.exploration_pool,
            "Optimize QKV fused kernel throughput",
        )
        brief_md = wf.frontier_brief_path.read_text(encoding="utf-8")
        if "Frontier Brief" not in brief_md or "Fused QKV Kernel" not in brief_md:
            raise AssertionError(f"Unexpected `frontier_brief.md` content:\n{brief_md}")

        # Verify TUI `AgentTeamGraph` renders `Review pool` (`审查池`), `Exploration pool` (`探索池`),
        # batch `check_publication` activity, multiple Explorers in `explorers`, and `<= 122` cols.
        write_private_text(sess / "report.md", "# Report\n")
        wf.exploration_pool.update(id1, checker_name="checker-1")
        wf.exploration_pool.update(id2, checker_name="checker-1")
        reused_pub_snap = build_agent_team_snapshot(
            {
                "members": [
                    {
                        "workgroup": "checkers",
                        "agent": "checker-1",
                        "role": "Checker",
                        "state": "running",
                        "step": "check_publication",
                        "model": "gpt-5.4",
                        "item_ids": [id1, id2],
                    }
                ]
            },
            {},
            items=wf.exploration_pool.list(),
        )
        if reused_pub_snap.members[0].item_ids != (id1, id2):
            raise AssertionError(
                f"Expected `checker-1` running `check_publication` to display batch `item_ids={(id1, id2)}`, "
                f"got {reused_pub_snap.members[0]!r}"
            )
        team_snap = build_agent_team_snapshot(
            {
                "members": [
                    {
                        "workgroup": "global",
                        "agent": "coordinator",
                        "role": "Coordinator",
                        "state": "sleeping",
                        "model": "gpt-5.4",
                    },
                    {
                        "workgroup": "watchdogs",
                        "agent": "watchdog-1",
                        "role": "Watchdog",
                        "state": "sleeping",
                        "model": "gpt-5.4",
                    },
                    {
                        "workgroup": "checkers",
                        "agent": "checker-1",
                        "role": "Checker",
                        "state": "running",
                        "step": "check_publication",
                        "model": "gpt-5.4",
                        "effort": "high",
                        "item_ids": [id1],
                    },
                    {
                        "workgroup": "explorers",
                        "agent": "explorer-1",
                        "role": "Explorer",
                        "state": "running",
                        "step": "exploration",
                        "model": "claude-opus-4-6",
                        "effort": "high",
                        "active_subagents": 2,
                        "max_subagents": 5,
                    },
                ]
            },
            {
                "checker_pool_agents": ["checker-1", "checker-2"],
                "explorer_pool_slots": [
                    {
                        "explorer_name": "explorer-1",
                        "stage": "implement",
                        "item_id": id1,
                    }
                ],
                "pending_conclusion_items": [id2],
            },
            items=wf.exploration_pool.list(),
            explorer_slots=(1, 4),
        )
        tui_app = WorkProgressApp(sess)
        async with tui_app.run_test(size=(140, 30)) as pilot:
            await pilot.pause()
            team_graph = tui_app.query_one(AgentTeamGraph)
            team_graph.show_team(team_snap, live=True)
            en_text = str(team_graph.canvas_surface.render())
            if (
                team_graph.canvas_width > 122
                or "Review pool 1/2" not in en_text
                or "Exploration pool 1/4" not in en_text
                or f"To conclude #{id2}" not in en_text
                or f"Auditing #{id1} publication…" not in en_text
                or "sub 2/5" not in en_text
                or "Pending explorers (×3)" not in en_text
                or "checker  —" in en_text
            ):
                raise AssertionError(
                    f"Unexpected `AgentTeamGraph` TUI rendering (w={team_graph.canvas_width}):\n{en_text}"
                )
            tui_app.apply_language("zh")
            team_graph.show_team(team_snap, live=True)
            zh_text = str(team_graph.canvas_surface.render())
            if (
                "审查池 1/2" not in zh_text
                or "探索池 1/4" not in zh_text
                or "巡检池" not in zh_text
                or "待启动探索者（×3）" not in zh_text
                or "子代理 2/5" not in zh_text
            ):
                raise AssertionError(
                    f"Expected Chinese `审查池 1/2`, `探索池 1/4`, `巡检池`, and `子代理 2/5` in TUI, got:\n{zh_text}"
                )

        # Verify 20-way concurrent locked Git worktree + dirty-overlay provisioning (including
        # intra-repo symlinks), CoW directory cloning, automatic candidate checkout provisioning,
        # and risk-tiered fast-probe gating on the existing `wf` session.
        from forersi.workflow_runtimes.workspace_provisioning import (
            provision_workspace_checkout,
            remove_provisioned_workspace,
        )
        from forersi.workflows.task.default.subflows.experiment_subflow import (
            ExperimentSubflow,
        )

        git_base = root / "git-source"

        def init_git_source() -> None:
            git_base.mkdir(parents=True, exist_ok=True)
            subprocess.run(["git", "-C", str(git_base), "init", "-q"], check=True)
            subprocess.run(
                ["git", "-C", str(git_base), "config", "user.email", "test@example.com"],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(git_base), "config", "user.name", "ForeRSI Test"], check=True
            )
            write_private_text(git_base / "engine.py", "VERSION = 1\n")
            tracked = ["engine.py"]
            if os.name != "nt":
                write_private_text(git_base / "v1.py", "V = 1\n")
                write_private_text(git_base / "v2.py", "V = 2\n")
                (git_base / "active.py").symlink_to("v1.py")
                tracked.extend(["v1.py", "v2.py", "active.py"])
            subprocess.run(["git", "-C", str(git_base), "add", *tracked], check=True)
            subprocess.run(["git", "-C", str(git_base), "commit", "-q", "-m", "init"], check=True)
            write_private_text(git_base / "engine.py", "VERSION = 2\n")
            write_private_text(git_base / "overlay_helper.py", "HELPER = True\n")
            if os.name != "nt":
                (git_base / "active.py").unlink()
                (git_base / "active.py").symlink_to("v2.py")

        await asyncio.to_thread(init_git_source)

        wt_targets = [root / "concurrent-wt" / f"wt-{idx}" for idx in range(20)]
        wt_results = await asyncio.gather(
            *(asyncio.to_thread(provision_workspace_checkout, git_base, dst) for dst in wt_targets)
        )
        if not all(wt_results):
            raise AssertionError(
                f"Concurrent 20-way `provision_workspace_checkout` failed: {wt_results}"
            )
        for dst in wt_targets:
            if (
                not (dst / ".git").is_file()
                or (dst / "engine.py").read_text(encoding="utf-8") != "VERSION = 2\n"
                or not (dst / "overlay_helper.py").is_file()
            ):
                raise AssertionError(f"Worktree overlay incomplete at {dst}")
            if os.name != "nt" and (
                not (dst / "active.py").is_symlink()
                or os.readlink(dst / "active.py") != "v2.py"
                or (dst / "v1.py").read_text(encoding="utf-8") != "V = 1\n"
                or (git_base / "v1.py").read_text(encoding="utf-8") != "V = 1\n"
            ):
                raise AssertionError(f"Dirty symlink overlay corrupted target at {dst}")
        await asyncio.gather(
            *(asyncio.to_thread(remove_provisioned_workspace, dst, git_base) for dst in wt_targets)
        )
        wt_list = (
            await asyncio.to_thread(
                subprocess.run,
                ["git", "-C", str(git_base), "worktree", "list", "--porcelain"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
        ).stdout
        if wt_list.count("worktree ") != 1:
            raise AssertionError(
                f"Expected pruned worktree list to return to 1 entry, got:\n{wt_list}"
            )

        plain_src = root / "plain-source"
        write_private_text(plain_src / "kernel.cu", "// cuda kernel\n")
        write_private_text(plain_src / "__pycache__" / "skip.pyc", "skip")
        plain_dst = root / "plain-cow-clone"
        if (
            not provision_workspace_checkout(plain_src, plain_dst)
            or not (plain_dst / "kernel.cu").is_file()
            or (plain_dst / "__pycache__").exists()
        ):
            raise AssertionError("Plain-directory CoW `provision_workspace_checkout` failed.")

        # Exercise `ExplorationSubflow.implement_and_review_item` auto-provisioning + fast-probe
        # bypass directly on `wf` (where `wf.checker_pool` holds an unstarted `HeadlessChecker`
        # that would stamp `checker_name` and fail `review_exploration` if ever leased).
        wf.experiments = ExperimentSubflow(wf, "w1")
        base_ws = wf.workspaces_directory / "0-base"
        provision_workspace_checkout(git_base, base_ws)
        wf.exploration_pool.update("0", code_workspace_path=str(base_ws))
        probe_ws = wf.workspaces_directory / "3-fast-probe"
        probe_ws.mkdir(parents=True, exist_ok=True)
        probe_id = wf.exploration_pool.add(
            ExplorationItem(
                name="Fast Probe",
                description="Single-unit 120s screen",
                status="exploring",
                parent_exploration_ids=["0"],
                code_workspace_path=str(probe_ws),
            ),
            task_revision_number=1,
            record_entry="## Candidate Direction\n",
        )
        assert probe_id is not None
        claude_ex.agent_runtime.agent_config.max_subagents = 5

        async def record_fast_probe(item_id: str, feedback: str | None) -> bool:
            del feedback
            if not (probe_ws / "engine.py").is_file() or not (probe_ws / ".git").is_file():
                raise AssertionError(
                    "Expected `implement_item` to auto-provision candidate worktree before `explore_item`."
                )
            write_private_text(probe_ws / "engine.py", "VERSION = 3\n")
            wf.exploration_pool.update(
                item_id,
                experiment_spec="Run 120s 1-GPU latency probe.",
                required_units=1,
                record_entry="\n### Probe Implementation\nVerified syntax.\n",
            )
            claude_ex.submitted_evaluation_mode = "screen"
            return True

        from forersi.workflow_runtimes import ExperimentReport
        from forersi.workflows.task.default.subflows.exploration_subflow import (
            NewExplorationRound,
        )

        probe_slot = wf.exploration.slot(claude_ex.agent_name)
        probe_slot.explorer = claude_ex
        probe_slot.begin_round(
            NewExplorationRound(suggested_direction="Coordinator requested fast screen")
        )
        claude_ex.explore_hook = record_fast_probe
        try:
            step_res = await wf.exploration.implement_item(probe_slot, probe_id)
        finally:
            claude_ex.explore_hook = None
        fast_item = wf.exploration_pool.get(probe_id)
        probe_entry = wf.experiments.entries.get(probe_id)
        probe_hint = probe_entry.hint if probe_entry is not None else None
        if (
            not isinstance(step_res, NewExplorationRound)
            or probe_id not in wf.exploration.in_flight_experiments
            or fast_item.checker_name is not None
            or fast_item.status != "queued_for_experiment"
            or probe_hint is None
            or probe_hint.priority != "high"
            or probe_hint.evaluation_mode != "screen"
        ):
            raise AssertionError(
                f"Expected `implement_item` to detach async experiment immediately without Checker gate, "
                f"got res={step_res!r}, item={fast_item}, hint={probe_hint}"
            )
        wf.experiments.finish_measurement(
            probe_id,
            ExperimentReport(
                text="Probe 1-GPU screen finished.",
                summary="1280 tok/s",
                resources_released=True,
                experiment_commands=["python engine.py"],
                estimated_seconds=20,
            ),
        )
        await asyncio.sleep(0.02)
        if probe_id not in wf.exploration.ready_to_conclude:
            raise AssertionError(
                f"Expected settled async experiment #{probe_id} to land in `ready_to_conclude`, "
                f"got {list(wf.exploration.ready_to_conclude)}"
            )

        # Verify tree-lookahead parent eligibility: branching from an unscreened `exploring` parent
        # fails, whereas a Stage-1-evaluated (`prior_stage_evaluations` non-empty) parent is allowed!
        from mcp.server.mcpserver.exceptions import ToolError

        from forersi.workflow_runtimes.base_agent import (
            ExpectedToolCalls,
            StepToolCalls,
        )
        from forersi.workflow_runtimes.experiment_report import (
            ExperimentMetricResult,
            MetricTarget,
        )
        from forersi.workflows.task.default.agents.explorer.tools import (
            submit_exploration_item,
        )

        rec_lookahead = wf.session_directory / "lookahead-rec.md"
        write_private_text(rec_lookahead, "## Lookahead Child\nBuild on Stage-1 winner.\n")
        claude_ex.record_draft_path = rec_lookahead
        claude_ex.spec_draft_path = None
        claude_ex.current_exploration_item_id = None
        claude_ex.step_tool_calls = StepToolCalls(
            ExpectedToolCalls(
                step="select_direction", tools=frozenset({"submit_exploration_item"})
            ),
            attempt_number=1,
        )
        try:
            await submit_exploration_item(
                name="Unscreened Child",
                description="Should reject unscreened exploring parent",
                parent_exploration_ids=[id1],
                code_workspace_path=None,
                explorer=claude_ex,
            )
        except ToolError:
            pass
        else:
            raise AssertionError("Expected unscreened `exploring` parent to be rejected.")
        from forersi.workflow_runtimes.experiment_report import StageEvaluationRecord

        wf.exploration_pool.update(
            id1,
            code_workspace_path=str(probe_ws),
            prior_stage_durations=[20],
            prior_stage_evaluations=[
                StageEvaluationRecord(
                    stage=1,
                    duration_seconds=20,
                    measurements=[
                        ExperimentMetricResult(
                            condition="c1",
                            metric="tok_s",
                            unit="tok/s",
                            direction="higher",
                            status="reference",
                            value=None,
                            evidence="skipped in fast screen",
                        ),
                        ExperimentMetricResult(
                            condition="c16",
                            metric="tok_s",
                            unit="tok/s",
                            direction="higher",
                            status="reference",
                            value=1290.0,
                            evidence="probe.json",
                        ),
                    ],
                )
            ],
        )
        lookahead_brief = write_frontier_brief(
            wf.exploration_pool,
            "Optimize QKV fused kernel throughput",
        ).read_text(encoding="utf-8")
        if "lookahead stage 1: c16/tok_s=1290 tok/s" not in lookahead_brief:
            raise AssertionError(
                f"Expected `write_frontier_brief` to skip null stage measurements cleanly:\n{lookahead_brief}"
            )
        claude_ex.step_tool_calls = StepToolCalls(
            ExpectedToolCalls(
                step="select_direction", tools=frozenset({"submit_exploration_item"})
            ),
            attempt_number=1,
        )
        lookahead_sub = await submit_exploration_item(
            name="Lookahead Child",
            description="Valid lookahead branch off Stage-1 screened parent",
            parent_exploration_ids=[id1],
            code_workspace_path=None,
            explorer=claude_ex,
        )
        id2_look = lookahead_sub["exploration_id"]
        if wf.exploration_pool.get(id2_look).parent_exploration_ids != [id1]:
            raise AssertionError(
                "Expected Stage-1-screened in-flight parent to pass lookahead check."
            )

        # Multi-layer lookahead deepening: unscreened 2nd-layer child is rejected until `id2_look`
        # passes a fast screen, then 2nd-layer deepening succeeds and blocks if ancestor `id1` retires.
        claude_ex.current_exploration_item_id = None
        claude_ex.step_tool_calls = StepToolCalls(
            ExpectedToolCalls(
                step="select_direction", tools=frozenset({"submit_exploration_item"})
            ),
            attempt_number=1,
        )
        try:
            await submit_exploration_item(
                name="Unscreened Layer2",
                description="Must reject unscreened 2nd-layer lookahead parent",
                parent_exploration_ids=[id2_look],
                code_workspace_path=None,
                explorer=claude_ex,
            )
        except ToolError:
            pass
        else:
            raise AssertionError("Expected unscreened 2nd-layer lookahead parent to be rejected.")

        ws_l2 = Path(
            wf.exploration_pool.get(id2_look).code_workspace_path
            or (wf.workspaces_directory / "look2")
        )
        ws_l2.mkdir(parents=True, exist_ok=True)
        write_private_text(ws_l2 / "layer2.py", "x = 2\n")
        wf.exploration_pool.update(
            id2_look,
            code_workspace_path=str(ws_l2),
            prior_stage_durations=[15],
            prior_stage_evaluations=[
                StageEvaluationRecord(
                    stage=1,
                    duration_seconds=15,
                    measurements=[
                        ExperimentMetricResult(
                            condition="c16",
                            metric="tok_s",
                            unit="tok/s",
                            direction="higher",
                            status="reference",
                            value=1380.0,
                            evidence="probe2.json",
                        )
                    ],
                )
            ],
        )
        claude_ex.step_tool_calls = StepToolCalls(
            ExpectedToolCalls(
                step="select_direction", tools=frozenset({"submit_exploration_item"})
            ),
            attempt_number=1,
        )
        lookahead_l2 = await submit_exploration_item(
            name="Lookahead Layer2",
            description="2nd-layer deepening down screen-verified subtree",
            parent_exploration_ids=[id2_look],
            code_workspace_path=None,
            explorer=claude_ex,
        )
        if wf.exploration_pool.get(lookahead_l2["exploration_id"]).parent_exploration_ids != [
            id2_look
        ]:
            raise AssertionError(
                "Expected 2nd-layer screen-verified lookahead branch to be accepted."
            )

        wf.exploration_pool.update(id1, status="retired")
        claude_ex.current_exploration_item_id = None
        claude_ex.step_tool_calls = StepToolCalls(
            ExpectedToolCalls(
                step="select_direction", tools=frozenset({"submit_exploration_item"})
            ),
            attempt_number=1,
        )
        try:
            await submit_exploration_item(
                name="Broken Ancestor Layer3",
                description="Must reject lookahead child whose upstream ancestor retired non-leader",
                parent_exploration_ids=[id2_look],
                code_workspace_path=None,
                explorer=claude_ex,
            )
        except ToolError:
            pass
        else:
            raise AssertionError(
                "Expected lookahead subtree with retired non-leader ancestor to be rejected."
            )
        wf.exploration_pool.update(id1, status="exploring")

        kb_entry_file = wf.knowledge_base.kind_directory("knowledge") / "kernels" / "tile-bounds.md"
        write_private_text(
            kb_entry_file,
            (
                "# Tile Bounds\n\n"
                "Fused QKV kernels with 128-row tiles spill shared memory above 96 KB on SM80, "
                "halving CTA occupancy and regressing C=16 throughput; capping tiles at 64 rows "
                "restores 2-CTA residency as verified on #1.\n\n"
                "## Motivation\n\n"
                "Naive fused QKV tile sweeps often pick 128x128 blocks to maximize register reuse, "
                "ignoring per-SM shared-memory allocation granularity on A100 (164 KB total). Once "
                "double-buffered stages exceed 82 KB per CTA, SM occupancy drops from 2 CTAs to 1 CTA "
                "and HBM latency can no longer be hidden under medium batch concurrency.\n\n"
                "## Principles and Analysis\n\n"
                "Two 64-row CTAs consume 64 KB SMEM each (128 KB total <= 164 KB).\n\n"
                "## Method\n\n"
                "Cap `BLOCK_M <= 64` when double-buffering `FP16` QKV tiles on SM80.\n\n"
                "## Results and Boundaries\n\n"
                "Delivers +29% C=16 throughput on #1; revisit on SM90 (228 KB SMEM).\n\n"
                "## References\n\n"
                "Exploration #1 (`artifacts/probe.json`).\n"
            ),
        )
        wf.knowledge_base.record(
            "knowledge",
            "kernels/tile-bounds.md",
            "Tile=128 saturates 96 KB SMEM; keep tile<=64 for 2-CTA occupancy.",
        )
        kb_brief_text = write_frontier_brief(
            wf.exploration_pool,
            "Optimize QKV fused kernel throughput",
            knowledge_base=wf.knowledge_base,
        ).read_text(encoding="utf-8")
        if (
            "## Knowledge Base Digest" not in kb_brief_text
            or "kernels/tile-bounds.md" not in kb_brief_text
        ):
            raise AssertionError(
                f"Expected `write_frontier_brief` to render `Knowledge Base Digest`:\n{kb_brief_text}"
            )

        # Exercise `ExplorationSubflow.run()` + `ExperimentSubflow.run()` end-to-end across
        # `#0` setup, async decoupled `explorers` + `experimenters` + `AttachedCheckerSidecar`,
        # `advance_experiment` in-node stage promotion, 2-step `Verifier -> Checker`, and completion.
        from forersi.workflow_runtimes.base_agent import StepToolCalls
        from forersi.workflow_runtimes.experiment_report import (
            ExperimentReportSubmission,
        )
        from forersi.workflows.task.default.agents.experimenter import ExperimenterAgent
        from forersi.workflows.task.default.agents.experimenter.tools import (
            submit_experiment_report,
        )
        from forersi.workflows.task.default.agents.explorer.tools import (
            ConclusionDecision,
            report_no_viable_direction,
            submit_exploration_update,
            submit_next_action,
        )

        sub_sess = sess.parent / "slot-subflow-session"
        sub_wf = TaskDefaultWorkflow(WorkflowConfig(), sub_sess, cache_directory=cache)
        sub_wf.checker_sidecar = sub_wf.build_checker_sidecar("w1")
        sub_wf.exploration = ExplorationSubflow(sub_wf, "w1")
        sub_wf.experiments = ExperimentSubflow(sub_wf, "w1")
        slot_roles = {
            "Explorer": [AgentAllocation(harness="codex", model="gpt-5.4", effort="high", quota=4)],
            "Checker": [
                AgentAllocation(harness="claude", model="claude-opus-4-6", effort="high", quota=1)
            ],
            "Experimenter": [
                AgentAllocation(harness="codex", model="gpt-5.4", effort="high", quota=1)
            ],
        }
        sub_rev = sub_wf.task.publish_task(
            TaskSubmission(
                goal="Verify decoupled ExplorerSlot, AttachedCheckerSidecar, and ExperimentSubflow lifecycle",
                constraints=TaskConstraints(
                    common_constraints={},
                    resources=Resource(
                        deployment_resources={},
                        experiment_resources=ExperimentResources(
                            units={"gpu0": "A100", "gpu1": "A100"}
                        ),
                    ),
                    stop_conditions=[],
                    time_budget=None,
                ),
                agent_team=AgentTeam(
                    roles=slot_roles, watchdog_interval_seconds=None, team_comments=[]
                ),
                environment_variables={},
                task_comments=[],
            )
        )
        async with sub_wf.agent_scheduler.role_quota_update(slot_roles):
            pass
        sub_wf.experiments.request_team_update(None, sub_rev)

        proposed_candidate = False
        candidate_proposed = asyncio.Event()
        explorer_parked_once = asyncio.Event()
        reviewed_pub_ids: list[str] = []
        propose_calls_by_agent: dict[str, int] = {}
        explorer_reset_calls = 0
        max_pre_baseline_explorers = 0

        def bind_noop_runtime(agent_obj: Any, *, count_explorer_resets: bool = False) -> None:
            async def noop_async(*s_args: Any, **s_kwargs: Any) -> None:
                return None

            async def track_reset() -> None:
                nonlocal explorer_reset_calls
                explorer_reset_calls += 1

            agent_obj.agent_runtime.start = noop_async
            agent_obj.agent_runtime.close = noop_async
            agent_obj.agent_runtime.reset_conversation = (
                track_reset if count_explorer_resets else noop_async
            )

        class SlotExplorer(ExplorerAgent):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                bind_noop_runtime(self, count_explorer_resets=True)

            async def study_framework(self, task_file: Path) -> None:
                del task_file
                if "0" not in self.workflow.exploration.in_flight_experiments:
                    raise AssertionError(
                        "Expected cold-start `#0` baseline to be queued onto `ExperimentSubflow` before `study_framework` runs."
                    )
                write_private_text(self.workflow.target_profile_path, "# Target Profile\n")

            async def prepare_baseline(
                self, *, allow_reference_adoption: bool = True, feedback: str | None = None
            ) -> None:
                del allow_reference_adoption, feedback
                b_ws = self.workspaces_directory / "0-baseline"
                provision_workspace_checkout(git_base, b_ws)
                rec = self.drafts_directory / "b-rec.md"
                spc = self.drafts_directory / "b-spc.md"
                write_private_text(rec, "## Baseline #0\nUnmodified checkout.\n")
                write_private_text(spc, "Measure c16 tok_s on baseline.")
                self.record_draft_path = rec
                self.spec_draft_path = spc
                self.step_tool_calls = StepToolCalls(
                    ExpectedToolCalls(
                        step="prepare_baseline", tools=frozenset({"submit_exploration_item"})
                    ),
                    attempt_number=1,
                )
                try:
                    await submit_exploration_item(
                        name="Baseline",
                        description="Clean reference",
                        parent_exploration_ids=[],
                        code_workspace_path=str(b_ws),
                        target_metrics=[
                            MetricTarget(
                                condition="c16",
                                metric="tok_s",
                                unit="tok/s",
                                direction="higher",
                            )
                        ],
                        explorer=self,
                    )
                finally:
                    self.step_tool_calls = None

            async def propose_direction(
                self, feedback: str | None, required_parent_exploration_id: str | None
            ) -> str | None:
                del feedback
                nonlocal max_pre_baseline_explorers, proposed_candidate
                if not self.workflow.exploration.baseline_settled:
                    live_slots = sum(
                        1 for s in self.workflow.exploration.slots.values() if s.is_working_slot()
                    )
                    max_pre_baseline_explorers = max(max_pre_baseline_explorers, live_slots)
                propose_calls_by_agent[self.agent_name] = (
                    propose_calls_by_agent.get(self.agent_name, 0) + 1
                )
                self.current_exploration_item_id = None
                self.required_parent_exploration_id = required_parent_exploration_id
                self.reported_no_viable_direction = False
                if not proposed_candidate:
                    proposed_candidate = True
                    rec = self.drafts_directory / f"{self.agent_name}-prop.md"
                    write_private_text(rec, "## Candidate\nTwo-stage fused kernel.\n")
                    self.record_draft_path = rec
                    self.spec_draft_path = None
                    self.step_tool_calls = StepToolCalls(
                        ExpectedToolCalls(
                            step="select_direction",
                            tools=frozenset(
                                {"submit_exploration_item", "report_no_viable_direction"}
                            ),
                            require_all=False,
                        ),
                        attempt_number=1,
                    )
                    try:
                        await submit_exploration_item(
                            name="Fused Kernel",
                            description="Screen then full benchmark",
                            parent_exploration_ids=["0"],
                            code_workspace_path=None,
                            target_metrics=[
                                MetricTarget(
                                    condition="c16",
                                    metric="tok_s",
                                    unit="tok/s",
                                    direction="higher",
                                )
                            ],
                            explorer=self,
                        )
                    finally:
                        self.step_tool_calls = None
                    candidate_proposed.set()
                    return self.current_exploration_item_id

                self.step_tool_calls = StepToolCalls(
                    ExpectedToolCalls(
                        step="select_direction",
                        tools=frozenset({"report_no_viable_direction"}),
                    ),
                    attempt_number=1,
                )
                try:
                    await report_no_viable_direction("No further viable work.", explorer=self)
                finally:
                    self.step_tool_calls = None
                explorer_parked_once.set()
                return None

            async def explore_item(self, exploration_item_id: str, feedback: str | None) -> bool:
                del feedback
                self.current_exploration_item_id = exploration_item_id
                item = self.workflow.exploration_pool.get(exploration_item_id)
                assert item.code_workspace_path is not None
                stage_num = len(item.prior_stage_durations) + 1
                write_private_text(
                    Path(item.code_workspace_path) / "engine.py",
                    f"VERSION = {stage_num + 1}\n",
                )
                rec = self.drafts_directory / f"item-{exploration_item_id}-rec.md"
                spc = self.drafts_directory / f"item-{exploration_item_id}-spc.md"
                write_private_text(rec, f"Implemented stage {stage_num}.\n")
                write_private_text(spc, f"Run stage {stage_num} benchmark.\n")
                self.record_draft_path = rec
                self.spec_draft_path = spc
                self.step_tool_calls = StepToolCalls(
                    ExpectedToolCalls(
                        step="exploration", tools=frozenset({"submit_exploration_update"})
                    ),
                    attempt_number=1,
                )
                try:
                    await submit_exploration_update(
                        exploration_id=exploration_item_id,
                        has_experiment=True,
                        evaluation_mode="screen" if stage_num == 1 else "full",
                        explorer=self,
                    )
                finally:
                    self.step_tool_calls = None
                return True

            async def conclude_exploration(
                self, exploration_item_id: str, feedback: str | None
            ) -> ConclusionDecision | None:
                del feedback
                self.current_exploration_item_id = exploration_item_id
                self.next_action = None
                item = self.workflow.exploration_pool.get(exploration_item_id)
                rec = self.drafts_directory / f"item-{exploration_item_id}-conc.md"
                write_private_text(rec, f"Concluded #{exploration_item_id}.\n")
                self.record_draft_path = rec
                self.step_tool_calls = StepToolCalls(
                    ExpectedToolCalls(
                        step="conclude_exploration", tools=frozenset({"submit_next_action"})
                    ),
                    attempt_number=1,
                )
                try:
                    if exploration_item_id == "0":
                        await submit_next_action(
                            exploration_id="0",
                            action="start_new_round",
                            analysis_summary="Baseline settled at 1000 tok/s.",
                            adopted_conditions=["c16"],
                            publish=True,
                            explorer=self,
                        )
                    elif not item.prior_stage_durations:
                        await submit_next_action(
                            exploration_id=exploration_item_id,
                            action="advance_experiment",
                            analysis_summary="Screen passed; advance to full valid run.",
                            adopted_conditions=[],
                            publish=False,
                            explorer=self,
                        )
                    else:
                        await submit_next_action(
                            exploration_id=exploration_item_id,
                            action="start_new_round",
                            analysis_summary="Full evaluation reached 1300 tok/s (+30%).",
                            adopted_conditions=["c16"],
                            publish=True,
                            explorer=self,
                        )
                finally:
                    self.step_tool_calls = None
                return self.next_action

        class SlotVerifier(VerifierAgent):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                bind_noop_runtime(self)

            async def verify_candidate(self, **kwargs: Any) -> VerificationProbeDecision:
                cand = kwargs["candidate"]
                return VerificationProbeDecision(
                    passed=True,
                    probe_summary=f"Isolated Step-1 Verifier passed #{cand.exploration_id}.",
                    invalidate_measurements=False,
                )

        class SlotChecker(SidecarCheckerAgent):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                bind_noop_runtime(self)

            async def review_publication_batch(
                self,
                *,
                target_session_dir: Path,
                target_pool: Any,
                revision: Any,
                specs: Any,
                conversation_records: Any = None,
                validate_conclusion_fn: Any = None,
            ) -> Any:
                del target_session_dir, conversation_records
                verdicts: list[PublicationVerdict] = []
                for spec in specs:
                    reviewed_pub_ids.append(spec.item_id)
                    verdicts.append(
                        PublicationVerdict(
                            exploration_item_id=spec.item_id,
                            approved=True,
                            made_progress=True,
                            adopted_conditions=None,
                            reason=f"Verified publication for #{spec.item_id}.",
                        )
                    )
                validated = validate_publication_check(
                    target_pool=target_pool,
                    target_revision=revision,
                    active_specs=specs,
                    submission=PublicationCheck(verdicts=verdicts),
                    validate_conclusion_fn=validate_conclusion_fn,
                )
                checker_model, _ = self.agent_runtime.model_selection()
                return commit_publication_check(
                    target_pool=target_pool,
                    active_specs=specs,
                    checker_name=self.agent_name,
                    checker_model=checker_model,
                    submission=validated,
                )

        class SlotExperimenter(ExperimenterAgent):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                bind_noop_runtime(self)

            async def study_framework(self, task_file: Path) -> None:
                del task_file
                write_private_text(self.workflow.runbook_path, "# Experiment Runbook\n")

            async def run_experiments(
                self,
                assignments: Any = (),
                *,
                menu_item_ids: Any = (),
                **kwargs: Any,
            ) -> str | None:
                from forersi.workflows.task.default.agents.experimenter.tools import (
                    claim_experiment,
                )
                from forersi.workflows.task.default.subflows.experiment_leases import (
                    free_units as pool_free_units,
                )

                del kwargs
                target_ids = [eid for eid, _ in assignments]
                if not target_ids and menu_item_ids:
                    for mid in menu_item_ids:
                        free_now = list(pool_free_units(self.workflow.experiments))
                        if not free_now:
                            break
                        await claim_experiment(
                            exploration_id=str(mid),
                            resource_ids=free_now[:1],
                            reason="Claimed from candidate menu",
                            experimenter=self,
                        )
                        target_ids.append(str(mid))
                for eid in target_ids:
                    item = self.workflow.exploration_pool.get(eid)
                    if eid == "0":
                        await asyncio.wait_for(candidate_proposed.wait(), timeout=5.0)
                        status_val: Any = "valid"
                        measured_val = 1000.0
                    elif not item.prior_stage_durations:
                        await asyncio.wait_for(explorer_parked_once.wait(), timeout=5.0)
                        status_val = "reference"
                        measured_val = 1280.0
                    else:
                        status_val = "valid"
                        measured_val = 1300.0
                        from forersi.workflows.task.default.agents.experimenter.tools import (
                            track_experiment,
                        )

                        await track_experiment(
                            exploration_id=eid,
                            state="running",
                            note="host=zxcpu1 CUDA_VISIBLE_DEVICES=2 port=30102",
                            experiment_commands=["python engine.py"],
                            estimated_seconds=10,
                            experimenter=self,
                        )
                    rep_md = self.workflow.exploration_pool.item_file(
                        eid, "experiment_report.md", name=item.name
                    )
                    rep_json = self.workflow.exploration_pool.item_file(
                        eid, "experiment_report.json", name=item.name
                    )
                    write_private_text(rep_md, f"Measured {measured_val} tok/s.\n")
                    write_private_text(
                        rep_json,
                        ExperimentReportSubmission(
                            exploration_id=eid,
                            experiment_commands=["python engine.py"],
                            estimated_seconds=10,
                            experiment_summary=f"{measured_val} tok/s",
                            resources_released=True,
                            measurements=[
                                ExperimentMetricResult(
                                    condition="c16",
                                    metric="tok_s",
                                    unit="tok/s",
                                    direction="higher",
                                    status=status_val,
                                    value=measured_val,
                                    evidence="engine.py",
                                )
                            ],
                        ).model_dump_json(indent=2),
                    )
                    await submit_experiment_report(exploration_id=eid, experimenter=self)
                return None

        sub_orig_create = sub_wf.agent_scheduler.create_agent
        role_map: dict[Any, Any] = {
            ExplorerAgent: SlotExplorer,
            ExperimenterAgent: SlotExperimenter,
        }

        async def create_slot_agent(**kwargs: Any) -> Any:
            target_cls = kwargs.get("agent_class")
            sub_cls = role_map.get(target_cls)
            if sub_cls is not None:
                sub_wf.agent_scheduler.quotas[sub_cls] = sub_wf.agent_scheduler.quotas[target_cls]
                created = await sub_orig_create(**{**kwargs, "agent_class": sub_cls})
                slot_entry = sub_wf.agent_scheduler.active_agents.pop(created)
                sub_wf.agent_scheduler.active_agents[created] = (target_cls, slot_entry[1])
                sub_wf.agent_scheduler.quotas.pop(sub_cls, None)
                return created
            return await sub_orig_create(**kwargs)

        sub_wf.agent_scheduler.create_agent = create_slot_agent  # type: ignore[method-assign]
        sub_checker_wf = await sub_wf.checker_sidecar.ensure_started()
        sub_checker_orig_create = sub_checker_wf.agent_scheduler.create_agent
        sub_checker_role_map: dict[Any, Any] = {
            VerifierAgent: SlotVerifier,
            SidecarCheckerAgent: SlotChecker,
        }

        async def create_slot_checker_agent(**kwargs: Any) -> Any:
            target_cls = kwargs.get("agent_class")
            sub_cls = sub_checker_role_map.get(target_cls)
            if sub_cls is not None:
                sub_checker_wf.agent_scheduler.quotas[sub_cls] = (
                    sub_checker_wf.agent_scheduler.quotas[target_cls]
                )
                created = await sub_checker_orig_create(**{**kwargs, "agent_class": sub_cls})
                slot_entry = sub_checker_wf.agent_scheduler.active_agents.pop(created)
                sub_checker_wf.agent_scheduler.active_agents[created] = (
                    target_cls,
                    slot_entry[1],
                )
                sub_checker_wf.agent_scheduler.quotas.pop(sub_cls, None)
                return created
            return await sub_checker_orig_create(**kwargs)

        sub_checker_wf.agent_scheduler.create_agent = create_slot_checker_agent  # type: ignore[method-assign]
        exp_runner = asyncio.create_task(sub_wf.experiments.run())
        try:
            await asyncio.wait_for(sub_wf.exploration.run(), timeout=20.0)
        finally:
            sub_wf.shutting_down = True
            exp_runner.cancel()
            await asyncio.gather(exp_runner, return_exceptions=True)
            sub_checker_wf.agent_scheduler.create_agent = sub_checker_orig_create  # type: ignore[method-assign]
            await sub_wf.checker_sidecar.close()

        settled_0 = sub_wf.exploration_pool.get("0")
        settled_1 = sub_wf.exploration_pool.get("1")
        warm_notes = [st.note for st in sub_wf.experiments.unit_warm_states.values()]
        if (
            settled_0.status != "mature"
            or settled_1.status != "mature"
            or settled_1.adopted_conditions != ["c16"]
            or len(settled_1.prior_stage_durations) != 1
            or not sub_wf.exploration.baseline_settled
            or bool(sub_wf.experiments.entries)
            or sorted(reviewed_pub_ids) != ["0", "1"]
            or max_pre_baseline_explorers < 1
            or max_pre_baseline_explorers > 4
            or not (4 <= len(propose_calls_by_agent) <= 5)
            or explorer_reset_calls != 0
            or "host=zxcpu1 CUDA_VISIBLE_DEVICES=2 port=30102" not in warm_notes
            or not settled_1.code_workspace_path
            or not Path(settled_1.code_workspace_path).is_dir()
        ):
            raise AssertionError(
                f"Unexpected `ExplorationSubflow.run()` + `ExperimentSubflow.run()` end state: "
                f"#0={settled_0.status}, #1={settled_1.status} (stages={settled_1.prior_stage_durations}, "
                f"adopted={settled_1.adopted_conditions}), reviewed_pub={reviewed_pub_ids}, "
                f"max_pre_baseline={max_pre_baseline_explorers}, proposes={propose_calls_by_agent}, "
                f"resets={explorer_reset_calls}, warm_notes={warm_notes}, "
                f"entries={list(sub_wf.experiments.entries)}"
            )

        # Verify default `elastic_slots=False` keeps total non-dormant role slots bounded by
        # `quota`, and opt-in per-role (`AgentAllocation.elastic_slots=True`) or workflow-level
        # (`WorkflowConfig(elastic_slots=True)`) elasticity opens `2 * quota` slots across roles.
        elastic_wf = TaskDefaultWorkflow(
            WorkflowConfig(),
            sess.parent / "elastic-queued-spawn-check",
            cache_directory=cache,
        )
        elastic_wf.exploration = ExplorationSubflow(elastic_wf, "")
        elastic_sub = elastic_wf.exploration
        elastic_sub.baseline_initialized = True
        elastic_sub.baseline_settled = True
        elastic_wf.shared_directory.mkdir(parents=True, exist_ok=True)
        write_private_text(elastic_wf.shared_directory / "target_profile.md", "# Target Profile\n")
        async with elastic_wf.agent_scheduler.role_quota_update(
            {ExplorerAgent.role_name: [AgentAllocation(model="gpt-5.4", effort="high", quota=4)]}
        ):
            pass
        elastic_orig_create = elastic_wf.agent_scheduler.create_agent

        async def create_elastic_agent(**kwargs: Any) -> Any:
            target_cls = kwargs.get("agent_class")
            if target_cls is ExplorerAgent:
                elastic_wf.agent_scheduler.quotas[SlotExplorer] = elastic_wf.agent_scheduler.quotas[
                    ExplorerAgent
                ]
                created = await elastic_orig_create(**{**kwargs, "agent_class": SlotExplorer})
                entry = elastic_wf.agent_scheduler.active_agents.pop(created)
                elastic_wf.agent_scheduler.active_agents[created] = (ExplorerAgent, entry[1])
                elastic_wf.agent_scheduler.quotas.pop(SlotExplorer, None)
                return created
            return await elastic_orig_create(**kwargs)

        elastic_wf.agent_scheduler.create_agent = create_elastic_agent  # type: ignore[method-assign]
        elastic_wf.exploration_pool.add(
            ExplorationItem(name="Baseline", description="#0", status="mature"),
            task_revision_number=1,
        )
        for q_idx in (1, 2, 3):
            qid = elastic_wf.exploration_pool.add(
                ExplorationItem(
                    name=f"Queued {q_idx}",
                    description=f"Queued branch {q_idx}",
                    parent_exploration_ids=["0"],
                    status="queued_for_experiment",
                    explorer_name=f"explorer-{q_idx}",
                ),
                task_revision_number=1,
            )
            q_slot = await elastic_sub.allocate_new_slot()
            assert q_slot is not None
            q_slot.awaiting_experiment_id = qid
            await elastic_sub.park_slot_waiting(q_slot)
        w_slot4 = await elastic_sub.allocate_new_slot()
        assert w_slot4 is not None
        w_slot4.driver_task = asyncio.create_task(asyncio.sleep(30))
        spawned_drivers: list[str] = []

        async def stub_run_elastic_slot(slot_arg: Any) -> None:
            spawned_drivers.append(slot_arg.explorer_name)
            await asyncio.sleep(30)

        elastic_sub.run_slot = stub_run_elastic_slot  # type: ignore[method-assign]
        try:
            async with asyncio.TaskGroup() as el_tg:
                await elastic_sub.reconcile_explorer_pool(4, el_tg)
                await asyncio.sleep(0.02)
                if spawned_drivers or len(elastic_sub.slots) != 4:
                    raise AssertionError(
                        f"Expected default `elastic_slots=False` to spawn 0 extra slots, got {spawned_drivers}"
                    )
                if elastic_wf.agent_scheduler.max_role_slots(
                    ExperimenterAgent, 2
                ) != 2 or elastic_wf.agent_scheduler.is_role_elastic(ExperimenterAgent):
                    raise AssertionError("Expected default Experimenter `elastic_slots=False`.")
                async with elastic_wf.agent_scheduler.role_quota_update(
                    {
                        ExplorerAgent.role_name: [
                            AgentAllocation(
                                model="gpt-5.4", effort="high", quota=4, elastic_slots=True
                            )
                        ],
                        ExperimenterAgent.role_name: [
                            AgentAllocation(
                                model="gpt-5.4", effort="high", quota=2, elastic_slots=True
                            )
                        ],
                    }
                ):
                    pass
                if elastic_wf.agent_scheduler.max_role_slots(ExperimenterAgent, 2) != 4:
                    raise AssertionError(
                        "Expected per-role `elastic_slots=True` to double Experimenter slot ceiling to 4."
                    )
                await elastic_sub.reconcile_explorer_pool(4, el_tg)
                await asyncio.sleep(0.02)
                if spawned_drivers != ["explorer-5", "explorer-6", "explorer-7"] or (
                    sum(1 for s in elastic_sub.slots.values() if s.is_working_slot()) != 4
                ):
                    raise AssertionError(
                        f"Expected opt-in elastic spawn of explorer-5..7 while explorer-1..3 await queued experiments, got {spawned_drivers}"
                    )
                # Verify `2 * quota` (`8` total slots for `quota=4`) ceiling prevents unbounded
                # `explorer-9+` spawning when all `8` slots enter `awaiting_experiment_id`.
                for s_name in ("explorer-4", "explorer-5", "explorer-6", "explorer-7"):
                    s_cur = elastic_sub.slots[s_name]
                    if s_cur.driver_task is not None and not s_cur.driver_task.done():
                        s_cur.driver_task.cancel()
                        with suppress(asyncio.CancelledError):
                            await s_cur.driver_task
                    s_cur.driver_task = None
                    qid_next = elastic_wf.exploration_pool.add(
                        ExplorationItem(
                            name=f"Queued {s_name}",
                            description=f"Queued branch for {s_name}",
                            parent_exploration_ids=["0"],
                            status="queued_for_experiment",
                            explorer_name=s_name,
                        ),
                        task_revision_number=1,
                    )
                    s_cur.awaiting_experiment_id = qid_next
                    await elastic_sub.park_slot_waiting(s_cur)
                await elastic_sub.reconcile_explorer_pool(4, el_tg)
                await asyncio.sleep(0.02)
                if (
                    spawned_drivers
                    != [
                        "explorer-5",
                        "explorer-6",
                        "explorer-7",
                        "explorer-8",
                    ]
                    or "explorer-9" in elastic_sub.slots
                ):
                    raise AssertionError(
                        f"Expected `2 * quota` cap (explorer-8 max) to block unbounded spawning, got {spawned_drivers}, slots={list(elastic_sub.slots)}"
                    )
                for s_obj in list(elastic_sub.slots.values()):
                    if s_obj.driver_task is not None and not s_obj.driver_task.done():
                        s_obj.driver_task.cancel()
                        with suppress(asyncio.CancelledError):
                            await s_obj.driver_task
        finally:
            if w_slot4.driver_task is not None and not w_slot4.driver_task.done():
                w_slot4.driver_task.cancel()
                with suppress(asyncio.CancelledError):
                    await w_slot4.driver_task

        # Verify file-pointer conclusion context (`exploration_record_path`, `code_workspace_path`)
        # renders primary paths and continuation guidance without inlining truncated file bodies.
        item1_rec_path = sub_wf.exploration_pool.exploration_record_path("1", name=settled_1.name)
        conc_rendered = sub_wf.render_role_prompt(
            "explorer/conclude_exploration.j2",
            {
                "task_file": sub_wf.task.current_revision_file,
                "feedback": None,
                "exploration_item": settled_1,
                "exploration_record_path": item1_rec_path,
                "comparison_catalog": sub_wf.exploration_pool.comparison_catalog(),
                "record_draft_path": sub_sess / "conc-draft.md",
                "tool": "submit_next_action",
            },
        )
        if (
            str(item1_rec_path) not in conc_rendered
            or str(settled_1.code_workspace_path) not in conc_rendered
            or "Two-stage fused kernel." in conc_rendered
            or 'reserve `"continue_exploration"` only when opening an immediate direct child node'
            not in conc_rendered
        ):
            raise AssertionError(
                f"Expected primary file paths (without inline truncated `record.md`) and continuation guidance in `conclude_exploration.j2`:\n{conc_rendered}"
            )

        # Verify real `drive_item -> conclude_item` self-retirement (`publish=False`,
        # `action="continue_exploration"`), Priority-1 `ready_to_conclude` preemption, backpressure
        # gating, and unprovisioned-child workspace protection preserve continuation checkouts.
        from forersi.workflows.task.default.checkpoint import load_checkpoint

        cont_parent_ws = sub_wf.workspaces_directory / "retired-cont-parent"
        cont_parent_ws.mkdir(parents=True, exist_ok=True)
        write_private_text(cont_parent_ws / "parent.py", "PARENT = 1\n")
        cont_parent_id = sub_wf.exploration_pool.add(
            ExplorationItem(
                name="Retired Continuation Parent",
                description="Self-retired after isolating partial kernel gain",
                status="exploring",
                parent_exploration_ids=["0"],
                code_workspace_path=str(cont_parent_ws),
                experiment_result="Measured 950 tok/s.",
            ),
            task_revision_number=1,
        )
        ready_item_ws = sub_wf.workspaces_directory / "settled-ready-item"
        ready_item_ws.mkdir(parents=True, exist_ok=True)
        write_private_text(ready_item_ws / "ready.py", "READY = 1\n")
        ready_item_id = sub_wf.exploration_pool.add(
            ExplorationItem(
                name="Settled Ready Item",
                description="Finished measurement awaiting Priority-1 conclusion",
                status="exploring",
                parent_exploration_ids=["0"],
                code_workspace_path=str(ready_item_ws),
                experiment_result="Measured 900 tok/s.",
            ),
            task_revision_number=1,
        )
        saved_settled_total = sub_wf.exploration.settled_candidates_total
        saved_startup_audit = sub_wf.exploration.startup_audit_requested
        test_slot = sub_wf.exploration.slot("explorer-1")
        slot_ex = await sub_wf.exploration.ensure_slot_explorer(test_slot)
        assert slot_ex is not None
        test_slot.dormant = False
        test_slot.idle_search_state = None
        test_slot.enter_conclude(cont_parent_id)
        orig_conclude_exploration = slot_ex.conclude_exploration
        orig_reset_conversation = slot_ex.reset_conversation
        reset_calls = 0

        async def stub_conclude_continue(
            item_id_arg: str, feedback_arg: str | None
        ) -> ConclusionDecision:
            del feedback_arg
            sub_wf.exploration_pool.update(
                item_id_arg,
                analysis_summary="Partial kernel gain isolated for direct child continuation.",
            )
            return ConclusionDecision(
                action="continue_exploration",
                summary="Partial kernel gain isolated for direct child continuation.",
                publish=False,
            )

        async def count_reset() -> bool:
            nonlocal reset_calls
            reset_calls += 1
            return False

        slot_ex.conclude_exploration = stub_conclude_continue  # type: ignore[method-assign]
        slot_ex.reset_conversation = count_reset  # type: ignore[method-assign]
        try:
            cont_decision = await sub_wf.exploration.drive_item(test_slot, cont_parent_id)
        finally:
            slot_ex.conclude_exploration = orig_conclude_exploration  # type: ignore[method-assign]
            slot_ex.reset_conversation = orig_reset_conversation  # type: ignore[method-assign]
            sub_wf.exploration.settled_candidates_total = saved_settled_total
            sub_wf.exploration.startup_audit_requested = saved_startup_audit
        if reset_calls != 0:
            raise AssertionError(
                f"Expected `drive_item(stage='conclude')` to preserve continuous Explorer session without calling `reset_conversation()`, got resets={reset_calls}"
            )
        # Verify `prepare_unadopted_reflection` NEVER resets an Explorer's continuous conversation
        # even when `rounds_without_progress >= threshold`.
        sub_wf.exploration_pool.update(cont_parent_id, explorer_name=slot_ex.agent_name)
        saved_streak = test_slot.rounds_without_progress
        test_slot.rounds_without_progress = 5
        slot_ex.reset_conversation = count_reset  # type: ignore[method-assign]
        try:
            refl = sub_wf.exploration.prepare_unadopted_reflection(test_slot)
        finally:
            slot_ex.reset_conversation = orig_reset_conversation  # type: ignore[method-assign]
            test_slot.rounds_without_progress = saved_streak
        if reset_calls != 0 or refl is None or refl.get("pivot_due") is not True:
            raise AssertionError(
                f"Expected `prepare_unadopted_reflection` to preserve continuous Explorer conversation (resets={reset_calls}, refl={refl})"
            )
        # Also verify in-place `AgentTransientTurnError` survival: exhausting turn retries must keep
        # stateful agents (`Explorer`, `Watchdog`, `Experimenter`, `Supervisor`) at `AgentState.READY`
        # instead of `AgentState.FAILED` so workgroups never destroy their live instances or memory.
        from forersi.workflow_runtimes.base_agent import (
            AgentState,
            AgentTransientTurnError,
        )

        prior_shutting_down = sub_wf.shutting_down
        sub_wf.shutting_down = False
        slot_ex.state = AgentState.RUNNING
        try:
            await slot_ex.recover_after_turn_error(
                RuntimeError("503 Service Unavailable: transient upstream EOF"),
                attempt=slot_ex.TRANSIENT_TURN_RETRY_LIMIT + 1,
                limit=slot_ex.TRANSIENT_TURN_RETRY_LIMIT,
                step="select_direction",
            )
            raise AssertionError(
                "Expected `recover_after_turn_error` past limit to raise `AgentTransientTurnError`."
            )
        except AgentTransientTurnError:
            pass
        finally:
            sub_wf.shutting_down = prior_shutting_down
        if slot_ex.state != AgentState.READY:
            raise AssertionError(
                f"Expected exhausted transient turn error to preserve `AgentState.READY` in place, got {slot_ex.state}"
            )
        if (
            not isinstance(cont_decision, NewExplorationRound)
            or cont_decision.required_parent_exploration_id != cont_parent_id
            or test_slot.required_parent_exploration_id != cont_parent_id
            or not cont_parent_ws.is_dir()
        ):
            raise AssertionError(
                "Self-retired `continue_exploration` parent lost continuation assignment or had its "
                f"checkout prematurely deleted inside `drive_item`: decision={cont_decision}, "
                f"slot_parent={test_slot.required_parent_exploration_id}, exists={cont_parent_ws.is_dir()}"
            )

        await sub_wf.exploration.park_slot_dormant(test_slot)
        if list(sub_wf.exploration.pending_continuation_parents) != [cont_parent_id]:
            raise AssertionError(
                "Expected `park_slot_dormant` to stash `required_parent_exploration_id` onto "
                f"`pending_continuation_parents`, got {list(sub_wf.exploration.pending_continuation_parents)}"
            )
        sub_wf.save_checkpoint()
        reloaded_ckpt = load_checkpoint(sub_sess)
        if reloaded_ckpt.pending_continuation_parents != [cont_parent_id]:
            raise AssertionError(
                f"Expected `pending_continuation_parents` in checkpoint.json, got {reloaded_ckpt.pending_continuation_parents}"
            )

        # Verify backpressure does not wake idle slots for Priority-2 queues or drop held parents.
        orig_can_open = sub_wf.exploration.can_start_new_direction
        test_slot.dormant = False
        test_slot.idle_search_state = sub_wf.exploration.current_search_state()
        sub_wf.exploration.requested_directions.append("investigate warp specialization")
        sub_wf.exploration.can_start_new_direction = lambda: False  # type: ignore[method-assign]
        try:
            if sub_wf.exploration.wake_idle_search_slots() or test_slot.idle_search_state is None:
                raise AssertionError(
                    "Expected `wake_idle_search_slots` not to wake idle slots for Priority-2 queues under backpressure!"
                )
            test_slot.idle_search_state = None
            test_slot.begin_round(
                NewExplorationRound(
                    required_parent_exploration_id=sub_wf.exploration.pop_continuation_parent()
                )
            )
            bp_decision = await sub_wf.exploration.execute_slot_round(test_slot)
            if (
                bp_decision != "task_stopped"
                or not test_slot.waiting_on_backpressure
                or list(sub_wf.exploration.pending_continuation_parents) != [cont_parent_id]
            ):
                raise AssertionError(
                    "Expected backpressure park to return held `required_parent_exploration_id` to "
                    f"`pending_continuation_parents`, got {bp_decision}, {list(sub_wf.exploration.pending_continuation_parents)}"
                )
        finally:
            sub_wf.exploration.can_start_new_direction = orig_can_open  # type: ignore[method-assign]
        peer_slot = sub_wf.exploration.slot("explorer-2")
        sub_wf.exploration.clear_idle_search_states()
        if (
            test_slot.required_parent_exploration_id != cont_parent_id
            or test_slot.suggested_direction is not None
            or peer_slot.suggested_direction != "investigate warp specialization"
            or peer_slot.required_parent_exploration_id is not None
        ):
            raise AssertionError(
                "Expected `clear_idle_search_states` to distribute `cont_parent_id` to explorer-1 "
                "and `suggested_direction` to explorer-2 without collision: "
                f"ex1=({test_slot.required_parent_exploration_id}, {test_slot.suggested_direction}), "
                f"ex2=({peer_slot.required_parent_exploration_id}, {peer_slot.suggested_direction})"
            )
        peer_slot.begin_round(NewExplorationRound())
        sub_wf.exploration.requested_directions.clear()

        sub_wf.exploration.enqueue_ready_conclusion(ready_item_id)
        observed_order: list[str] = []
        orig_drive_item = sub_wf.exploration.drive_item
        orig_select_direction = sub_wf.exploration.select_direction

        async def record_drive_item(
            slot_arg: Any, item_id_arg: str, *, reset_on_entry: bool = False
        ) -> Any:
            del slot_arg, reset_on_entry
            observed_order.append(f"conclude:{item_id_arg}")
            await sub_wf.exploration.reclaim_workspaces_if_needed()
            if not cont_parent_ws.is_dir():
                raise AssertionError(
                    "Stashed `pending_continuation_parents` checkout was prematurely deleted during Priority-1 conclusion!"
                )
            sub_wf.exploration_pool.update(ready_item_id, status="retired")
            return NewExplorationRound()

        async def record_select_direction(slot_arg: Any, assignment_arg: Any) -> Any:
            del slot_arg
            observed_order.append(f"propose:{assignment_arg.required_parent_exploration_id}")
            return None

        sub_wf.exploration.drive_item = record_drive_item  # type: ignore[method-assign]
        sub_wf.exploration.select_direction = record_select_direction  # type: ignore[method-assign]
        try:
            round1 = await sub_wf.exploration.execute_slot_round(test_slot)
            test_slot.begin_round(round1 if isinstance(round1, NewExplorationRound) else None)
            await sub_wf.exploration.execute_slot_round(test_slot)
        finally:
            sub_wf.exploration.drive_item = orig_drive_item  # type: ignore[method-assign]
            sub_wf.exploration.select_direction = orig_select_direction  # type: ignore[method-assign]

        # Verify an unprovisioned active child protects its retired parent checkout until provisioned.
        child_ws = sub_wf.workspaces_directory / "unprovisioned-cont-child"
        child_ws.mkdir(parents=True, exist_ok=True)
        child_id = sub_wf.exploration_pool.add(
            ExplorationItem(
                name="Continuation Child",
                description="Forks retired continuation parent",
                status="exploring",
                parent_exploration_ids=[cont_parent_id],
                code_workspace_path=str(child_ws),
            ),
            task_revision_number=1,
        )
        test_slot.begin_round(NewExplorationRound())
        await sub_wf.exploration.reclaim_workspaces_if_needed()
        if not cont_parent_ws.is_dir():
            raise AssertionError(
                "Retired parent checkout was deleted while active child workspace was still unprovisioned!"
            )
        await sub_wf.exploration.ensure_candidate_workspace_provisioned(child_id)
        if not (child_ws / "parent.py").is_file():
            raise AssertionError(
                "Expected child workspace to inherit `parent.py` from retired parent!"
            )
        sub_wf.exploration_pool.update(child_id, status="retired")
        await sub_wf.exploration.reclaim_workspaces_if_needed()
        if cont_parent_ws.is_dir():
            raise AssertionError(
                "Expected retired parent checkout to be reclaimed after child settled!"
            )
        if observed_order != [f"conclude:{ready_item_id}", f"propose:{cont_parent_id}"]:
            raise AssertionError(
                f"Expected Priority-1 conclusion ahead of deferred continuation parent, got {observed_order}"
            )

        sub_wf.consume_watchdog_wake_reasons()
        sub_wf.exploration.record_settlement_telemetry()
        early_reasons = sub_wf.consume_watchdog_wake_reasons()
        if not any("Early first-wave check" in r for r in early_reasons):
            raise AssertionError(
                f"Expected early first-wave Watchdog wake after 2nd settled node, got {early_reasons}"
            )
        scheduled = sub_wf.configure_watchdog_wakeup(
            next_review_after_seconds=180,
            wake_after_settled_nodes=2,
        )
        if scheduled != {"next_review_after_seconds": 180, "wake_after_settled_nodes": 2} or (
            sub_wf.watchdog_next_interval_seconds != 180.0
        ):
            raise AssertionError(f"Expected Watchdog self-scheduled wakeup, got {scheduled}")
        sub_wf.exploration.record_settlement_telemetry()
        if sub_wf.consume_watchdog_wake_reasons():
            raise AssertionError(
                "Watchdog should not wake before `wake_after_settled_nodes` is reached."
            )
        sub_wf.exploration.record_settlement_telemetry()
        scheduled_reasons = sub_wf.consume_watchdog_wake_reasons()
        if not any(
            "Watchdog-scheduled condition reached (2 newly settled" in r for r in scheduled_reasons
        ):
            raise AssertionError(
                f"Expected Watchdog wake after self-scheduled 2 settled nodes, got {scheduled_reasons}"
            )
        if sub_wf.watchdog_wake_settled_target is not None:
            raise AssertionError("Expected `watchdog_wake_settled_target` to clear after firing.")

        # Verify:
        # (a) Multi-unit coalescing hold does NOT freeze free GPUs away from 1-unit candidates,
        # (b) External shared-cluster contention (`free >= eff_req` while peer runs) schedules a
        #     60s retry backoff instead of deadlocking at `retry_not_before == 0.0`, and
        # (c) Parallel Watchdog shards rebalancing quotas do not drop sibling shard interventions.
        from forersi.workflows.task.default.subflows.experiment_tracking import (
            RunningExperiment,
        )

        sub_wf.shutting_down = False
        sub_wf.experiments.resource_units = {"gpu0": "A100", "gpu1": "A100"}
        exp_member = sub_wf.experiments.members[0]
        id_active = sub_wf.exploration_pool.add(
            ExplorationItem(
                name="Active Peer Run",
                description="Running on gpu0",
                status="exploring",
                parent_exploration_ids=["0"],
                code_workspace_path=str(settled_1.code_workspace_path),
                experiment_spec="Run peer.",
                required_units=1,
            ),
            task_revision_number=1,
        )
        id_multi = sub_wf.exploration_pool.add(
            ExplorationItem(
                name="MultiUnit Coalesce",
                description="Needs 2 GPUs",
                status="exploring",
                parent_exploration_ids=["0"],
                code_workspace_path=str(settled_1.code_workspace_path),
                experiment_spec="Run 2-GPU benchmark.",
                required_units=2,
            ),
            task_revision_number=1,
        )
        id_fast = sub_wf.exploration_pool.add(
            ExplorationItem(
                name="Fast Single Screen",
                description="Needs 1 GPU",
                status="exploring",
                parent_exploration_ids=["0"],
                code_workspace_path=str(settled_1.code_workspace_path),
                experiment_spec="Run 60s 1-GPU screen.",
                required_units=1,
            ),
            task_revision_number=1,
        )
        assert id_active and id_multi and id_fast
        sub_wf.experiments.queue_exploration_item_for_experiment(id_active)
        sub_wf.experiments.queue_exploration_item_for_experiment(id_multi)
        sub_wf.experiments.queue_exploration_item_for_experiment(id_fast, evaluation_mode="screen")
        sub_wf.experiments.entries[id_active].start_running(
            exp_member,
            ("gpu0",),
            RunningExperiment(
                started_at=time.monotonic(), next_check_at=time.monotonic() + 300.0, note="peer"
            ),
        )
        # `id_multi` needs 2 units while only `gpu1` is free -> internal coalescing (`retry_not_before == 0.0`),
        # yet `id_fast` (1 unit) MUST remain actionable on `gpu1`!
        sub_wf.experiments.defer_member_experiment(
            exp_member, sub_wf.experiments.entries[id_multi], "Waiting for 2 GPUs", required_units=2
        )
        usable_free, has_coal = sub_wf.experiments.usable_menu_free_units()
        act_ids = sub_wf.experiments.actionable_menu_ids(
            exp_member, (id_multi, id_fast), usable_free=usable_free, has_coalescing_hold=has_coal
        )
        if usable_free != ("gpu1",) or not has_coal or act_ids != (id_fast,):
            raise AssertionError(
                f"Expected 1-unit screen #{id_fast} to remain actionable on free `gpu1` during 2-unit coalescing, got free={usable_free}, coal={has_coal}, act={act_ids}"
            )
        # Deferring 1-unit `id_fast` while `gpu1` IS internally free (external cluster contention)
        # must set a positive `retry_not_before` timer even while `id_active` runs on `gpu0`!
        sub_wf.experiments.defer_member_experiment(
            exp_member,
            sub_wf.experiments.entries[id_fast],
            "External host RAM busy",
            required_units=1,
        )
        if sub_wf.experiments.entries[id_fast].retry_not_before <= time.monotonic():
            raise AssertionError(
                "Expected external-cluster contention deferral to schedule `retry_not_before > now` instead of deadlocking."
            )
        sub_wf.experiments.entries[id_fast].retry_not_before = 0.0
        sub_wf.experiments.entries[id_fast].deferred_by.clear()

        # Verify 2-Experimenter menu coordination across a genuine 2-member `experimenters` pool:
        # (1) a peer busy in a non-menu turn (`measure_exploration_items` / `check_member_experiments`
        #     on `gpu0`) does NOT count as `uncommitted_menu` and does NOT starve idle `experimenter-2`
        #     on free `gpu1`;
        # (2) an in-flight uncommitted menu Experimenter covers 1 actionable item without waking a
        #     duplicate second Experimenter, while waking `experimenter-2` as soon as a 2nd item lands
        #     (including when `experimenter-1` holds `multiplex_once` on `gpu0`); and
        # (3) `BaseAgent.tool_submission_status` settles as `"submitted"` when `completion_check` clears.
        from forersi.workflow_runtimes.base_agent import StepToolCalls

        exp_wg = sub_wf.workgroups.ensure("experimenters")
        exp_member_2 = SlotExperimenter(
            "experimenter-2",
            exp_wg,
            AgentConfig(harness="codex", model="gpt-5.4", effort="high"),
            workflow=sub_wf,
        )
        sub_wf.experiments.members.append(exp_member_2)
        woken_menu_members: list[str] = []
        orig_select_menu = sub_wf.experiments.select_and_measure_menu

        async def record_select_menu(
            member_arg: Any,
            menu_ids_arg: Any,
            **menu_kwargs: Any,
        ) -> None:
            del menu_ids_arg, menu_kwargs
            woken_menu_members.append(member_arg.agent_name)
            sub_wf.experiments.active_menu_members.discard(member_arg)
            sub_wf.experiments.busy_members.discard(member_arg)

        sub_wf.experiments.select_and_measure_menu = record_select_menu  # type: ignore[method-assign]
        sub_wf.experiments.busy_members.add(exp_member)
        exp_member.turn_claimed_ids.clear()
        exp_member.turn_settled_ids.clear()
        try:
            # `exp_member` is busy in a non-menu check/baseline turn (`not in active_menu_members`):
            # idle `exp_member_2` MUST wake for `id_fast` on free `gpu1`!
            async with asyncio.TaskGroup() as menu_tg:
                sub_wf.experiments.dispatch_to_idle_experimenters(menu_tg)
            if woken_menu_members != ["experimenter-2"]:
                raise AssertionError(
                    "Expected non-menu busy `experimenter-1` not to starve idle `experimenter-2` on free `gpu1`, "
                    f"got woken={woken_menu_members}"
                )
            woken_menu_members.clear()

            # Now `exp_member` IS an uncommitted menu selector (`in active_menu_members`) with 1 item:
            # `exp_member_2` must NOT be duplicate-woken for the same single item!
            sub_wf.experiments.active_menu_members.add(exp_member)
            async with asyncio.TaskGroup() as menu_tg:
                sub_wf.experiments.dispatch_to_idle_experimenters(menu_tg)
            if woken_menu_members:
                raise AssertionError(
                    f"Expected 1 uncommitted menu Experimenter to cover 1 item without duplicate wake, got {woken_menu_members}"
                )

            # With `exp_member` (`multiplex_once` on `gpu0`) uncommitted in menu + `gpu1` free + 2nd item,
            # `exp_member_2` MUST wake immediately (`capacity_slots = 1 free + 1 mux = 2`)!
            id_fast_2 = sub_wf.exploration_pool.add(
                ExplorationItem(
                    name="Second Fast Screen",
                    description="Second 1-GPU candidate",
                    status="exploring",
                    parent_exploration_ids=["0"],
                    code_workspace_path=str(settled_1.code_workspace_path),
                    experiment_spec="Run 60s 1-GPU screen #2.",
                    required_units=1,
                ),
                task_revision_number=1,
            )
            sub_wf.experiments.queue_exploration_item_for_experiment(
                id_fast_2, evaluation_mode="screen"
            )
            saved_multi_deferred = set(sub_wf.experiments.entries[id_multi].deferred_by)
            sub_wf.experiments.entries[id_multi].deferred_by.clear()
            sub_wf.experiments.member_capacity[exp_member] = "multiplex_once"
            try:
                async with asyncio.TaskGroup() as menu_tg:
                    sub_wf.experiments.dispatch_to_idle_experimenters(menu_tg)
            finally:
                sub_wf.experiments.entries[id_multi].deferred_by.update(saved_multi_deferred)
            if woken_menu_members != ["experimenter-2"]:
                raise AssertionError(
                    "Expected `experimenter-2` to wake on free `gpu1` when 2nd candidate arrives alongside "
                    f"`multiplex_once` uncommitted `experimenter-1`, got {woken_menu_members}"
                )
            sub_wf.experiments.cancel_queued_experiment(id_fast_2, "test cleanup")
        finally:
            sub_wf.experiments.select_and_measure_menu = orig_select_menu  # type: ignore[method-assign]
            sub_wf.experiments.member_capacity.pop(exp_member, None)
            sub_wf.experiments.active_menu_members.discard(exp_member)
            sub_wf.experiments.active_menu_members.discard(exp_member_2)
            sub_wf.experiments.busy_members.discard(exp_member)
            sub_wf.experiments.busy_members.discard(exp_member_2)
            if exp_member_2 in sub_wf.experiments.members:
                sub_wf.experiments.members.remove(exp_member_2)

        exp_member.step_tool_calls = StepToolCalls(
            exp_member.dispatch_tools,
            attempt_number=1,
            completion_check=lambda: True,
        )
        if exp_member.tool_submission_status(max_attempts=3) != "submitted":
            raise AssertionError(
                "Expected `tool_submission_status` to settle as `'submitted'` when `completion_check()` is satisfied."
            )
        exp_member.step_tool_calls = None

        # Companion `SidecarWatchdogWorkflow` attached to `sub_wf`: verify concurrent quota rebalance
        # resilience, blind-checked `cancel_queued_experiments` + `requested_directions`, zero-change
        # timer skip, `RUNNING` stall horizon wakeup, and per-model `role_allocations` rebalancing.
        from forersi.workflow_runtimes.watchdog_reports import WatchdogReports
        from forersi.workflows.sidecar.checker.workflow import SidecarCheckerWorkflow
        from forersi.workflows.sidecar.watchdog.agents.auditor import (
            AuditorAgent,
            QueuedExperimentCancellationSpec,
            WatchdogAuditDecision,
        )
        from forersi.workflows.sidecar.watchdog.agents.checker import (
            CheckerAgent as WatchdogCheckerAgent,
        )
        from forersi.workflows.sidecar.watchdog.agents.checker import InterventionCheckDecision
        from forersi.workflows.sidecar.watchdog.attach import build_watchdog_sidecar_submission
        from forersi.workflows.sidecar.watchdog.subflows.watchdog_subflow import (
            apply_verified_intervention,
            run_watchdog_sidecar_subflow,
        )
        from forersi.workflows.sidecar.watchdog.workflow import SidecarWatchdogWorkflow

        sub_wf.shutting_down = False
        wd_enabled_roles = {
            **slot_roles,
            "Watchdog": [AgentAllocation(harness="codex", model="gpt-5.4", effort="high", quota=1)],
        }
        wd_base_rev = sub_wf.task.publish_task(
            sub_rev.task_submission.model_copy(
                update={
                    "agent_team": sub_rev.task_submission.agent_team.model_copy(
                        update={
                            "roles": wd_enabled_roles,
                            "watchdog_interval_seconds": 3600,
                        }
                    )
                }
            )
        )
        wd_sidecar_dir = sub_sess / "subworkflows" / "sidecar-watchdog"
        wd_wf = SidecarWatchdogWorkflow(WorkflowConfig(), wd_sidecar_dir, cache_directory=cache)
        wd_wf.attached_parent = sub_wf
        wd_sub = build_watchdog_sidecar_submission(sub_wf, wd_base_rev)
        assert wd_sub is not None
        wd_rev = wd_wf.task.publish_task(wd_sub)
        async with wd_wf.agent_scheduler.role_quota_update(
            wd_wf.effective_team_roles(wd_sub.agent_team.roles)
        ):
            pass
        wd_aud_wg = wd_wf.workgroups.ensure(wd_wf.lead_workgroup_name)
        wd_chk_wg = wd_wf.workgroups.ensure(wd_wf.checker_workgroup_name)
        wd_auditor = AuditorAgent(
            "auditor-1",
            wd_aud_wg,
            AgentConfig(harness="codex", model="gpt-5.4"),
            workflow=wd_wf,
        )
        wd_checker = WatchdogCheckerAgent(
            "checker-1",
            wd_chk_wg,
            AgentConfig(harness="claude", model="claude-opus-4-6"),
            workflow=wd_wf,
        )
        bind_noop_runtime(wd_auditor)
        bind_noop_runtime(wd_checker)
        wd_aud_wg.agents[wd_auditor.agent_name] = wd_auditor
        wd_chk_wg.agents[wd_checker.agent_name] = wd_checker

        await sub_wf.apply_watchdog_rebalance(
            reviewed_revision=wd_base_rev,
            role_quotas={"Explorer": 3},
        )
        if sub_wf.task.current_task is wd_base_rev:
            raise AssertionError("Expected quota rebalance to advance `TaskRevision`.")
        wd_auditor.review_number = 1
        wd_draft_1 = WatchdogReports(wd_wf.session_directory).start_review("auditor-1", 1)
        write_private_text(wd_draft_1, "# Watchdog Review 1\n")
        await apply_verified_intervention(
            wd_wf,
            revision=wd_rev,
            auditor=wd_auditor,
            checker=wd_checker,
            verdict=InterventionCheckDecision(
                approved=True,
                summary="Verified superseded 2-GPU cancellation and synthesis direction.",
            ),
            target_dir=sub_sess,
            draft_report_path=wd_draft_1,
            decision=WatchdogAuditDecision(
                action="intervene",
                summary="Cancel superseded 2-GPU run and enqueue synthesis.",
                cancel_queued_experiments=[
                    QueuedExperimentCancellationSpec(
                        exploration_item_id=id_multi,
                        reason="Superseded 2-GPU run",
                    )
                ],
                requested_directions=["Synthesize #1 + fast screen"],
            ),
            staged_kb_dir=None,
            target_kb_dir=(sub_sess / "knowledge_base").resolve(),
        )
        if (
            id_multi in sub_wf.experiments.entries
            or "Synthesize #1 + fast screen" not in sub_wf.exploration.requested_directions
        ):
            raise AssertionError(
                "Expected verified Watchdog intervention to cancel queued 2-GPU entry and enqueue direction."
            )
        sub_wf.exploration.requested_directions.clear()

        # Verify `run_watchdog_sidecar_subflow` zero-change timer skip with active leased entries:
        # when no exploration node changed status/measurements and no wake reason fired, timer expiry
        # skips the LLM audit cleanly without self-waking or crashing on leased entries.
        sub_wf.consume_watchdog_wake_reasons()
        sub_wf.watchdog_next_interval_seconds = 0.01
        wd_audit_calls = 0

        async def unexpected_watchdog_audit(*_args: Any, **_kwargs: Any) -> Any:
            nonlocal wd_audit_calls
            wd_audit_calls += 1
            return (
                WatchdogAuditDecision(action="observe", summary="Unexpected."),
                wd_draft_1,
                {},
            )

        orig_ensure_auditor = wd_wf.ensure_auditor_member
        orig_run_audit_turn = wd_auditor.run_audit_turn

        async def stub_ensure_auditor(_ws_id: str) -> AuditorAgent:
            return wd_auditor

        wd_wf.ensure_auditor_member = stub_ensure_auditor  # type: ignore[method-assign]
        wd_auditor.run_audit_turn = unexpected_watchdog_audit  # type: ignore[method-assign]
        wd_task = asyncio.create_task(run_watchdog_sidecar_subflow(wd_wf, "ws-sub"))
        try:
            await asyncio.sleep(0.05)
        finally:
            wd_task.cancel()
            with suppress(asyncio.CancelledError):
                await wd_task
            wd_auditor.run_audit_turn = orig_run_audit_turn  # type: ignore[method-assign]
            sub_wf.watchdog_next_interval_seconds = None
        if wd_audit_calls != 0:
            raise AssertionError(
                f"Expected zero-change Watchdog timer tick to skip LLM audit, got {wd_audit_calls} calls"
            )
        if sub_wf.watchdog_last_review_elapsed_seconds is None:
            raise AssertionError("Expected Watchdog elapsed anchor to persist in checkpoint.")

        # Verify:
        # (1) Event-driven foundation Watchdog audit fires once `target_profile.md`, `runbook_path`,
        #     and a Wave-1 candidate exist;
        # (2) Active `RUNNING` Explorer triggers stall Watchdog audit across `stall_horizon`
        #     even when `ExplorationPool` signature is unchanged; and
        # (3) `SidecarCheckerWorkflow` `checker/check_publication.j2` exposes primary transcript paths.
        sub_wf.watchdog_foundation_audited = False
        sub_wf.consume_watchdog_wake_reasons()
        sub_wf.maybe_request_foundation_watchdog_review()
        found_reasons = sub_wf.consume_watchdog_wake_reasons()
        if not sub_wf.watchdog_foundation_audited or not any(
            "Foundation & Wave-1 launch check" in r for r in found_reasons
        ):
            raise AssertionError(f"Expected foundation Watchdog wake, got {found_reasons}")

        running_explorer = next(
            m for m in sub_wf.agent_scheduler.active_agents if isinstance(m, ExplorerAgent)
        )
        prev_ex_state = running_explorer.state
        saved_leased = sub_wf.experiments.entries[id_active].leased_units
        sub_wf.experiments.entries[id_active].leased_units = ()
        running_explorer.state = AgentState.RUNNING
        sub_wf.watchdog_last_review_elapsed_seconds = -1500.0
        sub_wf.watchdog_next_interval_seconds = 0.01
        wd_stall_reasons: list[tuple[str, ...]] = []

        async def capture_stall_watchdog_audit(
            _rev: Any,
            *,
            target_session_dir: Path,
            wake_reasons: tuple[str, ...] = (),
            target_snapshot: Any = None,
            feedback: str | None = None,
        ) -> Any:
            del target_session_dir, target_snapshot, feedback
            wd_stall_reasons.append(tuple(wake_reasons))
            wd_auditor.review_number = 2
            draft = WatchdogReports(wd_wf.session_directory).start_review("auditor-1", 2)
            write_private_text(draft, "# Stall Watchdog Audit\n")
            return (
                WatchdogAuditDecision(action="observe", summary="Audited stall horizon."),
                draft,
                {},
            )

        wd_auditor.run_audit_turn = capture_stall_watchdog_audit  # type: ignore[method-assign]
        wd_task2 = asyncio.create_task(run_watchdog_sidecar_subflow(wd_wf, "ws-sub"))
        try:
            await asyncio.sleep(0.05)
        finally:
            wd_task2.cancel()
            with suppress(asyncio.CancelledError):
                await wd_task2
            sub_wf.experiments.entries[id_active].leased_units = saved_leased
            running_explorer.state = prev_ex_state
            wd_auditor.run_audit_turn = orig_run_audit_turn  # type: ignore[method-assign]
            wd_wf.ensure_auditor_member = orig_ensure_auditor  # type: ignore[method-assign]
            sub_wf.watchdog_next_interval_seconds = None
        if not wd_stall_reasons or not any(
            "zero exploration-pool state changes" in r for r in wd_stall_reasons[0]
        ):
            raise AssertionError(
                f"Expected active RUNNING worker with unchanged pool past stall horizon to trigger Watchdog audit, got {wd_stall_reasons}"
            )

        fake_ex_tp = sub_sess / "explorer-1-transcript.jsonl"
        fake_exp_tp = sub_sess / "experimenter-1-transcript.jsonl"
        write_private_text(fake_ex_tp, "{}\n")
        write_private_text(fake_exp_tp, "{}\n")
        sub_wf.workgroups.ensure("explorers").retired_records["explorers/explorer-1"] = (
            fake_ex_tp,
        )
        sub_wf.workgroups.ensure("experimenters").retired_records[
            "experimenters/experimenter-1"
        ] = (fake_exp_tp,)
        all_recs = sub_wf.conversation_records()
        chk_render_wf = SidecarCheckerWorkflow(
            WorkflowConfig(), sub_sess / "subworkflows" / "chk-render", cache_directory=cache
        )
        chk_render_wf.attached_parent = sub_wf
        chk_rendered = chk_render_wf.render_role_prompt(
            "checker/check_publication.j2",
            {
                "revision": 1,
                "task_file": sub_rev.revision_file_path,
                "target_session_dir": sub_sess,
                "exploration_database": sub_wf.exploration_pool.database_path,
                "candidates": [
                    {
                        "spec": PublicationCandidateSpec(
                            item_id="1",
                            publish=True,
                            is_finish=False,
                            is_baseline=False,
                            conclusion="Verified.",
                            probe_summary="Isolated Verifier passed.",
                        ),
                        "item": settled_1,
                        "record_path": item1_rec_path,
                        "artifacts_dir": None,
                        "parent_workspaces": [],
                        "comparison_catalog": sub_wf.exploration_pool.comparison_catalog(),
                    }
                ],
                "stop_conditions": (),
                "has_finish_claim": False,
                "target_profile_path": sub_wf.target_profile_path,
                "runbook_path": sub_wf.runbook_path,
                "conversation_records": all_recs,
                "pool_items": sub_wf.exploration_pool.list(),
                "tool": PublicationCheck.tool_name,
            },
            exploration_id="1",
        )
        ver_rendered = chk_render_wf.render_role_prompt(
            "verifier/verify_candidate.j2",
            {
                "revision": 1,
                "task_file": sub_rev.revision_file_path,
                "target_session_dir": sub_sess,
                "exploration_database": sub_wf.exploration_pool.database_path,
                "candidate": settled_1,
                "parent_workspaces": [],
                "verification_workspace": sub_sess / "verify-1",
                "record_path": item1_rec_path,
                "artifacts_dir": None,
                "conclusion": "Verified.",
                "publish": True,
                "is_finish": False,
                "stop_conditions": (),
                "comparison_catalog": sub_wf.exploration_pool.comparison_catalog(),
                "target_profile_path": sub_wf.target_profile_path,
                "runbook_path": sub_wf.runbook_path,
                "conversation_records": all_recs,
                "tool": VerificationProbeDecision.tool_name,
            },
            exploration_id="1",
        )
        if (
            str(fake_ex_tp) not in chk_rendered
            or str(fake_exp_tp) not in chk_rendered
            or str(fake_ex_tp) not in ver_rendered
            or "direction=higher" not in ver_rendered
            or "direction=higher" not in chk_rendered
        ):
            raise AssertionError(
                f"Expected transcripts and direction in `verify_candidate.j2` / `check_publication.j2`:\n{ver_rendered}\n---\n{chk_rendered}"
            )

        # Verify:
        # (d) Flexible AI-decided `role_allocations` rebalancing via verified `SidecarWatchdogWorkflow`
        #     intervention and in-flight multi-unit utilization accounting (`time_weighted_unit_utilization`);
        # (e) DAG lineage-based `unpromoted_continuation_streak` (zero cross-branch worker-slot
        #     contamination on `start_new_round`, accurate 3-hop cap across worker slots); and
        # (f) Primary-file pointer `conclude_exploration` context deduplication.
        from forersi.workflows.task.default.subflows.experiment_leases import (
            time_weighted_unit_utilization,
            watchdog_snapshot,
        )

        mixed_roles = {
            "Explorer": [
                AgentAllocation(harness="codex", model="gpt-5.4", effort="high", quota=2),
                AgentAllocation(harness="codex", model="gpt-5.4-mini", effort="medium", quota=2),
            ],
            "Checker": [
                AgentAllocation(harness="claude", model="claude-opus-4-6", effort="high", quota=1)
            ],
            "Experimenter": [
                AgentAllocation(harness="codex", model="gpt-5.4-mini", effort="medium", quota=1)
            ],
        }
        assert sub_wf.task.current_task is not None
        mixed_sub = sub_wf.task.current_task.task_submission.model_copy(
            update={
                "agent_team": sub_wf.task.current_task.task_submission.agent_team.model_copy(
                    update={"roles": mixed_roles}
                )
            }
        )
        async with sub_wf.agent_scheduler.role_quota_update(
            sub_wf.effective_team_roles(mixed_roles)
        ):
            sub_wf.task.publish_task(mixed_sub)

        sub_wf.exploration.ready_to_conclude.clear()
        sub_wf.exploration.pending_implementation_items.clear()
        sub_wf.exploration.pending_continuation_parents.clear()
        orig_can_start = sub_wf.exploration.can_start_new_direction
        sub_wf.exploration.can_start_new_direction = lambda: True  # type: ignore[method-assign]
        try:
            wd_auditor.review_number = 3
            wd_draft_3 = WatchdogReports(wd_wf.session_directory).start_review("auditor-1", 3)
            write_private_text(wd_draft_3, "# Watchdog Rebalance Per-Model Allocations\n")
            rebalanced_explorer_allocs = [
                AgentAllocation(
                    harness="codex",
                    model="gpt-5.4",
                    effort="xhigh",
                    quota=3,
                    max_subagents=6,
                ),
                AgentAllocation(
                    harness="codex",
                    model="gpt-5.4-mini",
                    effort="medium",
                    quota=0,
                ),
            ]
            await apply_verified_intervention(
                wd_wf,
                revision=wd_rev,
                auditor=wd_auditor,
                checker=wd_checker,
                verdict=InterventionCheckDecision(
                    approved=True,
                    summary="Verified per-model Explorer yield rebalance.",
                ),
                target_dir=sub_sess,
                draft_report_path=wd_draft_3,
                decision=WatchdogAuditDecision(
                    action="intervene",
                    summary="Concentrate Explorer slots on gpt-5.4 xhigh.",
                    requested_directions=["Synthesize #1 with persistent warp specialization"],
                    role_allocations={"Explorer": rebalanced_explorer_allocs},
                ),
                staged_kb_dir=None,
                target_kb_dir=(sub_sess / "knowledge_base").resolve(),
            )
            explorer_quotas_now = sub_wf.agent_scheduler.quotas.get(ExplorerAgent, {})
            if (
                explorer_quotas_now.get(("codex", "gpt-5.4", "xhigh")) != 3
                or explorer_quotas_now.get(("codex", "gpt-5.4-mini", "medium")) != 0
            ):
                raise AssertionError(
                    f"Expected Watchdog `role_allocations` to rebalance per-model quotas/effort, got {explorer_quotas_now}"
                )
            claimed_dir = sub_wf.exploration.claim_next_round_assignment()
            if (
                claimed_dir.suggested_direction
                != "Synthesize #1 with persistent warp specialization"
            ):
                raise AssertionError(
                    f"Expected unified `requested_directions` claim, got {claimed_dir}"
                )
        finally:
            sub_wf.exploration.can_start_new_direction = orig_can_start  # type: ignore[method-assign]

        # Verify `<session>/shared/` lightweight file index in `common/user.j2` lists file paths
        # + 1-line summaries automatically from disk without dumping full file contents.
        shared_note_path = sub_wf.shared_docs.directory / "bottleneck_map.md"
        write_private_text(
            shared_note_path,
            "# Decode Bottleneck Map\n\nHBM bandwidth dominates C=16 decode at 82% utilization.\n",
        )
        user_header = sub_wf.render_role_prompt("common/user.j2")
        if (
            str(shared_note_path) not in user_header
            or "Decode Bottleneck Map" not in user_header
            or "HBM bandwidth dominates C=16 decode at 82% utilization." not in user_header
        ):
            raise AssertionError(
                f"Expected `<session>/shared/` 1-line index in `common/user.j2`:\n{user_header}"
            )

        # Verify `time_weighted_unit_utilization` includes active in-flight leases.
        _, _, util_before = time_weighted_unit_utilization(sub_wf.experiments, now=1000.0)
        wd_snap = watchdog_snapshot(sub_wf.experiments)
        if "explorer_model_yield" not in wd_snap or any(
            isinstance(v, dict) and "tier" in v
            for v in wd_snap["explorer_model_yield"].values()  # type: ignore[union-attr]
        ):
            raise AssertionError(
                f"Expected tier-free `explorer_model_yield` in `watchdog_snapshot`, got {wd_snap}"
            )
        del util_before

        # Verify lineage-based continuation streak vs unrelated `start_new_round` probes,
        # plus strict `TaskDefaultWorkflowCheckpoint` validation (`extra="forbid"`) in `load_checkpoint`.
        streak_slot_a = sub_wf.exploration.slot("explorer-1")
        streak_slot_b = sub_wf.exploration.slot("explorer-2")
        ex_a = await sub_wf.exploration.ensure_slot_explorer(streak_slot_a)
        ex_b = await sub_wf.exploration.ensure_slot_explorer(streak_slot_b)
        assert ex_a is not None and ex_b is not None
        clean_cp_dir = sub_sess / "clean-cp-session"
        clean_cp_file = clean_cp_dir / "runtime" / "workflow" / "checkpoint.json"
        clean_cp_file.parent.mkdir(parents=True, exist_ok=True)
        write_private_text(
            clean_cp_file,
            json.dumps(
                {
                    "explorer_pool_slots": [
                        {
                            "explorer_name": "explorer-1",
                            "stage": "conclude",
                            "item_id": "1",
                        }
                    ]
                }
            ),
        )
        loaded_clean_cp = load_checkpoint(clean_cp_dir)
        if (
            len(loaded_clean_cp.explorer_pool_slots) != 1
            or loaded_clean_cp.explorer_pool_slots[0].stage != "conclude"
        ):
            raise AssertionError(
                f"Expected `load_checkpoint` to load slot state cleanly, got {loaded_clean_cp}"
            )
        streak_slot_a.begin_round()
        for idx in range(3):
            p_ws = sub_wf.workspaces_directory / f"indep-probe-{idx}"
            p_ws.mkdir(parents=True, exist_ok=True)
            write_private_text(p_ws / "probe.py", f"P = {idx}\n")
            pid = sub_wf.exploration_pool.add(
                ExplorationItem(
                    name=f"Indep Probe {idx}",
                    description="Independent #0 probe",
                    status="exploring",
                    parent_exploration_ids=["0"],
                    code_workspace_path=str(p_ws),
                    explorer_model="gpt-5.4-mini",
                ),
                task_revision_number=1,
            )
            orig_ce = ex_a.conclude_exploration

            async def stub_indep(eid_arg: str, fb_arg: str | None) -> ConclusionDecision:
                del eid_arg, fb_arg
                return ConclusionDecision(
                    action="start_new_round",
                    summary="Independent probe retired cleanly.",
                    publish=False,
                )

            ex_a.conclude_exploration = stub_indep  # type: ignore[method-assign]
            try:
                await sub_wf.exploration.conclude_item(streak_slot_a, pid)
            finally:
                ex_a.conclude_exploration = orig_ce  # type: ignore[method-assign]
            if sub_wf.exploration_pool.get(pid).branch_stop_reason is not None:
                raise AssertionError(
                    "Voluntary `start_new_round` probes from `#0` must never stamp a false `branch_stop_reason`."
                )

        chain_parent = "0"
        chain_ids: list[str] = []
        for hop, (hop_slot, hop_ex) in enumerate(
            ((streak_slot_a, ex_a), (streak_slot_b, ex_b), (streak_slot_a, ex_a)),
            start=1,
        ):
            c_ws = sub_wf.workspaces_directory / f"chain-hop-{hop}"
            c_ws.mkdir(parents=True, exist_ok=True)
            write_private_text(c_ws / "chain.py", f"HOP = {hop}\n")
            cid = sub_wf.exploration_pool.add(
                ExplorationItem(
                    name=f"Chain Hop {hop}",
                    description=f"Continuation hop {hop}",
                    status="exploring",
                    parent_exploration_ids=[chain_parent],
                    code_workspace_path=str(c_ws),
                ),
                task_revision_number=1,
            )
            chain_ids.append(cid)
            orig_ce = hop_ex.conclude_exploration

            async def stub_chain(eid_arg: str, fb_arg: str | None) -> ConclusionDecision:
                del eid_arg, fb_arg
                return ConclusionDecision(
                    action="continue_exploration",
                    summary="Unpromoted continuation hop.",
                    publish=False,
                )

            hop_ex.conclude_exploration = stub_chain  # type: ignore[method-assign]
            try:
                hop_out = await sub_wf.exploration.conclude_item(hop_slot, cid)
            finally:
                hop_ex.conclude_exploration = orig_ce  # type: ignore[method-assign]
            chain_parent = cid
            if hop < 3 and sub_wf.exploration_pool.get(cid).branch_stop_reason is not None:
                raise AssertionError(f"Unexpected early continuation cap at hop {hop}.")
            if hop == 3:
                stop_txt = sub_wf.exploration_pool.get(cid).branch_stop_reason or ""
                if (
                    "3 consecutive continuation rounds without progress" not in stop_txt
                    or not isinstance(hop_out, NewExplorationRound)
                    or hop_out.required_parent_exploration_id is not None
                ):
                    raise AssertionError(
                        f"Expected 3rd unpromoted continuation hop across worker slots to cap continuation, got stop={stop_txt!r}, out={hop_out}"
                    )

        # Conclusion primary file pointers: `conclude_exploration` passes `Primary node files`
        # paths directly without inlining truncated `record.md` bodies.
        captured_prompts: list[str] = []
        orig_req_sub = ex_a.request_submission

        async def capture_prompt_only(
            prompt_arg: str, *extra_args: object, **extra_kwargs: object
        ) -> bool:
            del extra_args, extra_kwargs
            captured_prompts.append(prompt_arg)
            return True

        ex_a.request_submission = capture_prompt_only  # type: ignore[method-assign]
        try:
            await ExplorerAgent.conclude_exploration(ex_a, "1", None)
        finally:
            ex_a.request_submission = orig_req_sub  # type: ignore[method-assign]
        if (
            len(captured_prompts) != 1
            or "Primary node files (read directly on disk):" not in captured_prompts[0]
            or str(item1_rec_path) not in captured_prompts[0]
            or "Two-stage fused kernel." in captured_prompts[0]
        ):
            raise AssertionError(
                "Expected `conclude_exploration` to pass primary file pointers without inlining `record.md`."
            )


async def verify_outputs_and_tui(session_dir: Path) -> None:
    """Verify `report.md`, PNG progress charts, and headless `WorkProgressApp` operator-stop rendering."""
    from textual.widgets import Button, Static, Tabs

    from forersi.ui.tui.work_progress.agent_team_graph import AgentTeamGraph
    from forersi.ui.tui.work_progress.app import WorkProgressApp
    from forersi.ui.tui.work_progress.exploration_graph import ExplorationGraph
    from forersi.utils.paths import write_private_text

    top_level_names = {entry.name for entry in session_dir.iterdir()}
    expected_top_level = {
        "report.md",
        "report_assets",
        "explorations",
        "workspaces",
        "watchdog",
        "knowledge_base",
        "shared",
        "runtime",
    }
    if top_level_names != expected_top_level:
        raise AssertionError(
            f"Session root contains unexpected entries: {sorted(top_level_names)} vs {sorted(expected_top_level)}"
        )

    report_md = (session_dir / "report.md").read_text(encoding="utf-8")
    frontier_brief = session_dir / "explorations" / "frontier_brief.md"
    assets_dir = session_dir / "report_assets"
    usage_json = session_dir / "runtime" / "usage.json"
    png_files = sorted(assets_dir.glob("*.png"))
    primary_milestones = [
        p
        for p in png_files
        if p.name.endswith("-milestones.png") and not p.name.endswith("-time-milestones.png")
    ]
    time_milestones = [p for p in png_files if p.name.endswith("-time-milestones.png")]
    primary_search = [
        p
        for p in png_files
        if p.name.endswith("-search.png") and not p.name.endswith("-step-search.png")
    ]
    step_search = [p for p in png_files if p.name.endswith("-step-search.png")]
    if (
        "+25%" not in report_md
        or not frontier_brief.is_file()
        or "`#1` Fused QKV Rope" not in frontier_brief.read_text(encoding="utf-8")
        or "+40%" not in report_md
        or "| Node | Parents | Exploration | Status | Duration |" not in report_md
        or "| #1, #2 |" not in report_md
        or "Stopped by user request" not in report_md
        or "## Efficiency and cost" not in report_md
        or "[Watchdog #1](watchdog/watchdog-1-review-1.md)" not in report_md
        or "## Knowledge base" not in report_md
        or "knowledge_base/knowledge/kernel-design/fused-qkv-rope-register-bound.md"
        not in report_md
        or "knowledge_base/meta-knowledge/evaluation/warm-server-cache-flush.md" not in report_md
        or "$1.52 / $10.00" not in report_md
        or "567K / 2.00M" not in report_md
        or "| Node | Calls | Duration |" not in report_md
        or "#1 Fused QKV Rope" not in report_md
        or "9m 22s" not in report_md
        or ("$0.70" not in report_md and "$0.69" not in report_md)
        or "Switch X-axis views" not in report_md
        or not usage_json.is_file()
        or list(assets_dir.glob("*.csv"))
        or len(primary_milestones) != 2
        or len(time_milestones) != 2
        or len(primary_search) != 2
        or len(step_search) != 2
    ):
        raise AssertionError(
            "Expected gain summary, per-node duration columns, efficiency/cost table, knowledge base links, usage.json, and primary + alternate time/step PNG pairs in session output."
        )
    for png_path in png_files:
        header = png_path.read_bytes()[:24]
        if header[:8] != b"\x89PNG\r\n\x1a\n" or png_path.stat().st_size < 25_000:
            raise AssertionError(
                f"Invalid or unexpectedly small chart PNG: {png_path} ({png_path.stat().st_size}B)"
            )
        width = int.from_bytes(header[16:20], "big")
        height = int.from_bytes(header[20:24], "big")
        expected_dims = (2064, 1152)
        if (width, height) != expected_dims:
            raise AssertionError(
                f"Unexpected PNG dimensions for {png_path.name}: {(width, height)} != {expected_dims}"
            )

    app = WorkProgressApp(session_dir)
    async with app.run_test(size=(150, 30)) as pilot:
        await pilot.pause()
        status_banner = str(app.query_one("#session-status", Static).render())
        cost_banner = str(app.query_one("#session-cost", Static).render())
        graph = app.query_one(ExplorationGraph)
        canvas_text = str(graph.canvas_surface.render())
        if (
            "Stopped by user" in status_banner
            or app.query("#session-actions")
            or app.sidebar_workflow_status() != "stopped"
        ):
            raise AssertionError(
                f"Expected workflow stop indicator and controls moved to left sidebar, got status={status_banner!r}, token={app.sidebar_workflow_status()!r}"
            )
        if "$1.52 / $10.00" not in cost_banner or "tok" in cost_banner or "cache" in cost_banner:
            raise AssertionError(
                f"Expected concise `#session-cost` USD badge in TUI masthead, got: {cost_banner!r}"
            )
        if (
            "#0 Baseline" not in canvas_text
            or "5m10s" not in canvas_text
            or "c16 out_tput 1000 tok/s" not in canvas_text
            or "#1 Fused QKV Rope" not in canvas_text
            or "explorer-1 · claude-opus-5-5" not in canvas_text
            or "9m22s" not in canvas_text
            or "from #0" not in canvas_text
            or "#3 Fused QKV + Batch Coalescer" not in canvas_text
            or "from #1, #2" not in canvas_text
            or "c16 out_tput 1250 tok/s (+25%)" not in canvas_text
            or "c32 p99_lat 120 ms (↓40%)" not in canvas_text
            or "c32 p99_lat 150 ms" not in canvas_text
            or "(ref)" in canvas_text
            or "← #" in canvas_text
            or ("┼►" not in canvas_text and "├►" not in canvas_text)
            or "Watchdog #1" not in canvas_text
            or "►" not in canvas_text
            or app.query("#resume-session")
        ):
            raise AssertionError(
                f"WorkProgressApp DAG missing expected nodes/metrics:\n{canvas_text}"
            )
        if len(app.report_paths) != 1:
            raise AssertionError(f"Expected 1 Watchdog report in TUI, got {app.report_paths}")
        if (
            app.details.tab != "overview-tab"
            or app.query("#detail-name")
            or app.query("#detail-parents")
        ):
            raise AssertionError(
                "Expected static left-aligned `#detail-tabs` bar opened on `overview-tab`."
            )

        selected = app.selected
        original_width, original_height = graph.canvas_width, graph.canvas_height
        wrapped_reports = [Path(f"watchdog-1-review-{idx}.md") for idx in range(1, 7)]
        graph.show_items(app.items, app.selected, frozenset(), wrapped_reports)
        wrapped_text = str(graph.canvas_surface.render())
        if (
            graph.canvas_width > original_width
            or "Watchdog #6" not in wrapped_text
            or "─╮" not in wrapped_text
            or "╰─►" not in wrapped_text
        ):
            raise AssertionError(
                f"Expected wrapped Watchdog chain to stay within DAG width ({graph.canvas_width} vs {original_width}) "
                f"with row-wrap connector:\n{wrapped_text}"
            )
        graph.show_items(app.items, app.selected, frozenset(), app.report_paths)
        zoom_out = app.query_one("#graph-zoom-out", Button)
        zoom_in = app.query_one("#graph-zoom-in", Button)
        zoom_reset = app.query_one("#graph-zoom-reset", Button)
        await pilot.click(zoom_out)
        await pilot.pause()
        canvas_75 = str(graph.canvas_surface.render())
        if (
            str(zoom_reset.label) != "75%"
            or "(+25%)" not in canvas_75
            or "explorer-1 · claude" not in canvas_75
            or "#1 #2" not in canvas_75
            or "from #0" in canvas_75
        ):
            raise AssertionError(
                f"Expected 75% zoom to preserve metric percentages and clean multi-parent `#1 #2`, got:\n{canvas_75}"
            )
        await pilot.press("minus")
        await pilot.pause()
        canvas_50 = str(graph.canvas_surface.render())
        if (
            str(zoom_reset.label) != "50%"
            or not zoom_out.disabled
            or graph.canvas_width >= original_width
            or graph.canvas_height >= original_height
            or "►" not in canvas_50
            or "+25%" not in canvas_50
            or "Fused QKV Rope" not in canvas_50
        ):
            raise AssertionError(
                f"Expected 50% mini-cards to preserve full titles, deltas, and links:\n{canvas_50}"
            )

        # Verify initial viewport centers on `#0` and an unclosed cross-pane mouse drag
        # (`MouseDown` inside `Work progress` + `MouseUp` outside on the terminal sidebar)
        # auto-clears on hover (`button=0`) or expiry and never freezes `refresh_items()`.
        if not graph.initial_viewport_centered:
            raise AssertionError(
                "Expected `ExplorationGraph` to center `#0` in the initial viewport on mount."
            )
        saved_states_raw = app.agent_states_path.read_text(encoding="utf-8")
        try:
            drag_states = json.loads(saved_states_raw)
            next(row for row in drag_states["members"] if row["agent"] == "explorer-1")["model"] = (
                "drag-hover-probe"
            )
            write_private_text(app.agent_states_path, json.dumps(drag_states))
            app.pointer_button_down = True
            app.pointer_down_at = time.monotonic()
            app.screen._selecting = True  # type: ignore[attr-defined]
            await app.refresh_items()
            if (
                any(m.model == "drag-hover-probe" for m in app.team_snapshot.members)
                or not app.deferred_refresh_after_drag
            ):
                raise AssertionError(
                    "Expected brief in-flight drag (<10s) to defer `refresh_items()` cleanly."
                )
            await pilot.hover("#session-status")
            await pilot.pause()
            if (
                app.pointer_button_down
                or bool(getattr(app.screen, "_selecting", False))
                or not any(m.model == "drag-hover-probe" for m in app.team_snapshot.members)
            ):
                raise AssertionError(
                    f"Unclosed cross-pane drag froze `WorkProgressApp.refresh_items()`: down={app.pointer_button_down}"
                )
            next(row for row in drag_states["members"] if row["agent"] == "explorer-1")["model"] = (
                "drag-timeout-probe"
            )
            write_private_text(app.agent_states_path, json.dumps(drag_states))
            app.pointer_button_down = True
            app.pointer_down_at = time.monotonic() - 30.0
            app.screen._selecting = True  # type: ignore[attr-defined]
            await app.refresh_items()
            if (
                app.pointer_button_down
                or bool(getattr(app.screen, "_selecting", False))
                or not any(m.model == "drag-timeout-probe" for m in app.team_snapshot.members)
            ):
                raise AssertionError(
                    "Stale drag timeout (>10s) did not recover `WorkProgressApp.refresh_items()`."
                )
        finally:
            write_private_text(app.agent_states_path, saved_states_raw)
            await app.refresh_items()

        from forersi.agent_runtimes.codex.app_server import CodexAppServer

        codex_srv = CodexAppServer()
        codex_srv.thread_id = "th-1"
        codex_srv.pending_inputs["c-1"] = "turn-wf"
        mcp_req = {
            "threadId": "th-1",
            "serverName": "forersi",
            "_meta": {"codex_approval_kind": "mcp_tool_call"},
        }
        if (
            codex_srv.unattended_reply(
                "mcpServer/elicitation/request", {**mcp_req, "turnId": "turn-wf"}
            )
            != {"action": "accept", "content": {}, "_meta": None}
            or codex_srv.unattended_reply(
                "mcpServer/elicitation/request", {**mcp_req, "turnId": "turn-manual"}
            )
            is not None
            or codex_srv.unattended_reply(
                "mcpServer/elicitation/request",
                {"threadId": "th-1", "turnId": "turn-wf", "serverName": "other"},
            )
            != {"action": "decline", "content": None, "_meta": None}
        ):
            raise AssertionError(
                "Unexpected `CodexAppServer.unattended_reply` MCP approval routing."
            )

        await pilot.click(zoom_reset)
        await pilot.press("plus", "equals_sign")
        await pilot.pause()
        if (
            str(zoom_reset.label) != "150%"
            or not zoom_in.disabled
            or graph.canvas_width <= original_width
            or graph.canvas_height <= original_height
            or app.selected != selected
        ):
            raise AssertionError(
                "Expected zoom-in to retain the selected node and enlarge the graph."
            )
        if graph.max_scroll_x > 0:
            start_sx = graph.scroll_x
            if not graph.pan_horizontal_by(12) or round(graph.scroll_x) <= round(start_sx):
                raise AssertionError("Expected horizontal canvas pan on wide lineage graph.")
            gx, gy = graph.region.x + 6, graph.region.y + 3
            prev_sx = graph.scroll_x
            await pilot.mouse_down(offset=(gx + 10, gy))
            await pilot.hover(offset=(gx + 2, gy))
            await pilot.mouse_up(offset=(gx + 2, gy))
            await pilot.pause()
            if round(graph.scroll_x) <= round(prev_sx) or app.selected != selected:
                raise AssertionError(
                    "Expected click-and-drag on ExplorationGraph to pan horizontally without changing selection."
                )
            from textual._xterm_parser import XTermParser

            graph.scroll_to(x=0, animate=False, immediate=True)
            await pilot.pause()
            detail_y = app.details.region.y + 4
            upper_y = graph.region.y + 4
            xterm_parser = XTermParser()
            for seq in (f"\x1b[<67;12;{detail_y}M", f"\x1b[<73;12;{detail_y}M"):
                before_sx = graph.scroll_x
                for ev in xterm_parser.feed(seq):
                    app.post_message(ev)
                await pilot.pause()
                if round(graph.scroll_x) != round(before_sx):
                    raise AssertionError(
                        f"Expected trackpad scroll over lower detail pane ({seq!r}) NOT to jitter upper ExplorationGraph."
                    )
            app.details.scroll_active_home()
            await pilot.pause()
            for seq in (f"\x1b[<67;12;{upper_y}M", f"\x1b[<73;12;{upper_y}M"):
                before_sx = graph.scroll_x
                for ev in xterm_parser.feed(seq):
                    app.post_message(ev)
                await pilot.pause()
                if round(graph.scroll_x) <= round(before_sx):
                    raise AssertionError(
                        f"Expected horizontal swipe / Option+wheel over upper graph pane ({seq!r}) to pan ExplorationGraph."
                    )
            hsb = graph.horizontal_scrollbar
            hsb_y = hsb.region.y + 1
            before_hsb_sx = graph.scroll_x
            for ev in xterm_parser.feed(f"\x1b[<66;10;{hsb_y}M"):
                app.post_message(ev)
            await pilot.pause()
            if round(graph.scroll_x) >= round(before_hsb_sx):
                raise AssertionError(
                    "Expected horizontal wheel over ExplorationGraph horizontal ScrollBar to pan left."
                )

        await pilot.press("0")
        await pilot.pause()
        if str(zoom_reset.label) != "100%" or str(graph.canvas_surface.render()) != canvas_text:
            raise AssertionError("Expected reset to restore the default lineage layout.")

        import io

        from rich.console import Console

        from forersi.ui.tui.work_progress.cost_tab import render_cost_view
        from forersi.ui.tui.work_progress.node_tabs import (
            render_experiments_view,
            render_proposal_view,
        )
        from forersi.ui.tui.work_progress.overview_tab import (
            active_prenode_activities,
            format_overview_metric_cell,
            render_overview_view,
        )

        overview_console = Console(file=io.StringIO(), width=120, record=True)
        overview_console.print(render_overview_view(app.details))
        overview_text = overview_console.export_text()
        if (
            "Maximize single-node output throughput under 256K context." not in overview_text
            or "explorer-1 · claude-opus-5-5" not in overview_text
            or "◆ agentx-256k-c16" not in overview_text
            or "◆ stress-c32" not in overview_text
            or "1250 (+25%)" not in overview_text
            or "120 (+40%)" not in overview_text
            or "#3" not in overview_text
            or "← #1 #2" not in overview_text
            or "#1+#2" in overview_text
            or "Explorations" not in overview_text
            or ("Show " in overview_text and "branches" in overview_text)
            or "Knowledge base" in overview_text
            or "Efficiency and cost" in overview_text
        ):
            raise AssertionError(
                f"Expected concise condition-grouped `Overview` showing all branches without folding, got:\n{overview_text}"
            )
        # Verify lineage-aware two-color distinction: #3 (1200 tok/s, child of #1 at 1250 tok/s) sits
        # above #0 (+20%) yet regressed vs its parent #1 (-4%), so it renders in baseline-only lime
        # (`#65a30d`) rather than parent-advancing emerald green (`#16a34a`).
        c16_key = next(k for k in app.comparable_groups if k[0] == "agentx-256k-c16")
        c16_obs_map = {obs.exploration_id: obs for obs in app.comparable_groups[c16_key]}
        regressed_cell = format_overview_metric_cell(
            app.details, "3", c16_key, c16_obs_map["3"], item_map=c16_obs_map, best_col_gain=25.0
        )
        regressed_styles = [str(span.style) for span in regressed_cell.spans]
        if any("#16a34a" in st for st in regressed_styles) or not any(
            "#65a30d" in st for st in regressed_styles
        ):
            raise AssertionError(
                f"Expected child #3 cell above #0 (regressed vs parent #1) to render in lime `#65a30d`, got spans={regressed_styles!r}"
            )

        overview_body = app.query_one("#overview-body", Static)
        sel_y = overview_body.region.y + 1
        await pilot.mouse_down(offset=(2, sel_y))
        await pilot.hover(offset=(32, sel_y))
        await pilot.mouse_up(offset=(32, sel_y))
        await pilot.pause()
        if not (app.screen.get_selected_text() or "").strip():
            raise AssertionError(
                "Expected lower-pane text selection in `Work progress` to extract text."
            )

        await app.action_show_cost()
        await pilot.pause()
        app.action_toggle_members()
        await pilot.pause()
        cost_console = Console(file=io.StringIO(), width=120, record=True)
        cost_console.print(render_cost_view(app.details, app.usage_summary))
        cost_text = cost_console.export_text()
        if (
            app.details.tab != "cost-tab"
            or not app.details.members_expanded
            or "$1.52 / $10.00" not in cost_text
            or "567K / 2.00M" not in cost_text
            or "/ 5m" not in cost_text
            or "$3/$0.15/$15" not in cost_text
            or "$2.5/$0.25/$15↑" not in cost_text
            or "Explorer" not in cost_text
            or "Checker" not in cost_text
            or "By node" not in cost_text
            or "#1 Fused QKV Rope" not in cost_text
            or ("$0.69" not in cost_text and "$0.70" not in cost_text)
            or "gpt-5.4" not in cost_text
            or "gemini-4-neon" not in cost_text
            or "explorers/explorer-2" not in cost_text
        ):
            raise AssertionError(
                f"Expected `Cost & usage` KPI, budgets, share bars, and members in TUI, got:\n{cost_text}"
            )
        from forersi.workflow_runtimes.task import TaskStop

        saved_stop = app.task_stop
        app.task_stop = TaskStop("budget", "Task cost budget exhausted ($10.10 / $10.00).", 1)
        if app.sidebar_workflow_status() != "stopped_budget" or not app.can_finish_session:
            raise AssertionError(
                f"Expected `stopped_budget` status and enabled `Terminate` on budget stop, got {app.sidebar_workflow_status()!r}"
            )
        app.task_stop = saved_stop

        from textual.widgets import Button as TuiButton
        from textual.widgets import Input as TuiInput

        app.action_open_budget_settings()
        await pilot.pause()
        modal_inputs = list(app.screen.query(TuiInput))
        modal_buttons = list(app.screen.query(TuiButton))
        if not modal_buttons or not modal_inputs:
            raise AssertionError("Expected `BudgetHarnessModal` to render Buttons and Inputs.")
        modal_inputs[-1].focus()
        await pilot.pause()
        from forersi.ui.tui.work_progress.budget_modal import mask_email_short

        if (
            mask_email_short("samminicholl3@gmail.com") != "samminicholl3@gmail.com"
            or mask_email_short("shiweijie0311@gmail.com") != "shiweijie0311@gmail.com"
        ):
            raise AssertionError("Expected account emails <=34 chars to render in full.")
        visible_modal_buttons = [btn for btn in modal_buttons if btn.display]
        if not visible_modal_buttons:
            raise AssertionError("Expected visible buttons in `BudgetHarnessModal`.")
        for btn in visible_modal_buttons:
            lbl_txt = str(btn.label)
            if lbl_txt in ("登录 / 换号", "立即登录", "Sign in / Switch"):
                raise AssertionError(f"Expected concise login/switch label, got {lbl_txt!r}")
            if btn.content_size.height < 1:
                raise AssertionError(
                    f"Clipped `BudgetHarnessModal` Button {btn.id!r} (content_size={btn.content_size})"
                )
        visible_modal_inputs = [inp for inp in modal_inputs if inp.display]
        if not visible_modal_inputs:
            raise AssertionError("Expected visible inputs in `BudgetHarnessModal`.")
        for inp in visible_modal_inputs:
            if inp.content_size.height < 1:
                raise AssertionError(
                    f"Clipped `BudgetHarnessModal` Input {inp.id!r} (content_size={inp.content_size})"
                )
        if "$surface" in app.screen.DEFAULT_CSS:
            raise AssertionError("Expected light-safe `BudgetHarnessModal` CSS without `$surface`.")
        caps_btn = app.screen.query_one("#btn-toggle-backend-caps", TuiButton)
        await pilot.click(caps_btn)
        await pilot.pause()
        for inp in app.screen.query(TuiInput):
            if not inp.display or inp.content_size.height < 1:
                raise AssertionError(
                    f"Expected expanded per-backend cap input {inp.id!r} to have height >= 1."
                )
        app.screen.adjust_role_concurrency(0, 1)
        app.screen.prune_zero_quota_slots()
        await pilot.press("escape")
        await pilot.pause()

        from forersi.agent_runtimes.account_profiles import (
            activate_account_profile,
            list_account_profiles,
            read_agy_account_email,
            save_current_account_profile,
        )
        from forersi.agent_runtimes.antigravity.auth_gate import is_agy_models_table_output
        from forersi.agent_runtimes.saved_transcript import (
            format_prose_block,
            parse_dormant_transcript_blocks,
        )
        from forersi.sessions.manager import unbind_session_storage
        from forersi.ui.tui.work_progress.overview_tab import render_overview_view
        from forersi.workflow_runtimes.session_portability import (
            export_session_archive,
            import_session_archive,
        )
        from forersi.workflow_runtimes.task_pool_workflow import (
            coordinator_prompts_path,
            enqueue_coordinator_prompt,
        )

        if (
            not is_agy_models_table_output(
                0,
                "\r⠋ Fetching available models...\rgemini-4-neon-high             Gemini 4 Neon (High)\n",
                "",
            )
            or is_agy_models_table_output(0, "ID                  Display Name\n", "")
            or is_agy_models_table_output(1, "Error: not signed in\n", "")
        ):
            raise AssertionError(
                "Expected `is_agy_models_table_output` to parse model rows and reject header-only output."
            )

        md_rendered = format_prose_block("### 核心配置\n\n- **预算**: $800\n- `task-default`")
        if "\n" not in md_rendered or "###" in md_rendered or "**" in md_rendered:
            raise AssertionError(
                f"Expected `format_prose_block` to preserve multi-line Markdown cleanly, got {md_rendered!r}"
            )
        parsed_folds = parse_dormant_transcript_blocks(
            "\x1b]777;fold;7;SGVsbG8=\x07  • run_command · ssh zxcpu6"
        )
        if parsed_folds != [(7, "  • run_command · ssh zxcpu6", ["Hello"])]:
            raise AssertionError(f"Unexpected `parse_dormant_transcript_blocks`: {parsed_folds!r}")

        with tempfile.TemporaryDirectory() as port_tmp:
            port_root = Path(port_tmp)
            big_home = port_root / "home"
            big_log = big_home / ".gemini" / "antigravity-cli" / "cli.log"
            big_log.parent.mkdir(parents=True, exist_ok=True)
            big_log.write_text(
                "I1215 22:00:00 server_oauth.go:221] applyAuthResult: email=head.account@gmail.com\n"
                + ("I1215 22:05:00 rpc.go:10] filler log line\n" * 3500),
                encoding="utf-8",
            )
            if read_agy_account_email(big_home) != "head.account@gmail.com":
                raise AssertionError(
                    "Expected `read_agy_account_email` to preserve startup header email on >120KB logs."
                )

            codex_auth = big_home / ".codex" / "auth.json"
            codex_auth.parent.mkdir(parents=True, exist_ok=True)
            prev_state_env = os.environ.get("XDG_STATE_HOME")
            os.environ["XDG_STATE_HOME"] = str(port_root / "state")
            try:
                codex_auth.write_text('{"OPENAI_API_KEY": "sk-acct-one"}\n', encoding="utf-8")
                p1 = save_current_account_profile("codex", custom_label="sub-one", home=big_home)
                codex_auth.write_text('{"OPENAI_API_KEY": "sk-acct-two"}\n', encoding="utf-8")
                p2 = save_current_account_profile("codex", custom_label="sub-two", home=big_home)
                listed = list_account_profiles("codex", home=big_home)
                if p1 is None or p2 is None or len(listed) != 2:
                    raise AssertionError(
                        f"Expected 2 saved Codex subscription profiles, got {listed}"
                    )
                if not activate_account_profile("codex", p1.profile_id, home=big_home):
                    raise AssertionError("Expected `activate_account_profile` to succeed.")
                if "sk-acct-one" not in codex_auth.read_text(encoding="utf-8"):
                    raise AssertionError("Expected `activate_account_profile` to swap credentials.")
            finally:
                if prev_state_env is None:
                    os.environ.pop("XDG_STATE_HOME", None)
                else:
                    os.environ["XDG_STATE_HOME"] = prev_state_env

            enqueue_coordinator_prompt(port_root / "coord-sess", "Focus on high-sensitivity merges")
            if not coordinator_prompts_path(port_root / "coord-sess").is_file():
                raise AssertionError("Expected `enqueue_coordinator_prompt` to write prompt queue.")

            # Cross-machine session export -> import relocation check (SQLite workspaces, dangling .git,
            # and external `$CODEX_HOME` Codex rollout + token-usage portability).
            from forersi.agent_runtimes.codex.runtime import CodexAgentRuntime
            from forersi.agent_runtimes.saved_transcript import (
                discover_saved_members,
                render_saved_member_transcript,
            )
            from forersi.agent_runtimes.usage import collect_session_usage

            export_codex_home = port_root / "export_codex_home"
            export_codex_id = "0196e2e0-0000-7000-8000-00000000e890"
            export_scoped_id = "0196e2e0-0000-7000-8000-000000005c09"
            export_member_id_file = CodexAgentRuntime.member_file_path(
                app.session_directory, "experimenters", "experimenter-export", ".id"
            )
            export_scoped_id_file = CodexAgentRuntime.member_file_path(
                app.session_directory, "checkers", "checker-export", ".scope-0001.id"
            )
            write_private_text(export_member_id_file, f"{export_codex_id}\n")
            write_private_text(export_scoped_id_file, f"{export_scoped_id}\n")
            write_private_text(
                export_codex_home
                / "sessions"
                / "2026"
                / "01"
                / "01"
                / f"rollout-2026-01-01T00-00-00-{export_codex_id}.jsonl",
                '{"type":"turn_context","payload":{"model":"gpt-5.4"}}\n'
                '{"timestamp":"2026-01-01T00:00:01Z","type":"event_msg","payload":{"type":"token_count","info":{"total_token_usage":{"input_tokens":1200,"cached_input_tokens":200,"cache_write_input_tokens":0,"output_tokens":300,"total_tokens":1500},"last_token_usage":{"input_tokens":1200,"cached_input_tokens":200,"cache_write_input_tokens":0,"output_tokens":300,"total_tokens":1500}}}}\n'
                '{"type":"response_item","payload":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Codex exported across machines"}]}}\n',
            )
            write_private_text(
                export_codex_home
                / "sessions"
                / "2026"
                / "01"
                / "01"
                / f"rollout-2026-01-01T00-00-02-{export_scoped_id}.jsonl",
                '{"type":"turn_context","payload":{"model":"gpt-5.4"}}\n'
                '{"timestamp":"2026-01-01T00:00:03Z","type":"event_msg","payload":{"type":"token_count","info":{"total_token_usage":{"input_tokens":400,"cached_input_tokens":0,"cache_write_input_tokens":0,"output_tokens":100,"total_tokens":500},"last_token_usage":{"input_tokens":400,"cached_input_tokens":0,"cache_write_input_tokens":0,"output_tokens":100,"total_tokens":500}}}}\n'
                '{"type":"response_item","payload":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Scoped Codex checker exported"}]}}\n',
            )
            prev_export_codex_home = os.environ.get("CODEX_HOME")
            os.environ["CODEX_HOME"] = str(export_codex_home)
            src_outputs = app.session_directory.parent
            src_name = app.session_directory.name
            archive_file = port_root / f"{src_name}.forersi.tar.gz"
            try:
                exported = export_session_archive(src_name, src_outputs, archive_path=archive_file)
            finally:
                if prev_export_codex_home is None:
                    os.environ.pop("CODEX_HOME", None)
                else:
                    os.environ["CODEX_HOME"] = prev_export_codex_home
                export_member_id_file.unlink(missing_ok=True)
                export_scoped_id_file.unlink(missing_ok=True)
                shutil.rmtree(
                    app.session_directory / "runtime" / "harnesses" / "codex",
                    ignore_errors=True,
                )
                shutil.rmtree(export_codex_home, ignore_errors=True)

            if not exported.is_file():
                raise AssertionError(
                    "Expected `export_session_archive` to create `.tar.gz` bundle."
                )
            machine_b_outputs = port_root / "machine-b" / "outputs"
            machine_b_cache = port_root / "machine-b" / "cache"
            imp_name, imp_dir = import_session_archive(
                exported,
                machine_b_outputs,
                session_name="migrated-session",
                cache_dir=machine_b_cache,
            )
            try:
                imp_record = json.loads((imp_dir / "runtime" / "workflow.json").read_text("utf-8"))
                if (
                    imp_name != "migrated-session"
                    or imp_record.get("session_name") != "migrated-session"
                    or "pid" in imp_record
                ):
                    raise AssertionError(f"Unexpected imported session record: {imp_record}")
                imported_members = discover_saved_members(imp_dir)
                imported_codex_text = render_saved_member_transcript(
                    imp_dir, "experimenters", "experimenter-export"
                )
                imported_scoped_text = render_saved_member_transcript(
                    imp_dir, "checkers", "checker-export"
                )
                imported_usage = collect_session_usage(imp_dir)
                if (
                    ("experimenters", "experimenter-export") not in imported_members
                    or ("checkers", "checker-export") not in imported_members
                    or "Codex exported across machines" not in imported_codex_text
                    or "Scoped Codex checker exported" not in imported_scoped_text
                    or not any(
                        m.agent == "experimenter-export" and m.usage.total_tokens == 1500
                        for m in imported_usage.members
                    )
                    or not any(
                        m.agent == "checker-export" and m.usage.total_tokens == 500
                        for m in imported_usage.members
                    )
                ):
                    raise AssertionError(
                        f"Expected `export_session_archive` -> `import_session_archive` to preserve regular & scoped Codex transcripts & token usage without source `$CODEX_HOME`: members={imported_members!r}, text={imported_codex_text!r} / {imported_scoped_text!r}, usage={imported_usage.members!r}"
                    )
                from forersi.workflow_runtimes.exploration_pool import ExplorationPool

                imp_pool = ExplorationPool(imp_dir, read_only=True)
                for imp_item in imp_pool.list():
                    if imp_item.code_workspace_path and not imp_item.code_workspace_path.startswith(
                        str(imp_dir)
                    ):
                        raise AssertionError(
                            f"Expected relocated `code_workspace_path` under {imp_dir}, got {imp_item.code_workspace_path}"
                        )

                # Verify `--ssh` validation, remote stdio delta mirroring, SQLite snapshot sync,
                # and bidirectional control forwarding against isolated `machine_b_outputs` (so
                # the active `app` 0.4s `watch_sidebar_stop_request()` timer does not race to
                # unlink `.stop-request` on `app.session_directory`).
                bad_ssh_proc = await asyncio.to_thread(run_cli, ["--ssh", "-oProxyCommand=bad"])
                if bad_ssh_proc.returncode != 2:
                    raise AssertionError(
                        f"Expected `--ssh -oProxyCommand=...` option injection to exit 2, got {bad_ssh_proc.returncode}"
                    )
                import shlex

                loopback_ssh = port_root / "fake_ssh.py"
                loopback_ssh.write_text(
                    "import subprocess, sys\n"
                    "remote_cmd = sys.argv[2]\n"
                    "if remote_cmd.startswith('python3 '):\n"
                    "    remote_cmd = f'\"{sys.executable}\" ' + remote_cmd[len('python3 '):]\n"
                    "sys.stdout.write('Welcome to fake GPU cluster MOTD\\n')\n"
                    "sys.stdout.flush()\n"
                    "raise SystemExit(subprocess.call(remote_cmd, shell=True))\n",
                    encoding="utf-8",
                )
                if os.name == "nt":
                    ssh_launcher = f'"{sys.executable}" -P "{loopback_ssh}"'
                else:
                    ssh_launcher = (
                        f"{shlex.quote(sys.executable)} -P {shlex.quote(str(loopback_ssh))}"
                    )
                prev_ssh_cmd = os.environ.get("FORERSI_SSH_COMMAND")
                os.environ["FORERSI_SSH_COMMAND"] = ssh_launcher
                try:
                    ssh_list_proc = await asyncio.to_thread(
                        run_cli,
                        [
                            "list",
                            "--ssh",
                            "tester@gpu-host",
                            "--output-dir",
                            str(machine_b_outputs),
                        ],
                    )
                    if ssh_list_proc.returncode != 0 or imp_name not in ssh_list_proc.stdout:
                        raise AssertionError(
                            f"Expected `forersi list --ssh` to list {imp_name}: {ssh_list_proc.stdout!r} / {ssh_list_proc.stderr!r}"
                        )
                    from forersi.agent_runtimes.codex.runtime import CodexAgentRuntime
                    from forersi.agent_runtimes.codex.threads import open_thread_index
                    from forersi.agent_runtimes.saved_transcript import (
                        discover_saved_members,
                        render_saved_member_transcript,
                        resolve_external_session_member_roster,
                    )
                    from forersi.sessions.remote_mirror import (
                        RemoteSessionMirror,
                        prune_stale_remote_mirrors,
                        read_next_protocol_frame,
                        remote_python_shell_command,
                    )
                    from forersi.utils.process import process_create_time
                    from forersi.workflow_runtimes import WorkflowRunner
                    from forersi.workflow_runtimes.task_pool_workflow import (
                        enqueue_coordinator_prompt,
                    )
                    from forersi.workflows.maintain.craft_audit import audit_fore_rsi_craft

                    compact_ssh_cmd = remote_python_shell_command({"mode": "list"})
                    spaced_python_cmd = remote_python_shell_command(
                        {"mode": "list"},
                        python_executable="C:/Program Files/Python313/python.exe",
                    )
                    if len(compact_ssh_cmd) >= 350 or not spaced_python_cmd.startswith(
                        '"C:/Program Files/Python313/python.exe" -u -c '
                    ):
                        raise AssertionError(
                            f"Expected compact stdin-bootstrapped SSH command (<350 chars & quoted spaces), got {len(compact_ssh_cmd)} chars: {compact_ssh_cmd!r} / {spaced_python_cmd!r}"
                        )

                    embedded_probe = port_root / "src" / "forersi" / "bad_embedded.py"
                    embedded_probe.parent.mkdir(parents=True, exist_ok=True)
                    embedded_body = "\n".join(
                        [
                            "import os",
                            "import sys",
                            *[f"CONST_{idx} = {idx}" for idx in range(22)],
                            "def hidden_worker() -> int:",
                            "    return os.getpid() + len(sys.argv)",
                        ]
                    )
                    embedded_probe.write_text(
                        "# SPDX-License-Identifier: Apache-2.0\n"
                        "# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project\n"
                        f'EMBEDDED_SCRIPT = """{embedded_body}"""\n',
                        encoding="utf-8",
                    )
                    craft_report = audit_fore_rsi_craft(
                        port_root,
                        target_paths=[embedded_probe],
                    )
                    if not any(
                        "embeds a" in violation
                        and "Python script inside a string literal" in violation
                        for violation in craft_report.hard_violations
                    ):
                        raise AssertionError(
                            f"Expected `craft_audit` to flag embedded Python script string literals: {craft_report.hard_violations}"
                        )
                    shutil.rmtree(port_root / "src", ignore_errors=True)

                    custom_meta = imp_dir / "custom_notes" / "summary.json"
                    write_private_text(custom_meta, '{"custom": true}\n')
                    agy_transcript = (
                        imp_dir
                        / "runtime"
                        / "harnesses"
                        / "agy"
                        / "conversations"
                        / "coordinator"
                        / "uuid-1"
                        / ".system_generated"
                        / "logs"
                        / "transcript.jsonl"
                    )
                    write_private_text(agy_transcript, '{"role":"assistant","text":"ok"}\n')
                    fake_codex_home = port_root / "remote_codex_home"
                    codex_thread_id = "0196e2e0-0000-7000-8000-00000000c0de"
                    codex_active_id = "0196e2e0-0000-7000-8000-00000000ac71"
                    codex_rotated_id = "0196e2e0-0000-7000-8000-000000007777"
                    codex_subagent_id = "0196e2e0-0000-7000-8000-0000000050ba"
                    codex_post_import_rotated_id = "0196e2e0-0000-7000-8000-000000008888"
                    codex_post_import_subagent_id = "0196e2e0-0000-7000-8000-000000008889"
                    (imp_dir / "subworkflows" / "sidecar-checker" / "runtime").mkdir(
                        parents=True, exist_ok=True
                    )
                    rsi_child_dir = imp_dir / "subworkflows" / "inner-rsi-eval"
                    write_private_text(
                        rsi_child_dir / "runtime" / "workflow.json",
                        json.dumps(
                            {
                                "session_name": "inner-rsi-eval",
                                "workflow_name": "task-default",
                                "workflow_spec": str(
                                    imp_dir / "workspaces" / "1-cand" / "workflow.py"
                                ),
                                "state": "stopped",
                            }
                        )
                        + "\n",
                    )
                    write_private_text(
                        rsi_child_dir / "runtime" / "active_workflow.json",
                        json.dumps(
                            {
                                "status": "active",
                                "workflow_dir": str(imp_dir / "workspaces" / "1-cand"),
                            }
                        )
                        + "\n",
                    )
                    write_private_text(
                        rsi_child_dir / "runtime" / "workflow_archive" / "history.jsonl",
                        json.dumps(
                            {
                                "previous_workflow_dir": str(imp_dir / "workspaces" / "0-base"),
                                "next_workflow_dir": str(imp_dir / "workspaces" / "1-cand"),
                            }
                        )
                        + "\n",
                    )
                    write_private_text(
                        rsi_child_dir
                        / "runtime"
                        / "workflow_archive"
                        / "0001-cand"
                        / "workflow.py",
                        "# heavy archived workflow snapshot excluded over SSH\n",
                    )
                    write_private_text(
                        imp_dir / "runtime" / "agent_states.json",
                        json.dumps(
                            {
                                "members": [
                                    {
                                        "workgroup": "global",
                                        "agent": "coordinator",
                                        "state": "sleeping",
                                        "model": "gpt-5.4",
                                        "effort": "high",
                                    },
                                    {
                                        "workgroup": "explorers",
                                        "agent": "explorer-codex",
                                        "state": "running",
                                        "model": "gpt-5.4",
                                        "effort": "medium",
                                    },
                                ]
                            }
                        )
                        + "\n",
                    )
                    write_private_text(
                        CodexAgentRuntime.member_file_path(
                            imp_dir, "global", "checker", ".scope-0001.id"
                        ),
                        f"{codex_thread_id}\n",
                    )
                    write_private_text(
                        CodexAgentRuntime.member_file_path(
                            imp_dir, "explorers", "explorer-codex", ".id"
                        ),
                        f"{codex_active_id}\n",
                    )
                    with open_thread_index() as thread_idx:
                        thread_idx.execute(
                            "INSERT OR REPLACE INTO codex_thread_history "
                            "(workflow, member, thread_id, codex_home, sqlite_home, log_dir) "
                            "VALUES (?, ?, ?, ?, ?, ?)",
                            (
                                str(imp_dir.resolve()),
                                CodexAgentRuntime.member_file_path(
                                    imp_dir, "watchdogs", "watchdog-1", ".id"
                                ).name,
                                codex_rotated_id,
                                str(fake_codex_home),
                                str(fake_codex_home),
                                "",
                            ),
                        )
                        thread_idx.execute(
                            "INSERT OR REPLACE INTO codex_subagent_threads "
                            "(workflow, member, thread_id, codex_home, sqlite_home, log_dir) "
                            "VALUES (?, ?, ?, ?, ?, ?)",
                            (
                                str(imp_dir.resolve()),
                                CodexAgentRuntime.member_file_path(
                                    imp_dir, "explorers", "explorer-codex", ".id"
                                ).name,
                                codex_subagent_id,
                                str(fake_codex_home),
                                str(fake_codex_home),
                                "",
                            ),
                        )
                        thread_idx.execute(
                            "INSERT OR REPLACE INTO codex_thread_history "
                            "(workflow, member, thread_id, codex_home, sqlite_home, log_dir) "
                            "VALUES (?, ?, ?, ?, ?, ?)",
                            (
                                str(imp_dir.resolve()),
                                CodexAgentRuntime.member_file_path(
                                    imp_dir, "experimenters", "experimenter-export", ".id"
                                ).name,
                                codex_post_import_rotated_id,
                                str(fake_codex_home),
                                str(fake_codex_home),
                                "",
                            ),
                        )
                        thread_idx.execute(
                            "INSERT OR REPLACE INTO codex_subagent_threads "
                            "(workflow, member, thread_id, codex_home, sqlite_home, log_dir) "
                            "VALUES (?, ?, ?, ?, ?, ?)",
                            (
                                str(imp_dir.resolve()),
                                CodexAgentRuntime.member_file_path(
                                    imp_dir, "experimenters", "experimenter-export", ".id"
                                ).name,
                                codex_post_import_subagent_id,
                                str(fake_codex_home),
                                str(fake_codex_home),
                                "",
                            ),
                        )
                    write_private_text(
                        fake_codex_home
                        / "sessions"
                        / "2026"
                        / "01"
                        / "01"
                        / f"rollout-2026-01-01T00-00-05-{codex_post_import_rotated_id}.jsonl",
                        '{"type":"turn_context","payload":{"model":"gpt-5.4"}}\n'
                        '{"type":"response_item","payload":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Post-import Codex rotated thread synced"}]}}\n'
                        '{"timestamp":"2026-01-01T00:00:06Z","type":"event_msg","payload":{"type":"token_count","info":{"total_token_usage":{"input_tokens":200,"cached_input_tokens":0,"cache_write_input_tokens":0,"output_tokens":100,"total_tokens":300},"last_token_usage":{"input_tokens":200,"cached_input_tokens":0,"cache_write_input_tokens":0,"output_tokens":100,"total_tokens":300}}}}\n',
                    )
                    write_private_text(
                        fake_codex_home
                        / "sessions"
                        / "2026"
                        / "01"
                        / "01"
                        / f"rollout-2026-01-01T00-00-07-{codex_post_import_subagent_id}.jsonl",
                        '{"type":"turn_context","payload":{"model":"gpt-5.4"}}\n'
                        '{"timestamp":"2026-01-01T00:00:08Z","type":"event_msg","payload":{"type":"token_count","info":{"total_token_usage":{"input_tokens":150,"cached_input_tokens":0,"cache_write_input_tokens":0,"output_tokens":50,"total_tokens":200},"last_token_usage":{"input_tokens":150,"cached_input_tokens":0,"cache_write_input_tokens":0,"output_tokens":50,"total_tokens":200}}}}\n',
                    )
                    write_private_text(
                        fake_codex_home
                        / "sessions"
                        / "2026"
                        / "01"
                        / "01"
                        / f"rollout-2026-01-01T00-00-04-{codex_subagent_id}.jsonl",
                        '{"type":"turn_context","payload":{"model":"gpt-5.4"}}\n'
                        '{"timestamp":"2026-01-01T00:00:05Z","type":"event_msg","payload":{"type":"token_count","info":{"total_token_usage":{"input_tokens":600,"cached_input_tokens":0,"cache_write_input_tokens":0,"output_tokens":150,"total_tokens":750},"last_token_usage":{"input_tokens":600,"cached_input_tokens":0,"cache_write_input_tokens":0,"output_tokens":150,"total_tokens":750}}}}\n',
                    )
                    write_private_text(
                        fake_codex_home
                        / "sessions"
                        / "2026"
                        / "01"
                        / "01"
                        / f"rollout-2026-01-01T00-00-00-{codex_thread_id}.jsonl",
                        '{"type":"response_item","payload":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Codex SSH rollout synced"}]}}\n',
                    )
                    write_private_text(
                        fake_codex_home
                        / "sessions"
                        / "2026"
                        / "01"
                        / "01"
                        / f"rollout-2026-01-01T00-00-01-{codex_active_id}.jsonl",
                        '{"type":"response_item","payload":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Codex active SSH member synced"}]}}\n',
                    )
                    write_private_text(
                        fake_codex_home
                        / "sessions"
                        / "2026"
                        / "01"
                        / "01"
                        / f"rollout-2026-01-01T00-00-02-{codex_rotated_id}.jsonl",
                        '{"type":"response_item","payload":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Codex rotated history synced"}]}}\n',
                    )
                    prev_codex_home = os.environ.get("CODEX_HOME")
                    os.environ["CODEX_HOME"] = str(fake_codex_home)
                    heavy_excluded = imp_dir / "workspaces" / "heavy-node" / "weights.bin"
                    write_private_text(heavy_excluded, "skip-heavy-checkout\n")
                    prior_remote_mtime_ns = (
                        (imp_dir / "runtime" / "workflow.json").stat().st_mtime_ns
                    )

                    from forersi.workflow_runtimes.quota_recovery import (
                        spawn_detached_quota_resume_watcher,
                    )

                    mirror = RemoteSessionMirror(
                        "tester@gpu-host",
                        imp_name,
                        remote_output_dir=str(machine_b_outputs),
                    )
                    stale_cached_file = mirror.mirror_directory / "stale_dir" / "obsolete.json"
                    write_private_text(stale_cached_file, '{"obsolete": true}\n')
                    local_kitty_flag = mirror.mirror_directory / "runtime" / ".client-kitty"
                    write_private_text(local_kitty_flag, "1\n")
                    paused_live = await mirror.start(resume_remote=False)
                    try:
                        if stale_cached_file.exists() or not local_kitty_flag.is_file():
                            raise AssertionError(
                                "Expected `RemoteSessionMirror` `initial=True` snapshot to purge stale cached files while preserving local `.client-kitty`."
                            )
                        discovered_ssh_members = discover_saved_members(mirror.mirror_directory)
                        rendered_codex_ssh = render_saved_member_transcript(
                            mirror.mirror_directory, "global", "checker"
                        )
                        rendered_codex_active = render_saved_member_transcript(
                            mirror.mirror_directory, "explorers", "explorer-codex"
                        )
                        rendered_codex_rotated = render_saved_member_transcript(
                            mirror.mirror_directory, "watchdogs", "watchdog-1"
                        )
                        rendered_codex_post_import = render_saved_member_transcript(
                            mirror.mirror_directory, "experimenters", "experimenter-export"
                        )
                        if (
                            ("global", "checker") not in discovered_ssh_members
                            or ("explorers", "explorer-codex") not in discovered_ssh_members
                            or ("watchdogs", "watchdog-1") not in discovered_ssh_members
                            or "Codex SSH rollout synced" not in rendered_codex_ssh
                            or "Codex active SSH member synced" not in rendered_codex_active
                            or "Codex rotated history synced" not in rendered_codex_rotated
                            or "Codex exported across machines" not in rendered_codex_post_import
                            or "Post-import Codex rotated thread synced"
                            not in rendered_codex_post_import
                        ):
                            raise AssertionError(
                                f"Expected `RemoteSessionMirror` to merge pre-import & post-import `CODEX_HOME` rollouts into `discover_saved_members` ({discovered_ssh_members!r}) & `render_saved_member_transcript`: {rendered_codex_ssh!r} / {rendered_codex_active!r} / {rendered_codex_rotated!r} / {rendered_codex_post_import!r}"
                            )
                        live_roster = {
                            (workgroup_name, agent_name): (member_state, badge)
                            for (
                                workgroup_name,
                                agent_name,
                                member_state,
                                badge,
                                _,
                            ) in resolve_external_session_member_roster(
                                mirror.mirror_directory,
                                workflow_state="running",
                                session_live=True,
                                saved_pairs=discovered_ssh_members,
                            )
                        }
                        stopped_roster = {
                            (workgroup_name, agent_name): member_state
                            for (
                                workgroup_name,
                                agent_name,
                                member_state,
                                _,
                                _,
                            ) in resolve_external_session_member_roster(
                                mirror.mirror_directory,
                                workflow_state="stopped",
                                session_live=False,
                                saved_pairs=discovered_ssh_members,
                            )
                        }
                        completed_roster = {
                            (workgroup_name, agent_name): member_state
                            for (
                                workgroup_name,
                                agent_name,
                                member_state,
                                _,
                                _,
                            ) in resolve_external_session_member_roster(
                                mirror.mirror_directory,
                                workflow_state="completed",
                                session_live=False,
                                saved_pairs=discovered_ssh_members,
                            )
                        }
                        if (
                            live_roster.get(("global", "coordinator"))
                            != ("ready", "gpt-5.4 · high")
                            or live_roster.get(("explorers", "explorer-codex"))
                            != ("running", "gpt-5.4 · medium")
                            or stopped_roster.get(("explorers", "explorer-codex")) != "paused"
                            or completed_roster.get(("explorers", "explorer-codex")) != "retired"
                            or completed_roster.get(("global", "coordinator")) != "retired"
                        ):
                            raise AssertionError(
                                f"Unexpected SSH member roster hydration across live/stopped/completed: live={live_roster!r}, stopped={stopped_roster!r}, completed={completed_roster!r}"
                            )
                        paused_observed = WorkflowRunner.read_workflow_session(
                            mirror.mirror_directory
                        )
                        if (
                            paused_live
                            or paused_observed is None
                            or paused_observed.get("state") != "stopped"
                            or paused_observed.get("standby_live") is not True
                            or WorkflowRunner.display_session_name(mirror.mirror_directory)
                            != imp_name
                        ):
                            raise AssertionError(
                                f"Expected paused `--ssh` mirror to preserve `state='stopped'`, `standby_live=True`, and `display_session_name=={imp_name!r}`: {paused_observed!r}"
                            )
                        if spawn_detached_quota_resume_watcher(
                            mirror.local_session_name, mirror.mirror_directory
                        ):
                            raise AssertionError(
                                "Expected `spawn_detached_quota_resume_watcher` to skip local `--ssh` mirror directories."
                            )
                        mirrored_pool = ExplorationPool(mirror.mirror_directory, read_only=True)
                        if len(mirrored_pool.list()) != len(app.items):
                            raise AssertionError(
                                "Expected `RemoteSessionMirror` initial SQLite snapshot to match source items."
                            )
                        if not (
                            mirror.mirror_directory / "custom_notes" / "summary.json"
                        ).is_file():
                            raise AssertionError(
                                "Expected `RemoteSessionMirror` exclusion filter to sync custom non-heavy metadata directories."
                            )
                        if not (
                            mirror.mirror_directory
                            / "runtime"
                            / "harnesses"
                            / "agy"
                            / "conversations"
                            / "coordinator"
                            / "uuid-1"
                            / ".system_generated"
                            / "logs"
                            / "transcript.jsonl"
                        ).is_file():
                            raise AssertionError(
                                "Expected `RemoteSessionMirror` to sync Antigravity `.system_generated/logs/transcript.jsonl` transcripts."
                            )
                        if (
                            mirror.mirror_directory / "workspaces" / "heavy-node" / "weights.bin"
                        ).exists():
                            raise AssertionError(
                                "Expected `RemoteSessionMirror` to exclude heavy `workspaces/` checkouts."
                            )
                        from forersi.ui.tui.work_progress.subworkflow_sessions import (
                            resolve_node_inner_sessions,
                        )
                        from forersi.workflow_runtimes.subworkflows import (
                            read_subworkflow_bindings,
                        )

                        mirrored_rsi_child = (
                            mirror.mirror_directory / "subworkflows" / "inner-rsi-eval"
                        )
                        mirrored_node_sessions = resolve_node_inner_sessions(
                            mirror.mirror_directory,
                            mirrored_pool.list(),
                            raw_checkpoint={
                                "active_inner_session": str(rsi_child_dir),
                            },
                        )
                        if (
                            not (mirrored_rsi_child / "runtime" / "active_workflow.json").is_file()
                            or not (
                                mirrored_rsi_child
                                / "runtime"
                                / "workflow_archive"
                                / "history.jsonl"
                            ).is_file()
                            or (
                                mirrored_rsi_child
                                / "runtime"
                                / "workflow_archive"
                                / "0001-cand"
                                / "workflow.py"
                            ).exists()
                            or not any(
                                entry.name == "inner-rsi-eval"
                                for entry in mirrored_node_sessions.get("1", ())
                            )
                            or not any(
                                entry.name == "inner-rsi-eval"
                                for entry in mirrored_node_sessions.get("0", ())
                            )
                        ):
                            raise AssertionError(
                                f"Expected Layer-2 `active_workflow.json` & `workflow_archive/history.jsonl` to survive `--ssh` mirror rebasing and resolve node inner sessions: {mirrored_node_sessions!r}"
                            )

                        mirrored_usage = collect_session_usage(mirror.mirror_directory)
                        if not any(
                            m.agent == "experimenter-export" and m.usage.total_tokens == 2000
                            for m in mirrored_usage.members
                        ) or not any(
                            m.agent == "explorer-codex" and m.usage.total_tokens == 750
                            for m in mirrored_usage.members
                        ):
                            raise AssertionError(
                                f"Expected `collect_session_usage` on `--ssh` mirror to read merged pre/post-import Codex parent & subagent rollouts: {mirrored_usage.members!r}"
                            )
                        import base64 as std_b64
                        import zlib as std_zlib

                        incremental_subwf_blob = std_b64.b64encode(
                            std_zlib.compress(
                                json.dumps(
                                    {
                                        "subworkflows": [
                                            {
                                                "name": "sidecar-checker",
                                                "workflow_name": "sidecar-checker",
                                                "directory": str(
                                                    imp_dir / "subworkflows" / "sidecar-checker"
                                                ),
                                                "state": "stopped",
                                            }
                                        ]
                                    }
                                ).encode("utf-8")
                            )
                        ).decode("ascii")
                        mirror.apply_delta_frame(
                            {
                                "updates": {"runtime/subworkflows.json": incremental_subwf_blob},
                                "removed": [],
                            },
                            initial=False,
                        )
                        mirrored_bindings = read_subworkflow_bindings(mirror.mirror_directory)
                        raw_subwf_record = json.loads(
                            (mirror.mirror_directory / "runtime" / "subworkflows.json").read_text(
                                encoding="utf-8"
                            )
                        )
                        expected_subwf_dir = (
                            mirror.mirror_directory / "subworkflows" / "sidecar-checker"
                        ).resolve()
                        if (
                            not mirrored_bindings
                            or mirrored_bindings[0].directory != expected_subwf_dir
                            or raw_subwf_record["subworkflows"][0]["directory"]
                            != str(expected_subwf_dir)
                        ):
                            raise AssertionError(
                                f"Expected incremental `apply_delta_frame(initial=False)` to rebase `subworkflows.json` onto local mirror ({expected_subwf_dir}), got {mirrored_bindings!r} / {raw_subwf_record!r}"
                            )
                        write_private_text(
                            WorkflowRunner.stop_request_path(mirror.mirror_directory),
                            "pause\n",
                        )
                        enqueue_coordinator_prompt(
                            mirror.mirror_directory, "Steer root coordinator over SSH"
                        )
                        (
                            mirror.mirror_directory / "subworkflows" / "sidecar-checker" / "runtime"
                        ).mkdir(parents=True, exist_ok=True)
                        enqueue_coordinator_prompt(
                            mirror.mirror_directory / "subworkflows" / "sidecar-checker",
                            "Steer subworkflow coordinator over SSH",
                        )
                        mirror_record_file = mirror.mirror_directory / "runtime" / "workflow.json"
                        mirror_record = json.loads(mirror_record_file.read_text("utf-8"))
                        mirror_record["auto_resume_on_quota_reset"] = True
                        mirror_record["harness"] = "codex"
                        mirror_record["entry_model"] = "gpt-5.4"
                        write_private_text(mirror_record_file, json.dumps(mirror_record) + "\n")
                        await mirror.forward_local_controls()
                        assert mirror.process is not None
                        ack_sequence: list[str] = []
                        seen_acks: set[str] = set()
                        prompt_ack_count = 0
                        spurious_sqlite_deltas = 0
                        while (
                            not {"stop_request", "update_workflow_preferences"}.issubset(seen_acks)
                            or prompt_ack_count < 2
                        ):
                            next_frame = await asyncio.wait_for(
                                read_next_protocol_frame(
                                    mirror.process, ssh_target="tester@gpu-host"
                                ),
                                timeout=5.0,
                            )
                            if next_frame.get("type") == "ack":
                                ack_cmd = str(next_frame.get("cmd") or "")
                                ack_sequence.append(ack_cmd)
                                seen_acks.add(ack_cmd)
                                if ack_cmd == "push_coordinator_prompts":
                                    prompt_ack_count += 1
                            elif next_frame.get("type") == "delta":
                                frame_updates = next_frame.get("updates")
                                if (
                                    isinstance(frame_updates, dict)
                                    and "explorations/lineage.sqlite3" in frame_updates
                                ):
                                    spurious_sqlite_deltas += 1
                        remote_stop = WorkflowRunner.stop_request_path(imp_dir)
                        remote_wf_path = imp_dir / "runtime" / "workflow.json"
                        remote_record = json.loads(remote_wf_path.read_text("utf-8"))
                        remote_root_prompts = imp_dir / "runtime" / ".coordinator-prompts.jsonl"
                        remote_sub_prompts = (
                            imp_dir
                            / "subworkflows"
                            / "sidecar-checker"
                            / "runtime"
                            / ".coordinator-prompts.jsonl"
                        )
                        if (
                            spurious_sqlite_deltas != 0
                            or ack_sequence.index("update_workflow_preferences")
                            > ack_sequence.index("stop_request")
                            or not remote_stop.is_file()
                            or remote_stop.read_text("utf-8").strip() != "pause"
                            or remote_record.get("auto_resume_on_quota_reset") is not True
                            or remote_record.get("harness") != "codex"
                            or remote_record.get("entry_model") != "gpt-5.4"
                            or remote_wf_path.stat().st_mtime_ns != prior_remote_mtime_ns
                            or not remote_root_prompts.is_file()
                            or "Steer root coordinator over SSH"
                            not in remote_root_prompts.read_text("utf-8")
                            or not remote_sub_prompts.is_file()
                            or "Steer subworkflow coordinator over SSH"
                            not in remote_sub_prompts.read_text("utf-8")
                        ):
                            raise AssertionError(
                                f"Expected local mirror controls, migrated harness, steering prompts & quota prefs to forward over SSH in mutation-before-lifecycle order preserving pause mtime (ack_sequence={ack_sequence!r}, spurious_sqlite={spurious_sqlite_deltas}, record={remote_record!r})."
                            )
                        remote_stop.unlink(missing_ok=True)
                        # Verify `stop_request` with `mode="finish"` on a paused remote session
                        # finalizes `runtime/task/stop.json` directly on the remote host.
                        write_private_text(
                            WorkflowRunner.stop_request_path(mirror.mirror_directory),
                            "finish\n",
                        )
                        await mirror.forward_local_controls()
                        seen_finish_ack = False
                        while not seen_finish_ack:
                            finish_frame = await asyncio.wait_for(
                                read_next_protocol_frame(
                                    mirror.process, ssh_target="tester@gpu-host"
                                ),
                                timeout=10.0,
                            )
                            if (
                                finish_frame.get("type") == "ack"
                                and finish_frame.get("cmd") == "stop_request"
                            ):
                                seen_finish_ack = True
                        if not (imp_dir / "runtime" / "task" / "stop.json").is_file():
                            raise AssertionError(
                                "Expected `stop_request` (`mode='finish'`) on a paused remote session to finalize `runtime/task/stop.json`."
                            )
                    finally:
                        await mirror.close()
                        if prev_codex_home is None:
                            os.environ.pop("CODEX_HOME", None)
                        else:
                            os.environ["CODEX_HOME"] = prev_codex_home

                    # Verify a dead remote PID (`99999991`) reconciles to `"interrupted"` over SSH,
                    # whereas a genuinely alive remote PID (`os.getpid()`) stays `"running"`.
                    dead_remote_record = json.loads(
                        (imp_dir / "runtime" / "workflow.json").read_text("utf-8")
                    )
                    dead_remote_record["state"] = "running"
                    dead_remote_record["pid"] = 99999991
                    dead_remote_record["process_created_at"] = 1234567890.0
                    write_private_text(
                        imp_dir / "runtime" / "workflow.json",
                        json.dumps(dead_remote_record) + "\n",
                    )
                    dead_mirror = RemoteSessionMirror(
                        "tester@gpu-host",
                        imp_name,
                        remote_output_dir=str(machine_b_outputs),
                    )
                    is_dead_started = await dead_mirror.start(resume_remote=False)
                    try:
                        dead_observed = WorkflowRunner.read_workflow_session(
                            dead_mirror.mirror_directory
                        )
                        if (
                            is_dead_started
                            or dead_observed is None
                            or dead_observed.get("state") != "interrupted"
                            or dead_observed.get("standby_live") is not True
                        ):
                            raise AssertionError(
                                f"Expected dead remote PID to reconcile to `state='interrupted'` over SSH: {dead_observed!r}"
                            )
                    finally:
                        await dead_mirror.close()

                    live_remote_record = json.loads(
                        (imp_dir / "runtime" / "workflow.json").read_text("utf-8")
                    )
                    live_remote_record["state"] = "running"
                    live_remote_record["pid"] = os.getpid()
                    live_remote_record["process_created_at"] = process_create_time(
                        psutil.Process(os.getpid())
                    )
                    write_private_text(
                        imp_dir / "runtime" / "workflow.json",
                        json.dumps(live_remote_record) + "\n",
                    )
                    live_mirror = RemoteSessionMirror(
                        "tester@gpu-host",
                        imp_name,
                        remote_output_dir=str(machine_b_outputs),
                    )
                    is_live_started = await live_mirror.start(resume_remote=False)
                    try:
                        live_observed = WorkflowRunner.read_workflow_session(
                            live_mirror.mirror_directory
                        )
                        if (
                            not is_live_started
                            or live_observed is None
                            or live_observed.get("state") != "running"
                            or live_observed.get("standby_live") is not False
                        ):
                            raise AssertionError(
                                f"Expected live `--ssh` mirror to report `state='running'` through `WorkflowRunner.read_workflow_session`: {live_observed!r}"
                            )
                    finally:
                        await live_mirror.close()
                        stale_extra = live_mirror.mirror_output_dir / "ssh-stale-old"
                        stale_extra.mkdir(parents=True, exist_ok=True)
                        prune_stale_remote_mirrors(max_mirrors=0)
                        if live_mirror.mirror_directory.exists() or stale_extra.exists():
                            raise AssertionError(
                                "Expected `prune_stale_remote_mirrors(max_mirrors=0)` to clean mirror directories."
                            )
                        shutil.rmtree(live_mirror.mirror_output_dir, ignore_errors=True)
                finally:
                    if prev_ssh_cmd is None:
                        os.environ.pop("FORERSI_SSH_COMMAND", None)
                    else:
                        os.environ["FORERSI_SSH_COMMAND"] = prev_ssh_cmd
            finally:
                unbind_session_storage("migrated-session", machine_b_outputs)

            from PIL import Image

            ssh_marker = app.root_session_directory / "runtime" / ".client-ssh"
            write_private_text(ssh_marker, "1\n")
            try:
                await app.poll_ui_controls()
                if not app.ssh_pty_viewer_active:
                    raise AssertionError(
                        "Expected `.client-ssh == 1` to activate `ssh_pty_viewer_active`."
                    )
                chart_keys = app.charts_view.sorted_numeric_keys()
                if chart_keys:
                    c_key = chart_keys[0]
                    m_png, s_png = await asyncio.to_thread(
                        app.charts_view.render_cached_png_pair, c_key, "step"
                    )
                    if m_png is None or s_png is None:
                        raise AssertionError("Expected static `.chart_cache` PNG pair to render.")
                    with Image.open(m_png) as chart_im:
                        if getattr(chart_im, "n_frames", 1) != 1 or chart_im.width != 1238:
                            raise AssertionError(
                                f"Expected single-frame 144-DPI SSH inline PNG (1238px, 1 frame), got {chart_im.size} frames={getattr(chart_im, 'n_frames', 1)}"
                            )
                    # Touch `lineage.sqlite3` mtime without changing measurements and verify zero cache miss.
                    db_file = app.session_directory / "explorations" / "lineage.sqlite3"
                    os.utime(db_file, None)
                    _, _, baselines_map, comp_map, _ = app.charts_view.chart_data_source()
                    c_meta = app.charts_view.build_meta(c_key, compact_unit=True)
                    _, _, needs_rerender = app.charts_view.resolve_inline_png_pair(
                        c_key,
                        "step",
                        list(comp_map.get(c_key, ())),
                        baselines_map.get(c_key),
                        c_meta,
                    )
                    if needs_rerender:
                        raise AssertionError(
                            "Expected inline chart signature cache to ignore `lineage.sqlite3` heartbeat mtime bumps."
                        )
            finally:
                ssh_marker.unlink(missing_ok=True)
                await app.poll_ui_controls()

        ov_console = Console(file=io.StringIO(), width=120, record=True)
        ov_console.print(render_overview_view(app.details))
        ov_text = ov_console.export_text()
        for ov_line in ov_text.splitlines():
            if "✓ #" in ov_line and ("· Mature" in ov_line or "· 已成熟" in ov_line):
                raise AssertionError(
                    f"Expected single-channel `✓` mature row without trailing status repetition: {ov_line!r}"
                )

        node_header_console = Console(file=io.StringIO(), width=120, record=True)
        node_1 = next(item for item in app.items if item.exploration_id == "1")
        node_header_console.print(render_proposal_view(app.details, node_1))
        node_header_text = node_header_console.export_text()
        if (
            ("Cost $0.69" not in node_header_text and "Cost $0.70" not in node_header_text)
            or "257K tok" not in node_header_text
            or "gpt-5.4" not in node_header_text
            or "Design & iteration log" not in node_header_text
            or app.details.record_expanded
        ):
            raise AssertionError(
                f"Expected per-node model, cost chip, and collapsed Design & iteration log in Proposal view, got:\n{node_header_text}"
            )
        app.action_toggle_record()
        if not app.details.record_expanded:
            raise AssertionError(
                "Expected `action_toggle_record` to expand `Design & iteration log`."
            )
        app.action_toggle_record()
        from forersi.ui.tui.work_progress.i18n import compact_node_owner_badge
        from forersi.ui.tui.work_progress.node_tabs import format_branch_stop_reason

        sup_badge = compact_node_owner_badge(
            app,
            node_1.model_copy(
                update={
                    "workgroup_name": "supervisors",
                    "explorer_name": "supervisor-1",
                    "explorer_model": "claude-opus-4-6",
                }
            ),
            max_cells=30,
        )
        long_badge = compact_node_owner_badge(
            app,
            node_1.model_copy(
                update={
                    "workgroup_name": "custom",
                    "explorer_name": "architecture-researcher-12",
                    "explorer_model": "gemini-3.1-pro-preview",
                }
            ),
            max_cells=24,
        )
        reused_badge = compact_node_owner_badge(
            app,
            node_1.model_copy(
                update={
                    "reused_from": "prev-sess #14",
                    "explorer_name": "explorer-1",
                    "explorer_model": "gemini-4-neon",
                }
            ),
            max_cells=30,
        )
        if (
            sup_badge != "supervisor-1 · opus-4.6"
            or not long_badge.startswith("arch")
            or "-12 · " not in long_badge
            or len(long_badge) > 24
            or reused_badge != "neon"
        ):
            raise AssertionError(
                f"Unexpected workflow-neutral node owner badges: sup={sup_badge!r}, long={long_badge!r}, reused={reused_badge!r}"
            )

        dup_stop_item = node_1.model_copy(
            update={
                "analysis_summary": "Kernel width overflowed on bs=2.",
                "branch_stop_reason": "3 consecutive rounds without progress: Kernel width overflowed on bs=2.",
            }
        )
        if (
            format_branch_stop_reason(app.details, dup_stop_item)
            != "3 consecutive rounds without progress"
        ):
            raise AssertionError(
                f"Expected deduplicated branch_stop_reason, got {format_branch_stop_reason(app.details, dup_stop_item)!r}"
            )

        from forersi.agent_runtimes.saved_transcript import (
            normalize_transcript_model_label,
        )
        from forersi.ui.tui.work_progress.detail_widgets import normalize_prose_markdown

        if (
            normalize_transcript_model_label("Gemini 4 Neon (High) high") != "gemini-4-neon · high"
            or normalize_transcript_model_label("gemini-4-carbon-medium", "medium")
            != "gemini-4-carbon · medium"
            or normalize_prose_markdown("- item 1\\n- keep `\\n` literal")
            != "- item 1\n- keep `\\n` literal"
        ):
            raise AssertionError("Unexpected model+effort or prose-newline normalization.")

        app.apply_language("zh")
        zh_cost_console = Console(file=io.StringIO(), width=120, record=True)
        zh_cost_console.print(render_cost_view(app.details, app.usage_summary))
        zh_cost_text = zh_cost_console.export_text()
        if (
            "估算成本" not in zh_cost_text
            or "按角色查看" not in zh_cost_text
            or "探索者" not in zh_cost_text
            or "审查者" not in zh_cost_text
            or "按节点查看" not in zh_cost_text
            or "按成员查看" not in zh_cost_text
            or "拆分" in zh_cost_text
            or str(app.query_one("#knowledge-tab").label) != "任务知识库"
            or str(app.query_one("#shared-tab").label) != "消息空间"
        ):
            raise AssertionError(
                f"Expected Chinese localization (`任务知识库`, `消息空间` & `Cost & usage`), got:\n{zh_cost_text}"
            )

        from forersi.agent_runtimes.usage import TokenUsage
        from forersi.ui.tui.work_progress.cost_tab import build_usage_table

        many_node_rows = [
            (
                f"#{idx} Node",
                TokenUsage(
                    turns=10,
                    input_tokens=1000,
                    output_tokens=100,
                    cost_usd=round(8.0 - idx * 0.18, 2),
                    priced_tokens=1100,
                ),
            )
            for idx in range(1, 40)
        ]
        many_total = TokenUsage(
            turns=390,
            input_tokens=39000,
            output_tokens=3900,
            cost_usd=sum(u.cost_usd for _, u in many_node_rows),
            priced_tokens=42900,
        )
        many_console = Console(file=io.StringIO(), width=120, record=True)
        many_console.print(build_usage_table(app.details, "节点", many_node_rows, total=many_total))
        many_text = many_console.export_text()
        if (
            "██████████" not in many_text
            or "░░░░░░░░░░" in many_text
            or not any(ch in many_text for ch in ("▏", "▎", "▍", "▌", "▋", "▊", "▉"))
        ):
            raise AssertionError(
                f"Expected smooth 1/8th relative share bars across 39-node breakdown, got:\n{many_text}"
            )
        from forersi.agent_runtimes.antigravity.transcript_view import decode_transcript_arg
        from forersi.ui.tui.work_progress.detail_widgets import render_markdown_math

        rendered_formula = render_markdown_math(
            "花费 $14 到 $1,000 USD，在 $\\mathbb{F}_{2^{24}}$ 上满足 $\\|w\\|_1 \\le 2^{-23}$ 与 $\\frac{a+b}{2}t$"
        )
        if (
            "$14" not in rendered_formula
            or "$1,000" not in rendered_formula
            or "𝔽" not in rendered_formula
            or "2²⁴" not in rendered_formula
            or "‖w‖₁ ≤ 2⁻²³" not in rendered_formula
            or "((a+b)/2)t" not in rendered_formula
        ):
            raise AssertionError(f"Unexpected LaTeX math rendering: {rendered_formula!r}")
        if (
            decode_transcript_arg('"python3 - << \'EOF\'\\nimport os\\nx = \\"ok\\"')
            != "python3 - << 'EOF'\nimport os\nx = \"ok\""
        ):
            raise AssertionError(
                "Expected truncated JSON-quoted transcript arg to unescape cleanly."
            )
        app.apply_language("en")
        if (
            str(app.query_one("#knowledge-tab").label) != "Task knowledge"
            or str(app.query_one("#shared-tab").label) != "Message space"
        ):
            raise AssertionError("Expected `#knowledge-tab` and `#shared-tab` labels in English.")

        app.shared_docs.append_message(
            sender="experimenters/experimenter-1",
            scope="global",
            audience="global",
            message="Progressive harness live-verified on gpu0.",
        )
        app.shared_docs.append_message(
            sender="experimenters/experimenter-1",
            scope="workgroup",
            audience="experimenters",
            message="Lock pool initialized for gpu0..gpu3.",
        )
        app.shared_docs.append_message(
            sender="explorers/explorer-1",
            scope="member",
            audience="explorers/explorer-2",
            message="Sync fused kernel tile width.",
        )
        app.shared_entries = app.shared_docs.list_entries()
        app.query_one("#detail-tabs", Tabs).active = "shared-tab"
        await pilot.pause()
        await app.action_toggle_shared_entry("shared/target_profile.md")
        await app.action_toggle_shared_entry("shared/benchmarks/bench_qkv.py")
        await pilot.pause()
        shared_console = Console(file=io.StringIO(), width=120, record=True)
        shared_console.print(app.details.render_shared_view())
        shared_text = shared_console.export_text()
        if (
            app.details.tab != "shared-tab"
            or "Global shared   1" not in shared_text
            or "Global messages   1" not in shared_text
            or "Team broadcast" not in shared_text
            or "Workgroup · Experimenters   1" not in shared_text
            or "Group channel" not in shared_text
            or "Direct messages   1" not in shared_text
            or "Explorers / explorer-2" not in shared_text
            or "Shared profiles   1" not in shared_text
            or "Shared benchmarks   1" not in shared_text
            or shared_text.count("Target Model & Roofline Profile") != 1
            or "Hardware limits" not in shared_text
            or "ridge point 161 FLOP/Byte" not in shared_text
            or "print('ok')" not in shared_text
        ):
            raise AssertionError(f"Expected expanded scoped message space, got:\n{shared_text}")
        app.apply_language("zh")
        shared_zh_console = Console(file=io.StringIO(), width=120, record=True)
        shared_zh_console.print(app.details.render_shared_view())
        shared_zh_text = shared_zh_console.export_text()
        app.apply_language("en")
        if (
            "全局共享   1" not in shared_zh_text
            or "全局消息   1" not in shared_zh_text
            or "全局广播" not in shared_zh_text
            or "同组可见 · 实验组   1" not in shared_zh_text
            or "组内频道" not in shared_zh_text
            or "定向消息   1" not in shared_zh_text
            or "探索组 / explorer-2" not in shared_zh_text
            or "基准与验证   1" not in shared_zh_text
            or "性能画像   1" not in shared_zh_text
        ):
            raise AssertionError(
                f"Expected localized Chinese scoped headings, got:\n{shared_zh_text}"
            )

        # Verify section folding, drag-select across clickable `@click` headers without collapsing,
        # and Node-page (`Proposal`) `Subworkflows` rendering + 1-click drill-down/return.
        from forersi.ui.tui.work_progress.detail_widgets import SelectableBody
        from forersi.workflow_runtimes.exploration_pool import (
            ExplorationItem,
            ExplorationPool,
        )
        from forersi.workflow_runtimes.subworkflows import (
            SubworkflowBinding,
            upsert_subworkflow_binding,
        )

        shared_body_widget = app.query_one("#shared-pane SelectableBody", SelectableBody)
        drag_x = shared_body_widget.region.x + 2
        drag_y = shared_body_widget.region.y + 0
        await pilot.mouse_down(offset=(drag_x, drag_y))
        await pilot.hover(offset=(drag_x + 18, drag_y))
        await pilot.mouse_up(offset=(drag_x + 18, drag_y))
        await pilot.pause()
        if not (
            app.details.is_section_expanded("shared:group:global")
            and app.details.is_section_expanded("shared:group:messages (global)")
        ):
            raise AssertionError(
                "Mouse drag-selection across a clickable section header must not collapse it."
            )
        app.action_toggle_section("shared:group:global", True)
        await pilot.pause()
        folded_shared_console = Console(file=io.StringIO(), width=120, record=True)
        folded_shared_console.print(app.details.render_shared_view())
        if "target_profile.md" in folded_shared_console.export_text():
            raise AssertionError(
                "Expected `Global shared` files to hide when section is collapsed."
            )
        app.action_toggle_section("shared:group:global", True)
        await pilot.pause()

        sub_dir = app.session_directory / "subworkflows" / "mtp-kb"
        (sub_dir / "runtime").mkdir(parents=True, exist_ok=True)
        (sub_dir / "runtime" / "workflow.json").write_text(
            json.dumps(
                {
                    "session_name": "mtp-kb",
                    "workflow_name": "sidecar-knowledge",
                    "workflow_spec": "sidecar-knowledge",
                    "harness": "codex",
                    "state": "completed",
                    "parent_node_id": "1",
                }
            ),
            encoding="utf-8",
        )
        ExplorationPool(sub_dir).add(
            ExplorationItem(
                exploration_id="0",
                name="Curated MTP Roofline",
                description="Distilled MTP draft-verify bounds.",
                status="mature",
                analysis_summary="Distilled 2 community MTP articles with roofline bounds.",
            ),
            task_revision_number=1,
        )
        upsert_subworkflow_binding(
            app.session_directory,
            SubworkflowBinding(
                name="mtp-kb",
                workflow_name="sidecar-knowledge",
                directory=sub_dir,
                node_id="1",
                state="completed",
                summary="Distilled 2 community MTP articles with roofline bounds.",
            ),
        )
        prev_selected_id = (
            app.selected.exploration_id
            if isinstance(app.selected, ExplorationItem) and app.selected.exploration_id
            else "0"
        )
        await app.refresh_items()
        await app.action_jump_to_node("1", "proposal-tab")
        await pilot.pause()
        prop_sub_console = Console(file=io.StringIO(), width=120, record=True)
        node_1_cur = next(item for item in app.items if item.exploration_id == "1")
        prop_sub_console.print(render_proposal_view(app.details, node_1_cur))
        prop_sub_text = prop_sub_console.export_text()
        if (
            "Subworkflows" not in prop_sub_text
            or "mtp-kb" not in prop_sub_text
            or "sidecar-knowledge" not in prop_sub_text
            or "Distilled 2 community MTP articles" not in prop_sub_text
        ):
            raise AssertionError(
                f"Expected `Subworkflows` block on node #1 Proposal page, got:\n{prop_sub_text}"
            )
        await app.action_open_inner_session("mtp-kb", "1")
        await pilot.pause()
        if app.is_root_view or app.session_directory != sub_dir.resolve():
            raise AssertionError(
                f"Expected 1-click drill-down into subworkflow `mtp-kb`, got {app.session_directory}"
            )
        await app.action_return_parent_session()
        await pilot.pause()
        if (
            not app.is_root_view
            or not isinstance(app.selected, ExplorationItem)
            or app.selected.exploration_id != "1"
        ):
            raise AssertionError(
                "Expected `return_parent_session` to restore root view with node #1 selected."
            )
        await app.action_jump_to_node(prev_selected_id, "overview-tab")
        await pilot.pause()

        app.query_one("#detail-tabs", Tabs).active = "knowledge-tab"
        await pilot.pause()
        await app.action_toggle_knowledge_entry(
            "knowledge/kernel-design/fused-qkv-rope-register-bound.md"
        )
        await app.action_toggle_knowledge_entry(
            "meta-knowledge/evaluation/warm-server-cache-flush.md"
        )
        await pilot.pause()
        kb_console = Console(file=io.StringIO(), width=120, record=True)
        kb_console.print(app.details.render_knowledge_view())
        kb_text = kb_console.export_text()
        if (
            app.details.tab != "knowledge-tab"
            or "Domain knowledge   1" not in kb_text
            or "Meta-knowledge   1" not in kb_text
            or any(
                kb_text.count(entry.title) != 1
                for entry in (*app.knowledge_entries, *app.meta_knowledge_entries)
            )
            or "apply_rope_in_registers" not in kb_text
            or "+3 files" not in kb_text
            or "fused_qkv_rope_kernel" not in kb_text
            or "bytes binary file" not in kb_text
            or "run_qkv_bench" not in kb_text
            or "原理与判断" not in kb_text
        ):
            raise AssertionError(
                f"Expected expanded `Knowledge` content with one title per entry, got:\n{kb_text}"
            )

        if (
            app.query_one("#graph-tabs").region.y != 0
            or app.query_one("#graph-tabs").region.right > app.query_one("#session-cost").region.x
        ):
            raise AssertionError(
                f"Expected `#graph-tabs` at top row (y=0) left of `#session-cost`, got "
                f"tabs={app.query_one('#graph-tabs').region}, cost={app.query_one('#session-cost').region}"
            )
        graphs_h_before = app.query_one("#graphs").region.height
        kitty_marker = session_dir / "runtime" / ".client-kitty"
        overlay_file = session_dir / "runtime" / ".charts-overlay.json"
        kitty_marker.unlink(missing_ok=True)
        await app.refresh_items()
        if app.charts_tab.display:
            raise AssertionError(
                "Expected `#charts-graph-tab` hidden when Kitty graphics are unavailable."
            )
        ov_console = Console(file=io.StringIO(), width=130, record=True)
        ov_console.print(render_overview_view(app.details))
        ov_text = ov_console.export_text()
        if "● Milestones chart  ○ Trajectory chart" not in ov_text:
            raise AssertionError(
                f"Expected `Overview` chart-kind selector on non-Kitty terminal, got:\n{ov_text}"
            )
        app.action_set_chart_kind("search")
        ov_search_console = Console(file=io.StringIO(), width=130, record=True)
        ov_search_console.print(render_overview_view(app.details))
        if "○ Milestones chart  ● Trajectory chart" not in ov_search_console.export_text():
            raise AssertionError("Expected `Overview` chart-kind selector to reflect `'search'`.")
        app.action_set_chart_kind("milestones")

        write_private_text(kitty_marker, "1\n")
        await app.refresh_items()
        await pilot.pause()
        if not app.charts_tab.display:
            raise AssertionError(
                "Expected `#charts-graph-tab` visible when `.client-kitty` is `'1'`."
            )
        await pilot.click("#charts-graph-tab")
        await pilot.pause()
        graphs_h_charts = app.query_one("#graphs").region.height
        charts_text = str(app.charts_view.render())
        if (
            not app.charts_view.display
            or app.graph.display
            or app.team_graph.display
            or graphs_h_charts != graphs_h_before
            or "● Milestones" not in charts_text
            or "○ Search trajectory" not in charts_text
            or "X-axis Time · Step · Cost · Calls · Tokens · Compute" not in charts_text
            or "X-axis Auto" in charts_text
            or "PNG ↗" not in charts_text
        ):
            raise AssertionError(
                f"Expected Kitty `Progress charts` tab with 6 X-axes and kind toggle, got:\n{charts_text}"
            )
        app.apply_language("zh")
        charts_zh_lines = str(app.charts_view.render()).splitlines()
        app.apply_language("en")
        if not any(
            "横轴 时间 · 步次 · 费用 · 轮次 · Token · 算力" in ln for ln in charts_zh_lines
        ) or any("自动" in ln for ln in charts_zh_lines):
            raise AssertionError(
                f"Expected Chinese 6-axis toolbar without `自动`, got: {charts_zh_lines!r}"
            )
        for axis_mode in ("cost", "calls", "tokens", "compute", "step", "time"):
            app.action_set_chart_axis(axis_mode)
            _ = app.charts_view.render()
            if app.charts_view.x_axis != axis_mode:
                raise AssertionError(
                    f"Expected chart axis `{axis_mode}`, got `{app.charts_view.x_axis}`."
                )
        sel_chart_key = app.charts_view.sync_selection()
        assert sel_chart_key is not None
        cost_m_png, cost_s_png = app.charts_view.render_cached_png_pair(sel_chart_key, "cost")
        if (
            cost_m_png is None
            or cost_s_png is None
            or not cost_m_png.is_file()
            or not cost_s_png.is_file()
            or cost_m_png.stat().st_size <= 0
            or cost_s_png.stat().st_size <= 0
        ):
            raise AssertionError(
                "Expected `render_cached_png_pair(..., 'cost')` to write non-empty PNGs."
            )
        app.charts_view.render_cached_png_pair(sel_chart_key, "time")
        _ = app.charts_view.render()
        overlay_data = json.loads(overlay_file.read_text(encoding="utf-8"))
        if (
            not overlay_data.get("visible")
            or len(overlay_data.get("charts", ())) != 1
            or not str(overlay_data["charts"][0]["path"]).endswith("-milestones.png")
        ):
            raise AssertionError(
                f"Unexpected milestone Kitty `.charts-overlay.json` payload: {overlay_data}"
            )
        app.action_set_chart_kind("search")
        _ = app.charts_view.render()
        overlay_search = json.loads(overlay_file.read_text(encoding="utf-8"))
        if (
            not overlay_search.get("visible")
            or len(overlay_search.get("charts", ())) != 1
            or not str(overlay_search["charts"][0]["path"]).endswith("-search.png")
        ):
            raise AssertionError(
                f"Unexpected search Kitty `.charts-overlay.json` payload: {overlay_search}"
            )
        app.action_set_chart_kind("milestones")

        await pilot.click("#team-graph-tab")
        await pilot.pause()
        kitty_marker.unlink(missing_ok=True)
        if json.loads(overlay_file.read_text(encoding="utf-8")).get("visible"):
            raise AssertionError(
                "Expected leaving `#charts-graph-tab` to hide `.charts-overlay.json`."
            )
        overlay_file.unlink(missing_ok=True)
        graphs_h_team = app.query_one("#graphs").region.height
        team_canvas_text = str(app.query_one(AgentTeamGraph).canvas_surface.render())
        if (
            not app.team_graph.display
            or app.graph.display
            or graphs_h_team != graphs_h_before
            or app.team_graph.canvas_width > 122
            or "Control & oversight" not in team_canvas_text
            or "Exploration pool" not in team_canvas_text
            or "Experiment pool" not in team_canvas_text
            or "coordinator" not in team_canvas_text
            or "explorer-1" not in team_canvas_text
            or "checker-1" not in team_canvas_text
            or "experimenter-1" not in team_canvas_text
            or "Finished" in team_canvas_text
        ):
            raise AssertionError(
                f"Expected 3-zone `Agent team` tab without `Finished` or divider jump, got:\n{team_canvas_text}"
            )
        prior_states_text = app.agent_states_path.read_text(encoding="utf-8")
        states = json.loads(prior_states_text)
        explorer = next(row for row in states["members"] if row["agent"] == "explorer-1")
        explorer.update(model="gpt-5.4-mini", effort="low")
        try:
            write_private_text(app.agent_states_path, json.dumps(states))
            await app.refresh_items()
            async with app.refresh_lock:
                team_canvas_text = str(app.team_graph.canvas_surface.render())
            if (
                "gpt-5.4-mini · low" not in team_canvas_text
                or "gemini-4-neon · xhigh" not in team_canvas_text
            ):
                raise AssertionError(
                    f"Agent team did not refresh the Explorer's model:\n{team_canvas_text}"
                )
        finally:
            write_private_text(app.agent_states_path, prior_states_text)
        await app.refresh_items()
        await pilot.pause()
        from forersi.ui.tui.work_progress.agent_team_graph import (
            AgentMemberSnapshot,
            AgentTeamSnapshot,
        )

        saved_stop, saved_state, saved_snap = app.task_stop, app.workflow_state, app.team_snapshot
        try:
            app.task_stop = None
            app.workflow_state = None
            app.team_snapshot = AgentTeamSnapshot(
                members=(
                    AgentMemberSnapshot(
                        "explorers",
                        "explorer-1",
                        "Explorer",
                        "running",
                        step="exploration",
                        item_ids=("1",),
                    ),
                    AgentMemberSnapshot(
                        "explorers", "explorer-2", "Explorer", "running", step="select_direction"
                    ),
                )
            )
            app.team_graph.show_team(app.team_snapshot, live=True)
            live_team_text = str(app.team_graph.canvas_surface.render())
            prenode = active_prenode_activities(app.details)
            if (
                "Implementing #1…" not in live_team_text
                or "Selecting direction…" not in live_team_text
                or prenode != [("explorers (explorer-2)", "Selecting direction…")]
            ):
                raise AssertionError(
                    f"Unexpected live step labels: team={live_team_text!r}, prenode={prenode!r}"
                )
        finally:
            app.task_stop, app.workflow_state, app.team_snapshot = (
                saved_stop,
                saved_state,
                saved_snap,
            )
            app.team_graph.show_team(app.team_snapshot, live=False)
        await pilot.click("#exploration-graph-tab")
        await pilot.pause()
        if app.query_one("#graphs").region.height != graphs_h_before:
            raise AssertionError(
                "Expected `#panel-divider` height to stay constant across `#graph-tabs` switches."
            )

        app.graph.focus()
        await pilot.press("right")
        await pilot.pause()
        app.query_one("#detail-tabs", Tabs).active = "experiment"
        await pilot.pause()
        app.action_toggle_spec()
        app.action_toggle_commands()
        await pilot.pause()
        console = Console(file=io.StringIO(), width=110, record=True)
        console.print(render_experiments_view(app.details, app.selected))
        body_text = console.export_text()
        if (
            not app.details.spec_expanded
            or not app.details.commands_expanded
            or "#1  Fused QKV Rope" not in body_text
            or "Explorer explorer-1 (claude-opus-5-5)" not in body_text
            or "Checker checker-1 (gemini-4-neon)" not in body_text
            or "Experimenter experimenter-1" not in body_text
            or "Parents #0" not in body_text
            or "vs #0" not in body_text
            or "+25% (1000)" not in body_text
            or "estimated 8m" not in body_text
            or "actual 5m 40s" not in body_text
            or "42s → 3m" not in body_text
            or "AgentX workload" not in body_text
            or "/flush_cache" not in body_text
        ):
            raise AssertionError(
                f"Expected concrete duration labels and expanded spec/commands in TUI, got:\n{body_text}"
            )

        await app.action_jump_to_node("3", "experiment")
        await pilot.pause()
        merged_console = Console(file=io.StringIO(), width=120, record=True)
        merged_console.print(render_experiments_view(app.details, app.selected))
        merged_text = merged_console.export_text()
        if (
            "vs #0" not in merged_text
            or "vs #1" not in merged_text
            or "vs #2" not in merged_text
            or "+20% (1000)" not in merged_text
            or "-4% (1250)" not in merged_text
            or "(150)" not in merged_text
            or "Screen reference" not in merged_text
        ):
            raise AssertionError(
                f"Expected `#0` and direct-parent comparison columns on `#3`, got:\n{merged_text}"
            )

        if not app.can_resume_session or app.can_pause_session or app.can_finish_session:
            raise AssertionError("Expected only sidebar resume enabled after operator TaskStop.")

        from forersi.workflow_runtimes.run_state import WorkflowState

        saved_stop2, saved_state2 = app.task_stop, app.workflow_state
        try:
            app.task_stop = None
            app.workflow_state = WorkflowState.RUNNING
            if (
                app.sidebar_workflow_status() != "running"
                or not app.can_pause_session
                or not app.can_finish_session
                or app.can_resume_session
            ):
                raise AssertionError(
                    "Expected sidebar running status with pause + finish controls while running."
                )
            app.workflow_state = WorkflowState.STOPPED
            if (
                app.sidebar_workflow_status() != "paused"
                or not app.can_resume_session
                or not app.can_finish_session
                or app.can_pause_session
            ):
                raise AssertionError(
                    "Expected sidebar paused status with resume + finish controls when paused."
                )
        finally:
            app.task_stop, app.workflow_state = saved_stop2, saved_state2

    # Deterministically verify that cancelling an in-flight `refresh_items` poll right as
    # `on_unmount` runs never overlaps `next(pool_changes)` with `pool_changes.close()`.
    entered_poll = threading.Event()
    release_poll = threading.Event()
    race_app = WorkProgressApp(session_dir)

    def slow_changes():
        entered_poll.set()
        release_poll.wait(timeout=2.0)
        yield True

    race_app.pool_changes = slow_changes()
    refresh_task = asyncio.create_task(race_app.refresh_items())
    if not await asyncio.to_thread(entered_poll.wait, 2.0):
        raise AssertionError(
            "Timed out waiting for WorkProgressApp background poll thread to enter generator."
        )
    refresh_task.cancel()
    unmount_task = asyncio.create_task(race_app.on_unmount())
    await asyncio.sleep(0.02)
    release_poll.set()
    await asyncio.gather(refresh_task, return_exceptions=True)
    await unmount_task
    if not race_app.pool_changes_closed:
        raise AssertionError(
            "Expected `on_unmount` to close `pool_changes` cleanly after cancelled poll settled."
        )


def build_cleanroom_sandbox_path(sandbox: Path) -> str:
    """Build a hermetic `PATH` containing only `sys.executable`'s bin dir, `git`, and OS system dirs.

    Stripping ambient developer directories (`~/.local/bin`, `/opt/homebrew/bin`, `~/.cargo/bin`,
    conda/npm globals) ensures local runs catch missing wheel scripts and clean-room tool fallbacks
    identically to bare CI runners without needing a separate machine.
    """
    scripts_dir = str(Path(sys.executable).parent)
    sandbox_bin = sandbox / "bin"
    sandbox_bin.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        sys_root = Path(os.environ.get("SystemRoot") or r"C:\Windows")
        system_dirs = [
            str(sys_root / "System32"),
            str(sys_root),
            str(sys_root / "System32" / "Wbem"),
            str(sys_root / "System32" / "WindowsPowerShell" / "v1.0"),
        ]
    else:
        system_dirs = ["/usr/bin", "/bin", "/usr/sbin", "/sbin"]

    extra_git_dirs: list[str] = []
    git_exe = shutil.which("git")
    if git_exe is not None:
        git_path = Path(git_exe).resolve()
        sys_resolved = {Path(d).resolve() for d in (scripts_dir, *system_dirs) if Path(d).is_dir()}
        if git_path.parent not in sys_resolved:
            if os.name == "nt":
                # Win32 `CreateProcessW("git", ...)` (`shell=False`) resolves `git.exe` rather than
                # `git.cmd`, and Git for Windows locates `..\mingw64` relative to `git.exe`.
                prog_files = Path(os.environ.get("ProgramFiles") or r"C:\Program Files")
                for candidate_dir in (git_path.parent, prog_files / "Git" / "cmd"):
                    if (
                        (candidate_dir / "git.exe").is_file()
                        and not (candidate_dir / "forersi.exe").exists()
                        and not (candidate_dir / "ruff.exe").exists()
                    ):
                        extra_git_dirs.append(str(candidate_dir))
                        break
            else:
                (sandbox_bin / "git").symlink_to(git_path)

    ordered = [
        scripts_dir,
        str(sandbox_bin),
        *(d for d in system_dirs if Path(d).is_dir()),
        *extra_git_dirs,
    ]
    return os.pathsep.join(dict.fromkeys(ordered))


def run_in_isolated_sandbox(raw_args: list[str]) -> int:
    """Create a short-path temporary OS state sandbox and re-execute this script inside it."""
    short_root = Path("/tmp") if os.name != "nt" and Path("/tmp").is_dir() else None
    real_home = Path.home()
    with tempfile.TemporaryDirectory(prefix="frsi-", dir=short_root) as tmp:
        sandbox = Path(tmp).resolve()
        sandbox_id = f"{sandbox.name}-{os.getpid()}"
        home, cfg, state, data, work, mpl = (
            sandbox / name for name in ("h", "c", "s", "d", "w", "m")
        )
        for directory in (home, cfg, state, data, work, mpl):
            directory.mkdir(parents=True, exist_ok=True)
        for cached_fontlist in (real_home / ".matplotlib").glob("fontlist-*.json"):
            shutil.copy2(cached_fontlist, mpl / cached_fontlist.name)

        env = {
            **os.environ,
            SANDBOX_SENTINEL: "1",
            SANDBOX_ID_ENV: sandbox_id,
            "PATH": build_cleanroom_sandbox_path(sandbox),
            "HOME": str(home),
            "USERPROFILE": str(home),
            "XDG_CONFIG_HOME": str(cfg),
            "XDG_STATE_HOME": str(state),
            "XDG_DATA_HOME": str(data),
            "APPDATA": str(cfg),
            "LOCALAPPDATA": str(state),
            "MPLBACKEND": "Agg",
            "MPLCONFIGDIR": str(mpl),
        }
        env.pop("PYTHONPATH", None)
        try:
            returncode = subprocess.run(
                [sys.executable, "-P", str(Path(__file__).resolve()), *raw_args],
                cwd=work,
                env=env,
                check=False,
            ).returncode
            if returncode == 0:
                deadline = time.monotonic() + 3.0
                leaked = find_sandbox_processes(sandbox_id)
                while leaked and time.monotonic() < deadline:
                    time.sleep(0.1)
                    leaked = find_sandbox_processes(sandbox_id)
                if leaked:
                    details = ", ".join(f"{p.pid}:{p.name()}" for p in leaked)
                    print(
                        f"ForeRSI E2E verification leaked background process(es): {details}",
                        file=sys.stderr,
                    )
                    return 1
            return returncode
        finally:
            terminate_sandbox_processes(sandbox_id)


def find_sandbox_processes(sandbox_id: str, *, needle: str | None = None) -> list[psutil.Process]:
    """Return live non-zombie processes tagged with `SANDBOX_ID_ENV == sandbox_id`."""
    if not sandbox_id:
        return []
    self_pid = os.getpid()
    matched: list[psutil.Process] = []
    for proc in psutil.process_iter(["pid", "name", "status"]):
        if proc.pid == self_pid:
            continue
        try:
            if proc.info.get("status") in (psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD):
                continue
            proc_env = proc.environ()
            if proc_env.get(SANDBOX_ID_ENV) != sandbox_id:
                continue
            if needle is not None:
                cmdline = " ".join(proc.cmdline())
                if needle not in (proc.info.get("name") or "") and needle not in cmdline:
                    continue
            matched.append(proc)
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return matched


def terminate_sandbox_processes(sandbox_id: str) -> None:
    """Terminate and reap any leftover processes spawned inside `sandbox_id`."""
    survivors = find_sandbox_processes(sandbox_id)
    if not survivors:
        return
    for proc in survivors:
        with suppress(psutil.Error):
            proc.terminate()
    _, alive = psutil.wait_procs(survivors, timeout=2.0)
    for proc in alive:
        with suppress(psutil.Error):
            proc.kill()
    if alive:
        psutil.wait_procs(alive, timeout=1.0)


def spawn_unix_pty(
    argv: list[str], *, env: dict[str, str], dimensions: tuple[int, int] = (24, 80)
) -> tuple[int, subprocess.Popen[bytes]]:
    """Spawn `argv` inside a fresh POSIX PTY session with a controlling terminal."""
    import fcntl
    import pty
    import struct
    import termios

    master_fd, slave_fd = pty.openpty()
    rows, cols = dimensions
    fcntl.ioctl(slave_fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
    ctty_exec = (
        "import fcntl, os, sys, termios; "
        "fcntl.ioctl(0, termios.TIOCSCTTY, 0); "
        "os.execvp(sys.argv[1], sys.argv[1:])"
    )
    try:
        proc = subprocess.Popen(
            [sys.executable, "-I", "-S", "-c", ctty_exec, *argv],
            stdin=slave_fd,
            stdout=slave_fd,
            stderr=slave_fd,
            env=env,
            start_new_session=True,
            close_fds=True,
        )
    except BaseException:
        os.close(master_fd)
        raise
    finally:
        os.close(slave_fd)
    return master_fd, proc


def close_unix_pty(master_fd: int, proc: subprocess.Popen[bytes]) -> None:
    """Close `master_fd` and terminate `proc` plus any detached descendants."""
    targets: list[psutil.Process] = []
    with suppress(psutil.Error):
        parent = psutil.Process(proc.pid)
        targets = [*parent.children(recursive=True), parent]
    with suppress(OSError):
        os.close(master_fd)
    for target in targets:
        with suppress(psutil.Error):
            target.terminate()
    if targets:
        _, alive = psutil.wait_procs(targets, timeout=1.5)
        for target in alive:
            with suppress(psutil.Error):
                target.kill()
        if alive:
            psutil.wait_procs(alive, timeout=1.0)
    with suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=1.0)


def verify_windows_launcher_resolution() -> None:
    """Verify npm/pnpm/vendor Codex shim unwrapping and Windows `CreateProcessW` launcher lookup."""
    from forersi.agent_runtimes.codex.runtime import (
        CodexAgentRuntime,
        unwrap_windows_codex_shim,
    )
    from forersi.agent_runtimes.installation import resolve_cli_executable

    with tempfile.TemporaryDirectory(prefix="frsi-win-shim-") as tmp:
        root = Path(tmp).resolve()

        # 1. Standard npm global layout (`%APPDATA%/npm/codex.cmd` + sibling `node_modules`).
        npm_bin = root / "npm"
        npm_exe = (
            npm_bin
            / "node_modules"
            / "@openai"
            / "codex-win32-x64"
            / "vendor"
            / "x86_64-pc-windows-msvc"
            / "bin"
            / "codex.exe"
        )
        npm_exe.parent.mkdir(parents=True)
        npm_exe.write_bytes(b"MZ")
        npm_shim = npm_bin / "codex.cmd"
        npm_shim.write_text(
            '@ECHO off\r\n"%dp0%\\node_modules\\@openai\\codex\\bin\\codex.js" %*\r\n',
            encoding="utf-8",
        )
        if unwrap_windows_codex_shim(npm_shim, machine="AMD64") != npm_exe.resolve():
            raise AssertionError("Failed to unwrap standard npm `codex.cmd` to native `codex.exe`.")

        # 2. pnpm global virtual-store layout (`%LOCALAPPDATA%/pnpm/codex.cmd` -> `.pnpm/...`).
        pnpm_bin = root / "pnpm"
        pnpm_store_nm = (
            root / "pnpm" / "global" / "5" / ".pnpm" / "@openai+codex@0.118.0" / "node_modules"
        )
        (pnpm_store_nm / "@openai" / "codex" / "bin").mkdir(parents=True)
        pnpm_exe = (
            pnpm_store_nm
            / "@openai"
            / "codex-win32-arm64"
            / "vendor"
            / "aarch64-pc-windows-msvc"
            / "bin"
            / "codex.exe"
        )
        pnpm_exe.parent.mkdir(parents=True)
        pnpm_exe.write_bytes(b"MZ")
        pnpm_shim = pnpm_bin / "codex.cmd"
        pnpm_shim.write_text(
            '@ECHO off\r\n"%~dp0\\global\\5\\.pnpm\\@openai+codex@0.118.0\\node_modules\\@openai\\codex\\bin\\codex.js" %*\r\n',
            encoding="utf-8",
        )
        if unwrap_windows_codex_shim(pnpm_shim, machine="ARM64") != pnpm_exe.resolve():
            raise AssertionError(
                "Failed to unwrap pnpm virtual-store `codex.cmd` to native `codex.exe`."
            )

        # 3. Direct vendor fallback (`@openai/codex/vendor/<triple>/bin/codex.exe`) & standalone `.cmd`.
        vendor_bin = root / "vendor-install"
        vendor_exe = (
            vendor_bin
            / "node_modules"
            / "@openai"
            / "codex"
            / "vendor"
            / "x86_64-pc-windows-msvc"
            / "bin"
            / "codex.exe"
        )
        vendor_exe.parent.mkdir(parents=True)
        vendor_exe.write_bytes(b"MZ")
        vendor_shim = vendor_bin / "codex.cmd"
        vendor_shim.write_text(
            '@"%~dp0node_modules\\@openai\\codex\\bin\\codex.js" %*\r\n', encoding="utf-8"
        )
        if unwrap_windows_codex_shim(vendor_shim, machine="x86_64") != vendor_exe.resolve():
            raise AssertionError(
                "Failed to unwrap direct-vendor `codex.cmd` to native `codex.exe`."
            )

        standalone_dir = root / "standalone-wrapper"
        standalone_dir.mkdir(parents=True)
        standalone_cmd = standalone_dir / "codex.cmd"
        standalone_cmd.write_text("@echo off\r\necho wrapper\r\n", encoding="utf-8")
        (standalone_dir / "codex.ps1").write_text("Write-Output wrapper\n", encoding="utf-8")
        if unwrap_windows_codex_shim(standalone_cmd, machine="x86_64") is not None:
            raise AssertionError(
                "Expected standalone wrapper without vendor binary to return `None`."
            )

        if os.name == "nt":
            prev_path = os.environ.get("PATH")
            prev_pathext = os.environ.get("PATHEXT")
            prev_install = os.environ.get("CODEX_INSTALL_DIR")
            try:
                os.environ["PATH"] = str(standalone_dir)
                os.environ["PATHEXT"] = ".PS1;.COM;.EXE;.BAT;.CMD"
                os.environ["CODEX_INSTALL_DIR"] = str(root / "empty-install")
                if resolve_cli_executable("codex") != standalone_cmd.absolute():
                    raise AssertionError(
                        "Expected `resolve_cli_executable` to skip `.ps1` for `.cmd` on Windows."
                    )
                if CodexAgentRuntime.find_executable() != standalone_cmd.absolute():
                    raise AssertionError(
                        "Expected `CodexAgentRuntime.find_executable()` to fall back to `.cmd` wrapper."
                    )
            finally:
                if prev_path is None:
                    os.environ.pop("PATH", None)
                else:
                    os.environ["PATH"] = prev_path
                if prev_pathext is None:
                    os.environ.pop("PATHEXT", None)
                else:
                    os.environ["PATHEXT"] = prev_pathext
                if prev_install is None:
                    os.environ.pop("CODEX_INSTALL_DIR", None)
                else:
                    os.environ["CODEX_INSTALL_DIR"] = prev_install


def verify_atomic_replace_retry() -> None:
    """Verify atomic replacement survives concurrent Windows read handles and cleans up staging files."""
    from forersi.agent_runtimes.antigravity.native_status import atomic_write_json, persist_id_file
    from forersi.sessions.remote_responder import write_atomic_remote_bytes
    from forersi.utils.paths import replace_path, write_private_bytes, write_private_text

    with tempfile.TemporaryDirectory(prefix="frsi-atomic-replace-") as tmp:
        root = Path(tmp).resolve()
        cases = (
            (
                root / "checkpoint.json",
                lambda path: write_private_text(path, '{"round": 1}\n', newline="\n"),
                b'{"round": 1}\n',
            ),
            (
                root / "snapshot.bin",
                lambda path: write_private_bytes(path, b"updated"),
                b"updated",
            ),
            (
                root / "status.json",
                lambda path: atomic_write_json(path, {"state": "idle"}),
                b'{"state": "idle"}',
            ),
            (root / "member.id", lambda path: persist_id_file(path, "conv-1"), b"conv-1\n"),
            (
                root / "remote.json",
                lambda path: write_atomic_remote_bytes(path, b'{"rev": 1}\n'),
                b'{"rev": 1}\n',
            ),
        )
        # Hold a real OS read handle (`WinError 5` on Windows) while each atomic writer overwrites.
        for target_path, writer_call, expected_bytes in cases:
            target_path.write_bytes(b"seed")
            opened = threading.Event()

            def hold_reader(path: Path = target_path, ready: threading.Event = opened) -> None:
                with path.open("rb"):
                    ready.set()
                    time.sleep(0.08)

            holder = threading.Thread(target=hold_reader, daemon=True)
            holder.start()
            if not opened.wait(timeout=5.0):
                raise AssertionError(f"Reader thread failed to open {target_path}.")
            try:
                writer_call(target_path)
            finally:
                holder.join(timeout=5.0)
            actual = target_path.read_bytes()
            if target_path.name == "member.id":
                actual = actual.replace(b"\r\n", b"\n")
            if actual != expected_bytes:
                raise AssertionError(f"Atomic writer mismatch for {target_path.name}: {actual!r}")

        # Stress real concurrent JSON reads against repeated atomic checkpoint rewrites.
        text_target = cases[0][0]
        stop_reading = threading.Event()
        read_errors: list[BaseException] = []

        def read_loop() -> None:
            while not stop_reading.is_set():
                try:
                    parsed = json.loads(text_target.read_text(encoding="utf-8"))
                    if not isinstance(parsed, dict) or "round" not in parsed:
                        raise AssertionError(f"Corrupt concurrent JSON snapshot: {parsed!r}")
                except PermissionError:
                    continue
                except BaseException as exc:
                    read_errors.append(exc)
                    return

        reader = threading.Thread(target=read_loop, daemon=True)
        reader.start()
        try:
            for iteration in range(2, 42):
                write_private_text(
                    text_target, json.dumps({"round": iteration}) + "\n", newline="\n"
                )
        finally:
            stop_reading.set()
            reader.join(timeout=5.0)
        if read_errors:
            raise AssertionError(f"Concurrent JSON reader failed: {read_errors[0]!r}")

        # Verify direct `replace_path` and clean staging teardown on non-empty directory errors.
        direct_source, direct_dest = root / "direct.tmp", root / "direct.txt"
        direct_source.write_text("ok", encoding="utf-8")
        replace_path(direct_source, direct_dest)
        if direct_dest.read_text(encoding="utf-8") != "ok" or direct_source.exists():
            raise AssertionError("Direct `replace_path` did not move source onto destination.")

        non_empty_dir = root / "occupied-dir"
        non_empty_dir.mkdir()
        (non_empty_dir / "keep.txt").write_text("keep", encoding="utf-8")
        mismatch_started = time.monotonic()
        try:
            write_private_text(non_empty_dir, "should-fail")
        except OSError:
            pass
        else:
            raise AssertionError("Expected `write_private_text` onto non-empty directory to fail.")
        if time.monotonic() - mismatch_started >= 0.5:
            raise AssertionError(
                "Expected file-over-directory replacement to fast-fail without sleeping."
            )

        expected_entries = {path.name for path, _, _ in cases} | {"direct.txt", "occupied-dir"}
        remaining = {entry.name for entry in root.iterdir()}
        if remaining != expected_entries:
            raise AssertionError(
                f"Leftover staging files after atomic replace checks: {sorted(remaining - expected_entries)}"
            )


def run_cli(arguments: list[str]) -> subprocess.CompletedProcess[str]:
    """Invoke `python -P -m forersi <arguments>` in the active environment."""
    return subprocess.run(
        [sys.executable, "-P", "-m", "forersi", *arguments],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def dump_failure_logs(sandbox_work_dir: Path) -> None:
    """Print tails of any `workflow.log` files inside `sandbox_work_dir` to stderr on failure."""
    for log_path in sorted(sandbox_work_dir.rglob("workflow.log")):
        try:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
        except OSError:
            continue
        if tail.strip():
            print(f"\n--- {log_path} ---\n{tail}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
