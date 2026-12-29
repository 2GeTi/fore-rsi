# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""0-token deterministic evaluation subprocess supervisor, milestone early-stop, and report synthesis.

Owns `execute_deterministic_evaluation` and `cleanup_orphan_eval_tmp_dirs`, coordinating pre/post
read-only tamper verification, cross-platform subprocess launch/reattachment, cancellation-safe
teardown and resumable pause preservation, streaming `milestones.jsonl` early-stop regression
detection, non-destructive clean-exit classification, and `experiment_report.json` adjudication.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import sys
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from forersi.utils.paths import write_private_text
from forersi.utils.process import (
    BACKGROUND_PROCESS_FLAGS,
    is_pid_alive,
    terminate_local_pid_tree,
    terminate_process_tree,
)
from forersi.workflow_runtimes.evaluation.ladder import (
    DETERMINISTIC_EVAL_LOG_RELPATH,
    DeterministicEvalContract,
    EvalCommandContext,
    private_eval_directory_for_item,
    render_deterministic_command,
)
from forersi.workflow_runtimes.evaluation.readonly_integrity import (
    ReadonlyIntegrityManifest,
    purge_workspace_readonly_bytecode,
    relock_shared_readonly_paths,
    verify_readonly_integrity_manifest,
)
from forersi.workflow_runtimes.evaluation.report import (
    EXPERIMENT_REPORT_FILENAME,
    ExecutionMode,
    ExperimentMetricResult,
    ExperimentReportSubmission,
    MetricTarget,
    ParentMetricValue,
)
from forersi.workflow_runtimes.types import BASELINE_ID

__all__ = [
    "DeterministicEvalResult",
    "DeterministicOutcomeKind",
    "cleanup_orphan_eval_tmp_dirs",
    "execute_deterministic_evaluation",
]

type DeterministicOutcomeKind = Literal[
    "settled",
    "candidate_bounced",
    "candidate_crashed",
    "tamper_detected",
    "infra_fault",
    "cancelled",
]
type _StopTrigger = Literal["completed", "early_stop", "timeout", "stall", "aborted"]

_CANDIDATE_BOUNCE_EXIT_CODE = 65
_UNAMBIGUOUS_INFRA_STDERR_SIGNATURES = (
    "no space left on device",
    "address already in use",
    "eaddrinuse",
    "host key verification failed",
    "all predefined address pools have been fully subnetted",
    "could not find an available, non-overlapping ipv4 address pool",
)
_TAIL_INFRA_STDERR_SIGNATURES = (
    "connection refused",
    "connection timed out",
    "broken pipe",
    "network is unreachable",
)


@dataclass(frozen=True, slots=True)
class DeterministicEvalResult:
    """Immutable outcome receipt returned by `execute_deterministic_evaluation`."""

    kind: DeterministicOutcomeKind
    executed_command: str
    reason: str = ""
    exit_code: int | None = None
    wall_seconds: float = 0.0
    early_stopped: bool = False
    cleanup_ran: bool = False
    cleanup_ok: bool = True
    cleanup_detail: str = ""
    rendered_cleanup_command: str = ""
    log_path: Path | None = None
    settled_topology_key: str = ""


@dataclass(slots=True)
class _RunExecutionState:
    """Single-owner lifecycle state for one in-flight deterministic evaluation subprocess."""

    stop_trigger: _StopTrigger = "completed"
    early_stop_reason: str | None = None
    target_terminated: bool = False
    preserve_live_proc: bool = False
    is_clean_bounce_confirmed: bool = False
    cleanup_ran: bool = False
    cleanup_ok: bool = True
    cleanup_detail: str = ""
    cleanup_notified: bool = False
    exit_code: int | None = None
    milestone_offset: int = 0
    collected_milestones: dict[tuple[str, str], ExperimentMetricResult] = field(
        default_factory=dict
    )

    def has_abnormal_trigger(self) -> bool:
        """Return `True` when execution stopped due to timeout, stall, abort, or early-stop."""
        return self.stop_trigger != "completed" or self.early_stop_reason is not None

    def cleanup_reason_tag(self, *, timeout_seconds: float, stall_limit: float | None) -> str:
        """Format the concise reason tag passed to `run_cleanup_fn`."""
        if self.early_stop_reason:
            return f"early_stop ({self.early_stop_reason})"
        if self.stop_trigger == "timeout":
            return f"timeout ({timeout_seconds:.0f}s)"
        if self.stop_trigger == "stall" and stall_limit is not None:
            return f"stall ({stall_limit:.0f}s)"
        if self.stop_trigger == "aborted":
            return "aborted"
        return f"exit_{self.exit_code}"


# ------------------------------------------------------------------
# Primary public scratch cleanup and 0-token evaluation runner
# ------------------------------------------------------------------


def cleanup_orphan_eval_tmp_dirs(
    runtime_directory: Path,
    preserved_active_ids: frozenset[str] | set[str] = frozenset(),
) -> None:
    """Remove `runtime/eval_tmp/*` scratch directories not owned by a live preserved PID.

    Purpose: reclaim leftover per-run scratch directories on startup/resume without disturbing
        in-flight preserved PIDs or `#0` calibration runs.
    Caller: `DeterministicEvalScheduler.restore_from_checkpoint`.
    Output and side effects: best-effort deletes unpreserved subdirectories under
        `<runtime>/eval_tmp/`.
    Failure invariants: suppresses `OSError` and never removes directories matching
        `preserved_active_ids`.
    """
    eval_tmp_root = (runtime_directory / "eval_tmp").resolve()
    if not eval_tmp_root.is_dir():
        return
    keep_names = {f"eval-{eid}" for eid in preserved_active_ids}
    if BASELINE_ID in preserved_active_ids:
        keep_names.add("baseline_screen_cal")
    with suppress(OSError):
        for child in eval_tmp_root.iterdir():
            if child.name in keep_names:
                continue
            if child.name.startswith("eval-"):
                tail = child.name.removeprefix("eval-")
                if (tail.rsplit("-", 1)[0] if "-" in tail else tail) in preserved_active_ids:
                    continue
            shutil.rmtree(child, ignore_errors=True)


async def execute_deterministic_evaluation(
    *,
    contract: DeterministicEvalContract,
    manifest: ReadonlyIntegrityManifest | None,
    session_directory: Path,
    shared_directory: Path,
    runtime_directory: Path,
    item_directory: Path,
    workspace_path: Path | None,
    parent_workspace_path: Path | None = None,
    exploration_id: str,
    evaluation_mode: str,
    leased_units: Sequence[str],
    planned_execution_mode: ExecutionMode = "cold_start",
    resident_topology: str | None = None,
    topology_key: str = "default",
    target_metrics: Sequence[MetricTarget] = (),
    ancestor_baselines: Mapping[tuple[str, str, str], tuple[ParentMetricValue, ...]] | None = None,
    inline: bool = False,
    reattach_pid: int | None = None,
    prior_elapsed_seconds: float = 0.0,
    on_pid_started: Callable[[int], None] | None = None,
    should_abort: Callable[[], bool] | None = None,
    preserve_process_on_cancel: Callable[[], bool] | None = None,
    run_cleanup_fn: Callable[[str, str], Awaitable[tuple[bool, str]]] | None = None,
    on_cleanup_result: Callable[[bool, str, str], None] | None = None,
) -> DeterministicEvalResult:
    """Spawn or reattach a parameterized 0-token evaluation with read-only tamper guards and early-stop.

    Purpose: execute one leased rung command at zero LLM tokens, monitor `milestones.jsonl` and
        artifact progress against monotonic wall/stall deadlines, enforce symmetric cancellation and
        cleanup, verify pre/post read-only integrity, and adjudicate the resulting report or log.
    Caller: `deterministic_execution.execute_leased_deterministic_run` (under `shared_rw_lock`
        read lock).
    Output and side effects: creates `<item_dir>/artifacts/`, `<runtime>/eval_tmp/eval-<id>/`,
        writes/normalizes `experiment_report.json` when settled or early-stopped, and invokes
        `on_pid_started` / `run_cleanup_fn` / `on_cleanup_result` callbacks.
    Failure invariants: never swallows outer `asyncio.CancelledError`; preserves healthy live PIDs
        strictly on non-inline resumable pauses when `preserve_process_on_cancel()` returns `True`,
        otherwise terminates the process tree, runs `cleanup_command` if required, notifies
        `on_cleanup_result` exactly once, and cleans up `<runtime>/eval_tmp/eval-<id>/`.

    Execution flow:
        pre-tamper verify (fresh launch)
            --> prepare dirs + purge workspace readonly bytecode + launch/reattach subprocess
            --> monitor loop (deadline, abort, milestones.jsonl early-stop, stall signature)
            --> [still running] terminate process tree --> final milestone drain
            --> non-destructive clean-exit check --> [destructive/error] run_cleanup_fn
            --> [CancelledError] preserve live PID on resumable pause OR terminate + cleanup + re-raise
        finally: cancel internal wait_task + remove eval_tmp (unless preserved)
            --> post-tamper verify (unlink report + relock shared/ on tamper)
            --> synthesize early-stop report OR normalize/validate report OR classify log tail
    """
    command_template = contract.command_for(evaluation_mode)
    if not command_template:
        return DeterministicEvalResult(
            kind="infra_fault",
            executed_command="",
            reason=f"No `{evaluation_mode}` command configured in `DeterministicEvalContract`.",
        )

    # Stage 1: verify pre-evaluation read-only integrity before launching a fresh subprocess.
    if reattach_pid is None:
        pre_tamper = await asyncio.to_thread(
            verify_readonly_integrity_manifest,
            session_directory,
            manifest,
            check_shared_mode_bits=True,
            workspace_path=workspace_path,
        )
        if pre_tamper is not None:
            await asyncio.to_thread(relock_shared_readonly_paths, session_directory, manifest)
            return DeterministicEvalResult(
                kind="tamper_detected",
                executed_command=command_template,
                reason=f"Pre-evaluation read-only integrity violation: {pre_tamper}",
            )

    resolved_rung = contract.resolve_rung(evaluation_mode)
    effective_rung_id = resolved_rung.rung_id if resolved_rung is not None else evaluation_mode
    effective_scope = contract.scope_for(evaluation_mode)
    is_canonical_rung = contract.is_canonical_mode(evaluation_mode)
    command_context = EvalCommandContext.for_item(
        session_directory=session_directory,
        shared_directory=shared_directory,
        item_directory=item_directory,
        workspace_path=workspace_path,
        parent_workspace_path=parent_workspace_path,
        exploration_id=exploration_id,
        evaluation_mode=evaluation_mode,
        leased_units=leased_units,
        resident_topology=resident_topology,
        expected_execution_mode=planned_execution_mode,
        topology_key=topology_key,
        milestone_file=contract.milestone_file,
        rung_id=effective_rung_id,
        evaluation_scope=effective_scope,
    )
    artifacts_dir = command_context.artifacts_directory
    private_eval_dir = (
        command_context.private_eval_directory
        if command_context.private_eval_directory is not None
        else private_eval_directory_for_item(
            session_directory,
            exploration_id,
            item_directory=item_directory,
        )
    )
    report_json_path = command_context.report_json_path
    milestones_path = command_context.milestones_path
    log_path = (item_directory / DETERMINISTIC_EVAL_LOG_RELPATH).resolve()
    run_tmp_dir = (runtime_directory / "eval_tmp" / f"eval-{exploration_id}").resolve()

    rendered_cmd, env = render_deterministic_command(command_template, command_context)
    rendered_cleanup = (
        render_deterministic_command(contract.cleanup_command, command_context)[0]
        if contract.cleanup_command
        else ""
    )

    # Stage 2: prepare clean per-run directories and launch subprocess (unless reattaching).
    proc: asyncio.subprocess.Process | None = None
    if reattach_pid is None:

        def _prepare_dirs() -> None:
            artifacts_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            private_eval_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            log_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            milestones_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            shutil.rmtree(run_tmp_dir, ignore_errors=True)
            run_tmp_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            report_json_path.unlink(missing_ok=True)
            milestones_path.unlink(missing_ok=True)
            purge_workspace_readonly_bytecode(workspace_path, manifest)

        await asyncio.to_thread(_prepare_dirs)
        env["TMPDIR"] = env["TMP"] = env["TEMP"] = str(run_tmp_dir)
        with log_path.open("wb") as log_handle:
            try:
                proc = await asyncio.create_subprocess_shell(
                    rendered_cmd,
                    cwd=str(session_directory.resolve()),
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=log_handle,
                    stderr=asyncio.subprocess.STDOUT,
                    env=env,
                    start_new_session=(sys.platform != "win32"),
                    creationflags=BACKGROUND_PROCESS_FLAGS,
                )
            except OSError as launch_err:
                await asyncio.to_thread(shutil.rmtree, run_tmp_dir, True)
                return DeterministicEvalResult(
                    kind="infra_fault",
                    executed_command=rendered_cmd,
                    reason=f"Failed to launch evaluation subprocess: {launch_err}",
                    log_path=log_path,
                )
        if on_pid_started is not None and proc.pid is not None:
            on_pid_started(proc.pid)

    baselines = ancestor_baselines or {}
    prior_elapsed = max(0.0, float(prior_elapsed_seconds)) if reattach_pid is not None else 0.0
    timeout_seconds = contract.timeout_for(evaluation_mode, inline=inline)
    stall_limit = float(contract.stall_timeout_seconds) if contract.stall_timeout_seconds else None
    started_mono = time.monotonic()
    deadline_mono = started_mono + max(1.0, timeout_seconds - prior_elapsed)
    last_progress_mono = started_mono
    last_progress_sig: tuple[int, int] = (0, 0)

    state = _RunExecutionState()
    wait_task: asyncio.Task[int] | None = (
        asyncio.create_task(proc.wait()) if proc is not None else None
    )

    def _notify_cleanup(ok: bool, detail: str) -> None:
        if not state.cleanup_notified:
            state.cleanup_notified = True
            if on_cleanup_result is not None:
                on_cleanup_result(ok, detail, rendered_cleanup)

    def _is_running() -> bool:
        return (not wait_task.done()) if wait_task is not None else is_pid_alive(reattach_pid)

    async def _terminate_target() -> None:
        state.target_terminated = True
        if proc is not None:
            try:
                await terminate_process_tree(proc, timeout=1.0)
            finally:
                if proc.returncode is None:
                    with suppress(ProcessLookupError, OSError):
                        proc.kill()
            await _cancel_and_drain_wait_task(wait_task)
        elif reattach_pid is not None:
            await terminate_local_pid_tree(reattach_pid, grace_seconds=0.8)

    # Stage 3: bounded wait loop with milestone early-stop, stall detection, and cancel-safe cleanup.
    try:
        while _is_running():
            remaining = deadline_mono - time.monotonic()
            if remaining <= 0.0:
                state.stop_trigger = "timeout"
                break
            if should_abort is not None and should_abort():
                state.stop_trigger = "aborted"
                break

            if wait_task is not None:
                with suppress(TimeoutError):
                    await asyncio.wait_for(asyncio.shield(wait_task), timeout=min(0.5, remaining))
                if wait_task.done():
                    break
            else:
                await asyncio.sleep(min(0.5, remaining))
                if not is_pid_alive(reattach_pid):
                    break

            state.milestone_offset, stop_note = await asyncio.to_thread(
                _poll_milestones_file,
                milestones_path,
                state.milestone_offset,
                state.collected_milestones,
                evaluation_mode=evaluation_mode,
                is_canonical_rung=is_canonical_rung,
                rung_id=effective_rung_id,
                evaluation_scope=effective_scope,
                exploration_id=exploration_id,
                contract=contract,
                ancestor_baselines=baselines,
            )
            if stop_note:
                state.stop_trigger = "early_stop"
                state.early_stop_reason = stop_note
                break

            if stall_limit is not None:
                cur_sig = await asyncio.to_thread(
                    _sample_artifacts_progress_signature,
                    artifacts_dir,
                    report_json_path,
                    private_eval_dir,
                )
                if cur_sig != last_progress_sig:
                    last_progress_sig = cur_sig
                    last_progress_mono = time.monotonic()
                elif (time.monotonic() - last_progress_mono) >= stall_limit:
                    state.stop_trigger = "stall"
                    break

        if _is_running():
            await _terminate_target()
        state.exit_code = (
            proc.returncode if proc is not None else (0 if report_json_path.is_file() else None)
        )

        if (
            state.stop_trigger != "aborted"
            and state.early_stop_reason is None
            and milestones_path.is_file()
        ):
            _, stop_note = await asyncio.to_thread(
                _poll_milestones_file,
                milestones_path,
                state.milestone_offset,
                state.collected_milestones,
                evaluation_mode=evaluation_mode,
                is_canonical_rung=is_canonical_rung,
                rung_id=effective_rung_id,
                evaluation_scope=effective_scope,
                exploration_id=exploration_id,
                contract=contract,
                ancestor_baselines=baselines,
            )
            if stop_note:
                state.stop_trigger = "early_stop"
                state.early_stop_reason = stop_note

        # Read-only clean-exit classification before cleanup; report normalization and persistence
        # stay strictly AFTER post-evaluation tamper verification below.
        is_clean_exit = await asyncio.to_thread(
            _is_non_destructive_clean_exit,
            exploration_id=exploration_id,
            evaluation_mode=evaluation_mode,
            is_canonical_rung=is_canonical_rung,
            rung_id=effective_rung_id,
            evaluation_scope=effective_scope,
            executed_command=rendered_cmd,
            default_execution_mode=planned_execution_mode,
            wall_seconds=max(0.001, prior_elapsed + (time.monotonic() - started_mono)),
            exit_code=state.exit_code,
            report_json_path=report_json_path,
            stop_trigger=state.stop_trigger,
            target_terminated=state.target_terminated,
            ancestor_baselines=baselines,
        )
        state.is_clean_bounce_confirmed = is_clean_exit
        if (
            rendered_cleanup
            and run_cleanup_fn is not None
            and not is_clean_exit
            and (
                state.has_abnormal_trigger()
                or state.target_terminated
                or (state.exit_code is not None and state.exit_code != 0)
                or (proc is None and reattach_pid is not None and state.exit_code is None)
            )
        ):
            state.cleanup_ran = True
            reason_tag = state.cleanup_reason_tag(
                timeout_seconds=timeout_seconds,
                stall_limit=stall_limit,
            )
            state.cleanup_ok, state.cleanup_detail = await run_cleanup_fn(
                rendered_cleanup, reason_tag
            )
            _notify_cleanup(state.cleanup_ok, state.cleanup_detail)

    except asyncio.CancelledError:
        still_alive = (proc is not None and proc.returncode is None) or (
            proc is None and is_pid_alive(reattach_pid)
        )
        state.preserve_live_proc = bool(
            not inline
            and not state.has_abnormal_trigger()
            and not state.target_terminated
            and preserve_process_on_cancel is not None
            and preserve_process_on_cancel()
            and still_alive
        )
        if not state.preserve_live_proc:
            need_cancel_cleanup = bool(rendered_cleanup) and (
                still_alive
                or state.target_terminated
                or state.has_abnormal_trigger()
                or state.cleanup_ran
                or (
                    not state.is_clean_bounce_confirmed
                    and (
                        (proc is not None and proc.returncode not in (None, 0))
                        or (
                            proc is None
                            and reattach_pid is not None
                            and not report_json_path.is_file()
                        )
                    )
                )
            )
            try:
                if still_alive:
                    await _terminate_target()
                if (
                    need_cancel_cleanup
                    and not state.cleanup_ran
                    and not state.cleanup_notified
                    and run_cleanup_fn is not None
                ):
                    state.cleanup_ran = True
                    cancel_ok, cancel_detail = await run_cleanup_fn(rendered_cleanup, "cancelled")
                    _notify_cleanup(cancel_ok, cancel_detail)
            finally:
                if need_cancel_cleanup and not state.cleanup_notified:
                    _notify_cleanup(False, "cleanup_command interrupted by task cancellation")
        raise
    finally:
        try:
            await _cancel_and_drain_wait_task(wait_task)
        finally:
            if not state.preserve_live_proc:
                try:
                    await asyncio.to_thread(shutil.rmtree, run_tmp_dir, True)
                except BaseException:
                    shutil.rmtree(run_tmp_dir, ignore_errors=True)
                    raise
                finally:
                    with suppress(OSError):
                        if run_tmp_dir.parent.is_dir() and not any(run_tmp_dir.parent.iterdir()):
                            run_tmp_dir.parent.rmdir()
                    with suppress(OSError):
                        if private_eval_dir.is_dir() and not any(private_eval_dir.iterdir()):
                            private_eval_dir.rmdir()

    wall_seconds = max(0.001, prior_elapsed + (time.monotonic() - started_mono))

    def _outcome(
        kind: DeterministicOutcomeKind,
        reason: str,
        *,
        early: bool = False,
        topo: str = "",
    ) -> DeterministicEvalResult:
        return DeterministicEvalResult(
            kind=kind,
            executed_command=rendered_cmd,
            reason=reason,
            exit_code=state.exit_code,
            wall_seconds=wall_seconds,
            early_stopped=early,
            cleanup_ran=state.cleanup_ran,
            cleanup_ok=state.cleanup_ok,
            cleanup_detail=state.cleanup_detail,
            rendered_cleanup_command=rendered_cleanup,
            log_path=log_path,
            settled_topology_key=topo,
        )

    # Stage 4: post-evaluation tamper check MUST precede any report synthesis or normalization.
    post_tamper = await asyncio.to_thread(
        verify_readonly_integrity_manifest,
        session_directory,
        manifest,
        check_shared_mode_bits=True,
        workspace_path=workspace_path,
    )
    if post_tamper is not None:
        await asyncio.to_thread(report_json_path.unlink, True)
        await asyncio.to_thread(relock_shared_readonly_paths, session_directory, manifest)
        return _outcome(
            "tamper_detected",
            f"Post-evaluation read-only integrity violation: {post_tamper}",
        )
    if not state.cleanup_ok:
        return _outcome(
            "infra_fault", f"Cleanup command failed after run ({state.cleanup_detail})."
        )
    if state.stop_trigger == "aborted":
        return _outcome("cancelled", "Evaluation aborted on lease teardown or session stop.")

    # Stage 5: synthesize early-stop report, validate written report, or classify failure log.
    if state.early_stop_reason is not None:
        err = await asyncio.to_thread(
            _write_early_stopped_report,
            report_json_path=report_json_path,
            exploration_id=exploration_id,
            executed_command=rendered_cmd,
            default_execution_mode=planned_execution_mode,
            wall_seconds=wall_seconds,
            early_stop_reason=state.early_stop_reason,
            completed_milestones=state.collected_milestones,
            target_metrics=target_metrics,
            ancestor_baselines=baselines,
        )
        if err is not None:
            return _outcome(
                "infra_fault",
                f"Failed to synthesize early-stop report: {err}",
                early=True,
            )
        return _outcome(
            "settled",
            state.early_stop_reason,
            early=True,
            topo=topology_key if not state.cleanup_ran else "",
        )

    if report_json_path.is_file() or (state.exit_code == 0 and state.collected_milestones):
        outcome_kind, detail, resident_kept = await asyncio.to_thread(
            _normalize_and_validate_report_file,
            report_json_path=report_json_path,
            exploration_id=exploration_id,
            evaluation_mode=evaluation_mode,
            is_canonical_rung=is_canonical_rung,
            rung_id=effective_rung_id,
            evaluation_scope=effective_scope,
            executed_command=rendered_cmd,
            default_execution_mode=planned_execution_mode,
            wall_seconds=wall_seconds,
            exit_code=state.exit_code,
            completed_milestones=state.collected_milestones,
            ancestor_baselines=baselines,
        )
        if state.cleanup_ran or not resident_kept:
            kept_topo = ""
        elif outcome_kind == "settled":
            if state.exit_code in (0, None):
                kept_topo = topology_key
            elif resident_topology and topology_key == resident_topology:
                kept_topo = resident_topology
            else:
                kept_topo = ""
        elif outcome_kind == "candidate_bounced":
            kept_topo = resident_topology or ""
        else:
            kept_topo = ""
        return _outcome(outcome_kind, detail, topo=kept_topo)

    log_tail, matched_infra_line = await asyncio.to_thread(_read_log_tail_and_infra_match, log_path)
    if exploration_id != BASELINE_ID and state.exit_code == _CANDIDATE_BOUNCE_EXIT_CODE:
        return _outcome(
            "candidate_bounced",
            log_tail or f"Evaluator exited with bounce code {_CANDIDATE_BOUNCE_EXIT_CODE}.",
            topo="" if state.cleanup_ran else (resident_topology or ""),
        )

    missing_report_on_exit_zero = state.stop_trigger == "completed" and state.exit_code == 0
    if state.stop_trigger == "timeout":
        failure_summary = f"Evaluation timed out after {timeout_seconds:.0f}s"
    elif state.stop_trigger == "stall" and stall_limit is not None:
        failure_summary = (
            f"Evaluation stalled with zero artifact/log progress for {stall_limit:.0f}s"
        )
    elif missing_report_on_exit_zero:
        failure_summary = (
            f"Evaluator exited with code 0 without writing `{EXPERIMENT_REPORT_FILENAME}` "
            "at `$FRSI_REPORT_JSON` (contract harness must atomically write JSON to "
            "`$FRSI_REPORT_JSON` / `{report_json}` rather than stdout)"
        )
    else:
        failure_summary = (
            f"Evaluator exited with code {state.exit_code} without writing "
            f"`{EXPERIMENT_REPORT_FILENAME}`"
        )
    if matched_infra_line and matched_infra_line not in log_tail:
        failure_summary = f"{failure_summary}: {matched_infra_line}"
    if log_tail:
        failure_summary = f"{failure_summary}: {log_tail}"
    is_infra = (
        exploration_id == BASELINE_ID
        or missing_report_on_exit_zero
        or state.exit_code in (126, 127, 255)
        or bool(matched_infra_line)
    )
    return _outcome("infra_fault" if is_infra else "candidate_crashed", failure_summary)


# ------------------------------------------------------------------
# Private clean-exit, milestone polling, report synthesis, and log classification helpers
# ------------------------------------------------------------------


async def _cancel_and_drain_wait_task(wait_task: asyncio.Task[int] | None) -> None:
    """Cancel an internal `proc.wait()` task without swallowing an outer task cancellation."""
    if wait_task is None or wait_task.done():
        return
    current = asyncio.current_task()
    before = current.cancelling() if current is not None else 0
    wait_task.cancel()
    try:
        await wait_task
    except asyncio.CancelledError:
        if current is not None and current.cancelling() > before:
            raise


def _is_non_destructive_clean_exit(
    *,
    exploration_id: str,
    evaluation_mode: str,
    is_canonical_rung: bool,
    rung_id: str | None,
    evaluation_scope: str,
    executed_command: str,
    default_execution_mode: ExecutionMode,
    wall_seconds: float,
    exit_code: int | None,
    report_json_path: Path,
    stop_trigger: _StopTrigger,
    target_terminated: bool,
    ancestor_baselines: Mapping[tuple[str, str, str], tuple[ParentMetricValue, ...]],
) -> bool:
    """Return `True` when a self-exited run bounced cleanly or already wrote a valid released report.

    Prevents redundant SSH `cleanup_command` teardowns and resident-topology wipes when a business-
    side evaluation failure exits non-zero after writing a schema-valid `$FRSI_REPORT_JSON` that
    explicitly confirms `resources_released=true` without stopping the resident service.
    """
    if stop_trigger != "completed" or target_terminated:
        return False
    # Signal kills (`< 0` or `>= 128`), shell command-not-found/permission faults (`126`/`127`),
    # and SSH transport aborts (`255`) must always trigger `cleanup_command`.
    if exit_code is not None and (exit_code < 0 or exit_code >= 126):
        return False
    if report_json_path.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            obj = json.loads(report_json_path.read_text(encoding="utf-8"))
            if isinstance(obj, dict):
                if str(obj.get("infra_fault") or "").strip():
                    return False
                if exploration_id != BASELINE_ID and str(obj.get("bounce_reason") or "").strip():
                    return not bool(obj.get("resident_service_stopped", False))
                if obj.get("resources_released") is True and not bool(
                    obj.get("resident_service_stopped", False)
                ):
                    validated, _ = _validate_report_payload_dict(
                        dict(obj),
                        exploration_id=exploration_id,
                        evaluation_mode=evaluation_mode,
                        is_canonical_rung=is_canonical_rung,
                        rung_id=rung_id,
                        evaluation_scope=evaluation_scope,
                        executed_command=executed_command,
                        default_execution_mode=default_execution_mode,
                        wall_seconds=wall_seconds,
                        exit_code=exit_code,
                        ancestor_baselines=ancestor_baselines,
                    )
                    if validated is not None and validated.resources_released:
                        return True
    return exploration_id != BASELINE_ID and exit_code == _CANDIDATE_BOUNCE_EXIT_CODE


def _sample_artifacts_progress_signature(
    artifacts_dir: Path,
    report_json_path: Path,
    private_eval_dir: Path | None = None,
) -> tuple[int, int]:
    total_bytes = latest_mtime = 0
    if report_json_path.is_file():
        with suppress(OSError):
            st = report_json_path.stat()
            total_bytes += st.st_size
            latest_mtime = max(latest_mtime, st.st_mtime_ns)
    for watched_dir in (artifacts_dir, private_eval_dir):
        if watched_dir is not None and watched_dir.is_dir():
            with suppress(OSError):
                for entry in watched_dir.rglob("*"):
                    with suppress(OSError):
                        if entry.is_file():
                            st = entry.stat()
                            total_bytes += st.st_size
                            latest_mtime = max(latest_mtime, st.st_mtime_ns)
    return total_bytes, latest_mtime


def _poll_milestones_file(
    milestones_path: Path,
    offset: int,
    collected: dict[tuple[str, str], ExperimentMetricResult],
    *,
    evaluation_mode: str,
    is_canonical_rung: bool,
    rung_id: str | None,
    evaluation_scope: str,
    exploration_id: str,
    contract: DeterministicEvalContract,
    ancestor_baselines: Mapping[tuple[str, str, str], tuple[ParentMetricValue, ...]],
) -> tuple[int, str | None]:
    if not milestones_path.is_file():
        return offset, None
    try:
        with milestones_path.open("rb") as handle:
            handle.seek(offset)
            chunk = handle.read()
    except OSError:
        return offset, None
    if not chunk or (last_nl := chunk.rfind(b"\n")) < 0:
        return offset, None

    complete_bytes = chunk[: last_nl + 1]
    new_offset = offset + len(complete_bytes)
    for raw_line in complete_bytes.decode("utf-8", errors="replace").splitlines():
        if not (stripped := raw_line.strip()):
            continue
        with suppress(ValueError):
            payload = json.loads(stripped)
            if not isinstance(payload, dict):
                continue
            if payload.get("early_stop") is True or payload.get("abort_remaining") is True:
                return new_offset, str(
                    payload.get("reason")
                    or payload.get("early_stop_reason")
                    or "Evaluator milestone requested early stop."
                ).strip()
            m_obj = payload.get("measurement") if "measurement" in payload else payload
            if not isinstance(m_obj, dict) or "metric" not in m_obj:
                continue
            parsed = ExperimentMetricResult.model_validate(
                _normalize_raw_measurement_dict(
                    m_obj,
                    evaluation_mode=evaluation_mode,
                    is_canonical_rung=is_canonical_rung,
                    rung_id=rung_id,
                    evaluation_scope=evaluation_scope,
                    exploration_id=exploration_id,
                    ancestor_baselines=ancestor_baselines,
                )
            )
            collected[parsed.condition, parsed.metric] = parsed
            effective_max_reg = contract.resolve_early_stop_max_regression_pct(
                rung_id or evaluation_mode,
                metric=parsed.metric,
            )
            if (
                effective_max_reg is not None
                and exploration_id != BASELINE_ID
                and parsed.value is not None
                and parsed.status in ("valid", "reference")
                and (anc := ancestor_baselines.get((parsed.condition, parsed.metric, parsed.unit)))
            ):
                ref_val = max(
                    (a.value for a in anc),
                    key=lambda v: v if parsed.direction == "higher" else -v,
                )
                if abs(ref_val) > 1e-12:
                    reg_pct = (
                        (
                            (ref_val - parsed.value)
                            if parsed.direction == "higher"
                            else (parsed.value - ref_val)
                        )
                        / abs(ref_val)
                        * 100.0
                    )
                    if reg_pct > float(effective_max_reg):
                        return (
                            new_offset,
                            f"Milestone `{parsed.condition} / {parsed.metric}`={parsed.value} "
                            f"{parsed.unit} regressed {reg_pct:.2f}% (> "
                            f"{float(effective_max_reg):g}%) vs ancestor baseline {ref_val}.",
                        )
    return new_offset, None


def _normalize_raw_measurement_dict(
    raw: Mapping[str, object],
    *,
    evaluation_mode: str,
    is_canonical_rung: bool = False,
    rung_id: str | None = None,
    evaluation_scope: str = "global",
    exploration_id: str,
    ancestor_baselines: Mapping[tuple[str, str, str], tuple[ParentMetricValue, ...]],
) -> dict[str, object]:
    row = dict(raw)
    if (
        not is_canonical_rung
        and evaluation_mode not in ("full", "canonical")
        and exploration_id != BASELINE_ID
        and row.get("status") == "valid"
    ):
        row["status"] = "reference"
    clean_rung = (rung_id or "").strip()
    if clean_rung and clean_rung not in ("full", "canonical") and not row.get("rung_id"):
        row["rung_id"] = clean_rung
    clean_scope = (evaluation_scope or "").strip()
    if clean_scope and clean_scope.lower() != "global" and not row.get("scope"):
        row["scope"] = clean_scope
    if not row.get("parents") and exploration_id != BASELINE_ID:
        key = (
            str(row.get("condition") or "").strip(),
            str(row.get("metric") or "").strip(),
            str(row.get("unit") or "").strip(),
        )
        if anc := ancestor_baselines.get(key):
            row["parents"] = [p.model_dump(mode="json") for p in anc]
    return row


def _write_early_stopped_report(
    *,
    report_json_path: Path,
    exploration_id: str,
    executed_command: str,
    default_execution_mode: ExecutionMode,
    wall_seconds: float,
    early_stop_reason: str,
    completed_milestones: Mapping[tuple[str, str], ExperimentMetricResult],
    target_metrics: Sequence[MetricTarget],
    ancestor_baselines: Mapping[tuple[str, str, str], tuple[ParentMetricValue, ...]],
) -> str | None:
    measurements = list(completed_milestones.values())
    seen = set(completed_milestones.keys())
    for t in target_metrics:
        if (t.condition, t.metric) not in seen:
            seen.add((t.condition, t.metric))
            measurements.append(
                ExperimentMetricResult(
                    condition=t.condition,
                    metric=t.metric,
                    unit=t.unit,
                    direction=t.direction,
                    status="failed",
                    value=None,
                    evidence=DETERMINISTIC_EVAL_LOG_RELPATH,
                    parents=list(ancestor_baselines.get((t.condition, t.metric, t.unit), ())),
                )
            )
    try:
        validated = ExperimentReportSubmission.model_validate(
            {
                "exploration_id": exploration_id,
                "experiment_commands": [executed_command]
                if executed_command
                else ["early_stopped_run"],
                "execution_mode": default_execution_mode,
                "startup_load_seconds": 0.0,
                "active_eval_seconds": round(wall_seconds, 2),
                "experiment_summary": " ".join(f"Early-stopped: {early_stop_reason}".split())[:240],
                "resources_released": True,
                "measurements": [m.model_dump(mode="json") for m in measurements],
            }
        )
    except ValueError as err:
        return str(err)
    write_private_text(report_json_path, validated.model_dump_json(indent=2) + "\n")
    return None


def _validate_report_payload_dict(
    raw_obj: dict[str, object],
    *,
    exploration_id: str,
    evaluation_mode: str,
    is_canonical_rung: bool = False,
    rung_id: str | None = None,
    evaluation_scope: str = "global",
    executed_command: str,
    default_execution_mode: ExecutionMode,
    wall_seconds: float,
    exit_code: int | None,
    ancestor_baselines: Mapping[tuple[str, str, str], tuple[ParentMetricValue, ...]],
) -> tuple[ExperimentReportSubmission | None, str]:
    """Normalize and validate an in-memory report dict into `ExperimentReportSubmission`."""
    payload = dict(raw_obj)
    payload.pop("resident_service_stopped", None)
    declared_eid = payload.get("exploration_id")
    if declared_eid is None or not str(declared_eid).strip():
        payload["exploration_id"] = exploration_id
    elif str(declared_eid).strip() != exploration_id:
        return (
            None,
            f"`{EXPERIMENT_REPORT_FILENAME}` exploration_id {declared_eid!r} mismatches {exploration_id!r}.",
        )

    if not payload.get("experiment_commands"):
        payload["experiment_commands"] = [executed_command] if executed_command else []
    payload.setdefault("resources_released", True)
    if payload.get("execution_mode") is None:
        payload["execution_mode"] = default_execution_mode
    if payload.get("startup_load_seconds") is None and payload.get("active_eval_seconds") is None:
        payload["startup_load_seconds"] = 0.0
        payload["active_eval_seconds"] = round(wall_seconds, 2)
    elif payload.get("active_eval_seconds") is None:
        raw_load = payload.get("startup_load_seconds")
        load_s = (
            float(raw_load)
            if isinstance(raw_load, int | float) and not isinstance(raw_load, bool)
            else 0.0
        )
        payload["active_eval_seconds"] = round(max(0.0, wall_seconds - load_s), 2)

    if isinstance(raw_rows := payload.get("measurements"), list):
        payload["measurements"] = [
            _normalize_raw_measurement_dict(
                r,
                evaluation_mode=evaluation_mode,
                is_canonical_rung=is_canonical_rung,
                rung_id=rung_id,
                evaluation_scope=evaluation_scope,
                exploration_id=exploration_id,
                ancestor_baselines=ancestor_baselines,
            )
            if isinstance(r, Mapping)
            else r
            for r in raw_rows
        ]

    payload["experiment_summary"] = " ".join(
        str(payload.get("experiment_summary") or "").split()
    ) or (
        f"Deterministic `{evaluation_mode}` evaluation completed in {wall_seconds:.1f}s."
        if exit_code in (0, None)
        else f"Deterministic `{evaluation_mode}` evaluation exited with code {exit_code}."
    )
    try:
        validated = ExperimentReportSubmission.model_validate(payload)
    except ValueError as err:
        return (None, f"`{EXPERIMENT_REPORT_FILENAME}` failed schema validation: {err}")
    if not validated.resources_released:
        return (None, f"`{EXPERIMENT_REPORT_FILENAME}` reported `resources_released=false`.")
    return (validated, "")


def _normalize_and_validate_report_file(
    *,
    report_json_path: Path,
    exploration_id: str,
    evaluation_mode: str,
    is_canonical_rung: bool = False,
    rung_id: str | None = None,
    evaluation_scope: str = "global",
    executed_command: str,
    default_execution_mode: ExecutionMode,
    wall_seconds: float,
    exit_code: int | None,
    completed_milestones: Mapping[tuple[str, str], ExperimentMetricResult],
    ancestor_baselines: Mapping[tuple[str, str, str], tuple[ParentMetricValue, ...]],
) -> tuple[DeterministicOutcomeKind, str, bool]:
    raw_obj: dict[str, object]
    if report_json_path.is_file():
        try:
            loaded = json.loads(report_json_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as err:
            return ("infra_fault", f"Invalid JSON in `{EXPERIMENT_REPORT_FILENAME}`: {err}", False)
        if not isinstance(loaded, dict):
            return (
                "infra_fault",
                f"`{EXPERIMENT_REPORT_FILENAME}` must contain a JSON object.",
                False,
            )
        raw_obj = dict(loaded)
    else:
        raw_obj = {
            "experiment_summary": f"Completed {len(completed_milestones)} `{evaluation_mode}` milestone(s).",
            "measurements": [m.model_dump(mode="json") for m in completed_milestones.values()],
        }

    resident_stopped = bool(raw_obj.pop("resident_service_stopped", False))
    explicit_resources_released = raw_obj.get("resources_released") is True
    if infra_msg := str(raw_obj.get("infra_fault") or "").strip():
        report_json_path.unlink(missing_ok=True)
        return ("infra_fault", infra_msg, False)
    if bounce_reason := str(raw_obj.get("bounce_reason") or "").strip():
        report_json_path.unlink(missing_ok=True)
        if exploration_id == BASELINE_ID:
            return ("infra_fault", f"Baseline `#0` reported bounce_reason: {bounce_reason}", False)
        return ("candidate_bounced", bounce_reason, not resident_stopped)

    validated, validation_err = _validate_report_payload_dict(
        raw_obj,
        exploration_id=exploration_id,
        evaluation_mode=evaluation_mode,
        is_canonical_rung=is_canonical_rung,
        rung_id=rung_id,
        evaluation_scope=evaluation_scope,
        executed_command=executed_command,
        default_execution_mode=default_execution_mode,
        wall_seconds=wall_seconds,
        exit_code=exit_code,
        ancestor_baselines=ancestor_baselines,
    )
    if validated is None:
        return ("infra_fault", validation_err, False)

    write_private_text(report_json_path, validated.model_dump_json(indent=2) + "\n")
    exit_is_signal_or_transport = exit_code is not None and (exit_code < 0 or exit_code >= 126)
    has_valid_or_ref = any(
        m.status in ("valid", "reference") and m.value is not None for m in validated.measurements
    )
    confirmed_resident_alive = (
        explicit_resources_released
        and not resident_stopped
        and (has_valid_or_ref or validated.execution_mode in ("warm_reuse", "hot_reload"))
    )
    resident_kept = (
        not exit_is_signal_or_transport
        and not resident_stopped
        and (exit_code in (0, None) or confirmed_resident_alive)
    )
    return ("settled", validated.experiment_summary, resident_kept)


def _read_log_tail_and_infra_match(log_path: Path, *, max_chars: int = 420) -> tuple[str, str]:
    """Return `(concise_tail, matched_infra_line)` scanning the tail and unambiguous 8 KiB host faults."""
    if not log_path.is_file():
        return "", ""
    try:
        size = log_path.stat().st_size
        with log_path.open("rb") as stream:
            if size > 8192:
                stream.seek(size - 8192)
            raw = stream.read().decode("utf-8", errors="replace")
    except OSError:
        return "", ""
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if not lines:
        return "", ""
    tail_lines = lines[-4:]
    tail = (" | ".join(tail_lines))[-max_chars:]
    matched_line = ""
    all_tail_sigs = (*_UNAMBIGUOUS_INFRA_STDERR_SIGNATURES, *_TAIL_INFRA_STDERR_SIGNATURES)
    for line in reversed(tail_lines):
        low = line.lower()
        if any(sig in low for sig in all_tail_sigs):
            matched_line = line[-max_chars:]
            break
    if not matched_line:
        for line in reversed(lines[:-4]):
            low = line.lower()
            if any(sig in low for sig in _UNAMBIGUOUS_INFRA_STDERR_SIGNATURES):
                matched_line = line[-max_chars:]
                break
    return tail, matched_line
