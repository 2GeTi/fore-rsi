# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner hardware experiment lease process teardown and interrupted-lease release.

Owns local process-tree termination (`psutil` descendants, POSIX process-group signals, Windows
`taskkill /T /F`), bounded remote/cloud `cleanup_command` execution with atomic log capture
(`<session>/runtime/hooks/lease_cleanup-<id>.log`), unit-collision protection on failed remote
teardown, Watchdog kick/invalidation lease reclamation, and `Experimenter.release_interrupted_lease`:

    kick_and_respawn / repair_pool(invalidate) / quota_failover / return_queued_experiment
        --> teardown_experiment_lease(table, exploration_id, ...)
            --> terminate_local_pid_tree(lease.pid) + run_lease_cleanup_command(lease.cleanup_command)
                +-- [PID dead & cleanup exit 0] --> free units from active_leases, update pool & wake
                +-- [cleanup failed / timeout]  --> retain lease as interrupted=True with
                                                    last_cleanup_status & alert Watchdog/Experimenter
                    --> Experimenter verifies host --> verify_and_release_interrupted_lease(...)
"""

from __future__ import annotations

import asyncio
import ipaddress
import os
import re
import shlex
import socket
import sys
from collections.abc import Iterable, Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from loguru import logger

from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.utils.paths import write_private_text
from forersi.utils.process import (
    BACKGROUND_PROCESS_FLAGS,
    is_pid_alive,
    terminate_local_pid_tree,
    terminate_process_tree,
)
from forersi.workflow_runtimes.evaluation.ladder import private_eval_directory_for_item
from forersi.workflow_runtimes.evaluation.report import EXPERIMENT_REPORT_FILENAME
from forersi.workflow_runtimes.exploration_pool import (
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
    ExplorationPool,
)
from forersi.workflow_runtimes.monitoring.budget_pacing import redact_worker_budget_figures

from .checkpoint import EvaluationMode, checkpoint_file_path, load_checkpoint, save_checkpoint
from .experiment_timing import (
    close_queue_wait,
    open_queue_wait,
    pop_active_lease_and_advance_standby,
)
from .promotion_hooks import HOOKS_DIR_NAME, publish_runtime_hook_alert

if TYPE_CHECKING:
    from .checkpoint import EvaluationMode
    from .experimenter_driver import ExperimentLeaseTable

type InterruptedLeaseDisposition = Literal["requeue", "bounce", "retire"]

__all__ = [
    "InterruptedLeaseDisposition",
    "drain_active_experiment_leases",
    "find_units_requiring_cleanup_command",
    "is_pid_alive",
    "resolve_cleanup_item_paths",
    "run_lease_cleanup_command",
    "teardown_experiment_lease",
    "teardown_invalidated_node_lease",
    "teardown_kicked_explorer_slot_lease",
    "teardown_owner_experiment_leases",
    "teardown_saved_checkpoint_leases",
    "terminate_local_pid_tree",
    "verify_and_release_interrupted_lease",
]

# Covers a WAN SSH connection handshake + remote PGID signal or cloud session stop CLI call
# without allowing a hung network endpoint to stall Watchdog kick_and_respawn or pool repair.
_LEASE_CLEANUP_TIMEOUT_SECONDS = 20.0

_EXPLICIT_LOCALITY_RE = re.compile(
    r"(?:^|[\s,;(])locality\s*[:=]\s*(local|remote)(?=$|[\s,;)\]}])",
    re.IGNORECASE,
)
_NEGATED_REMOTE_CLAUSE_RE = re.compile(
    r"\b(?:no|without|not|non-?)\s+(?:external\s+|off-?box\s+)?"
    r"(?:remote|cloud|cluster|ssh|slurm|sbatch|srun|kubectl|k8s|colab|colab_pool|colab-pool|"
    r"runpod|vastai|modal|sagemaker|vertex|skypilot|jumphost|proxyjump)"
    r"(?:\s+(?:cluster|cloud|server|node|host|access|gpu|machine|transport|pool|execution|runner|slot))*\b"
    r"|(?:无|非)(?:远端|远程|云端|集群)+",
    re.IGNORECASE,
)
_CLOUD_PROVIDER_UNIT_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:colab|colab_pool|colab-pool|runpod|vastai|modal|sagemaker|vertex|skypilot)(?:[^a-z0-9]|$)|云端",
    re.IGNORECASE,
)
_REMOTE_TRANSPORT_UNIT_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:ssh|jumphost|proxyjump|remote|slurm|sbatch|srun|kubectl|k8s|cloud|cluster|server_eval_slot)(?:[^a-z0-9]|$)|远端|远程|集群",
    re.IGNORECASE,
)
_EXPLICIT_HOST_KV_RE = re.compile(
    r"(?:^|[\s,;(])(?:host|hostname)\s*[:=]\s*(\[[0-9a-f:]+\]|[a-z0-9][a-z0-9._-]*)(?=$|[\s,;:/)\]}])",
    re.IGNORECASE,
)
_REMOTE_URI_HOST_RE = re.compile(
    r"\b(?:ssh|slurm|k8s|kubectl|docker\+ssh)://(?:[^@\s/]+@)?(\[[0-9a-f:]+\]|[a-z0-9][a-z0-9._-]*)",
    re.IGNORECASE,
)
_USER_AT_HOST_RE = re.compile(
    r"(?:^|(?<=[\s(\[{'\",;:=]))([a-z_][a-z0-9._-]{0,31})@(\[[0-9a-f:]+\]|[a-z0-9][a-z0-9.-]*)(?=$|[\s)\]}'\",;:/])",
    re.IGNORECASE,
)
_IPV4_CANDIDATE_RE = re.compile(
    r"(?<![.\w-])(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})(?![.\w-])",
)
_VERSION_PREFIX_RE = re.compile(
    r"(?:version|ver|release|build|==|>=|<=|~=)\s*v?\s*$|\bv$",
    re.IGNORECASE,
)
_IPV4_ADDRESS_CONTEXT_PREFIX_RE = re.compile(
    r"(?:^\s*|[\(\[{'\",;:=@/]\s*|"
    r"\b(?:on|at|via|from|to|host|hostname|ip|addr|address|node|server|machine|endpoint)\s+)$",
    re.IGNORECASE,
)
_NON_HOST_AT_TAGS = frozenset(
    {
        "latest",
        "next",
        "canary",
        "beta",
        "alpha",
        "rc",
        "stable",
        "nightly",
        "experimental",
        "dev",
        "main",
        "master",
        "head",
        "sha256",
    }
)
_OFF_BOX_EXECUTABLES = frozenset(
    {
        "ssh",
        "sbatch",
        "srun",
        "kubectl",
        "colab",
        "colab-pool",
        "runpodctl",
        "vastai",
        "modal",
        "sky",
        "skypilot",
    }
)
_SHELL_SEGMENT_OPERATORS = frozenset({";", "&&", "||", "|", "&", "(", ")", "\n"})
_SSH_FLAGS_WITH_VALUE = frozenset(
    {
        "-B",
        "-b",
        "-c",
        "-D",
        "-E",
        "-e",
        "-F",
        "-I",
        "-i",
        "-J",
        "-L",
        "-l",
        "-m",
        "-O",
        "-o",
        "-P",
        "-p",
        "-Q",
        "-R",
        "-S",
        "-W",
        "-w",
    }
)
_ENV_ASSIGNMENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")


# ------------------------------------------------------------------
# Primary lease teardown and Experimenter interrupted-lease release entry points
# ------------------------------------------------------------------


async def teardown_experiment_lease(
    table: ExperimentLeaseTable,
    exploration_id: str,
    *,
    reason: str,
    requeue: bool = False,
    deferred: bool = False,
    retire_reason: str | None = None,
    bounce_reason: str | None = None,
    preserve_shared_siblings: bool = True,
    owner_confirmed_released: bool = False,
    notify_waiters: bool = True,
    force_status_on_dirty_cleanup: bool = False,
) -> tuple[bool, str]:
    """Reap local process tree, execute registered `cleanup_command`, and reconcile hardware units."""
    workflow = table.workflow
    eid = exploration_id.strip()
    table.deterministic.mark_aborted(eid)
    lease = table.active_leases.get(eid)
    local_dead = True
    cmd_ok = True
    status_summary = "no_active_lease"

    if lease is not None:
        sibling_leases = (
            [other for other_id, other in table.active_leases.items() if other_id != eid]
            if preserve_shared_siblings
            else []
        )
        same_owner_unit_retained = bool(
            owner_confirmed_released
            and lease.owner
            and any(
                other.owner == lease.owner and bool(set(other.units) & set(lease.units))
                for other in sibling_leases
            )
        )
        pid_shared = same_owner_unit_retained or bool(
            lease.pid is not None and any(other.pid == lease.pid for other in sibling_leases)
        )
        cleanup_shared = same_owner_unit_retained or bool(
            lease.cleanup_command
            and any(other.cleanup_command == lease.cleanup_command for other in sibling_leases)
        )
        if pid_shared:
            local_dead = True
        else:
            local_dead = await terminate_local_pid_tree(lease.pid)
        if lease.cleanup_command and not cleanup_shared:
            item_dir, workspace_path, parent_ws_path = resolve_cleanup_item_paths(
                workflow.exploration_pool, eid
            )
            contract = table.deterministic.contract
            resolved_rung = (
                contract.resolve_rung(lease.evaluation_mode) if contract is not None else None
            )
            cmd_ok, status_summary, _ = await run_lease_cleanup_command(
                workflow.session_directory,
                workflow.runtime_directory,
                eid,
                lease.cleanup_command,
                reason=reason,
                leased_units=lease.units,
                shared_directory=workflow.shared_directory,
                item_directory=item_dir,
                workspace_path=workspace_path,
                parent_workspace_path=parent_ws_path,
                resident_topology=table.deterministic.resident_topology_by_group.get(
                    ",".join(lease.units)
                ),
                evaluation_mode=lease.evaluation_mode,
                rung_id=resolved_rung.rung_id if resolved_rung is not None else None,
                evaluation_scope=(
                    contract.scope_for(lease.evaluation_mode) if contract is not None else None
                ),
                execution_mode=lease.execution_mode,
                topology_key=lease.topology_key,
                milestone_file=contract.milestone_file if contract is not None else None,
            )
        elif pid_shared or cleanup_shared:
            status_summary = "shared_pipeline_sibling_preserved"
        else:
            status_summary = (
                "local_pid_terminated" if lease.pid is not None else "no_tracked_process"
            )

    if eid in table.fifo_queue:
        table.fifo_queue.remove(eid)

    can_release_units = lease is None or (local_dead and cmd_ok)
    if can_release_units or force_status_on_dirty_cleanup:
        if retire_reason is not None:
            with suppress(FileNotFoundError):
                cur_item = workflow.exploration_pool.get(eid)
                if cur_item.status in ("queued_for_experiment", "experimenting"):
                    table.queued_modes.pop(eid, None)
                    close_queue_wait(table, eid)
                    retire_updates: dict[str, object] = {
                        "status": "retired",
                        "branch_stop_reason": redact_worker_budget_figures(retire_reason),
                    }
                    if cur_item.experiment_duration_seconds is None:
                        retire_updates["estimated_seconds"] = None
                    workflow.exploration_pool.update(eid, retire_updates)
                    if notify_waiters and (ev := table.item_events.get(eid)):
                        ev.set()
        elif bounce_reason is not None:
            with suppress(FileNotFoundError):
                cur_item = workflow.exploration_pool.get(eid)
                if cur_item.status in ("queued_for_experiment", "experimenting"):
                    table.queued_modes.pop(eid, None)
                    close_queue_wait(table, eid)
                    workflow.exploration_pool.update(
                        eid,
                        status="exploring",
                        experiment_summary=bounce_reason,
                        estimated_seconds=None,
                    )
                    if notify_waiters and (ev := table.item_events.get(eid)):
                        ev.set()

    if can_release_units:
        had_lease = pop_active_lease_and_advance_standby(table, eid) is not None
        if had_lease:
            table.deferred_until_queue_change.clear()
        if deferred:
            table.deferred_until_queue_change.add(eid)
        if requeue and retire_reason is None and bounce_reason is None:
            with suppress(FileNotFoundError):
                item = workflow.exploration_pool.get(eid)
                if item.status == "experimenting":
                    workflow.exploration_pool.update(
                        eid,
                        status="queued_for_experiment",
                        estimated_seconds=None,
                    )
                if item.status in ("queued_for_experiment", "experimenting"):
                    open_queue_wait(table, eid)
                    if eid not in table.fifo_queue:
                        table.fifo_queue.append(eid)
        workflow.save_checkpoint()
        table.notify_queue()
        return True, status_summary

    failure_detail = f"cleanup_incomplete ({reason}): local_pid_dead={local_dead}, {status_summary}"
    lease.interrupted = True
    lease.last_cleanup_status = failure_detail
    lease.due_at_monotonic = 0.0
    workflow.save_checkpoint()
    alert = (
        f"Experiment lease #{eid} (units={list(lease.units)}) retained as interrupted after "
        f"incomplete cleanup: {failure_detail}"
    )
    publish_runtime_hook_alert(workflow, alert)
    table.notify_queue()
    return False, failure_detail


async def teardown_owner_experiment_leases(
    table: ExperimentLeaseTable,
    owner_name: str,
    *,
    reason: str,
    requeue: bool = True,
) -> list[tuple[str, bool, str]]:
    """Run bounded teardown across every active hardware lease owned by `owner_name`."""
    owned_eids = [
        eid for eid, lease in list(table.active_leases.items()) if lease.owner == owner_name
    ]
    results: list[tuple[str, bool, str]] = []
    for idx, eid in enumerate(owned_eids):
        ok, summary = await teardown_experiment_lease(
            table,
            eid,
            reason=reason,
            requeue=requeue,
            preserve_shared_siblings=(idx + 1 < len(owned_eids)),
        )
        results.append((eid, ok, summary))
    return results


async def drain_active_experiment_leases(
    table: ExperimentLeaseTable,
    *,
    reason: str,
    requeue: bool,
) -> list[tuple[str, bool, str]]:
    """Concurrently tear down all remaining active experiment leases on terminal session stop."""
    active_eids = list(table.active_leases)
    if not active_eids:
        return []
    outcomes = await asyncio.gather(
        *(
            teardown_experiment_lease(
                table,
                eid,
                reason=reason,
                requeue=requeue,
                preserve_shared_siblings=False,
            )
            for eid in active_eids
        )
    )
    return [(eid, ok, summary) for eid, (ok, summary) in zip(active_eids, outcomes, strict=True)]


async def teardown_saved_checkpoint_leases(
    session_directory: Path,
    *,
    reason: str,
    retire: bool = False,
) -> list[tuple[str, bool, str]]:
    """Tear down persisted `checkpoint.json` `interrupted_runs` leases on explicit stop or delete."""
    ckpt_file = checkpoint_file_path(session_directory)
    if not ckpt_file.is_file():
        return []
    try:
        ckpt = load_checkpoint(session_directory)
    except (OSError, ValueError, TypeError, KeyError) as error:
        logger.warning(
            "Failed to load checkpoint {} during saved lease teardown: {}",
            ckpt_file,
            error,
        )
        return []
    if not ckpt.interrupted_runs:
        return []

    runtime_dir = session_directory / WorkflowConfig.RUNTIME_DIR_NAME
    active_items = list(ckpt.interrupted_runs.items())
    has_pool_db = (session_directory / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME).is_file()
    lookup_pool = ExplorationPool(session_directory, read_only=retire) if has_pool_db else None
    saved_det = ckpt.deterministic_scheduler
    saved_contract = saved_det.contract if saved_det is not None else None
    saved_topos = saved_det.resident_topology_by_group if saved_det is not None else {}

    async def _teardown_one(
        eid: str,
        saved_pid: int | None,
        cleanup_cmd: str,
        *,
        units: Sequence[str],
        evaluation_mode: EvaluationMode | None,
        execution_mode: str | None,
        topology_key: str,
    ) -> tuple[bool, str]:
        local_dead = await terminate_local_pid_tree(saved_pid)
        if cleanup_cmd:
            item_dir, workspace_path, parent_ws_path = resolve_cleanup_item_paths(lookup_pool, eid)
            eff_mode = evaluation_mode or "full"
            resolved_rung = (
                saved_contract.resolve_rung(eff_mode) if saved_contract is not None else None
            )
            cmd_ok, status_summary, _ = await run_lease_cleanup_command(
                session_directory,
                runtime_dir,
                eid,
                cleanup_cmd,
                reason=reason,
                leased_units=units,
                item_directory=item_dir,
                workspace_path=workspace_path,
                parent_workspace_path=parent_ws_path,
                resident_topology=saved_topos.get(",".join(units)),
                evaluation_mode=evaluation_mode,
                rung_id=resolved_rung.rung_id if resolved_rung is not None else None,
                evaluation_scope=(
                    saved_contract.scope_for(eff_mode) if saved_contract is not None else None
                ),
                execution_mode=execution_mode,
                topology_key=topology_key,
                milestone_file=saved_contract.milestone_file if saved_contract is not None else None,
            )
        else:
            cmd_ok = True
            status_summary = (
                "local_pid_terminated" if saved_pid is not None else "no_tracked_process"
            )
        if local_dead and cmd_ok:
            return True, status_summary
        return (
            False,
            f"cleanup_incomplete ({reason}): local_pid_dead={local_dead}, {status_summary}",
        )

    outcomes = await asyncio.gather(
        *(
            _teardown_one(
                eid,
                saved.pid,
                saved.cleanup_command,
                units=saved.units,
                evaluation_mode=saved.evaluation_mode,
                execution_mode=saved.execution_mode,
                topology_key=saved.topology_key,
            )
            for eid, saved in active_items
        )
    )
    pool = lookup_pool if not retire else None
    results: list[tuple[str, bool, str]] = []
    requeued_front: list[tuple[str, EvaluationMode]] = []
    for (eid, saved), (ok, summary) in zip(active_items, outcomes, strict=True):
        results.append((eid, ok, summary))
        if ok:
            ckpt.interrupted_runs.pop(eid, None)
            if pool is not None:
                try:
                    if pool.get(eid).status == "experimenting":
                        pool.update(
                            eid,
                            status="queued_for_experiment",
                            estimated_seconds=None,
                        )
                        requeued_front.append((eid, saved.evaluation_mode or "full"))
                except FileNotFoundError:
                    pass
                except (OSError, ValueError) as error:
                    logger.warning(
                        "Failed to requeue exploration #{} after lease teardown: {}",
                        eid,
                        error,
                    )
        else:
            saved.interrupted = True
            saved.last_cleanup_status = summary
    if requeued_front:
        requeued_ids = {eid for eid, _ in requeued_front}
        ckpt.queued_experiments = [
            *requeued_front,
            *(pair for pair in ckpt.queued_experiments if pair[0] not in requeued_ids),
        ]
    try:
        save_checkpoint(session_directory, ckpt)
    except (OSError, ValueError) as error:
        logger.warning(
            "Failed to persist checkpoint {} after saved lease teardown: {}",
            ckpt_file,
            error,
        )
    return results


def find_units_requiring_cleanup_command(
    unit_ids: Iterable[str],
    resource_units: Mapping[str, str],
    *,
    experiment_commands: Iterable[str] = (),
) -> list[str]:
    """Require `cleanup_command` for unidentified units, off-box/cloud unit metadata, or remote launcher commands."""
    normalized_units = [u.strip() for u in unit_ids if u and u.strip()]
    if not normalized_units:
        return []
    local_hosts = _local_host_identifiers()
    commands_cross_host = any(
        _command_invokes_off_box_executable(cmd, local_hosts=local_hosts)
        for cmd in experiment_commands
        if cmd and cmd.strip()
    )

    flagged: list[str] = []
    for uid in normalized_units:
        # Checkpoints retain the cleanup command but not withdrawn host descriptions.
        if uid not in resource_units:
            flagged.append(uid)
            continue
        desc = resource_units[uid]
        combined = f"{uid} {desc}"
        locality_match = _EXPLICIT_LOCALITY_RE.search(combined)
        if locality_match is not None:
            if locality_match.group(1).lower() == "remote" or commands_cross_host:
                flagged.append(uid)
            continue
        if _unit_metadata_targets_remote_host(combined, local_hosts=local_hosts):
            flagged.append(uid)
            continue
        if commands_cross_host:
            flagged.append(uid)
    return flagged


async def teardown_kicked_explorer_slot_lease(
    table: ExperimentLeaseTable,
    *,
    active_item_id: str | None,
    explorer_member_name: str,
    kick_reason: str,
    preserve_node: bool = False,
    notify_waiters: bool = True,
) -> None:
    """Tear down any queued or running experiment lease held by an `ExplorerSlot` being kicked."""
    if not active_item_id or active_item_id == BASELINE_ID:
        return
    with suppress(FileNotFoundError):
        item = table.workflow.exploration_pool.get(active_item_id)
        if (
            active_item_id in table.active_leases
            or active_item_id in table.fifo_queue
            or item.status in ("queued_for_experiment", "experimenting")
        ):
            if preserve_node:
                table.workflow.exploration_pool.update(active_item_id, experiment_result=None)
                await teardown_experiment_lease(
                    table,
                    active_item_id,
                    reason=f"Watchdog preserve_node kick on {explorer_member_name}: {kick_reason}",
                    bounce_reason=(
                        f"Interrupted for clean Turn-1 continuation ({explorer_member_name}): "
                        f"{kick_reason}"
                    ),
                    notify_waiters=notify_waiters,
                    force_status_on_dirty_cleanup=True,
                )
            else:
                await teardown_experiment_lease(
                    table,
                    active_item_id,
                    reason=f"Watchdog kick on {explorer_member_name}: {kick_reason}",
                    retire_reason=f"Watchdog circuit-breaker respawn: {kick_reason}",
                    notify_waiters=notify_waiters,
                    force_status_on_dirty_cleanup=True,
                )


async def teardown_invalidated_node_lease(
    table: ExperimentLeaseTable,
    exploration_id: str,
    *,
    invalidation_reason: str,
) -> None:
    """Tear down any queued or running experiment lease before Watchdog invalidates `exploration_id`."""
    eid = exploration_id.strip().lstrip("#")
    if not eid or eid == BASELINE_ID:
        return
    with suppress(FileNotFoundError):
        item = table.workflow.exploration_pool.get(eid)
        if (
            eid in table.active_leases
            or eid in table.fifo_queue
            or item.status in ("queued_for_experiment", "experimenting")
        ):
            await teardown_experiment_lease(
                table,
                eid,
                reason=f"Watchdog invalidated node #{eid}: {invalidation_reason}",
                bounce_reason=(
                    f"Invalidated by Watchdog: {invalidation_reason}"
                    if item.status in ("queued_for_experiment", "experimenting")
                    else None
                ),
                force_status_on_dirty_cleanup=True,
            )


async def verify_and_release_interrupted_lease(
    table: ExperimentLeaseTable,
    exploration_id: str,
    *,
    experimenter_name: str,
    verification_note: str,
    disposition: InterruptedLeaseDisposition = "requeue",
    run_cleanup_command: bool = True,
) -> dict[str, object]:
    """Verify local/remote process termination and release an interrupted hardware lease directly.

    Raises `ValueError` (converted to `ToolError` by `ExperimenterAgent.release_interrupted_lease`)
    whenever `verification_note` is empty, `#0` is asked to retire, `cleanup_command` fails while
    `run_cleanup_command=True`, or `lease.pid` remains alive locally.
    """
    workflow = table.workflow
    eid = exploration_id.strip()
    cleaned_note = verification_note.strip()
    if not cleaned_note:
        raise ValueError(
            "`verification_note` must state how you verified process and device cleanup."
        )
    if eid == BASELINE_ID and disposition == "retire":
        raise ValueError(
            "Baseline `#0` cannot be retired; use `disposition='requeue'` or `'bounce'`."
        )

    lease = table.active_leases.get(eid)
    still_leased_elsewhere = {
        u for other_id, other in table.active_leases.items() if other_id != eid for u in other.units
    }
    freed_units: list[str] = (
        [u for u in lease.units if u not in still_leased_elsewhere] if lease is not None else []
    )
    eval_mode: EvaluationMode = lease.evaluation_mode if lease is not None else "full"
    cleanup_status = "verified_by_experimenter"

    if lease is not None:
        sibling_leases = [
            other for other_id, other in table.active_leases.items() if other_id != eid
        ]
        cleanup_shared = bool(
            lease.cleanup_command
            and any(other.cleanup_command == lease.cleanup_command for other in sibling_leases)
        )
        pid_shared = bool(
            lease.pid is not None and any(other.pid == lease.pid for other in sibling_leases)
        )
        if run_cleanup_command and lease.cleanup_command and not cleanup_shared:
            item_dir, workspace_path, parent_ws_path = resolve_cleanup_item_paths(
                workflow.exploration_pool, eid
            )
            contract = table.deterministic.contract
            resolved_rung = (
                contract.resolve_rung(lease.evaluation_mode) if contract is not None else None
            )
            cmd_ok, cmd_status, _ = await run_lease_cleanup_command(
                workflow.session_directory,
                workflow.runtime_directory,
                eid,
                lease.cleanup_command,
                reason=f"Experimenter release_interrupted_lease ({experimenter_name}): {cleaned_note}",
                leased_units=lease.units,
                shared_directory=workflow.shared_directory,
                item_directory=item_dir,
                workspace_path=workspace_path,
                parent_workspace_path=parent_ws_path,
                resident_topology=table.deterministic.resident_topology_by_group.get(
                    ",".join(lease.units)
                ),
                evaluation_mode=lease.evaluation_mode,
                rung_id=resolved_rung.rung_id if resolved_rung is not None else None,
                evaluation_scope=(
                    contract.scope_for(lease.evaluation_mode) if contract is not None else None
                ),
                execution_mode=lease.execution_mode,
                topology_key=lease.topology_key,
                milestone_file=contract.milestone_file if contract is not None else None,
            )
            cleanup_status = cmd_status
            if not cmd_ok:
                lease.interrupted = True
                lease.last_cleanup_status = cmd_status
                workflow.save_checkpoint()
                raise ValueError(
                    f"Registered `cleanup_command` did not exit 0 ({cmd_status}). "
                    "Inspect the target host/session directly; once the remote process is "
                    "confirmed exited and units are clean, call `release_interrupted_lease` "
                    "with `run_cleanup_command=False` and record the verification evidence."
                )
        if lease.pid is not None and not pid_shared and is_pid_alive(lease.pid):
            local_dead = await terminate_local_pid_tree(lease.pid)
            if not local_dead:
                raise ValueError(
                    f"Local PID {lease.pid} for `#{eid}` is still alive; terminate it before "
                    f"releasing leased units {list(lease.units)}."
                )
        pop_active_lease_and_advance_standby(table, eid)
        table.deferred_until_queue_change.clear()

    with suppress(FileNotFoundError):
        item = workflow.exploration_pool.get(eid)
        if item.status in ("experimenting", "queued_for_experiment"):
            if disposition == "requeue":
                workflow.exploration_pool.update(
                    eid,
                    status="queued_for_experiment",
                    estimated_seconds=None,
                )
                table.enqueue_experiment(eid, evaluation_mode=eval_mode)
            elif disposition == "retire":
                table.return_queued_item(eid, reason=cleaned_note, retire=True)
            else:
                table.return_queued_item(eid, reason=cleaned_note, retire=False)

    workflow.save_checkpoint()
    workflow.explorers.wake_all()
    table.notify_queue()
    return {
        "released_exploration_id": eid,
        "freed_units": freed_units,
        "disposition": disposition,
        "cleanup_status": cleanup_status,
    }


# ------------------------------------------------------------------
# Read-only log path query and bounded cross-platform process cleanup
# ------------------------------------------------------------------


def _lease_cleanup_log_path(runtime_directory: Path, exploration_id: str) -> Path:
    """Return `<session>/runtime/hooks/lease_cleanup-<id>.log`."""
    return (
        runtime_directory / HOOKS_DIR_NAME / f"lease_cleanup-{exploration_id.strip()}.log"
    ).resolve()


def resolve_cleanup_item_paths(
    pool: ExplorationPool | None,
    exploration_id: str,
) -> tuple[Path | None, Path | None, Path | None]:
    """Best-effort resolve `(item_directory, workspace_path, parent_workspace_path)` for cleanup env."""
    if pool is None:
        return None, None, None
    with suppress(FileNotFoundError, OSError, ValueError):
        item = pool.get(exploration_id)
        item_dir = pool.item_directory(exploration_id, item.name)
        ws_path = (
            Path(item.code_workspace_path).resolve()
            if item.code_workspace_path and Path(item.code_workspace_path).is_dir()
            else None
        )
        parent_ws: Path | None = None
        parent_id = item.provisioned_from_parent_id or (
            item.parent_exploration_ids[0] if item.parent_exploration_ids else None
        )
        if parent_id:
            with suppress(FileNotFoundError, OSError, ValueError):
                parent_item = pool.get(parent_id)
                if parent_item.code_workspace_path and Path(parent_item.code_workspace_path).is_dir():
                    parent_ws = Path(parent_item.code_workspace_path).resolve()
        return item_dir, ws_path, parent_ws
    return None, None, None


async def run_lease_cleanup_command(
    session_directory: Path,
    runtime_directory: Path,
    exploration_id: str,
    command: str,
    *,
    reason: str,
    timeout_seconds: float = _LEASE_CLEANUP_TIMEOUT_SECONDS,
    leased_units: Sequence[str] = (),
    shared_directory: Path | None = None,
    item_directory: Path | None = None,
    workspace_path: Path | None = None,
    parent_workspace_path: Path | None = None,
    resident_topology: str | None = None,
    evaluation_mode: str | None = None,
    rung_id: str | None = None,
    evaluation_scope: str | None = None,
    execution_mode: str | None = None,
    topology_key: str | None = None,
    milestone_file: str | None = None,
) -> tuple[bool, str, Path]:
    """Execute a lease's registered shell `cleanup_command` with all 18 `FRSI_*` env vars initialized."""
    eid = exploration_id.strip()
    log_path = _lease_cleanup_log_path(runtime_directory, eid)
    session_root = session_directory.resolve()
    session_dir_str = str(session_root)
    shared_dir_str = str(
        shared_directory.resolve() if shared_directory is not None else (session_root / "shared")
    )
    clean_units = [str(unit).strip() for unit in leased_units if str(unit).strip()]
    units_csv = ",".join(clean_units)
    unit_count_str = str(len(clean_units))
    private_eval_str = str(
        private_eval_directory_for_item(session_root, eid, item_directory=item_directory)
    )
    if item_directory is not None:
        resolved_item = item_directory.resolve()
        item_dir_str = str(resolved_item)
        artifacts_str = str((resolved_item / "artifacts").resolve())
        report_str = str((resolved_item / EXPERIMENT_REPORT_FILENAME).resolve())
        clean_milestone = (milestone_file or "artifacts/milestones.jsonl").strip().replace("\\", "/").lstrip("/")
        milestones_str = str((resolved_item / (clean_milestone or "artifacts/milestones.jsonl")).resolve())
    else:
        item_dir_str = ""
        artifacts_str = ""
        report_str = ""
        milestones_str = ""
    workspace_str = str(workspace_path.resolve()) if workspace_path is not None else ""
    parent_ws_str = (
        str(parent_workspace_path.resolve()) if parent_workspace_path is not None else ""
    )
    clean_mode = (evaluation_mode or "").strip()
    clean_rung = (rung_id or "").strip() or clean_mode
    clean_scope = (evaluation_scope or "").strip()
    env = {
        **os.environ,
        "PYTHONUTF8": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "ARTIFACTS_DIR": artifacts_str,
        "FRSI_SESSION_DIR": session_dir_str,
        "FRSI_SHARED_DIR": shared_dir_str,
        "FRSI_ITEM_DIR": item_dir_str,
        "FRSI_ARTIFACTS_DIR": artifacts_str,
        "FRSI_PRIVATE_EVAL_DIR": private_eval_str,
        "FRSI_REPORT_JSON": report_str,
        "FRSI_MILESTONES_FILE": milestones_str,
        "FRSI_WORKSPACE": workspace_str,
        "FRSI_PARENT_WORKSPACE": parent_ws_str,
        "FRSI_RESIDENT_TOPOLOGY": (resident_topology or "").strip(),
        "FRSI_EXPECTED_EXECUTION_MODE": (execution_mode or "").strip(),
        "FRSI_TOPOLOGY_KEY": (topology_key or "").strip(),
        "FRSI_EXPLORATION_ID": eid,
        "FRSI_EVALUATION_MODE": clean_mode,
        "FRSI_EVALUATION_RUNG": clean_rung,
        "FRSI_EVALUATION_SCOPE": clean_scope,
        "FRSI_LEASED_UNITS": units_csv,
        "FRSI_UNIT_COUNT": unit_count_str,
    }
    timed_out = False
    exit_code: int | None = None
    output_text = ""
    launch_error = ""

    try:
        proc = await asyncio.create_subprocess_shell(
            command,
            cwd=session_dir_str,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=env,
            start_new_session=(sys.platform != "win32"),
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        try:
            async with asyncio.timeout(timeout_seconds):
                raw_out, _ = await proc.communicate()
            output_text = raw_out.decode("utf-8", errors="replace")
            exit_code = proc.returncode
        except TimeoutError:
            timed_out = True
            await terminate_process_tree(proc, timeout=1.0)
            if proc.stdout is not None:
                with suppress(OSError, RuntimeError, TimeoutError):
                    async with asyncio.timeout(0.5):
                        partial = await proc.stdout.read()
                    output_text = partial.decode("utf-8", errors="replace")
            exit_code = proc.returncode
        finally:
            if proc.returncode is None:
                await terminate_process_tree(proc, timeout=1.0)
    except OSError as error:
        launch_error = str(error)

    log_lines = [
        f"exploration_id: {eid}",
        f"leased_units: {units_csv or '(none)'}",
        f"reason: {reason}",
        f"cleanup_command: {command}",
        f"timeout_seconds: {timeout_seconds}",
        f"timed_out: {timed_out}",
        f"exit_code: {exit_code}",
    ]
    if launch_error:
        log_lines.append(f"launch_error: {launch_error}")
    log_lines.append("--- output ---")
    log_lines.append(output_text.rstrip())
    write_private_text(log_path, "\n".join(log_lines).rstrip() + "\n")

    if launch_error:
        return False, f"launch_error ({launch_error}; log: {log_path})", log_path
    if timed_out:
        return (
            False,
            f"timed_out after {timeout_seconds:.0f}s (log: {log_path})",
            log_path,
        )
    if exit_code == 0:
        return True, f"cleanup_succeeded (exit 0; log: {log_path})", log_path
    return False, f"cleanup_exit_{exit_code} (log: {log_path})", log_path


def _local_host_identifiers() -> frozenset[str]:
    """Return normalized local hostnames (short name and FQDN) plus standard loopback tokens."""
    names = {"localhost", "localhost.localdomain", "local"}
    with suppress(OSError):
        raw = socket.gethostname().strip().lower()
        if raw:
            names.add(raw)
            names.add(raw.split(".", 1)[0])
    return frozenset(names)


def _is_remote_host_target(raw_host: str, *, local_hosts: frozenset[str]) -> bool:
    """Return `True` when `raw_host` identifies a non-loopback host different from this machine."""
    cleaned = raw_host.strip().strip("[]").lower().rstrip(".")
    if not cleaned or cleaned in local_hosts:
        return False
    try:
        addr = ipaddress.ip_address(cleaned)
    except ValueError:
        pass
    else:
        return not (addr.is_loopback or addr.is_unspecified or addr.is_link_local)
    short_name = cleaned.split(".", 1)[0]
    return short_name not in local_hosts


def _contains_remote_ipv4_address(text: str) -> bool:
    """Return `True` when `text` contains a non-loopback IPv4 address outside software version strings."""
    for match in _IPV4_CANDIDATE_RE.finditer(text):
        raw_ip = match.group(1)
        try:
            addr = ipaddress.IPv4Address(raw_ip)
        except ValueError:
            continue
        if (
            addr.is_loopback
            or addr.is_unspecified
            or addr.is_link_local
            or raw_ip == "255.255.255.255"
        ):
            continue
        prefix = text[: match.start()]
        if _VERSION_PREFIX_RE.search(prefix):
            continue
        tail = text[match.end() :]
        has_port = tail.startswith(":") and len(tail) > 1 and tail[1].isdigit()
        is_rfc1918_or_cgnat = addr.is_private and not addr.is_reserved
        if has_port or is_rfc1918_or_cgnat or _IPV4_ADDRESS_CONTEXT_PREFIX_RE.search(prefix):
            return True
    return False


def _unit_metadata_targets_remote_host(text: str, *, local_hosts: frozenset[str]) -> bool:
    """Detect off-box hosts, cloud/cluster transports, or non-loopback IPv4 targets against `local_hosts`."""
    positive_keywords = _NEGATED_REMOTE_CLAUSE_RE.sub(" ", text)
    if _CLOUD_PROVIDER_UNIT_RE.search(positive_keywords) or _REMOTE_TRANSPORT_UNIT_RE.search(
        positive_keywords
    ):
        return True
    for match in _REMOTE_URI_HOST_RE.finditer(text):
        if _is_remote_host_target(match.group(1), local_hosts=local_hosts):
            return True
    for match in _EXPLICIT_HOST_KV_RE.finditer(text):
        if _is_remote_host_target(match.group(1), local_hosts=local_hosts):
            return True
    for match in _USER_AT_HOST_RE.finditer(text):
        raw_host = match.group(2)
        lower_host = raw_host.lower()
        if lower_host in _NON_HOST_AT_TAGS:
            continue
        # Skip version tags such as `pkg@v1.2.3` or `pkg@2.0` while keeping valid IP addresses.
        if re.fullmatch(r"v?\d+(?:\.\d+)*", lower_host):
            try:
                ipaddress.ip_address(lower_host)
            except ValueError:
                continue
        if _is_remote_host_target(raw_host, local_hosts=local_hosts):
            return True
    return _contains_remote_ipv4_address(text)


def _split_shell_command_segments(command: str) -> list[list[str]]:
    """Split a shell command into pipeline/compound command token lists using POSIX `shlex`."""
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        tokens = command.split()

    segments: list[list[str]] = []
    current: list[str] = []
    for tok in tokens:
        if tok in _SHELL_SEGMENT_OPERATORS:
            if current:
                segments.append(current)
                current = []
        else:
            current.append(tok)
    if current:
        segments.append(current)
    return segments


def _extract_segment_executable(segment: list[str]) -> tuple[str, list[str]] | None:
    """Return `(executable_basename, remaining_args)` after stripping env assignments and wrappers."""
    idx = 0
    total = len(segment)
    while idx < total:
        tok = segment[idx]
        if _ENV_ASSIGNMENT_RE.match(tok):
            idx += 1
            continue
        base = Path(tok).name.lower()
        if base == "env":
            idx += 1
            while idx < total:
                cur = segment[idx]
                if cur in ("-u", "-C", "-S", "--unset", "--chdir"):
                    idx += 2
                elif cur.startswith("-") or _ENV_ASSIGNMENT_RE.match(cur):
                    idx += 1
                else:
                    break
            continue
        if base in ("nohup", "setsid", "time"):
            idx += 1
            while idx < total and segment[idx].startswith("-"):
                idx += 1
            continue
        if base == "timeout":
            idx += 1
            while idx < total and segment[idx].startswith("-"):
                cur = segment[idx]
                idx += 2 if cur in ("-k", "-s", "--kill-after", "--signal") else 1
            if idx < total:
                idx += 1  # duration positional argument
            continue
        if base in ("nice", "ionice", "stdbuf", "sudo"):
            idx += 1
            while idx < total and segment[idx].startswith("-"):
                cur = segment[idx]
                takes_val = (
                    (base == "nice" and cur in ("-n", "--adjustment"))
                    or (base == "ionice" and cur in ("-c", "-n", "-p", "-P", "-u"))
                    or (base == "stdbuf" and cur in ("-i", "-o", "-e"))
                    or (
                        base == "sudo"
                        and cur in ("-u", "-g", "-C", "-h", "-p", "-r", "-t", "-T", "-U")
                    )
                )
                idx += 2 if takes_val else 1
            continue
        return base, segment[idx + 1 :]
    return None


def _ssh_args_target_remote_host(args: list[str], *, local_hosts: frozenset[str]) -> bool:
    """Return `True` unless an `ssh` invocation explicitly targets localhost or the current host."""
    idx = 0
    while idx < len(args):
        tok = args[idx]
        if tok == "--":
            idx += 1
            break
        if tok == "-J" or tok.startswith("-J"):
            return True
        if tok == "-o" and idx + 1 < len(args):
            opt_val = args[idx + 1].strip().lower()
            if opt_val.startswith(("proxyjump=", "proxyjump ", "proxycommand=", "proxycommand ")):
                return True
            idx += 2
            continue
        if tok.startswith("-o") and len(tok) > 2:
            opt_val = tok[2:].strip().lower()
            if opt_val.startswith(("proxyjump=", "proxyjump ", "proxycommand=", "proxycommand ")):
                return True
            idx += 1
            continue
        if tok in _SSH_FLAGS_WITH_VALUE:
            idx += 2
            continue
        if tok.startswith("-"):
            idx += 1
            continue
        break
    if idx < len(args):
        raw_dest = args[idx]
        if raw_dest.lower().startswith("ssh://"):
            match = _REMOTE_URI_HOST_RE.match(raw_dest)
            dest = match.group(1) if match is not None else raw_dest
        else:
            dest = raw_dest.rsplit("@", 1)[-1]
        return _is_remote_host_target(dest, local_hosts=local_hosts)
    return True


def _extract_shell_c_payload(args: list[str]) -> str | None:
    """Return the command string passed to `sh/bash/zsh -c <cmd>` (including combined flags like `-lc`)."""
    idx = 0
    while idx < len(args):
        tok = args[idx]
        if tok == "--":
            return None
        if tok.startswith("-") and not tok.startswith("--") and "c" in tok[1:]:
            return args[idx + 1] if idx + 1 < len(args) else None
        if not tok.startswith("-"):
            return None
        idx += 1
    return None


def _command_invokes_off_box_executable(
    command: str,
    *,
    local_hosts: frozenset[str],
    _depth: int = 0,
) -> bool:
    """Return `True` when any shell segment launches a remote transport or cluster/cloud CLI."""
    if _depth > 3:
        return False
    for segment in _split_shell_command_segments(command):
        extracted = _extract_segment_executable(segment)
        if extracted is None:
            continue
        exe_name, args = extracted
        if exe_name == "ssh":
            if _ssh_args_target_remote_host(args, local_hosts=local_hosts):
                return True
        elif exe_name in _OFF_BOX_EXECUTABLES:
            return True
        elif exe_name in ("sh", "bash", "zsh", "dash"):
            nested = _extract_shell_c_payload(args)
            if nested and _command_invokes_off_box_executable(
                nested, local_hosts=local_hosts, _depth=_depth + 1
            ):
                return True
    return False
