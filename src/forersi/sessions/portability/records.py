# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Session JSON record, checkpoint, parent-pointer, and transient-marker rebasing.

Leaf module of the `sessions/portability` package (zero imports from sibling portability modules).
Owns fail-closed JSON read/write helpers, safe single-segment path validation, bound-session
directory lookup, foreign-host transient marker cleanup, in-memory `runtime/workflow.json` field
rebasing, `runtime/workflow/checkpoint.json` rebasing, `runtime/parent_outer_session.json`
rebasing, and copied-parent subworkflow reference retargeting.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from loguru import logger

from forersi.config import WorkflowConfig
from forersi.sessions.location import (
    is_directory_usable_for_cache,
    is_foreign_os_path,
    is_inside,
    rebase_session_internal_path,
    rebase_task_file_path,
    rebase_workflow_spec,
    rebase_workspace_path_string,
    resolve_local_workflow_spec_dir,
    resolve_session_agent_working_directory,
)
from forersi.utils.paths import safe_expanduser, write_private_text
from forersi.workflow_runtimes.types import WorkflowState

__all__ = [
    "RebasedWorkflowRecordResult",
    "clean_relocated_transient_markers",
    "is_safe_single_segment",
    "read_optional_json_dict",
    "rebase_parent_outer_session_pointer",
    "rebase_workflow_checkpoint_file",
    "rebase_workflow_record_fields",
    "resolve_bound_session_directory",
    "retarget_copied_parent_subworkflow_reference",
    "write_rebased_json_dict",
]

_TRANSIENT_RELOCATED_RUNTIME_NAMES = frozenset(
    {
        ".resume-request",
        ".stop-request",
        ".workflow-switch",
        ".quota-auto-resume.json",
        ".host-guardian.json",
        ".host-crash-recovery.json",
        ".workflow-boot.log",
    }
)

_HOST_PROCESS_RECORD_KEYS = (
    "pid",
    "process_created_at",
    "standby_pid",
    "standby_created_at",
    "python_executable",
)


@dataclass(frozen=True, slots=True)
class RebasedWorkflowRecordResult:
    """In-memory outcome of rebasing `runtime/workflow.json` fields before final commit."""

    record_changed: bool
    effective_cache: Path
    workflow_name: str
    workflow_source_alias: tuple[str, str] | None
    is_ssh_mirror: bool


def is_safe_single_segment(name: str) -> bool:
    """Return whether `name` is a single non-traversal directory/file segment safe to join."""
    return bool(
        name
        and name not in {".", ".."}
        and "/" not in name
        and "\\" not in name
        and "\x00" not in name
        and not (len(name) >= 2 and name[0].isalpha() and name[1] == ":")
        and not Path(name).is_absolute()
        and Path(name).name == name
    )


def read_optional_json_dict(
    path: Path,
    *,
    label: str,
    reject_non_dict: bool = True,
) -> tuple[dict[str, object] | None, bool]:
    """Read an optional JSON object from `path`, returning `(None, True)` only when absent.

    Logs a warning and returns `(None, False)` on I/O errors (`PermissionError`, `EIO`), corrupt
    UTF-8/JSON, or non-object payloads (when `reject_non_dict=True`) so relocation retries fail
    closed instead of crashing or silently skipping broken files.
    """
    try:
        raw_text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None, True
    except (OSError, UnicodeError) as error:
        logger.warning("Failed to read {} ({}): {}", label, path, error)
        return None, False
    try:
        parsed = json.loads(raw_text)
    except ValueError as error:
        logger.warning("Failed to parse {} ({}): {}", label, path, error)
        return None, False
    if not isinstance(parsed, dict):
        if reject_non_dict:
            logger.warning(
                "Expected JSON object in {} ({}); skipping relocation stamp.", label, path
            )
            return None, False
        return None, True
    return parsed, True


def write_rebased_json_dict(
    path: Path,
    payload: Mapping[str, object],
    *,
    label: str,
) -> bool:
    """Atomically persist a rebased JSON object with owner-only permissions."""
    try:
        write_private_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    except OSError as error:
        logger.warning("Failed to write rebased {} ({}): {}", label, path, error)
        return False
    return True


def resolve_bound_session_directory(
    session_name: str,
    *,
    output_root: Path,
    exclude_root: Path,
) -> Path | None:
    """Look up an existing bound local session directory for `session_name` excluding `exclude_root`."""
    if not is_safe_single_segment(session_name):
        return None
    # Break import cycle with sessions.manager -> workflow_runner -> sessions.portability.
    from forersi.sessions.manager import resolve_session_storage

    with suppress(OSError, sqlite3.Error):
        bound_root = resolve_session_storage(session_name, output_root).resolve()
        candidate_bound = (bound_root / session_name).resolve()
        if candidate_bound != exclude_root and candidate_bound.is_dir():
            return candidate_bound
    return None


def clean_relocated_transient_markers(runtime_directory: Path) -> bool:
    """Remove foreign-host transient request, guardian, watcher, and lock files from `runtime_directory`."""
    if not runtime_directory.is_dir():
        return True
    try:
        entries = list(runtime_directory.iterdir())
    except OSError as error:
        logger.warning(
            "Failed to list runtime directory {} while cleaning transient markers: {}",
            runtime_directory,
            error,
        )
        return False
    all_ok = True
    for entry in entries:
        if entry.is_dir():
            continue
        entry_name = entry.name
        if (
            entry_name in _TRANSIENT_RELOCATED_RUNTIME_NAMES
            or entry_name.startswith(".stop-")
            or entry_name.endswith(".lock")
        ):
            try:
                entry.unlink(missing_ok=True)
            except OSError as error:
                logger.warning("Failed to remove relocated transient marker {}: {}", entry, error)
                all_ok = False
    return all_ok


def rebase_workflow_record_fields(
    record: dict[str, object],
    *,
    session_root: Path,
    output_root: Path,
    fallback_cache: Path,
    original_mtime_ns: int,
    force: bool,
    name_changed: bool,
    relocated_copy: bool,
    prior_session_name: str | None = None,
) -> RebasedWorkflowRecordResult:
    """Rebase `runtime/workflow.json` fields in memory without writing to disk yet.

    Called by `forersi.sessions.portability.relocation.rebase_relocated_session_directory` so
    `workflow.json` is committed only after all downstream relocation steps succeed.
    """
    # Break import cycle with `workflow_runtimes.runtime.session_records`.
    from forersi.workflow_runtimes.runtime.session_records import (
        has_valid_process_identity,
        infer_saved_workflow_name,
        matching_workflow_process,
    )

    record_changed = False
    if name_changed:
        record["session_name"] = session_root.name
        record_changed = True

    is_ssh_mirror = bool(
        isinstance(record.get("remote_ssh_target"), str) and record["remote_ssh_target"]
    )
    raw_state = str(record.get("state") or "")
    if is_ssh_mirror or relocated_copy:
        if not is_ssh_mirror and raw_state == WorkflowState.RUNNING.value:
            record["state"] = WorkflowState.STOPPED.value
            record.setdefault("paused_at", original_mtime_ns / 1_000_000_000.0)
            record_changed = True
        for process_key in _HOST_PROCESS_RECORD_KEYS:
            if process_key in record:
                record.pop(process_key, None)
                record_changed = True
    elif "standby_pid" in record or "standby_created_at" in record:
        # Un-relocated local session: preserve dead-PID `state == "running"` records untouched so
        # `session_records.observe_workflow_state` classifies local crashes as `INTERRUPTED`.
        standby_pid = record.get("standby_pid")
        standby_created_at = record.get("standby_created_at")
        standby_live = (
            has_valid_process_identity(standby_pid, standby_created_at)
            and isinstance(standby_pid, int)
            and isinstance(standby_created_at, (int, float))
            and (matching_workflow_process(standby_pid, float(standby_created_at)) is not None)
        )
        if not standby_live:
            record.pop("standby_pid", None)
            record.pop("standby_created_at", None)
            record_changed = True

    saved_working_dir = record.get("working_directory")
    if isinstance(saved_working_dir, str) and saved_working_dir:
        rebased_working_dir = rebase_session_internal_path(saved_working_dir, session_root)
        if rebased_working_dir != saved_working_dir:
            rebased_working_path = Path(rebased_working_dir)
            if rebased_working_path.is_dir():
                resolved_working_dir = str(rebased_working_path.resolve())
                if resolved_working_dir != saved_working_dir:
                    record["working_directory"] = resolved_working_dir
                    record_changed = True
            else:
                fallback_working_dir = str(Path.cwd().resolve())
                if fallback_working_dir != saved_working_dir:
                    record["working_directory"] = fallback_working_dir
                    record_changed = True
        elif is_foreign_os_path(saved_working_dir) or not Path(saved_working_dir).is_dir():
            record["working_directory"] = str(Path.cwd().resolve())
            record_changed = True

    if any(
        key in record
        for key in ("agent_working_directory", "session_uuid", "binds_launch_repository_cwd")
    ):
        effective_wd_str = record.get("working_directory")
        expanded_eff_wd = (
            safe_expanduser(effective_wd_str)
            if isinstance(effective_wd_str, str) and effective_wd_str.strip()
            else None
        )
        effective_wd = (
            expanded_eff_wd.resolve()
            if expanded_eff_wd is not None and expanded_eff_wd.is_dir()
            else Path.cwd().resolve()
        )
        healed_uuid, healed_agent_cwd, healed_scope = resolve_session_agent_working_directory(
            session_root,
            binds_launch_repository_cwd=bool(record.get("binds_launch_repository_cwd")),
            launch_working_directory=effective_wd,
            record=record,
        )
        if record.get("session_uuid") != healed_uuid:
            record["session_uuid"] = healed_uuid
            record_changed = True
        if record.get("agent_working_directory") != str(healed_agent_cwd):
            record["agent_working_directory"] = str(healed_agent_cwd)
            record_changed = True
        if record.get("context_scope_root") != str(healed_scope):
            record["context_scope_root"] = str(healed_scope)
            record_changed = True

    saved_cache = record.get("cache_dir")
    effective_cache = fallback_cache
    if isinstance(saved_cache, str) and saved_cache:
        if (
            not force
            and not relocated_copy
            and is_directory_usable_for_cache(saved_cache)
            and (expanded_cache := safe_expanduser(saved_cache)) is not None
        ):
            effective_cache = expanded_cache.resolve()
        elif str(fallback_cache) != saved_cache:
            record["cache_dir"] = str(fallback_cache)
            record_changed = True

    saved_task = record.get("task")
    if isinstance(saved_task, str) and saved_task:
        rebased_internal_task = rebase_session_internal_path(saved_task, session_root)
        if rebased_internal_task != saved_task and Path(rebased_internal_task).is_file():
            resolved_internal_task = str(Path(rebased_internal_task).resolve())
            if resolved_internal_task != saved_task:
                record["task"] = resolved_internal_task
                record_changed = True
        else:
            task_candidate = safe_expanduser(saved_task)
            should_rebase_task = (
                task_candidate is None
                or not task_candidate.is_file()
                or (relocated_copy and not is_inside(task_candidate, session_root))
            )
            if should_rebase_task:
                rebased_task = rebase_task_file_path(
                    saved_task,
                    session_root=session_root,
                    prefer_portable=relocated_copy,
                )
                if rebased_task is not None and str(rebased_task) != saved_task:
                    record["task"] = str(rebased_task)
                    record_changed = True

    workflow_name = infer_saved_workflow_name(session_root, record)
    workflow_source_alias: tuple[str, str] | None = None
    if not is_ssh_mirror:
        saved_spec = str(record.get("workflow_spec") or workflow_name)
        rebased_spec = rebase_workflow_spec(
            saved_spec,
            fallback_workflow_name=workflow_name,
            session_root=session_root,
            output_root=output_root,
            prefer_portable=relocated_copy,
            prior_session_name=prior_session_name,
            allow_co_relocated_sibling=not name_changed,
        )
        rebased_spec_dir = resolve_local_workflow_spec_dir(rebased_spec)
        mapped_host_target = str(rebased_spec_dir) if rebased_spec_dir is not None else rebased_spec
        if saved_spec and mapped_host_target and saved_spec != mapped_host_target:
            workflow_source_alias = (saved_spec, mapped_host_target)
        if rebased_spec != saved_spec:
            record["workflow_spec"] = rebased_spec
            record_changed = True

    if _rebase_workflow_record_references(
        record,
        session_root=session_root,
        output_root=output_root,
        relocated_copy=relocated_copy,
    ):
        record_changed = True
    return RebasedWorkflowRecordResult(
        record_changed=record_changed,
        effective_cache=effective_cache,
        workflow_name=workflow_name,
        workflow_source_alias=workflow_source_alias,
        is_ssh_mirror=is_ssh_mirror,
    )


def rebase_parent_outer_session_pointer(session_root: Path, *, output_root: Path) -> bool:
    """Rebase `<session>/runtime/parent_outer_session.json` alongside sibling sessions in `output_root`."""
    from forersi.workflow_runtimes.monitoring.budget_pacing import (
        parent_outer_session_path,
        read_parent_outer_session_dir,
        write_parent_outer_session_pointer,
    )

    pointer_file = parent_outer_session_path(session_root)
    if not pointer_file.is_file():
        return True
    resolved_outer = read_parent_outer_session_dir(session_root, output_dir=output_root)
    if resolved_outer is not None:
        try:
            write_parent_outer_session_pointer(session_root, resolved_outer)
        except (OSError, ValueError) as error:
            logger.warning(
                "Failed to rebase parent outer session pointer {}: {}",
                pointer_file,
                error,
            )
            return False
    return True


def rebase_workflow_checkpoint_file(
    session_root: Path,
    *,
    output_root: Path,
    relocated_copy: bool,
    rebased_references: Sequence[object] | None = None,
    enclosing_parent: Path | None = None,
) -> bool:
    """Rebase session-internal and co-relocated session paths inside `runtime/workflow/checkpoint.json`."""
    checkpoint_path = (
        session_root
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / "checkpoint.json"
    )
    payload, read_ok = read_optional_json_dict(
        checkpoint_path,
        label="workflow checkpoint",
        reject_non_dict=False,
    )
    if not read_ok:
        return False
    if payload is None:
        return True
    changed = False

    def _rebase_external_session_reference(raw_reference: str) -> str:
        cleaned = raw_reference.strip()
        if not cleaned:
            return raw_reference
        normalized = cleaned.replace("\\", "/").rstrip("/")
        leaf_name = normalized.rsplit("/", 1)[-1].strip()
        is_foreign_reference = is_foreign_os_path(cleaned)
        looks_like_path = is_foreign_reference or "/" in normalized
        if is_safe_single_segment(leaf_name):
            expanded_ref = None if is_foreign_reference else safe_expanduser(cleaned)
            should_relocate = (
                relocated_copy
                or is_foreign_reference
                or expanded_ref is None
                or not expanded_ref.is_dir()
            )
            sibling = (output_root / leaf_name).resolve()
            if sibling != session_root and sibling.is_dir() and should_relocate:
                return str(sibling) if looks_like_path else leaf_name
            if should_relocate:
                bound_dir = resolve_bound_session_directory(
                    leaf_name,
                    output_root=output_root,
                    exclude_root=session_root,
                )
                if bound_dir is not None:
                    return str(bound_dir)
        return raw_reference

    raw_target_session = payload.get("target_session")
    if isinstance(raw_target_session, str) and raw_target_session.strip():
        if enclosing_parent is not None and not rebased_references:
            rebased_target = str(enclosing_parent.resolve())
        else:
            rebased_target = _rebase_external_session_reference(raw_target_session)
            if (
                rebased_target == raw_target_session
                and rebased_references
                and isinstance(rebased_references[0], dict)
            ):
                first_reference_dir = str(rebased_references[0].get("directory") or "").strip()
                expanded_target_session = safe_expanduser(raw_target_session)
                if (
                    first_reference_dir
                    and Path(first_reference_dir).is_dir()
                    and (
                        relocated_copy
                        or expanded_target_session is None
                        or not expanded_target_session.is_dir()
                    )
                ):
                    rebased_target = str(Path(first_reference_dir).resolve())
        if rebased_target != raw_target_session:
            payload["target_session"] = rebased_target
            changed = True

    raw_active_inner = payload.get("active_inner_session")
    if isinstance(raw_active_inner, str) and raw_active_inner.strip():
        rebased_active_inner = _rebase_external_session_reference(raw_active_inner)
        if rebased_active_inner != raw_active_inner:
            payload["active_inner_session"] = rebased_active_inner
            changed = True

    raw_managed_inner = payload.get("managed_inner_sessions")
    if isinstance(raw_managed_inner, list):
        rebased_managed = [
            _rebase_external_session_reference(item) if isinstance(item, str) else item
            for item in raw_managed_inner
        ]
        if rebased_managed != raw_managed_inner:
            payload["managed_inner_sessions"] = rebased_managed
            changed = True

    raw_candidate_inner = payload.get("candidate_inner_sessions")
    if isinstance(raw_candidate_inner, dict):
        rebased_candidate_map: dict[str, object] = {}
        for candidate_id, raw_list in raw_candidate_inner.items():
            if isinstance(raw_list, list):
                rebased_candidate_map[str(candidate_id)] = [
                    _rebase_external_session_reference(item) if isinstance(item, str) else item
                    for item in raw_list
                ]
            else:
                rebased_candidate_map[str(candidate_id)] = raw_list
        if rebased_candidate_map != raw_candidate_inner:
            payload["candidate_inner_sessions"] = rebased_candidate_map
            changed = True

    def _rebase_checkpoint_overlay_dir(raw_dir: str) -> str:
        rebased_ws = rebase_workspace_path_string(
            raw_dir,
            session_root,
            prefer_portable_baseline=relocated_copy,
        )
        if rebased_ws and rebased_ws != raw_dir:
            return rebased_ws
        return rebase_session_internal_path(raw_dir, session_root)

    raw_first_lap = payload.get("first_lap_hypothesis")
    if isinstance(raw_first_lap, dict):
        raw_switched = raw_first_lap.get("switched_workflow_dir")
        if isinstance(raw_switched, str) and raw_switched.strip():
            rebased_switched = _rebase_checkpoint_overlay_dir(raw_switched)
            if rebased_switched != raw_switched:
                payload["first_lap_hypothesis"] = {
                    **raw_first_lap,
                    "switched_workflow_dir": rebased_switched,
                }
                changed = True

    raw_sleep_baselines = payload.get("last_review_sleep_baselines")
    if isinstance(raw_sleep_baselines, dict):
        rebased_sleep_baselines: dict[str, object] = {}
        for raw_session_key, raw_baseline in raw_sleep_baselines.items():
            if not isinstance(raw_session_key, str):
                continue
            rebased_key = _rebase_external_session_reference(raw_session_key)
            entry_value: object = raw_baseline
            if isinstance(raw_baseline, dict):
                entry_copy = dict(raw_baseline)
                raw_overlay_dir = entry_copy.get("overlay_workflow_dir")
                if isinstance(raw_overlay_dir, str) and raw_overlay_dir.strip():
                    entry_copy["overlay_workflow_dir"] = _rebase_checkpoint_overlay_dir(
                        raw_overlay_dir
                    )
                entry_value = entry_copy
            existing_entry = rebased_sleep_baselines.get(rebased_key)
            if (
                isinstance(existing_entry, dict)
                and isinstance(entry_value, dict)
                and isinstance(existing_entry.get("hardware_settled_items"), int)
                and isinstance(entry_value.get("hardware_settled_items"), int)
                and existing_entry["hardware_settled_items"]
                <= entry_value["hardware_settled_items"]
            ):
                continue
            rebased_sleep_baselines[rebased_key] = entry_value
        if rebased_sleep_baselines != raw_sleep_baselines:
            payload["last_review_sleep_baselines"] = rebased_sleep_baselines
            changed = True

    raw_retired = payload.get("retired_records")
    if isinstance(raw_retired, dict):
        rebased_retired: dict[str, list[str]] = {}
        retired_changed = False
        for member_name, raw_paths in raw_retired.items():
            if not isinstance(raw_paths, list):
                continue
            member_paths: list[str] = []
            for raw_item in raw_paths:
                if not isinstance(raw_item, str):
                    continue
                rebased_item = rebase_session_internal_path(raw_item, session_root)
                if rebased_item != raw_item:
                    retired_changed = True
                if rebased_item not in member_paths:
                    member_paths.append(rebased_item)
            rebased_retired[str(member_name)] = member_paths
        if retired_changed:
            payload["retired_records"] = rebased_retired
            changed = True

    raw_cycle = payload.get("pending_cycle_state")
    if isinstance(raw_cycle, dict):
        rebased_cycle = dict(raw_cycle)
        cycle_changed = False
        for report_path_key in ("draft_report_path", "review_path"):
            raw_report_path = rebased_cycle.get(report_path_key)
            if isinstance(raw_report_path, str) and raw_report_path.strip():
                rebased_report = rebase_session_internal_path(
                    raw_report_path,
                    session_root,
                    include_watchdog_reports=True,
                )
                if rebased_report != raw_report_path:
                    rebased_cycle[report_path_key] = rebased_report
                    cycle_changed = True
        if cycle_changed:
            payload["pending_cycle_state"] = rebased_cycle
            changed = True

    from forersi.workflow_runtimes.evaluation.readonly_integrity import (
        rebase_readonly_manifest_dict,
    )

    raw_det_sched = payload.get("deterministic_scheduler")
    if isinstance(raw_det_sched, dict):
        raw_nested_ro = raw_det_sched.get("readonly_manifest")
        if isinstance(raw_nested_ro, dict):
            rebased_nested_ro, nested_changed = rebase_readonly_manifest_dict(
                raw_nested_ro,
                session_root,
            )
            if nested_changed:
                payload["deterministic_scheduler"] = {
                    **raw_det_sched,
                    "readonly_manifest": rebased_nested_ro,
                }
                changed = True

    if relocated_copy:
        raw_interrupted = payload.get("interrupted_runs")
        if isinstance(raw_interrupted, dict):
            for run_entry in raw_interrupted.values():
                if isinstance(run_entry, dict):
                    if run_entry.get("pid") is not None:
                        run_entry["pid"] = None
                        changed = True
                    if run_entry.get("pid_created_at") is not None:
                        run_entry["pid_created_at"] = None
                        changed = True

    if changed:
        return write_rebased_json_dict(checkpoint_path, payload, label="workflow checkpoint")
    return True


def retarget_copied_parent_subworkflow_reference(
    child_directory: Path,
    *,
    prior_parent_name: str,
    new_parent_root: Path,
) -> bool:
    """Rebind self-parent `references` and `target_session` when an enclosing parent session is copied under a new name."""
    all_ok = True
    record_file = (
        child_directory / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
    )
    record, record_read_ok = read_optional_json_dict(
        record_file, label="subworkflow workflow record"
    )
    if not record_read_ok:
        all_ok = False
    raw_refs = record.get("references") if record is not None else None
    if record is not None and isinstance(raw_refs, list):
        ref_changed = False
        for entry in raw_refs:
            if not isinstance(entry, dict):
                continue
            ref_name = str(entry.get("name") or "").strip()
            raw_dir = str(entry.get("directory") or "").strip()
            leaf = raw_dir.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
            if ref_name == prior_parent_name or leaf == prior_parent_name:
                entry["name"] = new_parent_root.name
                entry["directory"] = str(new_parent_root.resolve())
                ref_changed = True
        if ref_changed and not write_rebased_json_dict(
            record_file, record, label="subworkflow parent reference"
        ):
            all_ok = False

    checkpoint_file = (
        child_directory
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / "checkpoint.json"
    )
    checkpoint, checkpoint_read_ok = read_optional_json_dict(
        checkpoint_file, label="subworkflow checkpoint"
    )
    if not checkpoint_read_ok:
        all_ok = False
    if checkpoint is not None:
        raw_target = str(checkpoint.get("target_session") or "").strip()
        target_leaf = raw_target.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
        if target_leaf == prior_parent_name:
            checkpoint["target_session"] = str(new_parent_root.resolve())
            if not write_rebased_json_dict(
                checkpoint_file, checkpoint, label="subworkflow checkpoint target_session"
            ):
                all_ok = False
    return all_ok


def _rebase_workflow_record_references(
    record: dict[str, object],
    *,
    session_root: Path,
    output_root: Path,
    relocated_copy: bool,
) -> bool:
    """Rebase `record['references']` onto sibling output directories or bound local sessions."""
    raw_references = record.get("references")
    if not isinstance(raw_references, list):
        return False
    rebased_references: list[dict[str, str]] = []
    references_changed = False
    for reference_entry in raw_references:
        if not isinstance(reference_entry, dict):
            continue
        reference_name = str(reference_entry.get("name") or "").strip()
        reference_dir = str(reference_entry.get("directory") or "").strip()
        if not reference_name:
            continue
        sibling_reference_dir = (
            (output_root / reference_name).resolve()
            if is_safe_single_segment(reference_name)
            else None
        )
        is_foreign_reference = is_foreign_os_path(reference_dir)
        candidate_reference_dir = (
            safe_expanduser(reference_dir) if reference_dir and not is_foreign_reference else None
        )
        if (
            relocated_copy
            and sibling_reference_dir is not None
            and sibling_reference_dir.is_dir()
            and sibling_reference_dir != session_root
        ):
            resolved_sibling_text = str(sibling_reference_dir)
            rebased_references.append({"name": reference_name, "directory": resolved_sibling_text})
            if resolved_sibling_text != reference_dir:
                references_changed = True
        elif (
            reference_dir
            and not is_foreign_reference
            and candidate_reference_dir is not None
            and candidate_reference_dir.is_dir()
            and candidate_reference_dir.resolve() != session_root
        ):
            rebased_references.append(
                {"name": reference_name, "directory": str(candidate_reference_dir.resolve())}
            )
        elif (
            sibling_reference_dir is not None
            and sibling_reference_dir.is_dir()
            and sibling_reference_dir != session_root
        ):
            rebased_references.append(
                {"name": reference_name, "directory": str(sibling_reference_dir)}
            )
            references_changed = True
        else:
            bound_reference_dir = resolve_bound_session_directory(
                reference_name,
                output_root=output_root,
                exclude_root=session_root,
            )
            if bound_reference_dir is not None:
                rebased_references.append(
                    {"name": reference_name, "directory": str(bound_reference_dir)}
                )
                references_changed = True
            else:
                rebased_references.append({"name": reference_name, "directory": reference_dir})
    if references_changed:
        record["references"] = rebased_references
    return references_changed
