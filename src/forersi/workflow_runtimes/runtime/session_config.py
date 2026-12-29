# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Reference-session resolution, saved-config override merging, and creation-option conflict checks.

Separates CLI/launch option reconciliation from read-only session record metadata (`session_records.py`)
and live host supervision (`workflow_runner.py`).
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Collection, Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import cast

from forersi.config import AgentConfig, ReasoningEffort, WorkflowConfig
from forersi.sessions.location import (
    is_directory_usable_for_cache,
    is_foreign_os_path,
    is_inside,
    is_relocated_session_directory,
    rebase_session_internal_path,
    rebase_task_file_path,
    rebase_workflow_spec,
)
from forersi.sessions.portability.cli_targets import (
    inspect_cli_session_target,
    resolve_cli_session_target,
)
from forersi.sessions.portability.relocation import rebase_relocated_session_directory
from forersi.utils.paths import read_json_object, resolve_project_path, safe_expanduser
from forersi.workflow_runtimes.base_workflow import ReferenceSession
from forersi.workflow_runtimes.runtime.session_records import (
    canonicalize_recorded_harness,
    infer_saved_workflow_name,
    observe_workflow_state,
    runtime_directory,
    session_directory,
    session_record_file,
    validate_reference_session_directory,
)
from forersi.workflow_runtimes.runtime.subworkflows import resolve_session_sibling_root
from forersi.workflow_runtimes.types import WorkflowState

__all__ = [
    "conflicting_new_session_options",
    "parse_saved_reference_sessions",
    "resolve_reference_sessions",
    "resolve_saved_config",
]


def parse_saved_reference_sessions(
    raw: object,
    *,
    output_dir: Path | None = None,
    prefer_sibling: bool = False,
    session_root: Path | None = None,
) -> tuple[ReferenceSession, ...]:
    """Parse persisted `references` entries from `runtime/workflow.json` into live `ReferenceSession`s."""
    if not isinstance(raw, list):
        return ()
    resolved_session_root = session_root.resolve() if session_root is not None else None
    parsed: list[ReferenceSession] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        name = entry.get("name")
        directory = entry.get("directory")
        if not (isinstance(name, str) and name and isinstance(directory, str) and directory):
            continue
        sibling_dir = (output_dir / name).resolve() if output_dir is not None else None
        expanded_dir = None if is_foreign_os_path(directory) else safe_expanduser(directory)
        resolved_dir = expanded_dir.resolve() if expanded_dir is not None else None
        candidates = (sibling_dir, resolved_dir) if prefer_sibling else (resolved_dir, sibling_dir)
        matched = next(
            (
                cand
                for cand in candidates
                if cand is not None and cand.is_dir() and cand != resolved_session_root
            ),
            None,
        )
        if matched is not None:
            parsed.append(ReferenceSession(name=name, directory=matched))
            continue
        # Break import cycle with sessions.manager -> workflow_runner -> session_config.
        from forersi.sessions.manager import resolve_session_storage

        fallback_root = (
            output_dir
            if output_dir is not None
            else (resolved_dir.parent if resolved_dir is not None else Path.cwd())
        )
        with suppress(OSError, sqlite3.Error):
            bound_root = resolve_session_storage(name, fallback_root).resolve()
            bound_dir = (bound_root / name).resolve()
            if bound_dir.is_dir() and bound_dir != resolved_session_root:
                parsed.append(ReferenceSession(name=name, directory=bound_dir))
    return tuple(parsed)


def resolve_reference_sessions(
    names: Sequence[str],
    output_dir: Path,
    *,
    cache_dir: Path | None = None,
    explicit_output_dir: bool = False,
) -> tuple[ReferenceSession, ...]:
    """Resolve `--reference` session names or directories to verified `ReferenceSession`s.

    Called by `forersi.main`, `sessions.host`, and `WorkflowRunner.__init__`. Deduplicates by
    resolved directory, disambiguates duplicate display names, rebases relocated copies, and
    raises `ValueError` when any referenced session is missing or incompatible.
    """
    if not names:
        return ()

    resolved: list[ReferenceSession] = []
    seen_directories: set[Path] = set()
    seen_names: set[str] = set()
    resolved_output = output_dir.resolve()
    parent_output = (
        resolved_output.parent.parent
        if resolved_output.name == WorkflowConfig.SUBWORKFLOWS_DIR_NAME
        else None
    )
    for name in names:
        reference_label, reference_dir = _locate_reference_session_dir(
            name,
            resolved_output=resolved_output,
            parent_output=parent_output,
            cache_dir=cache_dir,
            explicit_output_dir=explicit_output_dir,
        )
        if reference_dir in seen_directories:
            continue
        seen_directories.add(reference_dir)
        unique_label = reference_label
        if unique_label in seen_names:
            parent_stem = reference_dir.parent.name.strip("._-")
            if parent_stem and f"{parent_stem}-{reference_label}" not in seen_names:
                unique_label = f"{parent_stem}-{reference_label}"
            else:
                suffix_index = 2
                while f"{reference_label}-{suffix_index}" in seen_names:
                    suffix_index += 1
                unique_label = f"{reference_label}-{suffix_index}"
        seen_names.add(unique_label)
        rebase_relocated_session_directory(
            reference_dir,
            output_dir=reference_dir.parent,
            cache_dir=cache_dir,
        )
        try:
            validate_reference_session_directory(reference_dir)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
            raise ValueError(
                f"Referenced session {name!r} uses an incompatible or corrupted format ({error}); "
                f"delete it with 'forersi delete --session {reference_label}' or omit '--reference {name}'."
            ) from error
        resolved.append(ReferenceSession(name=unique_label, directory=reference_dir))
    return tuple(resolved)


def resolve_saved_config(
    record_path: Path,
    overrides: WorkflowConfig,
    supplied_options: Collection[str] = (),
    *,
    default_cache_dir: Path | None = None,
) -> tuple[WorkflowState, str, WorkflowConfig, Path]:
    """Merge persisted `runtime/workflow.json` settings with explicit CLI `overrides`.

    Called by `sessions.host` before opening standby or resuming a saved session.
    Returns `(observed_state, workflow_spec, merged_workflow_config, resolved_cache_dir)`.
    """
    session_root = record_path.parent.parent.resolve()
    rebase_relocated_session_directory(
        record_path.parent.parent,
        cache_dir=default_cache_dir,
    )
    record = json.loads(record_path.read_text(encoding="utf-8"))
    state = observe_workflow_state(
        WorkflowState(record.get("state", WorkflowState.UNKNOWN)),
        record.get("pid"),
        record.get("process_created_at"),
    )
    sibling_output_dir = resolve_session_sibling_root(session_root)
    workflow_name = infer_saved_workflow_name(session_root, record)
    raw_saved_spec = str(record.get("workflow_spec") or workflow_name)
    workflow_spec = (
        overrides.workflow_name
        if "--workflow" in supplied_options
        else rebase_workflow_spec(
            raw_saved_spec,
            fallback_workflow_name=workflow_name,
            session_root=session_root,
            output_root=sibling_output_dir,
        )
    )
    resolved_task = _resolve_saved_task_path(record.get("task"), session_root=session_root)
    sibling_cache = (sibling_output_dir.parent / "cache").resolve()
    fallback_cache = (
        default_cache_dir.resolve()
        if default_cache_dir is not None
        else (
            sibling_cache
            if is_directory_usable_for_cache(str(sibling_cache))
            else resolve_project_path(Path("./cache"))
        )
    )
    saved_cache = record.get("cache_dir")
    resolved_cache = (
        expanded_cache.resolve()
        if (
            "--cache-dir" not in supplied_options
            and isinstance(saved_cache, str)
            and saved_cache
            and is_directory_usable_for_cache(saved_cache)
            and (expanded_cache := safe_expanduser(saved_cache)) is not None
        )
        else fallback_cache
    )
    saved_refs = tuple(
        ref.name
        if ref.directory.parent == sibling_output_dir and ref.directory.name == ref.name
        else str(ref.directory)
        for ref in parse_saved_reference_sessions(
            record.get("references"),
            output_dir=sibling_output_dir,
            session_root=session_root,
        )
    )
    merged = WorkflowConfig(
        workflow_name=workflow_spec,
        task=resolved_task,
        references=saved_refs,
        skills=overrides.skills if "--skill" in supplied_options else (),
        knowledge=overrides.knowledge if "--knowledge" in supplied_options else (),
        account_profiles=(
            overrides.account_profiles if "--account-profile" in supplied_options else ()
        ),
        harness=canonicalize_recorded_harness(record.get("harness")),
        entry_model=(
            overrides.entry_model
            if "--model" in supplied_options
            else cast(str | None, record.get("entry_model"))
        ),
        entry_effort=(
            overrides.entry_effort
            if "--effort" in supplied_options
            else cast(ReasoningEffort | None, record.get("entry_effort"))
        ),
        max_attempts=(
            overrides.max_attempts
            if "--max-attempts" in supplied_options
            else int(record.get("max_attempts", overrides.max_attempts))
        ),
        elastic_slots=(
            overrides.elastic_slots
            if ("--elastic-slots" in supplied_options or "--no-elastic-slots" in supplied_options)
            else bool(record.get("elastic_slots", overrides.elastic_slots))
        ),
        auto_resume_on_quota_reset=(
            overrides.auto_resume_on_quota_reset
            if (
                "--auto-resume-on-quota-reset" in supplied_options
                or "--no-auto-resume-on-quota-reset" in supplied_options
            )
            else bool(
                record.get("auto_resume_on_quota_reset", overrides.auto_resume_on_quota_reset)
            )
        ),
        pause_after_cost=(
            overrides.pause_after_cost if "--pause-after-cost" in supplied_options else None
        ),
    )
    return state, workflow_spec, merged, resolved_cache


def conflicting_new_session_options(
    record_path: Path,
    requested: WorkflowConfig,
    supplied_options: Collection[str],
    *,
    reference_output_dir: Path | None = None,
    explicit_output_dir: bool = False,
) -> list[str]:
    """Return creation-only CLI flags that conflict with an already-saved `runtime/workflow.json`.

    Called by `forersi.main.validate_session_launch_state` when opening a saved session without
    an explicit `resume` subcommand. Propagates file/JSON errors for exit-code-2 reporting.
    """
    from forersi.agent_runtimes import canonical_harness_name

    record = json.loads(record_path.read_text(encoding="utf-8"))
    session_root = record_path.parent.parent.resolve()
    output_root = resolve_session_sibling_root(session_root)
    relocated_copy = is_relocated_session_directory(session_root, record)
    conflicts: list[str] = []

    if "--workflow" in supplied_options and _has_workflow_conflict(
        record,
        requested,
        session_root=session_root,
        output_root=output_root,
        relocated_copy=relocated_copy,
    ):
        conflicts.append("--workflow")
    if "--harness" in supplied_options:
        saved_harness = canonical_harness_name(str(record.get("harness") or AgentConfig.harness))
        if canonical_harness_name(requested.harness_or_default) != saved_harness:
            conflicts.append("--harness")
    if "--task" in supplied_options and _has_task_conflict(
        record,
        requested,
        session_root=session_root,
        relocated_copy=relocated_copy,
    ):
        conflicts.append("--task")
    if "--reference" in supplied_options and _has_reference_conflict(
        record,
        requested,
        session_root=session_root,
        output_root=output_root,
        relocated_copy=relocated_copy,
        reference_output_dir=reference_output_dir,
        explicit_output_dir=explicit_output_dir,
    ):
        conflicts.append("--reference")
    if "--skill" in supplied_options and _has_skill_conflict(record, requested, session_root):
        conflicts.append("--skill")
    if "--knowledge" in supplied_options and _has_knowledge_conflict(
        record, requested, session_root
    ):
        conflicts.append("--knowledge")
    if "--account-profile" in supplied_options and _has_account_profile_conflict(
        record, requested, session_root
    ):
        conflicts.append("--account-profile")
    if "--budget" in supplied_options or "--timeout" in supplied_options:
        conflicts.extend(
            _collect_budget_conflicts(requested, supplied_options, session_root=session_root)
        )
    return conflicts


# ------------------------------------------------------------------
# Private helpers
# ------------------------------------------------------------------


def _resolve_saved_task_path(
    saved_task: object,
    *,
    session_root: Path,
    relocated_copy: bool = False,
) -> Path | None:
    """Resolve a persisted `task` path, rebasing session-internal or portable task files cleanly."""
    if not isinstance(saved_task, str) or not saved_task:
        return None
    rebased_internal = rebase_session_internal_path(saved_task, session_root)
    candidate = safe_expanduser(rebased_internal)
    if (
        candidate is not None
        and candidate.is_file()
        and (not relocated_copy or is_inside(candidate, session_root))
    ):
        return candidate.resolve()
    return rebase_task_file_path(
        saved_task,
        session_root=session_root,
        prefer_portable=relocated_copy,
    )


def _locate_reference_session_dir(
    name: str,
    *,
    resolved_output: Path,
    parent_output: Path | None,
    cache_dir: Path | None,
    explicit_output_dir: bool,
) -> tuple[str, Path]:
    """Locate an existing `--reference` session directory, falling back to enclosing output root."""
    try:
        reference_label, reference_parent = resolve_cli_session_target(
            name,
            resolved_output,
            cache_dir=cache_dir,
            explicit_output_dir=explicit_output_dir,
            allow_new_directory=False,
            bind_storage=False,
            allow_bound_fallback=True,
        )
    except (OSError, ValueError, RuntimeError) as error:
        raise ValueError(f"Referenced session {name!r} does not exist ({error}).") from error
    reference_dir = session_directory(reference_parent, reference_label).resolve()
    reference_record = session_record_file(reference_dir)
    if not reference_record.is_file() and parent_output is not None:
        try:
            fallback_label, fallback_parent = resolve_cli_session_target(
                name,
                parent_output,
                cache_dir=cache_dir,
                allow_new_directory=False,
                bind_storage=False,
                allow_bound_fallback=True,
            )
        except (OSError, ValueError, RuntimeError):
            pass
        else:
            fallback_dir = session_directory(fallback_parent, fallback_label).resolve()
            if session_record_file(fallback_dir).is_file():
                reference_label = fallback_label
                reference_dir = fallback_dir
                reference_record = session_record_file(fallback_dir)
    if not reference_record.is_file():
        raise ValueError(f"Referenced session {name!r} does not exist.")
    return reference_label, reference_dir


def _has_workflow_conflict(
    record: Mapping[str, object],
    requested: WorkflowConfig,
    *,
    session_root: Path,
    output_root: Path,
    relocated_copy: bool,
) -> bool:
    workflow_name = infer_saved_workflow_name(session_root, record)
    raw_saved_spec = str(record.get("workflow_spec") or workflow_name)
    saved_specs = {raw_saved_spec, workflow_name}
    if raw_saved_spec:
        prior_session_name = str(record.get("session_name") or "").strip() or None
        saved_specs.add(
            rebase_workflow_spec(
                raw_saved_spec,
                fallback_workflow_name=workflow_name,
                session_root=session_root,
                output_root=output_root,
                prefer_portable=relocated_copy,
                prior_session_name=prior_session_name,
            )
        )
    return requested.workflow_name not in saved_specs


def _has_task_conflict(
    record: Mapping[str, object],
    requested: WorkflowConfig,
    *,
    session_root: Path,
    relocated_copy: bool,
) -> bool:
    from forersi.sessions.location import PORTABLE_TASK_FILENAME
    from forersi.workflow_runtimes.exploration_pool.starter_tasks import (
        builtin_task_name_for_path,
        resolve_task_path,
    )

    saved_task = record.get("task")
    saved_resolved = _resolve_saved_task_path(
        saved_task,
        session_root=session_root,
        relocated_copy=relocated_copy,
    )
    saved_builtin = (
        builtin_task_name_for_path(saved_resolved if saved_resolved is not None else saved_task)
        if isinstance(saved_task, str) and saved_task
        else None
    )
    requested_expanded = safe_expanduser(requested.task) if requested.task is not None else None
    requested_resolved = (
        resolve_task_path(requested.task)
        or (requested_expanded.resolve() if requested_expanded is not None else None)
        if requested.task is not None
        else None
    )
    requested_builtin = (
        builtin_task_name_for_path(requested_resolved) if requested_resolved is not None else None
    )
    if requested_resolved == saved_resolved:
        return False
    if saved_builtin is not None and saved_builtin == requested_builtin:
        return False
    portable_task = (runtime_directory(session_root) / "task" / PORTABLE_TASK_FILENAME).resolve()
    if (
        saved_resolved is not None
        and requested_resolved is not None
        and saved_resolved == portable_task
        and saved_resolved.is_file()
        and requested_resolved.is_file()
    ):
        with suppress(OSError, UnicodeError):
            saved_text = (
                saved_resolved.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n")
            )
            requested_text = (
                requested_resolved.read_text(encoding="utf-8")
                .replace("\r\n", "\n")
                .replace("\r", "\n")
            )
            if saved_text == requested_text:
                return False
    return True


def _has_reference_conflict(
    record: Mapping[str, object],
    requested: WorkflowConfig,
    *,
    session_root: Path,
    output_root: Path,
    relocated_copy: bool,
    reference_output_dir: Path | None,
    explicit_output_dir: bool,
) -> bool:
    effective_reference_output = (
        reference_output_dir.resolve()
        if reference_output_dir is not None
        else output_root.resolve()
    )
    saved_references = tuple(
        reference.directory.resolve()
        for reference in parse_saved_reference_sessions(
            record.get("references"),
            output_dir=output_root,
            prefer_sibling=relocated_copy,
            session_root=session_root,
        )
    )
    requested_dirs: list[Path] = []
    seen_requested: set[Path] = set()
    for reference_name in requested.references:
        try:
            inspected = inspect_cli_session_target(
                reference_name,
                effective_reference_output,
                explicit_output_dir=explicit_output_dir,
                allow_new_directory=False,
                bind_storage=False,
                allow_bound_fallback=True,
            )
            if (
                not inspected.saved_record_exists
                and not explicit_output_dir
                and output_root.resolve() != effective_reference_output
            ):
                inspected = inspect_cli_session_target(
                    reference_name,
                    output_root.resolve(),
                    explicit_output_dir=False,
                    allow_new_directory=False,
                    bind_storage=False,
                    allow_bound_fallback=True,
                )
        except (OSError, ValueError):
            return True
        if not inspected.saved_record_exists:
            return True
        resolved_ref_dir = inspected.session_directory.resolve()
        if resolved_ref_dir not in seen_requested:
            seen_requested.add(resolved_ref_dir)
            requested_dirs.append(resolved_ref_dir)
    return tuple(requested_dirs) != saved_references


def _has_skill_conflict(
    record: Mapping[str, object],
    requested: WorkflowConfig,
    session_root: Path,
) -> bool:
    from forersi.workflow_runtimes.knowledge.skills import (
        load_snapshotted_session_skills,
        resolve_skill_specs,
    )

    saved_skill_slugs = tuple(skill.slug for skill in load_snapshotted_session_skills(session_root))
    if not saved_skill_slugs and isinstance(raw_skills := record.get("skills"), list):
        saved_skill_slugs = tuple(str(entry).strip() for entry in raw_skills if str(entry).strip())
    try:
        requested_skill_slugs = tuple(
            skill.slug
            for skill in resolve_skill_specs(requested.skills, working_directory=Path.cwd())
        )
    except (OSError, ValueError):
        return True
    return requested_skill_slugs != saved_skill_slugs


def _has_knowledge_conflict(
    record: Mapping[str, object],
    requested: WorkflowConfig,
    session_root: Path,
) -> bool:
    from forersi.workflow_runtimes.knowledge.resolver import (
        load_snapshotted_session_knowledge,
        resolve_knowledge_specs,
    )

    saved_kb_slugs = tuple(kb.slug for kb in load_snapshotted_session_knowledge(session_root))
    if not saved_kb_slugs and isinstance(raw_knowledge := record.get("knowledge"), list):
        saved_kb_slugs = tuple(str(entry).strip() for entry in raw_knowledge if str(entry).strip())
    try:
        requested_kb_slugs = tuple(
            kb.slug
            for kb in resolve_knowledge_specs(requested.knowledge, working_directory=Path.cwd())
        )
    except (OSError, ValueError):
        return True
    return not set(requested_kb_slugs).issubset(set(saved_kb_slugs))


def _has_account_profile_conflict(
    record: Mapping[str, object],
    requested: WorkflowConfig,
    session_root: Path,
) -> bool:
    from forersi.agent_runtimes.account_profiles import (
        describe_session_oauth_pool,
        list_account_profiles,
        parse_subscription_expiry_timestamp,
        validate_cli_account_profile_specs,
    )

    effective_default_harness = requested.harness or str(
        record.get("harness") or requested.harness_or_default
    )
    try:
        requested_pools = validate_cli_account_profile_specs(
            requested.account_profiles,
            default_harness=effective_default_harness,
        )
    except ValueError:
        return True
    for harness_name, req_spec in requested_pools.items():
        req_ids = list(req_spec.enabled_profile_ids)
        req_assign = req_spec.assignments
        saved_pool = describe_session_oauth_pool(harness_name, session_root)
        saved_ids = [p.profile_id for p in saved_pool.enabled_profiles]
        ids_conflict = bool(req_ids) and (
            (
                req_ids == ["all"]
                and (
                    saved_pool.restrict_profiles
                    or any(k not in req_assign for k in saved_pool.assignments)
                )
            )
            or (req_ids != ["all"] and (not saved_pool.restrict_profiles or req_ids != saved_ids))
        )
        assign_conflict = any(
            (k in saved_pool.assignments) if not v else (saved_pool.assignments.get(k) != v)
            for k, v in req_assign.items()
        )
        expiry_conflict = False
        if req_spec.subscription_expiries:
            saved_by_id = {p.profile_id: p for p in list_account_profiles(harness_name)}
            for pid, raw_exp in req_spec.subscription_expiries.items():
                expected_ts = (
                    parse_subscription_expiry_timestamp(raw_exp, strict=False)
                    if raw_exp is not None
                    else None
                )
                current_ts = (
                    saved_by_id[pid].subscription_expires_at if pid in saved_by_id else None
                )
                if (expected_ts is None) != (current_ts is None) or (
                    expected_ts is not None
                    and current_ts is not None
                    and abs(expected_ts - current_ts) > 1.0
                ):
                    expiry_conflict = True
                    break
        if ids_conflict or assign_conflict or expiry_conflict:
            return True
    return False


def _collect_budget_conflicts(
    requested: WorkflowConfig,
    supplied_options: Collection[str],
    *,
    session_root: Path,
) -> list[str]:
    from forersi.workflow_runtimes.exploration_pool.task_state import read_task_budgets

    saved_caps = (
        read_json_object(runtime_directory(session_root) / "task" / "cli_budget_caps.json") or {}
    )
    saved_budgets = read_task_budgets(session_root)
    conflicts: list[str] = []
    if "--budget" in supplied_options:
        raw_saved_cost = saved_caps.get("cost_budget")
        saved_cost = (
            float(raw_saved_cost)
            if isinstance(raw_saved_cost, int | float) and not isinstance(raw_saved_cost, bool)
            else saved_budgets.cost_budget
        )
        if requested.cost_budget is not None and (
            saved_cost is None or abs(saved_cost - requested.cost_budget) > 1e-6
        ):
            conflicts.append("--budget")
    if "--timeout" in supplied_options:
        raw_saved_time = saved_caps.get("time_budget")
        saved_time = (
            float(raw_saved_time)
            if isinstance(raw_saved_time, int | float) and not isinstance(raw_saved_time, bool)
            else saved_budgets.time_budget
        )
        if requested.time_budget is not None and (
            saved_time is None or abs(saved_time - requested.time_budget) > 1e-6
        ):
            conflicts.append("--timeout")
    return conflicts
