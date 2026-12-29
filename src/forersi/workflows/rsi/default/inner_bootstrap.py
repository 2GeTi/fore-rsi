# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Zero-token inner-session bootstrap, staging, mount snapshotting, and anti-recursion guards.

Single owner of cold-start creation and pre-launch validation for managed inner Task-layer sessions:
  - Anti-recursion guards (`validate_non_recursive_inner_session`, `stop_accidental_recursive_session`)
  - Inner role/skill/knowledge validation and `revision_1.json` pre-staging
  - Zero-token `#0` seeding and detached inner launch (`bootstrap_managed_inner_session_zero_token`)

Flow:
  verify harness & charter -> seed `#0` overlay -> stage `<inner>` mounts & `revision_1.json`
      -> spawn detached `forersi run` -> wait <=60s for RUNNING -> bind checkpoint
      [any launch/staging fault] -> reap child, stop terminal, delete half-started `<inner>` & `#0`
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import shlex
import sqlite3
import subprocess
import sys
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Literal

from loguru import logger
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import ValidationError

from forersi.agent_runtimes import canonical_harness_name, get_agent_runtime_class
from forersi.agent_runtimes.account_profiles import (
    export_session_account_profile_specs,
    seed_child_session_oauth_profiles,
)
from forersi.agent_runtimes.authentication import (
    default_effort_for_harness_model,
    default_harness_allocation_model,
)
from forersi.agent_runtimes.ephemeral import wait_for_leader_exit
from forersi.config import ReasoningEffort, WorkflowConfig, user_pricing_path
from forersi.reporting import BASELINE_ID
from forersi.sessions.host import HOST_STARTUP_TIMEOUT_SECONDS
from forersi.sessions.location import is_valid_terminal_session_name
from forersi.sessions.manager import (
    find_terminal_session,
    read_session_bindings,
    stop_workflow_and_terminal,
    unbind_session_storage,
)
from forersi.utils.paths import remove_directory_tree, safe_expanduser, write_private_text
from forersi.utils.process import (
    BACKGROUND_PROCESS_FLAGS,
    close_asyncio_subprocess_transport,
    terminate_process_tree,
)
from forersi.utils.terminal import run_terminal
from forersi.workflow_runtimes.exploration_pool import EXPLORATIONS_DIR_NAME
from forersi.workflow_runtimes.exploration_pool.operator_intent import (
    record_task_submission_intent,
)
from forersi.workflow_runtimes.exploration_pool.task import (
    AgentTeam,
    Task,
    TaskSubmission,
    check_team_backends_ready,
    find_unpriced_budget_models,
    write_discovered_landmarks,
)
from forersi.workflow_runtimes.exploration_pool.task_state import (
    CADENCE_CONSTRAINT_FIELDS,
)
from forersi.workflow_runtimes.exploration_pool.task_submission import (
    SubmissionFileInput,
    TaskSubmissionInput,
    normalize_and_validate_team_allocations,
    resolve_coordinator_task_submission,
    scrub_unauthorized_quota_switches,
)
from forersi.workflow_runtimes.handoffs.quota_recovery import (
    detached_recovery_process_env,
    effective_quota_auto_resume_enabled,
    quota_auto_resume_preference,
)
from forersi.workflow_runtimes.monitoring.budget_pacing import write_parent_outer_session_pointer
from forersi.workflow_runtimes.monitoring.sidebar_panes import sync_workflow_sidebar_panes
from forersi.workflow_runtimes.runtime.agent_scheduler import AgentAllocation
from forersi.workflow_runtimes.runtime.loader import (
    load_workflow_class,
    load_workflow_class_from_directory,
)
from forersi.workflow_runtimes.runtime.session_records import (
    infer_saved_workflow_name,
    read_workflow_session,
    runtime_directory,
)
from forersi.workflow_runtimes.types import WorkflowState

from .candidate_overlay import seed_baseline_workflow_candidate
from .inner_sessions import (
    detect_distinct_inner_task_file,
    resolve_bootstrap_inner_workflow_target,
    sync_outer_operator_intent_to_inner,
    validate_non_recursive_inner_session,
)
from .inner_telemetry import read_inner_graduation_bytes

if TYPE_CHECKING:
    from .workflow import RsiDefaultWorkflow

__all__ = [
    "bootstrap_managed_inner_session_zero_token",
    "build_inner_launch_defaults",
    "build_inner_primary_paths",
    "stage_managed_inner_session_files",
    "validate_and_snapshot_inner_submission",
]


# ------------------------------------------------------------------
# Zero-token cold-start bootstrap & launch defaults
# ------------------------------------------------------------------


async def bootstrap_managed_inner_session_zero_token(workflow: RsiDefaultWorkflow) -> bool:
    """Seed `#0` and spawn a pre-seeded detached inner Task-layer session at 0 outer `Supervisor` LLM tokens.

    Bootstrap flow:
        verify `_should_auto_bootstrap_managed_inner` & pre-authenticated CLI harness
            --> seed `#0` (`status='mature'` delta-only overlay of resolved Task-layer workflow)
            --> stage `<outer>-inner` (`parent_outer_session.json`, validated/snapshotted `revision_1.json`,
                `shared/operator_intent.md`, snapshotted skills & knowledge; `register_managed=False`)
            --> spawn `python -m forersi run --detach --session <inner> --workflow <#0_dir> ...`
                from `workflow.working_directory`
            --> wait up to `HOST_STARTUP_TIMEOUT_SECONDS` (`60s`) for `<inner>/runtime/workflow.json`
                to report `RUNNING` (or `standby_live`)
            --> bind `<inner>` on outer checkpoint, sync sidebar panes, & enter `SLEEP_MONITOR_INNER`
        [any staging or launch failure] --> reap child, stop/delete half-started terminal & storage binding,
            remove `<inner>` & unlaunched `#0`, and fall back cleanly to `BOOTSTRAP_BASELINE`
    """
    if not _should_auto_bootstrap_managed_inner(workflow):
        return False

    workflow.inner_bootstrap_in_progress = True
    try:
        return await _bootstrap_managed_inner_session_zero_token_locked(workflow)
    finally:
        workflow.inner_bootstrap_in_progress = False


def build_inner_launch_defaults(workflow: RsiDefaultWorkflow) -> dict[str, object]:
    """Build exact host CLI inheritance defaults for launching a managed inner Task-layer session."""
    output_dir = str(workflow.session_directory.parent.resolve())
    cache_dir = str(workflow.cache_directory.resolve())
    harness = canonical_harness_name(
        str(workflow.config.harness or workflow.default_agent_config.harness)
    )
    entry_model = workflow.config.entry_model
    entry_effort = workflow.config.entry_effort
    elastic_slots = bool(workflow.config.elastic_slots)
    auto_resume = bool(
        workflow.config.auto_resume_on_quota_reset
        or effective_quota_auto_resume_enabled(workflow.session_directory)
    )
    baseline_ws = workflow.baseline_workspace_path()
    workflow_target = (
        str(baseline_ws)
        if baseline_ws is not None
        else resolve_bootstrap_inner_workflow_target(workflow)
    )
    cli_tokens: list[str] = [
        "--workflow",
        workflow_target,
        "--output-dir",
        output_dir,
        "--cache-dir",
        cache_dir,
        "--harness",
        harness,
    ]
    if entry_model:
        cli_tokens.extend(["--model", entry_model])
    if entry_effort:
        cli_tokens.extend(["--effort", str(entry_effort)])
    if elastic_slots:
        cli_tokens.append("--elastic-slots")
    if auto_resume:
        cli_tokens.append("--auto-resume-on-quota-reset")
    skill_paths = [str(skill.directory) for skill in workflow.session_skills]
    for skill_path in skill_paths:
        cli_tokens.extend(["--skill", skill_path])
    extra_outer_kbs = [
        kb for kb in workflow.session_knowledge if kb.slug != "workflows" and kb.name != "workflows"
    ]
    kb_paths = [str(kb.directory) for kb in extra_outer_kbs]
    for kb_path in kb_paths:
        cli_tokens.extend(["--knowledge", kb_path])
    account_profile_specs = export_session_account_profile_specs(
        workflow.session_directory,
        fallback_specs=workflow.config.account_profiles,
    )
    for profile_spec in account_profile_specs:
        cli_tokens.extend(["--account-profile", profile_spec])
    defaults: dict[str, object] = {
        "workflow": workflow_target,
        "output_dir": output_dir,
        "cache_dir": cache_dir,
        "harness": harness,
        "entry_model": entry_model,
        "entry_effort": entry_effort,
        "elastic_slots": elastic_slots,
        "auto_resume_on_quota_reset": auto_resume,
        "cli_argv": list(cli_tokens),
        "cli_flags": " ".join(shlex.quote(token) for token in cli_tokens),
    }
    if skill_paths:
        defaults["skills"] = [skill.slug for skill in workflow.session_skills]
    if kb_paths:
        defaults["knowledge"] = [kb.slug for kb in extra_outer_kbs]
    if account_profile_specs:
        defaults["account_profiles"] = list(account_profile_specs)
    return defaults


def build_inner_primary_paths(inner_dir: Path | None) -> dict[str, object] | None:
    """Resolve primary inner `shared/{operator_intent,target_profile,reference_landmarks,experiment_runbook}`, `knowledge/`, and source directories."""
    if inner_dir is None:
        return None
    shared_dir = (inner_dir / "shared").resolve()
    operator_intent = shared_dir / "operator_intent.md"
    target_profile = shared_dir / "target_profile.md"
    knowledge_index = (inner_dir / "knowledge" / "index.md").resolve()
    reference_landmarks = shared_dir / "reference_landmarks.json"
    experiment_runbook = shared_dir / "experiment_runbook.md"
    return {
        "session_directory": str(inner_dir.resolve()),
        "operator_intent_path": str(operator_intent),
        "operator_intent_exists": operator_intent.is_file(),
        "target_profile_path": str(target_profile),
        "target_profile_exists": target_profile.is_file(),
        "knowledge_index_path": str(knowledge_index),
        "knowledge_index_exists": knowledge_index.is_file(),
        "reference_landmarks_path": str(reference_landmarks),
        "reference_landmarks_exists": reference_landmarks.is_file(),
        "experiment_runbook_path": str(experiment_runbook),
        "experiment_runbook_exists": experiment_runbook.is_file(),
        "workspaces_directory": str((inner_dir / "workspaces").resolve()),
        "explorations_directory": str((inner_dir / EXPLORATIONS_DIR_NAME).resolve()),
    }


# ------------------------------------------------------------------
# Inner staging, anti-recursion guard, and submission validation
# ------------------------------------------------------------------


async def stage_managed_inner_session_files(
    workflow: RsiDefaultWorkflow,
    target_inner_session: str,
    *,
    candidate_id: str | None = None,
    inner_task_file: str | None = None,
    inner_task_submission: TaskSubmissionInput = None,
    submission_file: SubmissionFileInput = None,
    fallback_harness: str | None = None,
    fallback_model: str | None = None,
    fallback_effort: ReasoningEffort | None = None,
    target_workflow_spec: str | None = None,
    register_managed: bool = True,
) -> dict[str, object]:
    """Pre-stage `<inner>` (`parent_outer_session.json`, optional pre-seeded `revision_1.json`, `operator_intent.md`)."""
    outer_rev = workflow.task.current_task
    if outer_rev is None:
        raise ToolError("No active outer `TaskRevision` exists yet.")
    inner_dir, _ = await validate_non_recursive_inner_session(
        workflow,
        target_inner_session,
        require_existing_record=False,
    )
    if inner_dir.resolve() in workflow.reference_session_directories():
        raise ToolError(
            f"`{target_inner_session}` is a read-only `--reference` session; choose a fresh managed inner session name."
        )
    record_file = runtime_directory(inner_dir) / WorkflowConfig.SESSION_RECORD_NAME
    if record_file.is_file():
        raise ToolError(
            f"Inner session `{inner_dir.name}` already has `runtime/workflow.json`; use `attach_inner_session` for an already-launched session or choose a new session name."
        )

    explicit_inner_file: Path | None = None
    if inner_task_file and inner_task_file.strip():
        raw_inner_task = safe_expanduser(inner_task_file.strip())
        if raw_inner_task is None:
            raise ToolError(f"`inner_task_file` does not exist on disk: {inner_task_file}")
        resolved_inner_task = (
            raw_inner_task.resolve()
            if raw_inner_task.is_absolute()
            else (workflow.session_directory / raw_inner_task).resolve()
        )
        if not resolved_inner_task.is_file():
            alt_cwd = (workflow.working_directory / raw_inner_task).resolve()
            if alt_cwd.is_file():
                resolved_inner_task = alt_cwd
            else:
                raise ToolError(f"`inner_task_file` does not exist on disk: {resolved_inner_task}")
        explicit_inner_file = resolved_inner_task

    has_explicit_submission = inner_task_submission is not None or bool(
        submission_file and submission_file.strip()
    )
    detected_inner_file = (
        explicit_inner_file
        if explicit_inner_file is not None
        else (None if has_explicit_submission else detect_distinct_inner_task_file(workflow))
    )

    inner_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    pointer_path = write_parent_outer_session_pointer(
        inner_dir,
        workflow.session_directory,
    )
    with suppress(OSError, ValueError):
        await asyncio.to_thread(
            seed_child_session_oauth_profiles,
            workflow.session_directory,
            inner_dir,
            fallback_specs=workflow.config.account_profiles,
            default_harness=workflow.config.harness_or_default,
        )

    outer_policy = workflow.effective_exploration_policy()
    explicit_outer_kb = workflow.explicit_outer_knowledge_curation_interval()
    inner_rev_path: str | None = None
    if has_explicit_submission:
        raw_base_sub = resolve_coordinator_task_submission(
            inner_task_submission,
            submission_file,
            session_directory=workflow.session_directory,
        )
        base_sub, _ = await validate_and_snapshot_inner_submission(
            workflow,
            raw_base_sub,
            target_workflow_spec=target_workflow_spec,
            inner_dir=inner_dir,
        )
        explicit_cadence = set(
            base_sub.constraints.model_fields_set & set(CADENCE_CONSTRAINT_FIELDS)
        )
        inherited_cadence: dict[str, object] = {
            field_name: (
                explicit_outer_kb
                if field_name == "knowledge_curation_interval"
                else getattr(outer_policy, field_name)
            )
            for field_name in CADENCE_CONSTRAINT_FIELDS
            if field_name not in explicit_cadence
        }
        delegated_constraints = base_sub.constraints.model_copy(
            update={
                **inherited_cadence,
                "cost_budget": None,
                "token_budget": None,
                "time_budget": None,
                "harness_budgets": {},
            }
        )
        prepared_sub = base_sub.model_copy(update={"constraints": delegated_constraints})
        if explicit_inner_file is not None:
            inner_source_task = runtime_directory(inner_dir) / "task" / "source_task.md"
            try:
                raw_inner_task_text = explicit_inner_file.read_text(
                    encoding="utf-8", errors="replace"
                )
                inner_source_task.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                write_private_text(inner_source_task, raw_inner_task_text)
            except (OSError, UnicodeDecodeError) as error:
                logger.warning(
                    "Could not snapshot explicit inner task file {} to {}: {}",
                    explicit_inner_file,
                    inner_source_task,
                    error,
                )
        inner_task = Task(inner_dir, auto_start_clock=False)
        inner_rev = inner_task.publish_task(prepared_sub)
        inner_rev_path = str(inner_rev.revision_file_path)
        record_task_submission_intent(
            inner_dir,
            None,
            inner_rev,
            task_file=explicit_inner_file,
        )
        if prepared_sub.reference_benchmarks:
            with suppress(OSError):
                write_discovered_landmarks(inner_dir, prepared_sub.reference_benchmarks)
    elif detected_inner_file is None:
        outer_sub = outer_rev.task_submission
        outer_roles = outer_sub.agent_team.roles
        resolved_harness = canonical_harness_name(
            fallback_harness or workflow.config.harness or workflow.default_agent_config.harness
        )
        raw_fallback = next((list(allocs) for allocs in outer_roles.values() if allocs), None)
        resolved_fallback_model = (
            fallback_model
            or workflow.config.entry_model
            or default_harness_allocation_model(
                resolved_harness,
                session_directory=workflow.session_directory,
            )
        )
        fallback_alloc = (
            [
                alloc.model_copy(update={"specialty": "", "skills": (), "knowledge": ()})
                for alloc in raw_fallback
            ]
            if raw_fallback
            else [
                AgentAllocation(
                    harness=resolved_harness,
                    model=resolved_fallback_model,
                    effort=(
                        fallback_effort
                        or workflow.config.entry_effort
                        or default_effort_for_harness_model(
                            resolved_harness,
                            resolved_fallback_model,
                            session_directory=workflow.session_directory,
                        )
                    ),
                    quota=1,
                )
            ]
        )
        staged_roles: dict[str, list[AgentAllocation]] = {}
        for role_name, raw_allocs in workflow.checkpoint.staged_inner_roles.items():
            with suppress(ValidationError):
                parsed_allocs = [AgentAllocation.model_validate(a) for a in raw_allocs]
                if parsed_allocs:
                    staged_roles[role_name] = parsed_allocs

        def _strip_outer_workflow_mounts(
            role_name: str,
            allocs: Sequence[AgentAllocation],
        ) -> list[AgentAllocation]:
            if role_name in ("Checker", "Watchdog", "Knowledge"):
                return [
                    a.model_copy(update={"specialty": "", "skills": (), "knowledge": ()})
                    for a in allocs
                ]
            return [
                a.model_copy(
                    update={
                        "knowledge": tuple(
                            k
                            for k in a.knowledge
                            if (norm := str(k).strip().strip("/")) != "workflows"
                            and not norm.startswith("workflows/")
                        )
                    }
                )
                for a in allocs
            ]

        inner_roles: dict[str, list[AgentAllocation]] = (
            dict(staged_roles)
            if staged_roles
            else {
                role_name: _strip_outer_workflow_mounts(role_name, outer_roles[role_name])
                for role_name in ("Explorer", "Experimenter", "Checker", "Watchdog", "Knowledge")
                if role_name != "Watchdog" and outer_roles.get(role_name)
            }
        )
        if "Explorer" not in inner_roles:
            inner_roles["Explorer"] = [alloc.model_copy() for alloc in fallback_alloc]
        if "Checker" not in inner_roles:
            outer_checkers = outer_roles.get("Checker")
            if outer_checkers:
                has_active_outer = any(a.quota != 0 for a in outer_checkers)
                inner_roles["Checker"] = [
                    alloc.model_copy(
                        update={
                            "quota": (
                                alloc.quota
                                if (has_active_outer or idx > 0)
                                else 1
                            ),
                            "specialty": "",
                            "skills": (),
                            "knowledge": (),
                        }
                    )
                    for idx, alloc in enumerate(outer_checkers)
                ]
            else:
                inner_roles["Checker"] = [
                    alloc.model_copy(
                        update={
                            "quota": 1,
                            "specialty": "",
                            "skills": (),
                            "knowledge": (),
                        }
                    )
                    for alloc in fallback_alloc[:1]
                ]
        if (
            "Experimenter" not in inner_roles
            and outer_sub.constraints.resources.experiment_resources.units
        ):
            inner_roles["Experimenter"] = [
                alloc.model_copy(update={"quota": 1}) for alloc in fallback_alloc[:1]
            ]
        if "Watchdog" not in inner_roles:
            inner_roles["Watchdog"] = [
                alloc.model_copy(update={"quota": 1}) for alloc in fallback_alloc[:1]
            ]
        raw_base_sub = outer_sub.model_copy(
            update={
                "agent_team": AgentTeam(
                    roles=inner_roles,
                    team_comments=list(outer_sub.agent_team.team_comments),
                    auto_compact_tokens=outer_sub.agent_team.auto_compact_tokens,
                    watchdog_interval_seconds=outer_sub.agent_team.watchdog_interval_seconds,
                    elastic_slots=outer_sub.agent_team.elastic_slots,
                ),
            }
        )
        base_sub, _ = await validate_and_snapshot_inner_submission(
            workflow,
            raw_base_sub,
            target_workflow_spec=target_workflow_spec,
            inner_dir=inner_dir,
        )
        inherited_cadence = {
            field_name: (
                explicit_outer_kb
                if field_name == "knowledge_curation_interval"
                else getattr(outer_policy, field_name)
            )
            for field_name in CADENCE_CONSTRAINT_FIELDS
        }
        delegated_constraints = base_sub.constraints.model_copy(
            update={
                **inherited_cadence,
                "cost_budget": None,
                "token_budget": None,
                "time_budget": None,
                "harness_budgets": {},
            }
        )
        prepared_sub = base_sub.model_copy(update={"constraints": delegated_constraints})
        inner_task = Task(inner_dir, auto_start_clock=False)
        inner_rev = inner_task.publish_task(prepared_sub)
        inner_rev_path = str(inner_rev.revision_file_path)
        record_task_submission_intent(
            inner_dir,
            None,
            inner_rev,
            task_file=workflow.config.task,
        )
        if prepared_sub.reference_benchmarks:
            with suppress(OSError):
                write_discovered_landmarks(inner_dir, prepared_sub.reference_benchmarks)
    else:
        await asyncio.to_thread(
            _snapshot_outer_mounts_for_inner_parse_task_sync,
            workflow,
            inner_dir,
        )

    cleaned_ref = target_inner_session.strip()
    if register_managed:
        workflow.register_managed_inner_session(cleaned_ref, make_active=True)
        effective_cid = (candidate_id or "").strip().lstrip("#")
        if effective_cid:
            workflow.record_candidate_inner_session(
                effective_cid,
                cleaned_ref,
                register_managed=True,
            )
    sync_outer_operator_intent_to_inner(workflow, inner_dir)
    workflow.save_checkpoint()
    return {
        "prepared_inner_session": inner_dir.name,
        "session_directory": str(inner_dir),
        "parent_outer_session_file": str(pointer_path),
        "task_intake_mode": (
            "preseeded_revision" if inner_rev_path is not None else "inner_parse_task"
        ),
        "inner_task_file": str(detected_inner_file) if detected_inner_file is not None else None,
        "revision_file": inner_rev_path,
        "operator_intent_file": str(inner_dir / "shared" / "operator_intent.md"),
        "budget_owner": str(workflow.session_directory),
    }


async def validate_and_snapshot_inner_submission(
    workflow: RsiDefaultWorkflow,
    inner_submission: TaskSubmission,
    *,
    target_workflow_spec: str | None = None,
    inner_dir: Path | None = None,
) -> tuple[TaskSubmission, dict[str, list[AgentAllocation]]]:
    """Enforce quota scrubbing, pricing, backend readiness, and skill/knowledge snapshots on `inner_submission`."""
    disk_auto_resume = (
        True
        if workflow.config.auto_resume_on_quota_reset
        else await asyncio.to_thread(quota_auto_resume_preference, workflow.session_directory)
    )
    raw_roles = {k: list(v) for k, v in inner_submission.agent_team.roles.items()}
    scrubbed_sub, scrubbed_roles = scrub_unauthorized_quota_switches(
        workflow,
        inner_submission,
        raw_roles,
        disk_auto_resume=disk_auto_resume,
    )
    scrubbed_roles = normalize_and_validate_team_allocations(
        workflow,
        scrubbed_roles,
        error_prefix="Inner task declaration was not accepted",
    )
    scrubbed_sub = scrubbed_sub.model_copy(
        update={"agent_team": scrubbed_sub.agent_team.model_copy(update={"roles": scrubbed_roles})}
    )

    outer_rev = workflow.task.current_task
    has_cost_budget = bool(
        (outer_rev is not None and outer_rev.task_submission.constraints.cost_budget is not None)
        or scrubbed_sub.constraints.cost_budget is not None
    )
    if has_cost_budget:
        usage_summary = workflow.cached_usage_summary or await asyncio.to_thread(
            workflow.collect_usage
        )
        if unpriced := find_unpriced_budget_models(workflow, scrubbed_roles, usage_summary):
            models_text = ", ".join(repr(name) for name in unpriced)
            raise ToolError(
                "Inner task declaration was not accepted: constraints.cost_budget requires USD "
                f"pricing for every active inner model, but no rate was found for {models_text}. "
                f"Configure per-1M-token USD rates in {user_pricing_path()} or use "
                "constraints.token_budget instead."
            )

    if problem := await check_team_backends_ready(workflow, scrubbed_roles):
        raise ToolError(f"Inner task declaration was not accepted: {problem}")

    await asyncio.to_thread(
        _snapshot_inner_skills_and_knowledge_sync,
        workflow,
        scrubbed_sub=scrubbed_sub,
        scrubbed_roles=scrubbed_roles,
        target_workflow_spec=target_workflow_spec,
        inner_dir=inner_dir,
    )
    return scrubbed_sub, scrubbed_roles


# ------------------------------------------------------------------
# Private bootstrap & mount-snapshot helpers
# ------------------------------------------------------------------


def _should_auto_bootstrap_managed_inner(workflow: RsiDefaultWorkflow) -> bool:
    """Return `True` when `rsi-default` should deterministically seed `#0` and launch `<inner>` at 0 tokens."""
    if (
        not workflow.exploration_pool.is_empty()
        or workflow.checkpoint.active_inner_session
        or workflow.checkpoint.managed_inner_sessions
        or workflow.checkpoint.pending_closeout_due
    ):
        return False
    if workflow.checkpoint.auto_launch_inner_session is False:
        return False
    if workflow.task.current_task is None:
        return False
    if workflow.checkpoint.auto_launch_inner_session is True:
        return True
    if (
        workflow.checkpoint.staged_inner_workflow
        or workflow.checkpoint.staged_inner_roles
        or workflow.checkpoint.staged_inner_task_file
    ):
        return True
    return not bool(workflow.reference_sessions)


_MAX_INNER_SESSION_NAME_LENGTH = 64


def _format_bounded_inner_session_name(outer_name: str, suffix_num: int | None = None) -> str:
    """Format an inner session name strictly within the 64-char ASCII terminal name contract."""
    tail = "-inner" if suffix_num is None else f"-inner-{suffix_num}"
    sanitized_outer = "".join(
        ch if (ch.isascii() and (ch.isalnum() or ch in "._-")) else "-" for ch in outer_name
    ).strip(".-") or "session"
    direct = f"{sanitized_outer}{tail}"
    if len(direct.encode("utf-8")) <= _MAX_INNER_SESSION_NAME_LENGTH and is_valid_terminal_session_name(
        direct
    ):
        return direct
    digest = hashlib.sha256(outer_name.encode("utf-8")).hexdigest()[:8]
    hash_tail = f"-{digest}{tail}"
    max_stem_len = max(1, _MAX_INNER_SESSION_NAME_LENGTH - len(hash_tail))
    trimmed_stem = sanitized_outer[:max_stem_len].rstrip(".-") or "s"
    candidate = f"{trimmed_stem}{hash_tail}"
    if is_valid_terminal_session_name(candidate):
        return candidate
    return f"s-{digest}{tail}"[:_MAX_INNER_SESSION_NAME_LENGTH]


def _allocate_unused_inner_session_name(workflow: RsiDefaultWorkflow) -> str:
    """Choose an unused `<=64`-char `<outer_session>-inner` name under `output_root` and `sessions.sqlite3`."""
    output_root = workflow.session_directory.parent.resolve()
    outer_name = workflow.session_directory.name
    bound_names: set[str] = set()
    with suppress(OSError, sqlite3.Error):
        bound_names = set(read_session_bindings())
    candidate = _format_bounded_inner_session_name(outer_name)
    suffix = 2
    while (output_root / candidate).exists() or candidate in bound_names:
        candidate = _format_bounded_inner_session_name(outer_name, suffix)
        suffix += 1
    return candidate


def _inspect_inner_bootstrap_record_state(inner_dir: Path) -> Literal["pending", "live", "failed"]:
    """Inspect `<inner>/runtime/workflow.json` during 0-token detached bootstrap startup."""
    record = read_workflow_session(inner_dir)
    if not isinstance(record, Mapping):
        return "pending"
    state = str(record.get("state") or "").strip().lower()
    if state == WorkflowState.RUNNING.value or bool(record.get("standby_live")):
        return "live"
    if state in (
        WorkflowState.STOPPED.value,
        WorkflowState.INTERRUPTED.value,
        WorkflowState.COMPLETED.value,
        "failed",
    ):
        return "failed"
    return "pending"


_DETACHED_LAUNCHER_REAPERS: set[asyncio.Task[None]] = set()


async def _close_exited_bootstrap_launcher(proc: asyncio.subprocess.Process) -> None:
    """Close `proc`'s asyncio pipe transport and finish reaping once `proc` has actually exited."""
    with suppress(TimeoutError, OSError, ProcessLookupError):
        await asyncio.wait_for(proc.wait(), timeout=0.5)
    close_asyncio_subprocess_transport(proc)
    if proc.returncode is None:
        with suppress(TimeoutError, OSError, ProcessLookupError):
            await asyncio.wait_for(proc.wait(), timeout=0.5)


def _schedule_exited_launcher_reaper(proc: asyncio.subprocess.Process) -> None:
    """Reap a still-running `launch_ok` launcher CLI in the background without sending `SIGKILL`."""

    async def _wait_and_close() -> None:
        if await wait_for_leader_exit(proc, timeout=60.0):
            await _close_exited_bootstrap_launcher(proc)

    task = asyncio.create_task(_wait_and_close())
    _DETACHED_LAUNCHER_REAPERS.add(task)
    task.add_done_callback(_DETACHED_LAUNCHER_REAPERS.discard)


async def _reap_bootstrap_subprocess(
    proc: asyncio.subprocess.Process | None,
) -> tuple[str, str]:
    """Terminate/wait an unfinished detached launcher child and return `(stdout_tail, stderr_tail)`."""
    if proc is None:
        return ("", "")
    try:
        await terminate_process_tree(
            proc,
            timeout=1.5,
            assume_pgrp_leader=(os.name != "nt"),
            close_transport=False,
        )
        captured: list[str] = []
        for stream in (proc.stdout, proc.stderr):
            text = ""
            if stream is not None:
                with suppress(Exception):
                    raw = await asyncio.wait_for(stream.read(), timeout=0.5)
                    if raw:
                        text = raw.decode("utf-8", errors="replace").strip()[-1200:]
            captured.append(text)
        return (captured[0], captured[1])
    finally:
        close_asyncio_subprocess_transport(proc)


async def _rollback_failed_inner_bootstrap(
    workflow: RsiDefaultWorkflow,
    *,
    inner_name: str,
    inner_dir: Path,
    ws0_dir: Path | None,
) -> None:
    """Clean half-started terminal/storage bindings, `<inner>`, and unlaunched `#0` on bootstrap failure."""
    output_root = workflow.session_directory.parent.resolve()
    terminal_session: dict[str, object] | None = None
    with suppress(ImportError, OSError, subprocess.SubprocessError, ValueError, RuntimeError):
        terminal_session = await find_terminal_session(inner_name)
    with suppress(ImportError, OSError, subprocess.SubprocessError, ValueError, RuntimeError):
        await stop_workflow_and_terminal(
            inner_name,
            output_root,
            terminal_session,
            best_effort=True,
            allow_relocated_record=True,
        )
    if terminal_session is not None:
        with suppress(ImportError, OSError, subprocess.SubprocessError, ValueError, RuntimeError):
            await run_terminal(["session", "delete", "--", inner_name], capture_output=True)
    with suppress(OSError, sqlite3.Error, ValueError, RuntimeError):
        unbind_session_storage(inner_name, output_root)

    if workflow.checkpoint.active_inner_session == inner_name:
        workflow.checkpoint.active_inner_session = None
    while inner_name in workflow.checkpoint.managed_inner_sessions:
        workflow.checkpoint.managed_inner_sessions.remove(inner_name)
    for cid, sess_list in list(workflow.checkpoint.candidate_inner_sessions.items()):
        while inner_name in sess_list:
            sess_list.remove(inner_name)
        if not sess_list:
            workflow.checkpoint.candidate_inner_sessions.pop(cid, None)

    if inner_dir.is_dir():
        with suppress(OSError):
            remove_directory_tree(inner_dir, ignore_errors=True)

    baseline_ws = ws0_dir
    if baseline_ws is None:
        with suppress(FileNotFoundError):
            base_item = workflow.exploration_pool.get(BASELINE_ID)
            if base_item.code_workspace_path:
                baseline_ws = Path(base_item.code_workspace_path).resolve()
    if (
        workflow.exploration_pool.remove_unsettled_baseline(allow_settled_bootstrap=True)
        and baseline_ws is not None
        and baseline_ws.is_dir()
    ):
        with suppress(OSError):
            remove_directory_tree(baseline_ws, ignore_errors=True)
    workflow.save_checkpoint()


async def _bootstrap_managed_inner_session_zero_token_locked(
    workflow: RsiDefaultWorkflow,
) -> bool:
    """Execute zero-token `#0` seeding and detached inner launch while `inner_bootstrap_in_progress` is active."""
    harness = canonical_harness_name(
        workflow.config.harness or workflow.default_agent_config.harness
    )
    entry_model = workflow.config.entry_model
    entry_effort = workflow.config.entry_effort
    try:
        runtime_cls = get_agent_runtime_class(harness)
        if not await runtime_cls.can_open_standby(
            model=entry_model,
            session_dir=workflow.session_directory,
        ):
            return False
    except Exception:
        return False

    source_workflow = (
        workflow.checkpoint.staged_inner_workflow
        or resolve_bootstrap_inner_workflow_target(workflow)
    )
    inner_name = _allocate_unused_inner_session_name(workflow)
    output_root = workflow.session_directory.parent.resolve()
    inner_dir = (output_root / inner_name).resolve()
    ws0_dir: Path | None = None

    try:
        seeded = await seed_baseline_workflow_candidate(
            workflow,
            source_workflow=source_workflow,
            actor_name="host-bootstrap",
            actor_model=entry_model,
        )
        ws0_dir = Path(str(seeded["workspace_path"])).resolve()
        staged = await stage_managed_inner_session_files(
            workflow,
            inner_name,
            candidate_id=BASELINE_ID,
            inner_task_file=workflow.checkpoint.staged_inner_task_file,
            fallback_harness=harness,
            fallback_model=entry_model,
            fallback_effort=entry_effort,
            target_workflow_spec=source_workflow,
            register_managed=False,
        )
    except Exception as error:
        logger.warning(
            "Zero-token outer RSI pre-staging fell back to BOOTSTRAP_BASELINE on {}: {}",
            workflow.session_directory.name,
            error,
        )
        await _rollback_failed_inner_bootstrap(
            workflow,
            inner_name=inner_name,
            inner_dir=inner_dir,
            ws0_dir=ws0_dir,
        )
        return False

    cmd: list[str] = [
        sys.executable,
        "-m",
        "forersi",
        "run",
        "--detach",
        "--session",
        inner_name,
        "--workflow",
        str(ws0_dir),
        "--output-dir",
        str(output_root),
        "--cache-dir",
        str(workflow.cache_directory.resolve()),
        "--harness",
        harness,
    ]
    if entry_model:
        cmd.extend(["--model", entry_model])
    if entry_effort:
        cmd.extend(["--effort", str(entry_effort)])
    if workflow.config.elastic_slots:
        cmd.append("--elastic-slots")
    if workflow.config.auto_resume_on_quota_reset or effective_quota_auto_resume_enabled(
        workflow.session_directory
    ):
        cmd.append("--auto-resume-on-quota-reset")

    distinct_inner_task = staged.get("inner_task_file")
    if isinstance(distinct_inner_task, str) and Path(distinct_inner_task).is_file():
        cmd.extend(["--task", distinct_inner_task])
    elif workflow.config.task is not None and workflow.config.task.is_file():
        cmd.extend(["--task", str(workflow.config.task.resolve())])

    for skill in workflow.session_skills:
        cmd.extend(["--skill", str(skill.directory)])
    for kb in workflow.session_knowledge:
        if kb.slug != "workflows" and kb.name != "workflows":
            cmd.extend(["--knowledge", str(kb.directory)])
    for profile_spec in export_session_account_profile_specs(
        workflow.session_directory,
        fallback_specs=workflow.config.account_profiles,
    ):
        cmd.extend(["--account-profile", profile_spec])
    for ref in workflow.reference_sessions:
        rec = read_workflow_session(ref.directory)
        if infer_saved_workflow_name(ref.directory, rec) != workflow.workflow_name:
            cmd.extend(["--reference", str(ref.directory.resolve())])

    launch_ok = False
    proc: asyncio.subprocess.Process | None = None
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(workflow.working_directory),
            env=detached_recovery_process_env(),
            stdin=subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=(os.name != "nt"),
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        deadline = monotonic() + HOST_STARTUP_TIMEOUT_SECONDS
        while monotonic() < deadline:
            if (
                workflow.shutting_down
                or workflow.stop_requested.is_set()
                or workflow.task.should_stop
            ):
                break
            rec_state = _inspect_inner_bootstrap_record_state(inner_dir)
            if rec_state == "live":
                launch_ok = True
                break
            if rec_state == "failed":
                break
            if proc.returncode is not None:
                break
            try:
                await asyncio.wait_for(proc.wait(), timeout=0.2)
                break
            except TimeoutError:
                pass
        if not launch_ok and _inspect_inner_bootstrap_record_state(inner_dir) == "live":
            launch_ok = True
        if launch_ok and proc is not None:
            # Confirm the launcher CLI itself exited before closing its asyncio transport:
            # calling `transport.close()` on a live child triggers `SIGKILL`, while skipping it
            # after leader exit leaks pipe FDs if the detached host inherited stdout/stderr.
            if await wait_for_leader_exit(proc, timeout=2.0):
                await _close_exited_bootstrap_launcher(proc)
            else:
                _schedule_exited_launcher_reaper(proc)
    except Exception as error:
        logger.warning(
            "Zero-token detached inner session launch failed on {} ({}); falling back to Supervisor bootstrap.",
            workflow.session_directory.name,
            error,
        )
    finally:
        if not launch_ok:
            out_tail, err_tail = await _reap_bootstrap_subprocess(proc)
            if err_tail or out_tail or (proc is not None and proc.returncode not in (None, 0)):
                detail = err_tail or out_tail or f"exit status {proc.returncode if proc else '?'}"
                logger.warning(
                    "Zero-token detached inner session {!r} failed to become live (rc={}): {}",
                    inner_name,
                    proc.returncode if proc is not None else None,
                    detail,
                )

    if not launch_ok:
        await _rollback_failed_inner_bootstrap(
            workflow,
            inner_name=inner_name,
            inner_dir=inner_dir,
            ws0_dir=ws0_dir,
        )
        return False

    workflow.register_managed_inner_session(inner_name, make_active=True)
    workflow.record_candidate_inner_session(BASELINE_ID, inner_name, register_managed=True)
    sync_outer_operator_intent_to_inner(workflow, inner_dir)
    workflow.checkpoint.last_reviewed_graduation_bytes = read_inner_graduation_bytes(inner_dir)
    workflow.save_checkpoint()
    workflow.publish_agent_states()
    await sync_workflow_sidebar_panes(workflow)
    return True


def _resolve_target_inner_workflow_defaults(
    workflow: RsiDefaultWorkflow,
    target_workflow_spec: str | None = None,
) -> tuple[tuple[str | Path, ...], tuple[str | Path, ...]]:
    """Return declared `(skills, knowledge)` from the target inner Task-layer workflow class."""
    candidates: list[str] = []
    if target_workflow_spec and target_workflow_spec.strip():
        candidates.append(target_workflow_spec.strip())
    if (base_ws := workflow.baseline_workspace_path()) is not None:
        candidates.append(str(base_ws))
    if workflow.checkpoint.staged_inner_workflow:
        candidates.append(workflow.checkpoint.staged_inner_workflow)
    outer_rev = workflow.task.current_task
    task_txt = (
        "\n".join([outer_rev.task_submission.goal, *outer_rev.task_submission.task_comments])
        if outer_rev is not None
        else ""
    )
    inferred = workflow.resolve_coupled_inner_workflow_spec(task_text=task_txt)
    if inferred:
        candidates.append(inferred)

    for raw_spec in candidates:
        with suppress(Exception):
            spec_path = safe_expanduser(raw_spec)
            loaded_cls = (
                load_workflow_class_from_directory(spec_path.resolve())
                if spec_path is not None and spec_path.is_dir()
                else load_workflow_class(raw_spec)
            )
            if loaded_cls.workflow_name != workflow.workflow_name:
                return tuple(loaded_cls.skills), tuple(loaded_cls.knowledge)
    return (), ("general",)


def _snapshot_inner_skills_and_knowledge_sync(
    workflow: RsiDefaultWorkflow,
    *,
    scrubbed_sub: TaskSubmission,
    scrubbed_roles: Mapping[str, Sequence[AgentAllocation]],
    target_workflow_spec: str | None,
    inner_dir: Path | None,
) -> None:
    """Resolve and optionally snapshot inner skills and knowledge packages on a worker thread."""
    from forersi.workflow_runtimes.knowledge.resolver import (
        ResolvedKnowledge,
        is_knowledge_package_dir,
        resolve_knowledge_specs,
        snapshot_session_knowledge,
    )
    from forersi.workflow_runtimes.knowledge.skills import (
        resolve_skill_specs,
        snapshot_session_skills,
    )

    cls_skills, cls_kbs = _resolve_target_inner_workflow_defaults(workflow, target_workflow_spec)
    skill_specs: list[str | Path] = [
        *cls_skills,
        *(s.directory for s in workflow.session_skills),
        *(
            cleaned
            for allocs in scrubbed_roles.values()
            for alloc in allocs
            for raw_skill in alloc.skills
            if raw_skill and (cleaned := raw_skill.strip())
        ),
    ]
    if skill_specs:
        try:
            resolved_skills = resolve_skill_specs(
                list(dict.fromkeys(skill_specs)),
                working_directory=workflow.working_directory,
            )
        except ValueError as error:
            raise ToolError(f"Inner task declaration was not accepted: {error}") from error
        if inner_dir is not None and resolved_skills:
            snapshot_session_skills(inner_dir, resolved_skills, additive=True)

    forwarded_outer_kbs = [
        ResolvedKnowledge(
            slug=kb.slug,
            name=kb.name,
            description=kb.description,
            entry_count=kb.entry_count,
            source_directory=kb.directory,
            origin=kb.origin,
            local_overlay_files=kb.local_overlay_files,
            shadowed_cards=kb.shadowed_cards,
        )
        for kb in workflow.session_knowledge
        if kb.slug != "workflows"
        and kb.name != "workflows"
        and is_knowledge_package_dir(kb.directory)
    ]
    kb_specs: list[str | Path] = [
        *cls_kbs,
        *(
            cleaned
            for raw_kb in scrubbed_sub.extra_knowledge
            if raw_kb and (cleaned := raw_kb.strip())
        ),
        *(
            cleaned
            for allocs in scrubbed_roles.values()
            for alloc in allocs
            for raw_kb in alloc.knowledge
            if raw_kb and (cleaned := raw_kb.strip())
        ),
    ]
    resolved_kbs: list[ResolvedKnowledge] = list(forwarded_outer_kbs)
    if kb_specs:
        try:
            newly_resolved = resolve_knowledge_specs(
                list(dict.fromkeys(kb_specs)),
                working_directory=workflow.working_directory,
            )
        except ValueError as error:
            raise ToolError(f"Inner task declaration was not accepted: {error}") from error
        seen_slugs = {item.slug for item in resolved_kbs}
        for item in newly_resolved:
            if item.slug not in seen_slugs:
                seen_slugs.add(item.slug)
                resolved_kbs.append(item)
    if inner_dir is not None and resolved_kbs:
        snapshot_session_knowledge(inner_dir, resolved_kbs, additive=True)


def _snapshot_outer_mounts_for_inner_parse_task_sync(
    workflow: RsiDefaultWorkflow,
    inner_dir: Path,
) -> None:
    """Snapshot outer CLI-mounted skills and non-`workflows` knowledge into `inner_dir`."""
    if workflow.session_skills:
        from forersi.workflow_runtimes.knowledge.skills import (
            resolve_skill_specs,
            snapshot_session_skills,
        )

        with suppress(OSError, ValueError):
            resolved_outer_skills = resolve_skill_specs(
                [s.directory for s in workflow.session_skills],
                working_directory=workflow.working_directory,
            )
            if resolved_outer_skills:
                snapshot_session_skills(inner_dir, resolved_outer_skills, additive=True)
    extra_outer_kbs = [
        kb for kb in workflow.session_knowledge if kb.slug != "workflows" and kb.name != "workflows"
    ]
    if extra_outer_kbs:
        from forersi.workflow_runtimes.knowledge.resolver import (
            ResolvedKnowledge,
            is_knowledge_package_dir,
            snapshot_session_knowledge,
        )

        with suppress(OSError, ValueError):
            forwarded_outer_kbs = [
                ResolvedKnowledge(
                    slug=kb.slug,
                    name=kb.name,
                    description=kb.description,
                    entry_count=kb.entry_count,
                    source_directory=kb.directory,
                    origin=kb.origin,
                    local_overlay_files=kb.local_overlay_files,
                    shadowed_cards=kb.shadowed_cards,
                )
                for kb in extra_outer_kbs
                if is_knowledge_package_dir(kb.directory)
            ]
            if forwarded_outer_kbs:
                snapshot_session_knowledge(inner_dir, forwarded_outer_kbs, additive=True)
