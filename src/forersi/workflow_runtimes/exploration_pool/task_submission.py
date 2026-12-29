# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Coordinator `TaskSubmission` boundary parsing, quota-switch scrubbing, and atomic commit pipeline.

Enforces entry-boundary validation and physical safeguards before any task revision enters
`Task` and `AgentScheduler`:

    MCP args (`task_submission` | `submission_file`)
        --> resolve_coordinator_task_submission (UTF-8 JSON file or inline Pydantic validation)
        --> scrub_unauthorized_quota_switches (keep `elastic_slots` / `auto_resume` off unless user-authorized)
        --> normalize_and_validate_team_allocations (canonical `(harness, model, effort)` tuples)
        --> pricing check + coupled inner RSI budget isolation (clear inner caps on all revisions; inherit outer cadence on r1)
        --> backend auth readiness + dynamic session skill/knowledge snapshotting
        --> atomic `role_quota_update` + `Task.publish_task` + `operator_intent.md` & register sync
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

from loguru import logger
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field, ValidationError

from forersi.agent_runtimes import canonical_harness_name
from forersi.agent_runtimes.authentication import normalize_and_validate_harness_model_effort
from forersi.config import WorkflowConfig, user_pricing_path
from forersi.utils.paths import safe_expanduser
from forersi.workflow_runtimes.exploration_pool.coordinator_loop import (
    CoordinatorStep,
    write_coordinator_register,
)
from forersi.workflow_runtimes.exploration_pool.operator_intent import (
    extract_operator_raw_texts,
    record_task_submission_intent,
)
from forersi.workflow_runtimes.exploration_pool.task import (
    TaskRevision,
    TaskSubmission,
    check_team_backends_ready,
    find_unpriced_budget_models,
    read_task_budgets,
    write_discovered_landmarks,
)
from forersi.workflow_runtimes.exploration_pool.task_state import (
    CADENCE_CONSTRAINT_FIELDS,
    CADENCE_DEFAULT_VALUES,
    read_latest_task_revision_with_number,
    resolve_exploration_cadence_policy,
)
from forersi.workflow_runtimes.monitoring.budget_pacing import read_parent_outer_session_dir
from forersi.workflow_runtimes.runtime.agent_scheduler import AgentAllocation
from forersi.workflow_runtimes.runtime.session_records import update_session_record_fields

if TYPE_CHECKING:
    from forersi.workflow_runtimes.exploration_pool.task_pool_workflow import TaskPoolWorkflow

__all__ = [
    "SubmissionFileInput",
    "TaskSubmissionInput",
    "commit_coordinator_task_submission",
    "normalize_and_validate_team_allocations",
    "resolve_coordinator_task_submission",
    "scrub_unauthorized_quota_switches",
    "sync_live_session_record_flags",
]

TaskSubmissionInput = Annotated[
    TaskSubmission | None,
    Field(
        description=(
            "Inline `TaskSubmission` payload (omit or leave null when passing `submission_file`)."
        )
    ),
]
SubmissionFileInput = Annotated[
    str | None,
    Field(
        description=(
            "Path (relative to the session directory or absolute) to a UTF-8 JSON file containing "
            "the `TaskSubmission` object. Recommended for detailed, CJK, or shell-quoted task specs "
            "(especially on `agy`) so large nested payloads are never dropped in transit."
        )
    ),
]

_ELASTIC_SLOTS_USER_TOKENS: tuple[str, ...] = (
    "elastic_slots",
    "elastic-slots",
    "elastic slots",
    "弹性槽",
    "弹性并发",
    "弹性扩容",
)
_AUTO_RESUME_USER_TOKENS: tuple[str, ...] = (
    "auto_resume_on_quota_reset",
    "auto-resume-on-quota-reset",
    "auto_resume",
    "auto-resume",
    "自动续跑",
    "额度重置自动恢复",
    "配额重置自动恢复",
)


def resolve_coordinator_task_submission(
    task_submission: TaskSubmission | None,
    submission_file: str | None,
    *,
    session_directory: Path,
) -> TaskSubmission:
    """Resolve `TaskSubmission` from inline MCP args or a UTF-8 JSON file on disk."""
    clean_file = submission_file.strip() if submission_file else ""
    if task_submission is not None and clean_file:
        raise ToolError("Pass either `task_submission` or `submission_file`, not both.")
    if task_submission is not None:
        return task_submission
    if not clean_file:
        suggested_path = (
            session_directory / WorkflowConfig.RUNTIME_DIR_NAME / "task" / "submission.json"
        ).resolve()
        raise ToolError(
            "Provide either `task_submission` or `submission_file`. If an inline "
            "`task_submission` arrived as `null`, the harness dropped a large or deeply "
            "quoted payload during tool-call serialization: write the JSON object via "
            f"`write_file` to `{suggested_path}` and call `submit_task(submission_file=...)`."
        )
    candidate = safe_expanduser(clean_file)
    if candidate is None:
        raise ToolError(f"`submission_file` does not exist or is not a file: {clean_file}")
    resolved = (
        candidate.resolve()
        if candidate.is_absolute()
        else (session_directory / candidate).resolve()
    )
    if not resolved.is_file():
        raise ToolError(f"`submission_file` does not exist or is not a file: {resolved}")
    try:
        raw_text = resolved.read_text(encoding="utf-8")
        return TaskSubmission.model_validate_json(raw_text)
    except (OSError, UnicodeDecodeError, ValidationError) as error:
        raise ToolError(f"Invalid task submission in `{resolved}`: {error}") from error


def scrub_unauthorized_quota_switches(
    workflow: TaskPoolWorkflow,
    task_submission: TaskSubmission,
    effective_roles: Mapping[str, list[AgentAllocation]],
    *,
    disk_auto_resume: bool | None,
) -> tuple[TaskSubmission, dict[str, list[AgentAllocation]]]:
    """Keep default-off `elastic_slots` and `auto_resume_on_quota_reset` off unless user-authorized."""
    team = task_submission.agent_team
    has_model_elastic = team.elastic_slots is True or any(
        alloc.elastic_slots is True
        for allocs in (*team.roles.values(), *effective_roles.values())
        for alloc in allocs
    )
    has_model_auto_resume = (
        disk_auto_resume is not True
        and not workflow.config.auto_resume_on_quota_reset
        and task_submission.constraints.auto_resume_on_quota_reset is True
    )
    if not (not workflow.config.elastic_slots and has_model_elastic) and not has_model_auto_resume:
        return task_submission, {k: list(v) for k, v in effective_roles.items()}

    operator_text = extract_operator_raw_texts(workflow)
    cleaned_effective = {k: list(v) for k, v in effective_roles.items()}
    updated_sub = task_submission

    if (
        not workflow.config.elastic_slots
        and has_model_elastic
        and not any(tok in operator_text for tok in _ELASTIC_SLOTS_USER_TOKENS)
    ):
        scrubbed_team_roles = {
            rname: [
                alloc.model_copy(update={"elastic_slots": None})
                if alloc.elastic_slots is True
                else alloc
                for alloc in rallocs
            ]
            for rname, rallocs in team.roles.items()
        }
        cleaned_effective = {
            rname: [
                alloc.model_copy(update={"elastic_slots": None})
                if alloc.elastic_slots is True
                else alloc
                for alloc in rallocs
            ]
            for rname, rallocs in cleaned_effective.items()
        }
        updated_sub = updated_sub.model_copy(
            update={
                "agent_team": team.model_copy(
                    update={
                        "elastic_slots": None if team.elastic_slots is True else team.elastic_slots,
                        "roles": scrubbed_team_roles,
                    }
                )
            }
        )

    if has_model_auto_resume and not any(tok in operator_text for tok in _AUTO_RESUME_USER_TOKENS):
        updated_sub = updated_sub.model_copy(
            update={
                "constraints": updated_sub.constraints.model_copy(
                    update={"auto_resume_on_quota_reset": None}
                )
            }
        )
    return updated_sub, cleaned_effective


def normalize_and_validate_team_allocations(
    workflow: TaskPoolWorkflow,
    roles: Mapping[str, Sequence[AgentAllocation]],
    *,
    error_prefix: str = "Task declaration was not accepted",
) -> dict[str, list[AgentAllocation]]:
    """Canonicalize and validate every `(harness, model, effort)` tuple in `roles` before admission.

    Called by `commit_coordinator_task_submission` and Layer-2 inner submission validation so
    display names normalize into executable canonical slugs, standalone models never inherit
    unsupported `--effort`, and unrecognized models or invalid effort tiers fail cleanly in-turn
    with `ToolError` regardless of whether `cost_budget` is set.
    """
    allowed_entry_models = (workflow.config.entry_model,) if workflow.config.entry_model else ()
    normalized_roles: dict[str, list[AgentAllocation]] = {}
    for role_name, allocations in roles.items():
        cleaned_allocs: list[AgentAllocation] = []
        for alloc in allocations:
            norm_h = canonical_harness_name(alloc.harness or workflow.config.harness_or_default)
            try:
                norm_model, norm_effort = normalize_and_validate_harness_model_effort(
                    norm_h,
                    alloc.model,
                    alloc.effort,
                    default_effort=workflow.config.entry_effort,
                    allowed_models=allowed_entry_models,
                    session_directory=workflow.session_directory,
                )
            except ValueError as error:
                raise ToolError(f"{error_prefix}: role {role_name!r}: {error}") from error
            if norm_model != alloc.model or norm_effort != alloc.effort:
                cleaned_allocs.append(
                    alloc.model_copy(update={"model": norm_model, "effort": norm_effort})
                )
            else:
                cleaned_allocs.append(alloc)
        normalized_roles[role_name] = cleaned_allocs
    return normalized_roles


async def commit_coordinator_task_submission(
    workflow: TaskPoolWorkflow,
    task_submission: TaskSubmission,
    effective_roles: Mapping[str, list[AgentAllocation]],
    *,
    before_backend_check: Callable[[], None] | None = None,
) -> tuple[TaskRevision | None, TaskRevision]:
    """Validate model/effort pairs, pricing, custom pre-checks, and backend auth, then commit quotas.

    Called by `Coordinator.submit_task` handlers across Task, RSI, Maintain, and Sidecar layers.
    Enforces unauthorized quota-switch scrubbing, coupled outer/inner RSI budget isolation across
    every revision (clearing inner budgets on all revisions while inheriting outer cadence on r1),
    dynamic skill/knowledge snapshotting, atomic `AgentScheduler.role_quota_update` paired with
    `Task.publish_task`, and on-disk charter/register synchronization. Raises `ToolError` on
    validation or backend-readiness failures leaving existing quotas and task revisions untouched.
    """
    # Break import cycle with quota_recovery -> workflow_runtimes.
    from forersi.workflow_runtimes.handoffs.quota_recovery import quota_auto_resume_preference

    explicit_cadence_fields = set(
        task_submission.constraints.model_fields_set & set(CADENCE_CONSTRAINT_FIELDS)
    )
    if (prior_task := workflow.task.current_task) is not None:
        prior_constraints = prior_task.task_submission.constraints
        carried_cadence = {
            field_name: getattr(prior_constraints, field_name)
            for field_name in CADENCE_CONSTRAINT_FIELDS
            if field_name not in explicit_cadence_fields
        }
        if carried_cadence:
            task_submission = task_submission.model_copy(
                update={
                    "constraints": task_submission.constraints.model_copy(update=carried_cadence)
                }
            )

    disk_auto_resume = (
        quota_auto_resume_preference(workflow.session_directory)
        if workflow.task.current_task is None
        else (True if workflow.config.auto_resume_on_quota_reset else None)
    )
    task_submission, effective_roles = scrub_unauthorized_quota_switches(
        workflow,
        task_submission,
        effective_roles,
        disk_auto_resume=disk_auto_resume,
    )

    normalized_declared_roles = normalize_and_validate_team_allocations(
        workflow,
        task_submission.agent_team.roles,
    )
    effective_roles = normalize_and_validate_team_allocations(
        workflow,
        effective_roles,
    )
    task_submission = task_submission.model_copy(
        update={
            "agent_team": task_submission.agent_team.model_copy(
                update={"roles": normalized_declared_roles}
            )
        }
    )

    if workflow.task.current_task is None:
        if disk_auto_resume is not None:
            workflow.config.auto_resume_on_quota_reset = disk_auto_resume
            if task_submission.constraints.auto_resume_on_quota_reset is None:
                task_submission = task_submission.model_copy(
                    update={
                        "constraints": task_submission.constraints.model_copy(
                            update={"auto_resume_on_quota_reset": disk_auto_resume}
                        )
                    }
                )
        elif (
            workflow.config.auto_resume_on_quota_reset
            and task_submission.constraints.auto_resume_on_quota_reset is None
        ):
            task_submission = task_submission.model_copy(
                update={
                    "constraints": task_submission.constraints.model_copy(
                        update={"auto_resume_on_quota_reset": True}
                    )
                }
            )
    usage_summary = workflow.collect_usage()
    workflow.task.sync_usage(
        total_tokens=usage_summary.total.total_tokens,
        cost_usd=usage_summary.total.cost_usd,
        by_harness=usage_summary.by_harness,
        priced_tokens=usage_summary.total.priced_tokens,
        unpriced_tokens=usage_summary.total.unpriced_tokens,
    )
    parent_outer_dir = read_parent_outer_session_dir(workflow.session_directory)
    if workflow.task.current_task is None and parent_outer_dir is None:
        from forersi.workflow_runtimes.exploration_pool.task import apply_cli_budget_caps

        task_submission = apply_cli_budget_caps(workflow.session_directory, task_submission)
    requires_priced_models = task_submission.constraints.cost_budget is not None or (
        parent_outer_dir is not None and read_task_budgets(parent_outer_dir).cost_budget is not None
    )
    if requires_priced_models and (
        unpriced := find_unpriced_budget_models(workflow, effective_roles, usage_summary)
    ):
        models_text = ", ".join(repr(name) for name in unpriced)
        raise ToolError(
            "Task declaration was not accepted: constraints.cost_budget requires USD pricing "
            f"for every active model, but no rate was found for {models_text}. Configure "
            f"per-1M-token USD rates in {user_pricing_path()} or use constraints.token_budget instead."
        )
    if parent_outer_dir is not None:
        # Invariant: Coupled inner RSI runs always keep local budgets cleared across every revision
        # so only the authoritative outer budget tracks combined outer+inner spend; outer cadence
        # is inherited once on initial revision #1.
        inherited_cadence: dict[str, object] = {}
        if workflow.task.current_task is None:
            outer_rev_num, outer_rev_payload = read_latest_task_revision_with_number(
                parent_outer_dir
            )
            if outer_rev_num > 0:
                outer_cadence = resolve_exploration_cadence_policy(
                    parent_outer_dir,
                    revision_payload=outer_rev_payload,
                    revision_number=outer_rev_num,
                )
                inherited_cadence["watchdog_reflection_interval"] = (
                    outer_cadence.watchdog_reflection_interval
                )
                for field_name in CADENCE_CONSTRAINT_FIELDS:
                    if field_name == "watchdog_reflection_interval":
                        continue
                    outer_val = getattr(outer_cadence, field_name)
                    if (
                        outer_val != CADENCE_DEFAULT_VALUES[field_name]
                        or outer_rev_num > 1
                        or outer_cadence.has_overrides
                        or field_name not in explicit_cadence_fields
                    ):
                        inherited_cadence[field_name] = outer_val
                explicit_cadence_fields.update(inherited_cadence.keys())
        task_submission = task_submission.model_copy(
            update={
                "constraints": task_submission.constraints.model_copy(
                    update={
                        **inherited_cadence,
                        "cost_budget": None,
                        "token_budget": None,
                        "time_budget": None,
                        "harness_budgets": {},
                    }
                )
            }
        )

    if before_backend_check is not None:
        before_backend_check()

    if problem := await check_team_backends_ready(workflow, effective_roles):
        raise ToolError(f"Task declaration was not accepted: {problem}")

    requested_skill_specs = list(
        dict.fromkeys(
            cleaned
            for allocs in effective_roles.values()
            for alloc in allocs
            for raw_skill in alloc.skills
            if raw_skill and (cleaned := raw_skill.strip())
        )
    )
    missing_skills = [
        spec
        for spec in requested_skill_specs
        if spec not in workflow.agent_scheduler.available_session_skill_names
    ]
    if missing_skills:
        try:
            workflow.refresh_session_skills(
                missing_skills,
                working_directory=workflow.working_directory,
            )
        except ValueError as error:
            raise ToolError(f"Task declaration was not accepted: {error}") from error

    from forersi.workflow_runtimes.knowledge.resolver import parse_knowledge_slice_spec

    explicit_extra_kbs = [
        cleaned
        for raw_kb in task_submission.extra_knowledge
        if raw_kb and (cleaned := raw_kb.strip())
    ]
    alloc_kb_specs = [
        cleaned
        for allocs in effective_roles.values()
        for alloc in allocs
        for raw_kb in alloc.knowledge
        if raw_kb and (cleaned := raw_kb.strip())
    ]
    available_kbs_lower = {
        item.lower() for item in workflow.agent_scheduler.available_session_knowledge_names
    }
    missing_alloc_kbs: list[str] = []
    for spec in alloc_kb_specs:
        try:
            pkg_tok, _ = parse_knowledge_slice_spec(spec)
        except ValueError as error:
            raise ToolError(f"Task declaration was not accepted: {error}") from error
        if (
            pkg_tok not in workflow.agent_scheduler.available_session_knowledge_names
            and pkg_tok.lower() not in available_kbs_lower
        ):
            missing_alloc_kbs.append(spec)
    kbs_to_snapshot = list(dict.fromkeys([*explicit_extra_kbs, *missing_alloc_kbs]))
    if kbs_to_snapshot:
        try:
            workflow.refresh_session_knowledge(
                kbs_to_snapshot,
                working_directory=workflow.working_directory,
            )
        except ValueError as error:
            raise ToolError(f"Task declaration was not accepted: {error}") from error

    try:
        team = task_submission.agent_team
        scheduler_roles = await workflow.team_quotas.with_standby_harness_allocations(
            effective_roles,
            constraints=task_submission.constraints,
        )
        async with workflow.agent_scheduler.role_quota_update(
            scheduler_roles,
            auto_compact_tokens=team.effective_auto_compact_tokens,
            elastic_slots=team.elastic_slots,
        ):
            workflow.team_quotas.clear_watchdog_overrides()
            previous = workflow.task.current_task
            force_new_revision = False
            if previous is not None and explicit_cadence_fields:
                wf_ckpt = getattr(workflow, "checkpoint", None)
                if wf_ckpt is not None and any(
                    getattr(wf_ckpt, f"{f}_override", None) is not None
                    for f in explicit_cadence_fields
                ):
                    force_new_revision = True
                if not force_new_revision and callable(
                    eff_pol_fn := getattr(workflow, "effective_exploration_policy", None)
                ):
                    eff_pol = eff_pol_fn()
                    if eff_pol.has_overrides or any(
                        getattr(eff_pol, f) != getattr(task_submission.constraints, f)
                        for f in explicit_cadence_fields
                    ):
                        force_new_revision = True
                if not force_new_revision and callable(
                    list_inners := getattr(
                        workflow, "list_existing_managed_inner_directories", None
                    )
                ):
                    for inner_dir in list_inners():
                        inner_pol = resolve_exploration_cadence_policy(inner_dir)
                        if inner_pol.has_overrides or any(
                            getattr(inner_pol, f) != getattr(task_submission.constraints, f)
                            for f in explicit_cadence_fields
                        ):
                            force_new_revision = True
                            break
            revision = workflow.task.publish_task(
                task_submission,
                allow_clear_stop=workflow.can_clear_task_stop,
                explicit_cadence_fields=frozenset(explicit_cadence_fields),
                force_new_revision=force_new_revision,
            )
            workflow.subworkflow_reparse_task = False
            workflow.can_clear_task_stop = False
            has_submission_auto_resume = (
                task_submission.constraints.auto_resume_on_quota_reset is not None
            )
            if has_submission_auto_resume:
                workflow.config.auto_resume_on_quota_reset = bool(
                    task_submission.constraints.auto_resume_on_quota_reset
                )
            if team.elastic_slots is not None:
                workflow.config.elastic_slots = bool(team.elastic_slots)
            if has_submission_auto_resume or team.elastic_slots is not None:
                sync_live_session_record_flags(
                    workflow,
                    sync_auto_resume=has_submission_auto_resume,
                    auto_resume_configured=has_submission_auto_resume,
                )
    except ValueError as error:
        raise ToolError(f"Task declaration was not accepted: {error}") from error
    record_task_submission_intent(
        workflow.session_directory,
        previous,
        revision,
        task_file=workflow.config.task,
    )
    if task_submission.reference_benchmarks:
        try:
            write_discovered_landmarks(
                workflow.session_directory,
                task_submission.reference_benchmarks,
            )
        except OSError as error:
            logger.warning(
                "Could not persist discovered reference landmarks for {}: {}",
                workflow.session_directory,
                error,
            )
    try:
        write_coordinator_register(
            workflow,
            active_state=CoordinatorStep.RESIDENT_WATCH,
            recent_decisions=tuple(workflow.coordinator_decision_log),
            open_watchpoints=tuple(workflow.coordinator_open_watchpoints),
        )
    except (OSError, sqlite3.Error, ValueError) as error:
        logger.warning(
            "Could not refresh coordinator register for {}: {}",
            workflow.session_directory,
            error,
        )
    return previous, revision


def sync_live_session_record_flags(
    workflow: TaskPoolWorkflow,
    *,
    sync_auto_resume: bool = True,
    auto_resume_configured: bool = False,
) -> None:
    """Persist `auto_resume_on_quota_reset` and `elastic_slots` into `runtime/workflow.json` and sync helpers."""
    # Break import cycle with quota_recovery -> workflow_runtimes.
    from forersi.workflow_runtimes.handoffs.quota_recovery import (
        spawn_detached_host_guardian,
        stop_detached_recovery_helpers,
    )

    updates: dict[str, object] = {"elastic_slots": workflow.config.elastic_slots}
    if sync_auto_resume:
        updates["auto_resume_on_quota_reset"] = workflow.config.auto_resume_on_quota_reset
        if auto_resume_configured or workflow.config.auto_resume_on_quota_reset:
            updates["auto_resume_configured"] = True
    update_session_record_fields(workflow.session_directory, updates)
    if sync_auto_resume:
        if workflow.config.auto_resume_on_quota_reset and not workflow.standby:
            spawn_detached_host_guardian(
                workflow.session_directory.name,
                workflow.session_directory,
            )
        elif not workflow.config.auto_resume_on_quota_reset:
            stop_detached_recovery_helpers(workflow.session_directory)
