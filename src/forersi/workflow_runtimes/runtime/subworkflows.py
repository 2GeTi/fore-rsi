# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Subworkflow binding persistence, discovery, staging, and result assembly across ForeRSI sessions.

Every workflow can invoke subordinate workflows (`BaseWorkflow.run_subworkflow`) or register
node-scoped child sessions under `<session>/subworkflows/<name>/` and
`<session>/runtime/subworkflows.json`. Both `collect_session_usage` (cost/budget attribution) and
`Work progress` (node-page `Subworkflows` cards and 1-click breadcrumb drill-down) read this
single store without workflow-specific special cases.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import sqlite3
from collections.abc import Callable, Coroutine, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import count
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Any, Literal, Protocol

from loguru import logger

from forersi.agent_runtimes import canonical_harness_name, get_agent_runtime_class
from forersi.agent_runtimes.account_profiles import classify_profile_quota_or_auth_fault
from forersi.agent_runtimes.authentication import (
    default_effort_for_harness_model,
    default_harness_allocation_model,
)
from forersi.agent_runtimes.ephemeral import (
    DEFAULT_EPHEMERAL_TIMEOUT_SECONDS,
    EphemeralSubagentResult,
    run_ephemeral_subagent_with_failover,
)
from forersi.agent_runtimes.tools.tool_output_folding import fold_oversized_text
from forersi.agent_runtimes.usage.pricing import estimate_call_cost, load_pricing_overrides
from forersi.agent_runtimes.usage.summary import TokenUsage
from forersi.config import ReasoningEffort, WorkflowConfig
from forersi.utils.paths import remove_directory_tree, safe_expanduser, write_private_text
from forersi.workflow_runtimes.types import RequiredText, WorkflowState

if TYPE_CHECKING:
    from forersi.agent_runtimes.usage.summary import SessionUsageSummary
    from forersi.workflow_runtimes.base_agent import BaseAgent
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow
    from forersi.workflow_runtimes.exploration_pool import ExplorationItem
    from forersi.workflow_runtimes.exploration_pool.task import TaskSubmission

__all__ = [
    "SubworkflowBinding",
    "SubworkflowResult",
    "await_attached_subworkflow_startup",
    "build_subworkflow_result",
    "delegate_subagent",
    "discover_session_subworkflows",
    "execute_subworkflow",
    "is_attached_parent_stopping",
    "materialize_subworkflow_task",
    "publish_attached_sidecar_submission",
    "read_persisted_session_references",
    "reclaim_disabled_subworkflow_if_empty",
    "resolve_enclosing_parent_session_dir",
    "resolve_resumable_subworkflow_name",
    "resolve_root_owning_session_dir",
    "resolve_session_sibling_root",
    "resolve_sidecar_target_session_dir",
    "resolve_subworkflow_target",
    "stop_and_reclaim_attached_sidecar",
    "stop_attached_subworkflow_task",
    "subworkflows_directory",
    "subworkflows_record_path",
    "summarize_subworkflow_outcome",
    "upsert_subworkflow_binding",
]

SUBWORKFLOW_SLUG_RE = re.compile(r"[^a-z0-9]+")
NODE_PREFIX_RE = re.compile(r"^(?:node-)?(\d+)-")
_ATTACHED_SUBWORKFLOW_STARTUP_TIMEOUT_SECONDS = 120.0
_ATTACHED_SUBWORKFLOW_STOP_TIMEOUT_SECONDS = 10.0


class _AttachedSubworkflowTaskStore(Protocol):
    """Minimal parent `Task` stop-signal contract observed by attached companion sidecars."""

    @property
    def should_stop(self) -> bool:
        """Return `True` once a terminal or budget `TaskStop` has latched."""
        ...

    @property
    def recorded_stop(self) -> Any:
        """Return the persisted `TaskStop` record on the parent session, if any."""
        ...

    def wait_for_stop(self) -> Coroutine[Any, Any, Any]:
        """Suspend until a `TaskStop` is recorded or task intake closes."""
        ...


class _AttachedSubworkflowParent(Protocol):
    """Structural parent-workflow lifecycle contract for resident attached subworkflows."""

    shutting_down: bool
    stop_requested: asyncio.Event

    @property
    def task(self) -> _AttachedSubworkflowTaskStore:
        """Return the parent session's `Task` store."""
        ...

    def is_operator_host_stopping(self) -> bool:
        """Return `True` when this host or its root parent is tearing down on explicit operator stop."""
        ...

    def is_concluding_as_completed(self) -> bool:
        """Return `True` when the parent session is concluding naturally as `COMPLETED`."""
        ...


class _AttachedResidentSubworkflow(Protocol):
    """Structural lifecycle contract implemented by resident attached sidecar workflows."""

    shutting_down: bool
    stop_requested: asyncio.Event
    attached_close_event: asyncio.Event

    def is_operator_host_stopping(self) -> bool:
        """Return `True` when this subworkflow or its enclosing host is tearing down on operator stop."""
        ...

    def notify_operator_interrupt(self) -> None:
        """Wake the resident loop into natural completion when the parent concludes."""
        ...

    def request_operator_stop(self, reason: str, *, finish_task: bool = False) -> Any:
        """Request a controlled pause/stop when the parent session stops or disables the role."""
        ...


@dataclass(frozen=True, slots=True)
class SubworkflowBinding:
    """Persisted metadata linking one child workflow run to an optional parent exploration `#ID`."""

    name: str
    workflow_name: str
    directory: Path
    node_id: str | None = None
    state: str = WorkflowState.UNKNOWN.value
    summary: str = ""


@dataclass(frozen=True, slots=True)
class SubworkflowResult:
    """Completed or stopped outcome returned to Python callers of `BaseWorkflow.run_subworkflow`."""

    name: str
    workflow_name: str
    state: WorkflowState
    session_directory: Path
    node_id: str | None
    summary: str
    report_path: Path | None
    knowledge_dir: Path | None
    mature_items: tuple[ExplorationItem, ...]
    usage: SessionUsageSummary


async def execute_subworkflow(
    parent: BaseWorkflow,
    workflow: str | Path | type[BaseWorkflow],
    *,
    task: str | Path | TaskSubmission,
    name: str | None = None,
    node_id: str | None = None,
    references: Sequence[str | Path] = (),
    harness: str | None = None,
    model: str | None = None,
    effort: ReasoningEffort | None = None,
    max_attempts: int | None = None,
    resume: bool | None = None,
    configure_workflow: Callable[[BaseWorkflow], None] | None = None,
) -> SubworkflowResult:
    """Execute or resume a subordinate workflow under `<parent>/subworkflows/<name>/`.

    Called by `BaseWorkflow.run_subworkflow`. Shares the parent's `ToolMcpHost`, `SharedCache`,
    and terminal workspace (for 1st-level subworkflows), propagates usage and auth state upward,
    and aborts + reclaims empty directories immediately when the parent host is stopping.

    Lifecycle flow:
        check parent stopping --> resolve target & resumable name --> stage task & WorkflowRunner
                              --> _abort_if_parent_stopping (pre-configure)
                              --> configure_workflow --> _abort_if_parent_stopping (post-configure)
                              --> register active_subworkflows & binding --> runner.run()
        [finally]             --> detach parent listeners & active_subworkflows
                              --> persist task digest & flush child usage
                              --> update final binding & refresh parent usage summary
    """
    if parent.is_operator_host_stopping():
        raise asyncio.CancelledError("Aborted subworkflow launch because parent host is stopping.")

    from forersi.workflow_runtimes.exploration_pool.task import Task, TaskSubmission
    from forersi.workflow_runtimes.runtime.run_settlement import drain_tasks_uncancelled
    from forersi.workflow_runtimes.runtime.workflow_runner import WorkflowRunner

    workflow_cls, workflow_spec = resolve_subworkflow_target(workflow)
    clean_node_id = node_id.strip() if node_id and node_id.strip() else None
    sub_root = subworkflows_directory(parent.session_directory)
    sub_name, should_resume = resolve_resumable_subworkflow_name(
        parent.session_directory,
        workflow_name=workflow_cls.workflow_name,
        requested_name=name,
        node_id=clean_node_id,
        resume=resume,
    )
    sub_dir = (sub_root / sub_name).resolve()
    had_existing_record = (
        sub_dir / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
    ).is_file()
    digest_file = sub_dir / WorkflowConfig.RUNTIME_DIR_NAME / "subworkflow_task.sha256"
    previous_task_digest = (
        digest_file.read_text(encoding="utf-8").strip() if digest_file.is_file() else None
    )
    current_task_digest: str | None = None
    if isinstance(task, TaskSubmission):
        pre_submission: TaskSubmission | None = task
        task_path: Path | None = None
    else:
        pre_submission = None
        task_path = materialize_subworkflow_task(task, subworkflow_directory=sub_dir)
        current_task_digest = hashlib.sha256(task_path.read_bytes()).hexdigest()

    child_config = WorkflowConfig(
        workflow_name=workflow_spec,
        task=task_path,
        references=tuple(str(ref) for ref in references if str(ref).strip()),
        harness=harness or parent.default_agent_config.harness,
        entry_model=model if model is not None else parent.config.entry_model,
        entry_effort=effort if effort is not None else parent.config.entry_effort,
        max_attempts=max_attempts if max_attempts is not None else parent.config.max_attempts,
        elastic_slots=parent.config.elastic_slots,
        auto_resume_on_quota_reset=parent.config.auto_resume_on_quota_reset,
    )
    if not parent.storage_abandoned:
        parent.runtime_directory.mkdir(parents=True, exist_ok=True)
    runner = WorkflowRunner(
        workflow_class=workflow_cls,
        workflow_config=child_config,
        session_name=sub_name,
        output_dir=sub_root,
        cache_dir=parent.cache_directory,
        resume=should_resume,
        workflow_spec=workflow_spec,
        shared_tool_mcp_host=parent.tool_mcp_host,
        parent_node_id=clean_node_id,
        override_references=bool(child_config.references),
    )

    async def _abort_if_parent_stopping() -> None:
        if not parent.is_operator_host_stopping():
            return
        runner.workflow.mark_host_cancelled()
        runner.workflow.enclosing_parent_workflow = None
        if not had_existing_record and not runner.record_path.is_file():
            await reclaim_disabled_subworkflow_if_empty(
                parent.session_directory,
                sub_name,
                isolated_agent_working_directory=runner.workflow.agent_working_directory,
            )
        raise asyncio.CancelledError(
            f"Aborted subworkflow `{sub_name}` launch because parent host is stopping."
        )

    await _abort_if_parent_stopping()
    child_task_store = getattr(runner.workflow, "task", None)
    if should_resume:
        if isinstance(child_task_store, Task) and child_task_store.recorded_stop is not None:
            child_task_store.clear_stop()
        if runner.prior_state == WorkflowState.COMPLETED:
            runner.prior_state = WorkflowState.STOPPED
            runner.workflow.prior_state = WorkflowState.STOPPED
    if pre_submission is not None and isinstance(child_task_store, Task):
        current_rev = child_task_store.current_task
        if current_rev is None or current_rev.task_submission != pre_submission:
            child_task_store.publish_task(pre_submission, allow_clear_stop=True)
        with suppress(OSError):
            digest_file.unlink(missing_ok=True)
    elif (
        should_resume
        and current_task_digest is not None
        and isinstance(child_task_store, Task)
        and child_task_store.current_task is not None
        and previous_task_digest != current_task_digest
    ):
        runner.workflow.subworkflow_reparse_task = True
    runner.workflow.enclosing_parent_workflow = parent
    if configure_workflow is not None:
        configure_workflow(runner.workflow)
    await _abort_if_parent_stopping()
    runner.workflow.parent_usage_listener = (
        lambda sub_summary, _sub_name=sub_name, _node_id=clean_node_id: (
            parent.usage_ledger.fold_subworkflow_usage(
                _sub_name,
                sub_summary,
                node_id=_node_id,
            )
        )
    )
    runner.workflow.parent_auth_listener = parent.set_harness_auth_required
    if not parent.storage_abandoned:
        upsert_subworkflow_binding(
            parent.session_directory,
            SubworkflowBinding(
                name=sub_name,
                workflow_name=workflow_cls.workflow_name,
                directory=sub_dir,
                node_id=clean_node_id,
                state=WorkflowState.RUNNING.value,
            ),
        )

    final_state = WorkflowState.FAILED
    summary = ""
    runner.workflow.parent_active_work_target = (
        (parent, clean_node_id)
        if clean_node_id is not None
        and not parent.storage_abandoned
        and parent.active_work_pool() is not None
        else parent.parent_active_work_target
    )
    parent.active_subworkflows[sub_name] = runner.workflow
    try:
        child_workspace_id = (
            parent.active_workspace_id if parent.subworkflow_pane_prefix is None else ""
        )
        if child_workspace_id:
            runner.workflow.terminal_session_name = parent.terminal_session_name
            runner.workflow.subworkflow_pane_prefix = sub_name
        final_state = await runner.run(child_workspace_id)
    except BaseException as error:
        if parent.storage_abandoned:
            runner.workflow.storage_abandoned = True
        final_state, swallow = runner.workflow.run_settlement.resolve_exception_state(
            runner.workflow,
            error,
            stop_marker_exists=parent.is_operator_host_stopping(),
        )
        if not swallow:
            raise
    finally:
        parent.active_subworkflows.pop(sub_name, None)
        runner.workflow.enclosing_parent_workflow = None
        runner.workflow.parent_active_work_target = None
        if parent.storage_abandoned:
            runner.workflow.storage_abandoned = True
        if (
            current_task_digest is not None
            and not runner.workflow.storage_abandoned
            and isinstance(child_task_store, Task)
            and child_task_store.current_task is not None
            and not runner.workflow.subworkflow_reparse_task
        ):
            try:
                write_private_text(digest_file, f"{current_task_digest}\n")
            except OSError as error:
                logger.warning(
                    "Failed to persist subworkflow task digest {}: {}", digest_file, error
                )
        runner.workflow.parent_usage_listener = None
        runner.workflow.parent_auth_listener = None
        summary = summarize_subworkflow_outcome(
            sub_dir,
            fallback_reason=runner.workflow.stop_reason or "",
        )
        final_sub_usage = runner.workflow.cached_usage_summary

        async def _finalize_subworkflow_usage_and_binding() -> SessionUsageSummary | None:
            resolved_usage = runner.workflow.cached_usage_summary
            if not runner.workflow.standby and not runner.workflow.storage_abandoned:
                with suppress(OSError, ValueError):
                    resolved_usage = await runner.workflow.flush_usage_async(force=True)
            if resolved_usage is None and not runner.workflow.storage_abandoned:
                with suppress(OSError, ValueError):
                    resolved_usage = await asyncio.to_thread(runner.workflow.collect_usage)
            if not parent.storage_abandoned:
                upsert_subworkflow_binding(
                    parent.session_directory,
                    SubworkflowBinding(
                        name=sub_name,
                        workflow_name=workflow_cls.workflow_name,
                        directory=sub_dir,
                        node_id=clean_node_id,
                        state=final_state.value,
                        summary=summary,
                    ),
                )
                if resolved_usage is not None:
                    parent.usage_ledger.fold_subworkflow_usage(
                        sub_name,
                        resolved_usage,
                        node_id=clean_node_id,
                    )
            return resolved_usage

        finalize_task = asyncio.create_task(_finalize_subworkflow_usage_and_binding())
        caught_finalize_cancel = await drain_tasks_uncancelled((finalize_task,), cancel=False)
        if finalize_task.done() and not finalize_task.cancelled():
            finalize_exc = finalize_task.exception()
            if finalize_exc is not None:
                if not isinstance(finalize_exc, asyncio.CancelledError):
                    logger.warning(
                        "Failed to finalize subworkflow `{}` usage/binding: {}",
                        sub_name,
                        finalize_exc,
                    )
            else:
                final_sub_usage = finalize_task.result()
        if caught_finalize_cancel:
            raise asyncio.CancelledError()

    return build_subworkflow_result(
        name=sub_name,
        workflow_name=workflow_cls.workflow_name,
        state=final_state,
        subworkflow_directory=sub_dir,
        node_id=clean_node_id,
        summary=summary,
        usage=(
            final_sub_usage
            if final_sub_usage is not None
            else await asyncio.to_thread(runner.workflow.collect_usage)
        ),
    )


def discover_session_subworkflows(session_directory: Path) -> tuple[SubworkflowBinding, ...]:
    """Discover all subworkflows bound via `runtime/subworkflows.json` or `<session>/subworkflows/*`."""
    from forersi.workflow_runtimes.runtime.session_records import (
        infer_saved_workflow_name,
        read_workflow_session,
    )

    session_root = session_directory.resolve()
    by_name: dict[str, SubworkflowBinding] = {
        item.name: item for item in read_subworkflow_bindings(session_root)
    }
    sub_root = subworkflows_directory(session_root)
    if sub_root.is_dir():
        children: list[Path] = []
        with suppress(OSError):
            children = sorted(sub_root.iterdir())
        for child in children:
            if not child.is_dir():
                continue
            wf_json = child / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
            if not wf_json.is_file():
                continue
            raw_record: dict[str, Any] = {}
            with suppress(OSError, UnicodeError, json.JSONDecodeError):
                parsed = json.loads(wf_json.read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    raw_record = parsed
            observed_info: dict[str, object] | None = None
            with suppress(OSError, sqlite3.Error, ValueError, KeyError, TypeError):
                observed_info = read_workflow_session(child)
            live_state = (
                str(
                    (observed_info or {}).get("state")
                    or raw_record.get("state")
                    or WorkflowState.UNKNOWN.value
                )
                .strip()
                .lower()
            )
            wf_name = str(raw_record.get("workflow_name") or "").strip()
            raw_parent_nid = raw_record.get("parent_node_id")
            inferred_nid = (
                str(raw_parent_nid).strip()
                if raw_parent_nid is not None and str(raw_parent_nid).strip()
                else None
            )
            if inferred_nid is None and (match := NODE_PREFIX_RE.match(child.name)):
                inferred_nid = match.group(1)

            prior = by_name.get(child.name)
            summary = (prior.summary if prior and prior.summary else "") or str(
                raw_record.get("stop_reason") or ""
            ).strip()
            by_name[child.name] = SubworkflowBinding(
                name=child.name,
                workflow_name=wf_name
                or (
                    prior.workflow_name
                    if prior and prior.workflow_name
                    else infer_saved_workflow_name(child, raw_record)
                ),
                directory=child.resolve(),
                node_id=prior.node_id if (prior and prior.node_id is not None) else inferred_nid,
                state=live_state,
                summary=summary,
            )
    return tuple(item for item in by_name.values() if item.directory.is_dir())


def read_subworkflow_bindings(session_directory: Path) -> tuple[SubworkflowBinding, ...]:
    """Read persisted `SubworkflowBinding` entries from `<session>/runtime/subworkflows.json`."""
    from forersi.workflow_runtimes.runtime.session_records import infer_saved_workflow_name

    record_file = subworkflows_record_path(session_directory)
    if not record_file.is_file():
        return ()
    try:
        payload = json.loads(record_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return ()
    raw_items = payload.get("subworkflows") if isinstance(payload, dict) else None
    if not isinstance(raw_items, list):
        return ()

    session_root = session_directory.resolve()
    sub_root = subworkflows_directory(session_root)
    bindings: list[SubworkflowBinding] = []
    seen: set[str] = set()
    for entry in raw_items:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name") or "").strip()
        if not name or name in seen:
            continue
        raw_dir = str(entry.get("directory") or "").strip()
        local_fallback = (sub_root / name).resolve()
        normalized_raw = raw_dir.replace("\\", "/").rstrip("/")
        if (
            not raw_dir
            or local_fallback.is_dir()
            or normalized_raw.endswith(f"/{WorkflowConfig.SUBWORKFLOWS_DIR_NAME}/{name}")
        ):
            resolved_dir = local_fallback
        else:
            expanded_raw_dir = safe_expanduser(raw_dir)
            resolved_dir = (
                expanded_raw_dir.resolve() if expanded_raw_dir is not None else local_fallback
            )
        if resolved_dir == session_root:
            continue
        wf_name = str(
            entry.get("workflow_name") or ""
        ).strip() or infer_saved_workflow_name(resolved_dir, entry)
        raw_nid = entry.get("node_id")
        node_id = str(raw_nid).strip() if raw_nid is not None and str(raw_nid).strip() else None
        state = str(entry.get("state") or WorkflowState.UNKNOWN.value).strip().lower()
        summary = str(entry.get("summary") or "").strip()
        seen.add(name)
        bindings.append(
            SubworkflowBinding(
                name=name,
                workflow_name=wf_name,
                directory=resolved_dir,
                node_id=node_id,
                state=state,
                summary=summary,
            )
        )
    return tuple(bindings)


def upsert_subworkflow_binding(
    session_directory: Path,
    binding: SubworkflowBinding,
) -> None:
    """Insert or update `binding` by `name` inside `<session>/runtime/subworkflows.json`."""
    record_file = subworkflows_record_path(session_directory)
    existing = list(read_subworkflow_bindings(session_directory))
    replaced = False
    for idx, item in enumerate(existing):
        if item.name == binding.name:
            existing[idx] = binding
            replaced = True
            break
    if not replaced:
        existing.append(binding)
    serialized = {
        "subworkflows": [
            {
                "name": item.name,
                "workflow_name": item.workflow_name,
                "directory": str(item.directory),
                "node_id": item.node_id,
                "state": item.state,
                "summary": item.summary,
            }
            for item in existing
        ]
    }
    record_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_private_text(record_file, json.dumps(serialized, ensure_ascii=False, indent=2) + "\n")


def _remove_subworkflow_binding(session_directory: Path, name: str) -> None:
    """Remove `name` from `<session>/runtime/subworkflows.json`, unlinking the file if empty."""
    clean_name = name.strip()
    if not clean_name:
        return
    record_file = subworkflows_record_path(session_directory)
    if not record_file.is_file():
        return
    remaining = [
        item for item in read_subworkflow_bindings(session_directory) if item.name != clean_name
    ]
    if not remaining:
        with suppress(OSError):
            record_file.unlink(missing_ok=True)
        return
    serialized = {
        "subworkflows": [
            {
                "name": item.name,
                "workflow_name": item.workflow_name,
                "directory": str(item.directory),
                "node_id": item.node_id,
                "state": item.state,
                "summary": item.summary,
            }
            for item in remaining
        ]
    }
    write_private_text(record_file, json.dumps(serialized, ensure_ascii=False, indent=2) + "\n")


def _subworkflow_has_recorded_history(subworkflow_directory: Path) -> bool:
    """Return `True` when `subworkflow_directory` owns saved transcripts, spend, or published outputs.

    Fails closed (returns `True`) on transient SQLite lock or filesystem read errors against
    existing artifacts so `reclaim_disabled_subworkflow_if_empty` never deletes real history.
    """
    from forersi.agent_runtimes.usage.saved_transcript import discover_saved_members
    from forersi.agent_runtimes.usage.summary import read_saved_session_usage
    from forersi.workflow_runtimes.exploration_pool import ExplorationPool
    from forersi.workflow_runtimes.knowledge.store import KnowledgeStore
    from forersi.workflow_runtimes.monitoring.watchdog_reports import WatchdogReports

    resolved = subworkflow_directory.resolve()
    try:
        if not resolved.is_dir():
            return False
    except OSError as error:
        logger.warning(
            "Treating subworkflow {} as having history because directory status could not be checked: {}",
            resolved,
            error,
        )
        return True
    # Directly probe `<subworkflow>/runtime/harnesses/` first because `discover_saved_members`
    # catches `OSError` internally and returns `set()`; fail closed if any existing harness
    # directory cannot be listed.
    harnesses_root = (
        resolved / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.HARNESSES_DIR_NAME
    )
    try:
        if harnesses_root.exists():
            if not harnesses_root.is_dir():
                return True
            for subdir in list(harnesses_root.iterdir()):
                if not subdir.is_dir():
                    continue
                for scan_dir in (
                    subdir,
                    subdir / "conversations",
                    subdir / "projects",
                    subdir / "projects" / "agents",
                ):
                    if scan_dir.exists() and scan_dir.is_dir():
                        _ = list(scan_dir.iterdir())
        if discover_saved_members(resolved):
            return True
    except (OSError, ValueError) as error:
        logger.warning(
            "Treating subworkflow {} as having history because saved members could not be inspected: {}",
            resolved,
            error,
        )
        return True
    usage_file = resolved / WorkflowConfig.RUNTIME_DIR_NAME / "usage.json"
    try:
        saved_usage = read_saved_session_usage(resolved)
    except (OSError, ValueError, UnicodeError) as error:
        logger.warning(
            "Treating subworkflow {} as having history because usage.json could not be read: {}",
            resolved,
            error,
        )
        return True
    if saved_usage is not None and (
        saved_usage.total.total_tokens > 0
        or saved_usage.total.turns > 0
        or saved_usage.total.cost_usd > 0.0
        or bool(saved_usage.members)
        or saved_usage.experiment_seconds > 0
    ):
        return True
    if saved_usage is None:
        try:
            usage_exists = usage_file.is_file()
        except OSError as error:
            logger.warning(
                "Treating subworkflow {} as having history because {} could not be inspected: {}",
                resolved,
                usage_file.name,
                error,
            )
            return True
        if usage_exists:
            logger.warning(
                "Treating subworkflow {} as having history because existing {} could not be parsed.",
                resolved,
                usage_file.name,
            )
            return True
    try:
        if WatchdogReports(resolved).list():
            return True
    except (OSError, ValueError) as error:
        logger.warning(
            "Treating subworkflow {} as having history because Watchdog reports could not be read: {}",
            resolved,
            error,
        )
        return True
    durations_file = (
        resolved
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / "review_durations.jsonl"
    )
    try:
        if durations_file.is_file() and durations_file.stat().st_size > 0:
            return True
    except OSError as error:
        logger.warning(
            "Treating subworkflow {} as having history because {} could not be inspected: {}",
            resolved,
            durations_file.name,
            error,
        )
        return True
    ckpt_file = (
        resolved
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / "checkpoint.json"
    )
    try:
        has_ckpt = ckpt_file.is_file()
    except OSError as error:
        logger.warning(
            "Treating subworkflow {} as having history because checkpoint.json could not be inspected: {}",
            resolved,
            error,
        )
        return True
    if has_ckpt:
        try:
            ckpt = json.loads(ckpt_file.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            logger.warning(
                "Treating subworkflow {} as having history because checkpoint.json could not be read: {}",
                resolved,
                error,
            )
            return True
        if not isinstance(ckpt, Mapping):
            logger.warning(
                "Treating subworkflow {} as having history because checkpoint.json is not a JSON object.",
                resolved,
            )
            return True
        for counter_key in ("review_number", "verification_number", "curation_turn_number"):
            val = ckpt.get(counter_key)
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                return True
        for list_key in ("processed_node_ids", "retired_records"):
            raw_col = ckpt.get(list_key)
            if raw_col:
                return True
    kb_root = resolved / "knowledge"
    try:
        if kb_root.exists():
            if not kb_root.is_dir():
                return True
            _ = list(kb_root.iterdir())
            # `KnowledgeStore.list_session()` swallows `(OSError, UnicodeError)` inside
            # `_read_indexed_entries`; verify `index.md` readability directly to fail closed.
            kb_index = kb_root / "index.md"
            if kb_index.exists():
                if not kb_index.is_file():
                    return True
                _ = kb_index.read_text(encoding="utf-8")
            if KnowledgeStore(resolved, package_roots=()).list_session():
                return True
    except (OSError, UnicodeError, ValueError) as error:
        logger.warning(
            "Treating subworkflow {} as having history because knowledge store could not be read: {}",
            resolved,
            error,
        )
        return True
    db_file = resolved / "explorations" / "lineage.sqlite3"
    try:
        if db_file.is_file() and not ExplorationPool(resolved, read_only=True).is_empty():
            return True
    except (OSError, sqlite3.Error, ValueError) as error:
        logger.warning(
            "Treating subworkflow {} as having history because exploration database could not be read: {}",
            resolved,
            error,
        )
        return True
    return False


async def reclaim_disabled_subworkflow_if_empty(
    parent_session_directory: Path,
    subworkflow_name: str,
    *,
    terminal_session_name: str | None = None,
    isolated_agent_working_directory: Path | None = None,
) -> bool:
    """Reclaim an unstarted zero-history sidecar directory, binding, and placeholder panes on disable.

    Preserves `subworkflows/<subworkflow_name>/` as a stopped historical subworkflow whenever any
    conversation transcript, token usage, Watchdog/Checker report, or knowledge batch exists.
    """
    from forersi.sessions.location import (
        cleanup_session_agent_working_directories,
        is_isolated_session_cwd,
    )
    from forersi.workflow_runtimes.monitoring.sidebar_panes import evict_inner_subworkflow_panes

    clean_name = subworkflow_name.strip()
    if not clean_name:
        return False
    sub_root = subworkflows_directory(parent_session_directory)
    sub_dir = (sub_root / clean_name).resolve()
    has_history = await asyncio.to_thread(_subworkflow_has_recorded_history, sub_dir)
    if has_history:
        return False
    if terminal_session_name:
        await evict_inner_subworkflow_panes(terminal_session_name, clean_name)

    def _purge_on_disk() -> None:
        if sub_dir.is_dir():
            cleanup_session_agent_working_directories(sub_dir)
            remove_directory_tree(sub_dir, ignore_errors=True)
        if (
            isolated_agent_working_directory is not None
            and is_isolated_session_cwd(isolated_agent_working_directory)
            and isolated_agent_working_directory.exists()
        ):
            remove_directory_tree(isolated_agent_working_directory, ignore_errors=True)
        _remove_subworkflow_binding(parent_session_directory, clean_name)
        with suppress(OSError):
            if sub_root.is_dir() and not any(sub_root.iterdir()):
                sub_root.rmdir()

    await asyncio.to_thread(_purge_on_disk)
    return True


def is_attached_parent_stopping(
    parent: _AttachedSubworkflowParent,
    *,
    allow_natural_completion: bool = False,
) -> bool:
    """Return `True` when `parent` is shutting down, host-stopping, or stopping on `Task` / UI signal."""
    if parent.shutting_down or parent.is_operator_host_stopping() or parent.stop_requested.is_set():
        return True
    if not parent.task.should_stop:
        return False
    if allow_natural_completion:
        recorded = parent.task.recorded_stop
        if recorded is not None and getattr(recorded, "cause", None) == "condition":
            return False
    return True


def _is_host_aborting(subworkflow: _AttachedResidentSubworkflow | None) -> bool:
    """Return `True` when `subworkflow` or its enclosing host is aborting on external host stop."""
    if subworkflow is None:
        return False
    if subworkflow.is_operator_host_stopping() or bool(
        getattr(subworkflow, "storage_abandoned", False)
    ):
        return True
    for parent_attr in ("enclosing_parent_workflow", "attached_parent"):
        parent = getattr(subworkflow, parent_attr, None)
        if parent is None:
            continue
        if bool(getattr(parent, "storage_abandoned", False)):
            return True
        is_stopping = getattr(parent, "is_operator_host_stopping", None)
        if callable(is_stopping) and bool(is_stopping()):
            return True
    return False


async def stop_attached_subworkflow_task(
    subworkflow: _AttachedResidentSubworkflow | None,
    runner_task: asyncio.Task[SubworkflowResult] | None,
    *,
    reason: str,
    completed: bool = False,
    timeout_seconds: float = _ATTACHED_SUBWORKFLOW_STOP_TIMEOUT_SECONDS,
) -> None:
    """Signal and drain an attached resident subworkflow task without leaking background coroutines.

    Called by `AttachedCheckerSidecar`, `AttachedKnowledgeLiveSidecar`, and
    `run_attached_watchdog_sidecar` during normal `close()`, role-disable reclamation, and aborted
    startups. Separates external host termination (`_is_host_aborting(subworkflow)`) from internal
    parent wrapper-task teardown cancellation (`current.cancelling() > 0`) so companion sidecars
    settle gracefully as `COMPLETED` / `retired` (or controlled `STOPPED`) when their parent
    concludes, while cancelling immediately on external `SIGTERM` / `.stop-<pid>` or
    `timeout_seconds <= 0` and preserving Python 3.13 cancellation propagation on return.
    """
    if subworkflow is not None:
        if completed:
            subworkflow.attached_close_event.set()
            subworkflow.notify_operator_interrupt()
        else:
            subworkflow.request_operator_stop(reason)
            subworkflow.attached_close_event.set()
    if runner_task is None:
        return
    if runner_task.done():
        if not runner_task.cancelled():
            _ = runner_task.exception()
        return
    current = asyncio.current_task()
    initial_cancelling = current.cancelling() if current is not None else 0
    caller_cancelled_during_stop = False
    if subworkflow is not None and not _is_host_aborting(subworkflow) and timeout_seconds > 0.0:
        deadline = monotonic() + timeout_seconds
        while not runner_task.done() and not _is_host_aborting(subworkflow):
            remaining = deadline - monotonic()
            if remaining <= 0.0:
                break
            try:
                await asyncio.wait((runner_task,), timeout=remaining)
            except asyncio.CancelledError:
                if current is not None and current.cancelling() > initial_cancelling:
                    caller_cancelled_during_stop = True
    if not runner_task.done():
        runner_task.cancel()
        while not runner_task.done():
            try:
                await asyncio.wait((runner_task,))
            except asyncio.CancelledError:
                if current is not None and current.cancelling() > initial_cancelling:
                    caller_cancelled_during_stop = True
    if runner_task.done() and not runner_task.cancelled():
        _ = runner_task.exception()
    if caller_cancelled_during_stop or (
        current is not None and current.cancelling() > initial_cancelling
    ):
        raise asyncio.CancelledError()


async def stop_and_reclaim_attached_sidecar(
    *,
    parent: Any,
    subworkflow: _AttachedResidentSubworkflow | None,
    runner_task: asyncio.Task[SubworkflowResult] | None,
    subworkflow_name: str,
    reason: str,
) -> None:
    """Stop an attached sidecar subworkflow cleanly and reclaim its directory if zero history exists."""
    await stop_attached_subworkflow_task(
        subworkflow,
        runner_task,
        reason=reason,
    )
    await reclaim_disabled_subworkflow_if_empty(
        parent.session_directory,
        subworkflow_name,
        terminal_session_name=(
            parent.terminal_session_name if parent.active_workspace_id else None
        ),
    )


async def await_attached_subworkflow_startup[SubworkflowT: _AttachedResidentSubworkflow](
    *,
    sidecar_name: str,
    parent: _AttachedSubworkflowParent,
    runner_task: asyncio.Task[SubworkflowResult],
    ready_event: asyncio.Event,
    closing_event: asyncio.Event,
    subworkflow_getter: Callable[[], SubworkflowT | None],
    timeout_seconds: float = _ATTACHED_SUBWORKFLOW_STARTUP_TIMEOUT_SECONDS,
    allow_natural_completion: bool = False,
) -> SubworkflowT:
    """Await `ready_event` event-driven against parent/sidecar stop signals with lexical cleanup.

    Startup handshake:
        race `{ready_event, runner_task, closing_event, parent.stop_requested, parent.task.stop}`
            +-- `ready_event` & parent active --> return configured `SubworkflowT` (0 ms polling)
            +-- parent/sidecar stopping or caller cancelled
                --> cancel & drain unready `runner_task` --> raise `asyncio.CancelledError`
            +-- `runner_task` failed early while parent active
                --> propagate real startup exception (or `RuntimeError` on premature clean exit)
            +-- `timeout_seconds` elapsed while parent active
                --> cancel & drain hung `runner_task` --> raise `TimeoutError`
    """

    def _controller_or_parent_stopping() -> bool:
        if closing_event.is_set() or is_attached_parent_stopping(
            parent,
            allow_natural_completion=allow_natural_completion,
        ):
            return True
        sub_wf = subworkflow_getter()
        return bool(sub_wf is not None and sub_wf.attached_close_event.is_set())

    if (
        not _controller_or_parent_stopping()
        and ready_event.is_set()
        and not runner_task.done()
        and (ready_subworkflow := subworkflow_getter()) is not None
    ):
        return ready_subworkflow

    ready_wait = asyncio.create_task(ready_event.wait())
    close_wait = asyncio.create_task(closing_event.wait())
    parent_stop_wait = asyncio.create_task(parent.stop_requested.wait())
    signal_waiters: list[asyncio.Task[Any]] = [ready_wait, close_wait, parent_stop_wait]
    recorded = parent.task.recorded_stop
    if not (
        allow_natural_completion
        and recorded is not None
        and getattr(recorded, "cause", None) == "condition"
    ):
        signal_waiters.append(asyncio.create_task(parent.task.wait_for_stop()))
    try:
        await asyncio.wait(
            {runner_task, *signal_waiters},
            timeout=timeout_seconds,
            return_when=asyncio.FIRST_COMPLETED,
        )
    except asyncio.CancelledError:
        parent_completed = (
            parent.is_concluding_as_completed() and not parent.is_operator_host_stopping()
        )
        await stop_attached_subworkflow_task(
            subworkflow_getter(),
            runner_task,
            reason="Parent session stopping",
            completed=parent_completed,
            timeout_seconds=(
                _ATTACHED_SUBWORKFLOW_STOP_TIMEOUT_SECONDS if parent_completed else 0.0
            ),
        )
        raise
    finally:
        for waiter in signal_waiters:
            if not waiter.done():
                waiter.cancel()
        await asyncio.gather(*signal_waiters, return_exceptions=True)

    if (
        not _controller_or_parent_stopping()
        and ready_event.is_set()
        and not runner_task.done()
        and (ready_subworkflow := subworkflow_getter()) is not None
    ):
        return ready_subworkflow

    if _controller_or_parent_stopping():
        parent_completed = (
            parent.is_concluding_as_completed() and not parent.is_operator_host_stopping()
        )
        await stop_attached_subworkflow_task(
            subworkflow_getter(),
            runner_task,
            reason="Parent session stopping",
            completed=parent_completed,
            timeout_seconds=(
                _ATTACHED_SUBWORKFLOW_STOP_TIMEOUT_SECONDS if parent_completed else 0.0
            ),
        )
        raise asyncio.CancelledError(
            f"Aborted `{sidecar_name}` startup because parent session is stopping."
        )

    if runner_task.done():
        if runner_task.cancelled():
            raise asyncio.CancelledError(f"`{sidecar_name}` startup task was cancelled.")
        runner_task.result()
        raise RuntimeError(f"`{sidecar_name}` exited before becoming ready.")

    await stop_attached_subworkflow_task(
        subworkflow_getter(),
        runner_task,
        reason=f"`{sidecar_name}` startup timed out",
        timeout_seconds=0.0,
    )
    raise TimeoutError(f"Timed out waiting for `{sidecar_name}` startup.")


# ----------------------------------------------------------------------
# Subworkflow launch staging, naming, and result assembly helpers
# ----------------------------------------------------------------------


def resolve_subworkflow_target(
    workflow: str | Path | type[BaseWorkflow],
) -> tuple[type[BaseWorkflow], str]:
    """Resolve `workflow` (built-in name, directory/file path, or class) to `(cls, spec)`."""
    from forersi.workflow_runtimes.base_workflow import (
        BaseWorkflow as RuntimeBaseWorkflow,
    )
    from forersi.workflow_runtimes.runtime.loader import (
        canonicalize_workflow_spec,
        discover_builtin_workflows,
        load_workflow_class,
    )

    if isinstance(workflow, type) and issubclass(workflow, RuntimeBaseWorkflow):
        target_qual = f"{workflow.__module__}:{workflow.__qualname__}"
        builtins = discover_builtin_workflows()
        builtin_match = next(
            (key for key, decl in builtins.items() if decl.target == target_qual),
            None,
        )
        if builtin_match is None and workflow.workflow_name in builtins:
            builtin_match = workflow.workflow_name
        workflow_spec = builtin_match or (
            str(workflow.workflow_package_dir)
            if workflow.workflow_package_dir is not None
            else target_qual
        )
        return workflow, workflow_spec
    workflow_spec = canonicalize_workflow_spec(str(workflow))
    return load_workflow_class(workflow_spec), workflow_spec


def materialize_subworkflow_task(task: str | Path, *, subworkflow_directory: Path) -> Path:
    """Resolve `task` as an existing Markdown path or materialize inline Markdown into `runtime/`."""
    if isinstance(task, Path):
        task_path = task.expanduser().resolve()
        if not task_path.is_file():
            raise FileNotFoundError(f"Subworkflow task file does not exist: {task_path}")
        return task_path
    is_existing_file = False
    maybe_path: Path | None = None
    if "\n" not in task and len(task) <= 1024:
        maybe_path = safe_expanduser(task)
        if maybe_path is not None:
            with suppress(OSError):
                is_existing_file = maybe_path.is_file()
    if is_existing_file and maybe_path is not None:
        return maybe_path.resolve()
    task_text = task.strip()
    if not task_text:
        raise ValueError("Subworkflow `task` must be a non-empty task string or file path.")
    task_path = subworkflow_directory / WorkflowConfig.RUNTIME_DIR_NAME / "subworkflow_task.md"
    task_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_private_text(task_path, task_text + "\n")
    return task_path


def derive_subworkflow_base_slug(
    workflow_name: str,
    *,
    requested_name: str | None = None,
    node_id: str | None = None,
) -> str:
    """Derive the canonical single-segment slug for a named, `node_id`-scoped, or default subworkflow."""
    raw_base = (
        requested_name.strip()
        if requested_name and requested_name.strip()
        else (f"node-{node_id}-{workflow_name}" if node_id else workflow_name)
    )
    return SUBWORKFLOW_SLUG_RE.sub("-", raw_base.lower()).strip("-") or "subworkflow"


def resolve_resumable_subworkflow_name(
    session_directory: Path,
    *,
    workflow_name: str,
    requested_name: str | None = None,
    node_id: str | None = None,
    resume: bool | None = None,
) -> tuple[str, bool]:
    """Resolve `(subworkflow_name, should_resume)` so named, `node_id`-scoped, or `resume=True` runs resume in place."""
    from forersi.workflow_runtimes.runtime.session_records import read_workflow_session

    has_requested_name = bool(requested_name and requested_name.strip())
    slug = derive_subworkflow_base_slug(
        workflow_name,
        requested_name=requested_name,
        node_id=node_id,
    )
    if (has_requested_name and resume is not False) or resume is True:
        candidate_dir = (subworkflows_directory(session_directory) / slug).resolve()
        wf_json = (
            candidate_dir / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
        )
        if wf_json.is_file():
            observed: dict[str, object] | None = None
            with suppress(OSError, sqlite3.Error, ValueError, KeyError, TypeError):
                observed = read_workflow_session(candidate_dir)
            saved_state = str((observed or {}).get("state") or "").strip().lower()
            if resume is True or saved_state != WorkflowState.COMPLETED.value:
                return slug, True
    if resume is True:
        raise ValueError(
            f"Cannot resume subworkflow {slug!r}: no saved runtime/workflow.json found."
        )
    return (
        allocate_subworkflow_name(
            session_directory,
            workflow_name=workflow_name,
            requested_name=requested_name,
            node_id=node_id,
        ),
        False,
    )


def allocate_subworkflow_name(
    session_directory: Path,
    *,
    workflow_name: str,
    requested_name: str | None = None,
    node_id: str | None = None,
) -> str:
    """Choose a collision-free single-segment directory name under `<session>/subworkflows/`."""
    slug = derive_subworkflow_base_slug(
        workflow_name,
        requested_name=requested_name,
        node_id=node_id,
    )
    root = subworkflows_directory(session_directory)
    existing_names = {entry.name for entry in read_subworkflow_bindings(session_directory)}
    if root.is_dir():
        with suppress(OSError):
            existing_names.update(child.name for child in root.iterdir())
    if slug not in existing_names:
        return slug
    seq = 2
    while f"{slug}-{seq}" in existing_names:
        seq += 1
    return f"{slug}-{seq}"


def build_subworkflow_result(
    *,
    name: str,
    workflow_name: str,
    state: WorkflowState,
    subworkflow_directory: Path,
    node_id: str | None,
    summary: str,
    usage: SessionUsageSummary,
) -> SubworkflowResult:
    """Assemble `SubworkflowResult` with settled `mature_items` and output artifact paths."""
    from forersi.workflow_runtimes.exploration_pool import ExplorationPool

    mature_items: tuple[ExplorationItem, ...] = ()
    if (subworkflow_directory / "explorations" / "lineage.sqlite3").is_file():
        try:
            mature_items = tuple(
                it
                for it in ExplorationPool(subworkflow_directory, read_only=True).list()
                if it.status == "mature"
            )
        except (OSError, sqlite3.Error, ValueError) as error:
            logger.warning(
                "Failed to read mature items for subworkflow {} at {}: {}",
                name,
                subworkflow_directory,
                error,
            )
    report_file = subworkflow_directory / "report.md"
    kb_dir = subworkflow_directory / "knowledge"
    return SubworkflowResult(
        name=name,
        workflow_name=workflow_name,
        state=state,
        session_directory=subworkflow_directory,
        node_id=node_id,
        summary=summary,
        report_path=report_file if report_file.is_file() else None,
        knowledge_dir=kb_dir if kb_dir.is_dir() else None,
        mature_items=mature_items,
        usage=usage,
    )


def summarize_subworkflow_outcome(session_directory: Path, fallback_reason: str = "") -> str:
    """Extract a concise 1-line outcome summary from a subworkflow's pool and knowledge directory."""
    from forersi.workflow_runtimes.exploration_pool import ExplorationPool
    from forersi.workflow_runtimes.knowledge.store import KnowledgeStore

    latest_mature_summary = ""
    mature_count = 0
    db_file = session_directory / "explorations" / "lineage.sqlite3"
    if db_file.is_file():
        with suppress(OSError, sqlite3.Error, ValueError):
            items = ExplorationPool(session_directory, read_only=True).list()
            mature_items = [it for it in items if it.status == "mature"]
            mature_count = len(mature_items)
            if mature_items:
                chosen = mature_items[-1]
                raw_text = (chosen.analysis_summary or chosen.description or chosen.name).strip()
                first_line = next((ln.strip() for ln in raw_text.splitlines() if ln.strip()), "")
                latest_mature_summary = first_line[:160]

    kb_total = 0
    kb_root = session_directory / "knowledge"
    if kb_root.is_dir():
        with suppress(OSError, UnicodeError, ValueError):
            kb_total = len(KnowledgeStore(session_directory, package_roots=()).list_session())

    if latest_mature_summary:
        return latest_mature_summary
    bits: list[str] = []
    if mature_count > 0:
        bits.append(f"{mature_count} mature")
    if kb_total > 0:
        bits.append(f"{kb_total} knowledge entries")
    if bits:
        return ", ".join(bits)
    return fallback_reason.strip()[:160]


def resolve_enclosing_parent_session_dir(session_directory: Path) -> Path | None:
    """Return `<parent_session>` when `session_directory` lives under `<parent_session>/subworkflows/<name>`."""
    resolved = session_directory.expanduser().resolve()
    parent_dir = resolved.parent
    if parent_dir.name != WorkflowConfig.SUBWORKFLOWS_DIR_NAME:
        return None
    enclosing = parent_dir.parent
    if any(
        (enclosing / marker).is_dir()
        for marker in (
            WorkflowConfig.RUNTIME_DIR_NAME,
            "explorations",
            "workspaces",
            "knowledge",
        )
    ):
        return enclosing
    return None


def resolve_root_owning_session_dir(session_directory: Path) -> Path:
    """Walk enclosing `<parent>/subworkflows/<name>` ancestors to return the root owning session."""
    resolved = session_directory.expanduser().resolve()
    candidate = resolved
    root = resolved
    while candidate.parent.name == WorkflowConfig.SUBWORKFLOWS_DIR_NAME:
        enclosing = candidate.parent.parent
        candidate = enclosing
        if any(
            (enclosing / marker).is_dir()
            for marker in (
                WorkflowConfig.RUNTIME_DIR_NAME,
                "explorations",
                "workspaces",
                "knowledge",
            )
        ):
            root = enclosing
    return root


def resolve_session_sibling_root(session_directory: Path) -> Path:
    """Return `<outputs>` sibling root (`<enclosing_parent>.parent` for subworkflows, else `session_directory.parent`)."""
    enclosing = resolve_enclosing_parent_session_dir(session_directory)
    return (
        enclosing.parent
        if enclosing is not None
        else session_directory.expanduser().resolve().parent
    )


def read_persisted_session_references(session_directory: Path) -> tuple[str, ...]:
    """Return persisted `references[*].directory` (or `name`) values from `runtime/workflow.json`."""
    record_file = (
        session_directory.expanduser().resolve()
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.SESSION_RECORD_NAME
    )
    if not record_file.is_file():
        return ()
    try:
        payload = json.loads(record_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return ()
    raw_refs = payload.get("references") if isinstance(payload, dict) else None
    if not isinstance(raw_refs, list):
        return ()
    persisted: list[str] = []
    for entry in raw_refs:
        if not isinstance(entry, dict):
            continue
        target = str(entry.get("directory") or entry.get("name") or "").strip()
        if target:
            persisted.append(target)
    return tuple(persisted)


async def publish_attached_sidecar_submission(
    parent: Any,
    sub_wf: Any,
    *,
    new_submission: Any,
    constraints: Any,
    zero_preserve_role: str,
) -> None:
    """Apply `new_submission` role quotas (preserving explicit `quota=0` roles) onto an attached sidecar."""
    from forersi.workflow_runtimes.runtime.agent_scheduler import AgentAllocation

    sub_wf.team_quotas.cached_standby_targets = parent.team_quotas.cached_standby_targets
    effective = await sub_wf.team_quotas.with_standby_harness_allocations(
        sub_wf.effective_team_roles(new_submission.agent_team.roles),
        constraints=constraints,
    )
    role_allocs = tuple(new_submission.agent_team.roles.get(zero_preserve_role, ()))
    if not any(a.quota != 0 for a in role_allocs):
        zeroed = [
            a.model_copy(update={"quota": 0})
            for a in (role_allocs or effective.get(zero_preserve_role, ()))
        ]
        fallback_model = parent.config.entry_model or default_harness_allocation_model(
            parent.config.harness_or_default,
            session_directory=parent.session_directory,
        )
        effective[zero_preserve_role] = zeroed or [
            AgentAllocation(
                model=fallback_model,
                effort=(
                    parent.config.entry_effort
                    or default_effort_for_harness_model(
                        parent.config.harness_or_default,
                        fallback_model,
                        session_directory=parent.session_directory,
                    )
                ),
                quota=0,
            )
        ]
    async with sub_wf.agent_scheduler.role_quota_update(
        effective,
        auto_compact_tokens=new_submission.agent_team.effective_auto_compact_tokens,
        elastic_slots=new_submission.agent_team.elastic_slots,
    ):
        sub_wf.task.publish_task(new_submission)


def resolve_sidecar_target_session_dir(
    workflow: Any,
    *,
    persist_checkpoint: bool = True,
    fallback_own_session: bool = True,
) -> Path | None:
    """Resolve attached parent, `--reference`, enclosing parent, or checkpoint `target_session`."""
    from forersi.workflow_runtimes.monitoring.session_monitor import (
        resolve_monitored_session_target,
    )

    if workflow.attached_parent is not None:
        return workflow.attached_parent.session_directory.resolve()
    own_dir = workflow.session_directory
    enclosing = resolve_enclosing_parent_session_dir(own_dir)
    sibling_root = enclosing.parent if enclosing is not None else own_dir.parent
    persisted_refs = read_persisted_session_references(own_dir) or tuple(
        r.strip() for r in workflow.config.references if r and r.strip()
    )
    ckpt = getattr(workflow, "checkpoint", None)
    resolved: Path | None = None
    if workflow.reference_sessions:
        _, _, resolved = resolve_monitored_session_target(
            sibling_root,
            str(workflow.reference_sessions[0].directory),
        )
    elif enclosing is not None and not persisted_refs:
        resolved = enclosing
    else:
        raw_target = (
            (getattr(ckpt, "target_session", None) or "").strip() if ckpt is not None else ""
        )
        if raw_target:
            _, _, cand = resolve_monitored_session_target(sibling_root, raw_target)
            if cand.is_dir() or not persisted_refs:
                resolved = cand
        if resolved is None and persisted_refs:
            _, _, resolved = resolve_monitored_session_target(sibling_root, persisted_refs[0])
    if resolved is not None:
        if persist_checkpoint and ckpt is not None and hasattr(ckpt, "target_session"):
            ckpt.target_session = str(resolved)
        return resolved
    return own_dir.resolve() if fallback_own_session else None


def subworkflows_directory(session_directory: Path) -> Path:
    """Return `<session_directory>/subworkflows` holding nested subworkflow session directories."""
    return session_directory.resolve() / WorkflowConfig.SUBWORKFLOWS_DIR_NAME


def subworkflows_record_path(session_directory: Path) -> Path:
    """Return `<session_directory>/runtime/subworkflows.json` storing explicit subworkflow bindings."""
    return (
        session_directory.resolve()
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.SUBWORKFLOWS_RECORD_NAME
    )


EPHEMERAL_DIR_NAME = "ephemeral_subagents"
SUBAGENT_SEQ = count(1)


async def delegate_subagent(
    prompt: RequiredText,
    harness: Literal["agy", "codex", "claude", "pi"] | None = None,
    model: str | None = None,
    effort: ReasoningEffort | None = None,
    working_directory: str | None = None,
    timeout_seconds: int = DEFAULT_EPHEMERAL_TIMEOUT_SECONDS,
    *,
    caller: BaseAgent,
) -> dict[str, object]:
    """Run an isolated one-shot ephemeral subagent on `agy`, `codex`, `claude`, or `pi`.

    Defaults `harness` (and omitted `model`/`effort` on the same backend) to the calling agent's
    configured runtime. Prefer your CLI's built-in subagent tool when available; use
    `delegate_subagent` when your CLI has no native subagent tool (such as `pi`), when a subtask
    needs another CLI backend, or when overriding `model` and `effort`. Counts toward
    `max_subagents`, kills hung runs after `timeout_seconds`, and attributes token/cost usage.
    """
    from mcp.server.mcpserver.exceptions import ToolError

    if timeout_seconds < 1:
        raise ToolError("timeout_seconds must be at least 1 second.")
    caller_cfg = caller.agent_runtime.agent_config
    requested_harness = harness if harness is not None else caller_cfg.harness
    try:
        canonical = canonical_harness_name(requested_harness)
    except ValueError as error:
        raise ToolError(str(error)) from error
    runtime_class = get_agent_runtime_class(canonical)
    if not runtime_class.supports_ephemeral_subagent:
        raise ToolError(
            f"Harness {requested_harness!r} does not expose a headless ephemeral subagent mode; "
            "pass `harness='agy'`, `'codex'`, `'claude'`, or `'pi'`."
        )

    from forersi.sessions.location import materialize_isolated_session_cwd_if_needed

    if working_directory:
        expanded_cwd = safe_expanduser(working_directory)
        if expanded_cwd is None:
            raise ToolError(
                f"working_directory does not exist or is not a directory: {working_directory}"
            )
        cwd = expanded_cwd.resolve()
    else:
        cwd = materialize_isolated_session_cwd_if_needed(caller.base_workflow.agent_working_directory)
    if not cwd.is_dir():
        raise ToolError(f"working_directory does not exist or is not a directory: {cwd}")
    session_root = caller.base_workflow.session_directory.resolve()
    scope_root = (
        cwd
        if (working_directory and cwd.is_relative_to(session_root))
        else caller.base_workflow.context_scope_root
    )

    clean_model = model.strip() if model and model.strip() else None
    effective_effort = effort
    if harness is None:
        if clean_model is None and caller_cfg.model and caller_cfg.model.strip():
            clean_model = caller_cfg.model.strip()
        if effective_effort is None:
            effective_effort = caller_cfg.effort
    short_harness = runtime_class.harness_name
    if not await runtime_class.can_open_standby(
        model=clean_model,
        session_dir=caller.base_workflow.session_directory,
    ):
        if any(
            member.agent_runtime.harness_name == short_harness
            for workgroup in caller.base_workflow.workgroups.values()
            for member in workgroup.agents.values()
        ):
            caller.base_workflow.set_harness_auth_required(short_harness, True)
        raise ToolError(
            f"Target subagent harness {canonical!r} is not installed or signed in on this host"
            + (f" for model {clean_model!r}." if clean_model else ".")
        )
    executable = await runtime_class.ensure_installed()

    try:
        async with caller.acquire_subagent_slot():
            result = await run_ephemeral_subagent_with_failover(
                runtime_class,
                executable,
                prompt=prompt,
                cwd=cwd,
                model=clean_model,
                effort=effective_effort,
                timeout_seconds=float(timeout_seconds),
                extra_directories=caller.agent_runtime.accessible_directories(),
                skill_directories=caller.mounted_skill_directories(),
                auto_compact_tokens=caller.agent_runtime.agent_config.auto_compact_tokens,
                context_scope_root=scope_root,
            )
    except ToolError as error:
        _, is_auth_fault = classify_profile_quota_or_auth_fault(str(error))
        if is_auth_fault:
            caller.base_workflow.set_harness_auth_required(short_harness, True)
        raise
    if not result.timed_out:
        caller.base_workflow.set_harness_auth_required(short_harness, False)

    transcript_path = write_ephemeral_audit_log(
        caller,
        prompt=prompt,
        cwd=cwd,
        result=result,
        timeout_seconds=timeout_seconds if result.timed_out else None,
    )
    call_usage = record_ephemeral_subagent_usage(caller, result)
    if result.timed_out:
        raise ToolError(
            f"Ephemeral `{result.harness}` subagent timed out after {timeout_seconds}s; "
            f"partial transcript saved to {transcript_path}."
        )
    folded_output, spill_path = fold_oversized_text(
        result.output,
        log_directory=caller.agent_runtime.tool_output_spill_directory(),
        tool_name=f"delegate_subagent-{result.harness}",
    )
    payload: dict[str, object] = {
        "harness": result.harness,
        "model": result.model,
        "output": folded_output,
        "total_tokens": call_usage.total_tokens,
        "cost_usd": round(call_usage.cost_usd, 6),
        "transcript_path": str(transcript_path),
    }
    if spill_path is not None:
        payload["full_output_path"] = str(spill_path)
    return payload


def record_ephemeral_subagent_usage(
    caller: BaseAgent,
    result: EphemeralSubagentResult,
) -> TokenUsage:
    """Fold `result` into `<session>/runtime/usage.json` and `caller`'s active `by_node_usage`."""
    input_tokens = max(0, result.input_tokens)
    cache_read_tokens = max(0, result.cache_read_tokens)
    cache_write_tokens = max(0, result.cache_write_tokens)
    output_tokens = max(0, result.output_tokens)
    total_tokens = input_tokens + cache_read_tokens + cache_write_tokens + output_tokens
    if total_tokens == 0 and not (result.provider_cost_usd and result.provider_cost_usd > 0.0):
        return TokenUsage()

    overrides = load_pricing_overrides()
    clean_model = result.model.strip() if result.model and result.model.strip() else None
    model_label = clean_model or f"{result.harness}:default"
    cost_usd, is_priced = estimate_call_cost(
        clean_model,
        input_tokens=input_tokens,
        cache_read_tokens=cache_read_tokens,
        cache_write_tokens=cache_write_tokens,
        output_tokens=output_tokens,
        provider_cost_usd=result.provider_cost_usd,
        custom_pricing=overrides,
    )
    call_usage = TokenUsage(
        turns=1,
        input_tokens=input_tokens,
        cache_read_tokens=cache_read_tokens,
        cache_write_tokens=cache_write_tokens,
        output_tokens=output_tokens,
        cost_usd=cost_usd,
        priced_tokens=total_tokens if is_priced else 0,
        unpriced_tokens=0 if is_priced else total_tokens,
    )
    caller.base_workflow.usage_ledger.record_ephemeral_member_usage(
        caller,
        harness=result.harness,
        model_label=model_label,
        call_usage=call_usage,
        node_ids=tuple(caller.active_usage_node_ids()),
    )
    return call_usage


def write_ephemeral_audit_log(
    caller: BaseAgent,
    *,
    prompt: str,
    cwd: Path,
    result: EphemeralSubagentResult,
    timeout_seconds: int | None = None,
) -> Path:
    """Persist a readable Markdown audit record for an ephemeral subagent invocation."""
    seq = next(SUBAGENT_SEQ)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    log_dir = caller.base_workflow.runtime_directory / EPHEMERAL_DIR_NAME
    log_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = log_dir / f"{stamp}-{seq:04d}-{caller.agent_name}-{result.harness}.md"
    status_line = (
        f"- Status: `[TIMED OUT after {timeout_seconds}s]`\n"
        if timeout_seconds is not None
        else "- Status: `completed`\n"
    )
    body = (
        f"# Ephemeral Subagent ({result.harness})\n\n"
        f"- Caller: `{caller.get_full_name()}` ({caller.role_name})\n"
        f"- Model: `{result.model or 'default'}`\n"
        f"{status_line}"
        f"- Working directory: `{cwd}`\n\n"
        f"## Prompt\n\n{prompt.strip()}\n\n"
        f"## Output\n\n{result.output.strip()}\n"
    )
    write_private_text(path, body)
    return path
