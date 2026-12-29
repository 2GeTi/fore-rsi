# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Managed inner-session discovery, outer <-> inner synchronization, and lifecycle cascades.

Single owner of steady-state coordination across existing managed inner Task-layer sessions:
  - Read-only `--reference` vs managed inner directory discovery and workflow spec resolution
  - Outer <-> inner `operator_intent.md`, cadence, and role-allocation synchronization
  - Symmetric pause, resume, stop, cleanup, and paused-stop finalization cascades

Flow:
  resolve managed inners (excluding read-only `--reference`)
      -> sync roles / cadence / operator intent (preserving independent inner task charters)
      -> cascade lifecycle actions (resume / stop / cleanup / finalize_paused)
"""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Any

from loguru import logger
from mcp.server.mcpserver.exceptions import ToolError

from forersi.config import WorkflowConfig
from forersi.sessions.host import HOST_STARTUP_TIMEOUT_SECONDS
from forersi.sessions.location import read_session_workflow_record
from forersi.sessions.manager import (
    find_terminal_session,
    stop_session,
    stop_workflow_and_terminal,
)
from forersi.utils.paths import safe_expanduser, write_private_text
from forersi.workflow_runtimes.base_workflow import BaseWorkflow
from forersi.workflow_runtimes.exploration_pool.coordinator_loop import enqueue_coordinator_event
from forersi.workflow_runtimes.exploration_pool.cycle_checkpoint import load_pool_checkpoint
from forersi.workflow_runtimes.exploration_pool.operator_intent import (
    bump_operator_intent_revision,
    is_task_charter_intent_source,
    operator_intent_file_path,
)
from forersi.workflow_runtimes.exploration_pool.task import (
    Task,
    TaskRevision,
    TaskSubmission,
)
from forersi.workflow_runtimes.exploration_pool.task_state import (
    DEFAULT_IMPASSE_RESTUDY_STREAK,
    DEFAULT_MAX_INFLIGHT_SYNTHESES,
    DEFAULT_MIN_NON_MERGE_NODES_BETWEEN_SYNTHESES,
    read_latest_task_revision,
    read_latest_task_revision_with_number,
    read_task_stop,
    resolve_exploration_cadence_policy,
)
from forersi.workflow_runtimes.handoffs.quota_recovery import (
    spawn_detached_session_resume,
    stop_detached_recovery_helpers,
)
from forersi.workflow_runtimes.knowledge.shared_docs import split_operator_intent_document
from forersi.workflow_runtimes.monitoring.budget_pacing import write_parent_outer_session_pointer
from forersi.workflow_runtimes.monitoring.session_monitor import resolve_monitored_session_target
from forersi.workflow_runtimes.runtime.agent_scheduler import AgentAllocation
from forersi.workflow_runtimes.runtime.loader import (
    canonicalize_workflow_spec,
    discover_builtin_workflows,
    load_workflow_class,
)
from forersi.workflow_runtimes.runtime.workflow_runner import WorkflowRunner
from forersi.workflow_runtimes.types import WorkflowState

from .checkpoint import DEFAULT_OUTER_WAKE_EVENTS, MIN_OUTER_WAKE_EVENTS, RsiCheckpoint

if TYPE_CHECKING:
    from .workflow import RsiDefaultWorkflow

__all__ = [
    "cleanup_managed_inner_sessions",
    "default_outer_wave_events",
    "detect_distinct_inner_task_file",
    "extract_reference_session_directories",
    "finalize_paused_managed_inner_sessions",
    "iter_saved_managed_inner_directories",
    "resolve_active_inner_dir",
    "resolve_bootstrap_inner_workflow_target",
    "resolve_coupled_inner_workflow_spec",
    "resolve_existing_inner_directories",
    "resume_paused_managed_inner_sessions",
    "stop_accidental_recursive_session",
    "stop_managed_inner_sessions",
    "sync_outer_cadence_to_managed_inner",
    "sync_outer_inner_roles_to_managed_inners",
    "sync_outer_operator_intent_to_inner",
    "validate_non_recursive_inner_session",
]

_INNER_TASK_FLAG_RE = re.compile(r"--task(?:\s+|=)[\"'`]?([^\s\"'`,;\\)]+)")


# ------------------------------------------------------------------
# Session discovery, outer <-> inner sync, and lifecycle cascades
# ------------------------------------------------------------------


async def stop_accidental_recursive_session(inner_dir: Path) -> None:
    """Stop a mistakenly spawned recursive `rsi-default` inner session immediately without stdout noise."""
    terminal_session: dict[str, object] | None = None
    with suppress(ImportError, OSError, subprocess.SubprocessError, ValueError, RuntimeError):
        terminal_session = await find_terminal_session(inner_dir.name)
    with suppress(ImportError, OSError, subprocess.SubprocessError, ValueError, RuntimeError):
        await stop_workflow_and_terminal(
            inner_dir.name,
            inner_dir.parent,
            terminal_session,
            best_effort=True,
            allow_relocated_record=True,
        )


async def validate_non_recursive_inner_session(
    workflow: RsiDefaultWorkflow,
    inner_ref: str,
    *,
    require_existing_record: bool = False,
) -> tuple[Path, str]:
    """Verify `inner_ref` is neither the outer session itself nor a recursive `rsi-default` session."""
    cleaned = inner_ref.strip()
    if not cleaned:
        raise ToolError("`target_inner_session` cannot be empty.")
    output_root = workflow.session_directory.parent.resolve()
    try:
        _, _, inner_dir = resolve_monitored_session_target(output_root, cleaned)
    except ValueError as error:
        raise ToolError(str(error)) from error
    resolved_inner = inner_dir.resolve()
    if resolved_inner == workflow.session_directory.resolve():
        raise ToolError(
            "Inner target session cannot be the outer `rsi-default` session itself; "
            "launch a distinct inner task session with an explicit Task-layer `--workflow` "
            "(such as the `#0` snapshot directory, `task-default`, or `task-inference`)."
        )

    record_file = (
        WorkflowRunner.runtime_directory(resolved_inner) / WorkflowConfig.SESSION_RECORD_NAME
    )
    checkpoint_file = (
        WorkflowRunner.runtime_directory(resolved_inner)
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / "checkpoint.json"
    )
    raw_record: dict[str, object] | None = None
    if record_file.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            parsed = json.loads(record_file.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                raw_record = parsed
    elif require_existing_record and not checkpoint_file.is_file():
        raise ToolError(
            f"Inner target session {cleaned!r} has no `runtime/{WorkflowConfig.SESSION_RECORD_NAME}` "
            f"at `{resolved_inner}`; launch it first with an explicit Task-layer `--workflow`."
        )

    has_saved_identity = raw_record is not None or checkpoint_file.is_file()
    inferred_name = (
        WorkflowRunner.infer_saved_workflow_name(resolved_inner, raw_record)
        if has_saved_identity
        else ""
    )
    raw_spec = str((raw_record or {}).get("workflow_spec") or "").strip()
    is_recursive_rsi = inferred_name == workflow.workflow_name or raw_spec == workflow.workflow_name
    if not is_recursive_rsi and raw_spec:
        with suppress(Exception):
            loaded_cls = await asyncio.to_thread(load_workflow_class, raw_spec)
            is_recursive_rsi = loaded_cls.workflow_name == workflow.workflow_name

    if is_recursive_rsi:
        if record_file.is_file():
            await stop_accidental_recursive_session(resolved_inner)
        raise ToolError(
            f"Inner target session {resolved_inner.name!r} uses `workflow_name == 'rsi-default'` "
            "(recursive launch stopped). Launch the inner task session with an explicit Task-layer "
            "`--workflow` (such as the `#0` snapshot directory, `task-default`, or `task-inference`)."
        )
    return resolved_inner, (inferred_name or WorkflowConfig.LEGACY_SAVED_WORKFLOW_FALLBACK)


def extract_reference_session_directories(
    session_directory: Path,
    extra_refs: Sequence[Path] = (),
) -> frozenset[Path]:
    """Return resolved read-only `--reference` directories from `workflow.json` plus `extra_refs`."""
    resolved_outer = session_directory.resolve()
    resolved_refs: set[Path] = {path.resolve() for path in extra_refs}
    outer_record = read_session_workflow_record(resolved_outer)
    raw_refs = outer_record.get("references") if isinstance(outer_record, Mapping) else None
    if isinstance(raw_refs, list):
        output_root = resolved_outer.parent
        for entry in raw_refs:
            if isinstance(entry, str) and entry.strip():
                with suppress(OSError, ValueError):
                    _, _, ref_dir = resolve_monitored_session_target(output_root, entry)
                    resolved_refs.add(ref_dir.resolve())
                continue
            raw_dir = entry.get("directory") if isinstance(entry, Mapping) else None
            if (
                isinstance(raw_dir, str)
                and raw_dir.strip()
                and (expanded_dir := safe_expanduser(raw_dir)) is not None
            ):
                with suppress(OSError):
                    resolved_refs.add(expanded_dir.resolve())
    return frozenset(resolved_refs)


def resolve_existing_inner_directories(
    session_directory: Path,
    raw_refs: Sequence[str],
    *,
    readonly_refs: frozenset[Path] = frozenset(),
) -> tuple[Path, ...]:
    """Resolve unique on-disk inner session directories outside `session_directory` and `readonly_refs`."""
    resolved_outer = session_directory.resolve()
    output_root = resolved_outer.parent
    found: list[Path] = []
    for raw_ref in raw_refs:
        cleaned = raw_ref.strip()
        if not cleaned:
            continue
        with suppress(OSError, ValueError, RuntimeError):
            _, _, inner_dir = resolve_monitored_session_target(output_root, cleaned)
            resolved_inner = inner_dir.resolve()
            if (
                resolved_inner.is_dir()
                and resolved_inner != resolved_outer
                and resolved_inner not in readonly_refs
                and resolved_inner not in found
            ):
                found.append(resolved_inner)
    return tuple(found)


def iter_saved_managed_inner_directories(
    session_directory: Path,
    saved_checkpoint: RsiCheckpoint | None = None,
) -> tuple[Path, ...]:
    """Resolve non-reference `managed_inner_sessions` directories recorded on `session_directory`."""
    checkpoint = saved_checkpoint
    if checkpoint is None:
        with suppress(OSError, ValueError, KeyError, TypeError):
            checkpoint = load_pool_checkpoint(session_directory, RsiCheckpoint)
    if checkpoint is None or not checkpoint.managed_inner_sessions:
        return ()
    return resolve_existing_inner_directories(
        session_directory,
        checkpoint.managed_inner_sessions,
        readonly_refs=extract_reference_session_directories(session_directory),
    )


def resolve_active_inner_dir(workflow: RsiDefaultWorkflow) -> Path | None:
    """Resolve the explicitly bound managed inner session directory on disk (never read-only `--reference`)."""
    if workflow.checkpoint.active_inner_session:
        _, _, target = resolve_monitored_session_target(
            workflow.session_directory.parent.resolve(),
            workflow.checkpoint.active_inner_session,
        )
        resolved_target = target.resolve()
        if (
            resolved_target.is_dir()
            and resolved_target != workflow.session_directory.resolve()
            and resolved_target not in workflow.reference_session_directories()
        ):
            return resolved_target
    return None


def resolve_coupled_inner_workflow_spec(
    *,
    outer_workflow_name: str,
    outer_workflow_cls: type[BaseWorkflow],
    task_text: str = "",
    reference_workflow_specs: Sequence[str] = (),
) -> str | None:
    """Resolve the coupled inner Task-layer workflow spec for pre-flight `forersi check` verification."""
    builtins = discover_builtin_workflows()

    def accept_candidate_spec(raw_candidate: str) -> str | None:
        cleaned = raw_candidate.strip().strip("\"'`").rstrip(".,;:)")
        if not cleaned or cleaned == outer_workflow_name or cleaned.startswith("sidecar-"):
            return None
        if cleaned in builtins:
            return cleaned
        with suppress(Exception):
            canonical = canonicalize_workflow_spec(cleaned)
            if canonical == outer_workflow_name or canonical.startswith("sidecar-"):
                return None
            loaded_cls = load_workflow_class(canonical)
            if (
                issubclass(loaded_cls, outer_workflow_cls)
                or loaded_cls.workflow_name == outer_workflow_name
                or loaded_cls.workflow_name.startswith("sidecar-")
            ):
                return None
            return canonical
        return None

    for raw_ref_spec in reference_workflow_specs:
        if (matched := accept_candidate_spec(raw_ref_spec)) is not None:
            return matched

    if task_text:
        for flag_match in re.finditer(
            r"(?:--workflow|source_workflow)\s*(?:=|:|\s)\s*[\"'`]?([^\s\"'`,;)]+)",
            task_text,
        ):
            if (matched := accept_candidate_spec(flag_match.group(1))) is not None:
                return matched
        for quoted_match in re.finditer(r"[`\"']([^`\"'\n]+)[`\"']", task_text):
            token = quoted_match.group(1).strip()
            if ("/" in token or "\\" in token or ":" in token) and (
                matched := accept_candidate_spec(token)
            ) is not None:
                return matched
        if re.search(r"\btask-inference\b", task_text):
            return "task-inference"
        if re.search(r"\btask-default\b", task_text):
            return "task-default"

    return WorkflowConfig.LEGACY_SAVED_WORKFLOW_FALLBACK


def default_outer_wave_events(
    workflow: RsiDefaultWorkflow,
    inner_dir: Path | None = None,
    *,
    node_duration_p50_seconds: float | None = None,
) -> int:
    """Compute default macro wave wakeup size scaled continuously from inner slots and node duration p50."""
    target_dir = inner_dir or workflow.resolve_active_inner_directory()
    explorer_slots = 0
    if target_dir is not None and target_dir.is_dir():
        states_file = WorkflowRunner.runtime_directory(target_dir) / "agent_states.json"
        if states_file.is_file():
            with suppress(OSError, UnicodeError, json.JSONDecodeError):
                payload = json.loads(states_file.read_text(encoding="utf-8"))
                members = payload.get("members") if isinstance(payload, dict) else None
                if isinstance(members, list):
                    explorer_slots = sum(
                        1
                        for entry in members
                        if isinstance(entry, dict)
                        and entry.get("role") == "Explorer"
                        and entry.get("state") not in ("retired", "failed")
                    )
        if explorer_slots <= 0:
            revision = read_latest_task_revision(target_dir)
            if isinstance(revision, Mapping):
                submission = revision.get("task_submission", revision)
                roles = (
                    submission.get("agent_team", {}).get("roles", {})
                    if isinstance(submission, Mapping)
                    and isinstance(submission.get("agent_team"), Mapping)
                    else {}
                )
                if isinstance(roles, Mapping):
                    raw_explorers = roles.get("Explorer")
                    if isinstance(raw_explorers, list):
                        for alloc in raw_explorers:
                            if isinstance(alloc, Mapping):
                                quota = alloc.get("quota")
                                if isinstance(quota, int) and not isinstance(quota, bool):
                                    explorer_slots += max(0, quota)
    fast_wave = max(DEFAULT_OUTER_WAKE_EVENTS, MIN_OUTER_WAKE_EVENTS, explorer_slots)
    p50 = (
        float(node_duration_p50_seconds)
        if node_duration_p50_seconds is not None and node_duration_p50_seconds > 0.0
        else 0.0
    )
    if p50 <= 0.0 and target_dir is not None and target_dir.is_dir():
        with suppress(OSError, ValueError, RuntimeError):
            snap = workflow.inner_monitor.snapshot(str(target_dir))
            if snap is not None and snap.settled_node_p50_seconds > 0.0:
                p50 = float(snap.settled_node_p50_seconds)
    if p50 > 0.0:
        # Smooth hyperbolic scaling: preserves full `fast_wave` for fast tasks (<=300s/node)
        # while contracting continuously toward `MIN_OUTER_WAKE_EVENTS` (2) on hour-scale nodes.
        return max(MIN_OUTER_WAKE_EVENTS, round(fast_wave * (1800.0 / (1800.0 + p50))))
    return fast_wave


def detect_distinct_inner_task_file(workflow: RsiDefaultWorkflow) -> Path | None:
    """Return a distinct `--task <path>` declared inside the outer RSI task requirements, if any."""
    outer_task = workflow.config.task.resolve() if workflow.config.task is not None else None
    if workflow.checkpoint.staged_inner_task_file:
        staged_raw = safe_expanduser(workflow.checkpoint.staged_inner_task_file)
        if staged_raw is not None:
            for candidate in (
                staged_raw.resolve()
                if staged_raw.is_absolute()
                else (workflow.session_directory / staged_raw).resolve(),
                (workflow.working_directory / staged_raw).resolve(),
                (Path.cwd() / staged_raw).resolve(),
            ):
                if candidate.is_file() and candidate != outer_task:
                    return candidate

    texts: list[str] = []
    if outer_task is not None and outer_task.is_file():
        with suppress(OSError):
            texts.append(outer_task.read_text(encoding="utf-8", errors="replace"))
    intent_file = workflow.session_directory / "shared" / "operator_intent.md"
    if intent_file.is_file():
        with suppress(OSError):
            texts.append(intent_file.read_text(encoding="utf-8", errors="replace"))
    outer_rev = workflow.task.current_task
    if outer_rev is not None:
        texts.append(outer_rev.task_submission.goal)
        texts.extend(outer_rev.task_submission.task_comments)

    for text in texts:
        for match in _INNER_TASK_FLAG_RE.finditer(text):
            token = match.group(1).strip().strip("\"'`")
            if not token or token.startswith("$"):
                continue
            raw_cand = safe_expanduser(token)
            if raw_cand is None:
                continue
            if raw_cand.is_absolute():
                search_candidates: list[Path] = [raw_cand.resolve()]
            else:
                search_candidates = [
                    (workflow.session_directory / raw_cand).resolve(),
                    (workflow.working_directory / raw_cand).resolve(),
                    (Path.cwd() / raw_cand).resolve(),
                ]
                if outer_task is not None:
                    search_candidates.extend(
                        (ancestor / raw_cand).resolve() for ancestor in outer_task.parents
                    )
            for resolved_cand in search_candidates:
                if resolved_cand.is_file() and resolved_cand != outer_task:
                    return resolved_cand
    return None


def resolve_bootstrap_inner_workflow_target(workflow: RsiDefaultWorkflow) -> str:
    """Resolve the inner Task-layer `--workflow` target before `#0` is registered on disk."""
    text_chunks: list[str] = []
    if workflow.config.task is not None and workflow.config.task.is_file():
        with suppress(OSError):
            text_chunks.append(workflow.config.task.read_text(encoding="utf-8", errors="replace"))
    intent_path = operator_intent_file_path(workflow.session_directory)
    if intent_path.is_file():
        with suppress(OSError):
            text_chunks.append(intent_path.read_text(encoding="utf-8", errors="replace"))
    if (rev := workflow.task.current_task) is not None:
        text_chunks.append(rev.task_submission.goal)
        text_chunks.extend(rev.task_submission.task_comments)

    ref_specs: list[str] = []
    for ref in workflow.reference_sessions:
        with suppress(OSError, ValueError):
            rec = WorkflowRunner.read_workflow_session(ref.directory)
            if isinstance(rec, Mapping):
                raw_spec = str(rec.get("workflow_spec") or "").strip()
                if raw_spec:
                    ref_specs.append(raw_spec)
            inferred = WorkflowRunner.infer_saved_workflow_name(ref.directory, rec)
            if inferred and inferred not in ref_specs:
                ref_specs.append(inferred)

    resolved = workflow.resolve_coupled_inner_workflow_spec(
        task_text="\n".join(chunk for chunk in text_chunks if chunk),
        reference_workflow_specs=tuple(ref_specs),
    )
    return resolved or WorkflowConfig.LEGACY_SAVED_WORKFLOW_FALLBACK


def sync_outer_inner_roles_to_managed_inners(
    workflow: RsiDefaultWorkflow,
    inner_roles: Mapping[str, Sequence[Any]],
    *,
    inner_dir: Path | None = None,
) -> list[Path]:
    """Propagate validated outer `inner_roles` updates onto already-running managed inner sessions."""
    if not inner_roles:
        return []
    validated: dict[str, list[AgentAllocation]] = {}
    for role_name, allocs in inner_roles.items():
        clean_role = str(role_name).strip()
        if not clean_role:
            continue
        parsed = [
            a if isinstance(a, AgentAllocation) else AgentAllocation.model_validate(a)
            for a in allocs
        ]
        if parsed:
            validated[clean_role] = parsed
    if not validated:
        return []
    readonly_refs = workflow.reference_session_directories()
    targets = (
        (inner_dir.resolve(),)
        if inner_dir is not None
        else workflow.list_existing_managed_inner_directories()
    )
    updated_dirs: list[Path] = []
    for target_inner in targets:
        if (
            not target_inner.is_dir()
            or target_inner == workflow.session_directory.resolve()
            or target_inner in readonly_refs
        ):
            continue
        try:
            inner_task = Task(target_inner, auto_start_clock=False)
            prior_rev = inner_task.current_task
            if prior_rev is None:
                continue
            next_rev = inner_task.update_runtime_preferences(team_roles=validated)
            if next_rev is not None and next_rev.revision_number != prior_rev.revision_number:
                updated_dirs.append(target_inner)
        except (OSError, ValueError, RuntimeError) as error:
            logger.warning(
                "Could not propagate outer inner_roles to {}: {}",
                target_inner,
                error,
            )
    return updated_dirs


def sync_outer_cadence_to_managed_inner(workflow: RsiDefaultWorkflow, inner_dir: Path) -> None:
    """Propagate authoritative outer cadence settings onto a newly attached managed inner session."""
    resolved_inner = inner_dir.resolve()
    if (
        not resolved_inner.is_dir()
        or resolved_inner == workflow.session_directory.resolve()
        or resolved_inner in workflow.reference_session_directories()
    ):
        return
    workflow.flush_pending_inner_knowledge_requests(resolved_inner)
    try:
        inner_task = Task(resolved_inner, auto_start_clock=False)
        inner_rev = inner_task.current_task
        if inner_rev is None:
            return
        workflow._cadence_synced_inners.add(resolved_inner)
        if inner_rev.revision_number != 1:
            return
        outer_rev_num, outer_rev_payload = read_latest_task_revision_with_number(
            workflow.session_directory
        )
        outer_pol = resolve_exploration_cadence_policy(
            workflow.session_directory,
            revision_payload=outer_rev_payload,
            revision_number=outer_rev_num if outer_rev_num > 0 else None,
            checkpoint_data=workflow.checkpoint.model_dump(mode="json"),
        )
        inner_c = inner_rev.task_submission.constraints
        outer_customized = outer_rev_num > 1 or outer_pol.has_overrides
        upd_max = (
            outer_pol.max_inflight_syntheses
            if (
                outer_pol.max_inflight_syntheses != DEFAULT_MAX_INFLIGHT_SYNTHESES
                or outer_customized
            )
            and inner_c.max_inflight_syntheses != outer_pol.max_inflight_syntheses
            else None
        )
        upd_gap = (
            outer_pol.min_non_merge_nodes_between_syntheses
            if (
                outer_pol.min_non_merge_nodes_between_syntheses
                != DEFAULT_MIN_NON_MERGE_NODES_BETWEEN_SYNTHESES
                or outer_customized
            )
            and inner_c.min_non_merge_nodes_between_syntheses
            != outer_pol.min_non_merge_nodes_between_syntheses
            else None
        )
        upd_streak = (
            outer_pol.impasse_restudy_streak
            if (
                outer_pol.impasse_restudy_streak != DEFAULT_IMPASSE_RESTUDY_STREAK
                or outer_customized
            )
            and inner_c.impasse_restudy_streak != outer_pol.impasse_restudy_streak
            else None
        )
        explicit_outer_kb = workflow.explicit_outer_knowledge_curation_interval(
            revision_number=outer_rev_num if outer_rev_num > 0 else None,
            revision_payload=outer_rev_payload,
        )
        upd_kb = (
            explicit_outer_kb
            if explicit_outer_kb is not None
            and inner_c.knowledge_curation_interval != explicit_outer_kb
            else None
        )
        upd_wd = (
            outer_pol.watchdog_reflection_interval
            if inner_c.watchdog_reflection_interval != outer_pol.watchdog_reflection_interval
            else None
        )
        if any(val is not None for val in (upd_max, upd_gap, upd_streak, upd_kb, upd_wd)):
            inner_task.update_runtime_preferences(
                max_inflight_syntheses=upd_max,
                min_non_merge_nodes_between_syntheses=upd_gap,
                impasse_restudy_streak=upd_streak,
                knowledge_curation_interval=upd_kb,
                watchdog_reflection_interval=upd_wd,
            )
    except (OSError, ValueError, RuntimeError) as error:
        logger.warning(
            "Could not sync outer cadence policy to managed inner session {}: {}",
            resolved_inner,
            error,
        )


def sync_outer_operator_intent_to_inner(
    workflow: RsiDefaultWorkflow,
    inner_dir: Path | None = None,
) -> None:
    """Mirror non-conflicting outer `operator_intent.md` notes into managed inner sessions."""
    outer_intent_path = operator_intent_file_path(workflow.session_directory)
    if not outer_intent_path.is_file():
        return
    try:
        outer_text = outer_intent_path.read_text(encoding="utf-8").strip()
    except OSError:
        return
    if not outer_text:
        return

    readonly_refs = workflow.reference_session_directories()
    targets = (
        (inner_dir.resolve(),)
        if inner_dir is not None
        else workflow.list_existing_managed_inner_directories()
    )
    outer_preamble, outer_parsed = split_operator_intent_document(outer_text)
    outer_non_charter = [
        (full_blk, src, body)
        for full_blk, src, body in outer_parsed
        if not is_task_charter_intent_source(src)
    ]
    raw_outer_charter = next(
        (
            (full_blk, src, body)
            for full_blk, src, body in reversed(outer_parsed)
            if is_task_charter_intent_source(src)
        ),
        None,
    )
    for target_inner in targets:
        if (
            not target_inner.is_dir()
            or target_inner == workflow.session_directory.resolve()
            or target_inner in readonly_refs
        ):
            continue
        independent_inner_charter = _inner_owns_independent_task_charter(workflow, target_inner)
        outer_charter_block = None if independent_inner_charter else raw_outer_charter
        inner_intent_path = operator_intent_file_path(target_inner)
        inner_record_exists = (
            WorkflowRunner.runtime_directory(target_inner) / WorkflowConfig.SESSION_RECORD_NAME
        ).is_file()
        try:
            if not inner_intent_path.is_file():
                if independent_inner_charter:
                    if not outer_non_charter:
                        continue
                    seed_blocks = [blk for blk, _, _ in outer_non_charter]
                    rendered_seed = (
                        "\n\n".join(
                            [outer_preamble, *seed_blocks] if outer_preamble else seed_blocks
                        ).rstrip()
                        + "\n"
                    )
                else:
                    rendered_seed = outer_text + "\n"
                inner_intent_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                write_private_text(inner_intent_path, rendered_seed)
                bump_operator_intent_revision(target_inner)
                if inner_record_exists:
                    latest_preview = (
                        outer_non_charter[-1][0][:600]
                        if independent_inner_charter and outer_non_charter
                        else (outer_parsed[-1][0][:600] if outer_parsed else outer_text[:600])
                    )
                    enqueue_coordinator_event(
                        target_inner,
                        kind="intent_notice",
                        source="outer-rsi/coordinator",
                        summary=(
                            f"Outer task requirements synced into `{inner_intent_path.resolve()}`:\n"
                            f"{latest_preview}"
                        ),
                        coalesce_key="outer_operator_intent_sync",
                        relay_to_team=False,
                    )
                continue
            existing_inner = inner_intent_path.read_text(encoding="utf-8")
            inner_preamble, inner_parsed = split_operator_intent_document(existing_inner)
            merged_entries: list[str] = []
            charter_changed = False
            replaced_charter = False
            for full_blk, inner_src, inner_body in inner_parsed:
                if outer_charter_block is not None and is_task_charter_intent_source(inner_src):
                    if not replaced_charter:
                        merged_entries.append(outer_charter_block[0])
                        replaced_charter = True
                        if " ".join(inner_body.split()) != " ".join(outer_charter_block[2].split()):
                            charter_changed = True
                    else:
                        charter_changed = True
                    continue
                merged_entries.append(full_blk)
            if outer_charter_block is not None and not replaced_charter:
                merged_entries.insert(0, outer_charter_block[0])
                charter_changed = True

            existing_bodies = {" ".join(blk.split("\n", 1)[-1].split()) for blk in merged_entries}
            missing_blocks: list[str] = []
            for full_block, _, outer_body in outer_non_charter:
                norm_body = " ".join(outer_body.split())
                if norm_body in existing_bodies:
                    continue
                missing_blocks.append(full_block)
                existing_bodies.add(norm_body)
            if charter_changed or missing_blocks:
                preamble = inner_preamble or outer_preamble
                all_blocks = [*merged_entries, *missing_blocks]
                merged = (
                    "\n\n".join([preamble, *all_blocks] if preamble else all_blocks).rstrip() + "\n"
                )
                write_private_text(inner_intent_path, merged)
                bump_operator_intent_revision(target_inner)
                preview_blocks = (
                    missing_blocks
                    if missing_blocks
                    else ([outer_charter_block[0]] if outer_charter_block is not None else [])
                )
                latest_preview = "\n\n".join(preview_blocks)[-900:]
                enqueue_coordinator_event(
                    target_inner,
                    kind="intent_notice",
                    source="outer-rsi/coordinator",
                    summary=(
                        f"Outer task requirements updated in `{inner_intent_path.resolve()}`:\n"
                        f"{latest_preview}"
                    ),
                    coalesce_key="outer_operator_intent_sync",
                    relay_to_team=False,
                )
        except OSError as error:
            logger.warning(
                "Could not mirror outer operator intent into {}: {}",
                inner_intent_path,
                error,
            )


async def resume_paused_managed_inner_sessions(workflow: RsiDefaultWorkflow) -> list[str]:
    """Symmetrically resume paused managed inner sessions when `forersi resume --session <outer>` runs."""
    if not workflow.checkpoint.managed_inner_sessions:
        return []
    managed_keys = {
        key
        for ref in workflow.checkpoint.managed_inner_sessions
        if (key := workflow.canonical_inner_session_key(ref)) is not None
    }
    active_key = workflow.canonical_inner_session_key(workflow.checkpoint.active_inner_session)
    candidates = (
        (active_key,)
        if active_key is not None and active_key in managed_keys
        else tuple(
            key
            for ref in workflow.checkpoint.managed_inner_sessions
            if (key := workflow.canonical_inner_session_key(ref)) is not None
        )
    )
    resumed: list[str] = []
    resumed_dirs: list[Path] = []
    output_root = workflow.session_directory.parent.resolve()
    for ref in candidates:
        with suppress(OSError, ValueError, RuntimeError):
            _, _, inner_dir = resolve_monitored_session_target(output_root, ref)
            resolved_inner = inner_dir.resolve()
            if (
                resolved_inner == workflow.session_directory.resolve()
                or not resolved_inner.is_dir()
            ):
                continue
            inner_record = WorkflowRunner.read_workflow_session(resolved_inner)
            if inner_record is None:
                continue
            if (
                WorkflowRunner.infer_saved_workflow_name(resolved_inner, inner_record)
                == workflow.workflow_name
            ):
                continue
            inner_state = str(inner_record.get("state") or "").strip().lower()
            if inner_state not in (
                WorkflowState.STOPPED.value,
                WorkflowState.INTERRUPTED.value,
            ):
                continue
            existing_stop = read_task_stop(resolved_inner)
            if existing_stop is not None and not existing_stop.is_budget_limit:
                continue
            write_parent_outer_session_pointer(resolved_inner, workflow.session_directory)
            sync_outer_operator_intent_to_inner(workflow, resolved_inner)
            inner_task = Task(resolved_inner, auto_start_clock=False)
            outer_rev = workflow.task.current_task
            inner_rev = inner_task.current_task
            if outer_rev is not None and inner_rev is not None:
                outer_c = outer_rev.task_submission.constraints
                inner_c = inner_rev.task_submission.constraints
                budget_updates: dict[str, object] = {}
                if inner_c.cost_budget is not None:
                    budget_updates["cost_budget"] = outer_c.cost_budget
                if inner_c.token_budget is not None:
                    budget_updates["token_budget"] = outer_c.token_budget
                if inner_c.time_budget is not None:
                    budget_updates["time_budget"] = outer_c.time_budget
                if inner_c.harness_budgets:
                    budget_updates["harness_budgets"] = outer_c.harness_budgets
                if budget_updates:
                    inner_task.publish_task(
                        inner_rev.task_submission.model_copy(
                            update={"constraints": inner_c.model_copy(update=budget_updates)}
                        ),
                        allow_clear_stop=True,
                    )
                elif existing_stop is not None and existing_stop.is_budget_limit:
                    inner_task.clear_stop()
            elif existing_stop is not None and existing_stop.is_budget_limit:
                inner_task.clear_stop()
            if bool(inner_record.get("standby_live")) or bool(
                inner_record.get("remote_ssh_target")
            ):
                write_private_text(
                    WorkflowRunner.resume_request_path(resolved_inner),
                    "resume\n",
                )
                resumed.append(resolved_inner.name)
                resumed_dirs.append(resolved_inner)
            elif await asyncio.to_thread(
                spawn_detached_session_resume,
                resolved_inner.name,
                resolved_inner.parent,
            ):
                resumed.append(resolved_inner.name)
                resumed_dirs.append(resolved_inner)
    if resumed_dirs:
        await _await_inner_resume_progress_aware(workflow, resumed_dirs)
        terminal_names: set[str] = set()
        for target_dir in resumed_dirs:
            rec = WorkflowRunner.read_workflow_session(target_dir)
            state = str((rec or {}).get("state") or "").strip().lower()
            if state in (WorkflowState.FAILED.value, WorkflowState.COMPLETED.value):
                terminal_names.add(target_dir.name)
        if terminal_names:
            resumed = [name for name in resumed if name not in terminal_names]
    return resumed


def _snapshot_inner_lifecycle_progress_token(inner_dir: Path) -> tuple[object, ...]:
    """Read an O(1) progress token across inner `runtime/` files and `report.md` to detect active shutdown/startup."""
    runtime_dir = WorkflowRunner.runtime_directory(inner_dir)
    rec = WorkflowRunner.read_workflow_session(inner_dir) or {}
    state = str(rec.get("state") or "").strip().lower()
    stopping_mode = str(rec.get("stopping_mode") or "").strip().lower()
    stop_req_present = WorkflowRunner.stop_request_path(inner_dir).is_file()
    resume_req_present = WorkflowRunner.resume_request_path(inner_dir).is_file()
    file_sigs: list[tuple[int, int]] = []
    for candidate in (
        runtime_dir / WorkflowConfig.SESSION_RECORD_NAME,
        runtime_dir / "agent_states.json",
        runtime_dir / WorkflowConfig.USAGE_RECORD_NAME,
        runtime_dir / WorkflowConfig.HOST_LOG_NAME,
        runtime_dir / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME / "checkpoint.json",
        inner_dir / "report.md",
    ):
        try:
            st = candidate.stat()
            file_sigs.append((int(st.st_mtime_ns), int(st.st_size)))
        except OSError:
            file_sigs.append((0, 0))
    return (state, stopping_mode, stop_req_present, resume_req_present, tuple(file_sigs))


async def _await_inner_resume_progress_aware(
    workflow: RsiDefaultWorkflow,
    resumed_dirs: Sequence[Path],
) -> None:
    """Wait for resumed detached inner sessions using progress-aware startup checks up to `HOST_STARTUP_TIMEOUT_SECONDS`."""
    hard_cap = monotonic() + float(HOST_STARTUP_TIMEOUT_SECONDS)
    stall_window = 20.0
    last_progress: dict[Path, tuple[tuple[object, ...], float]] = {
        d: (_snapshot_inner_lifecycle_progress_token(d), monotonic()) for d in resumed_dirs
    }
    pending_dirs = list(resumed_dirs)
    while (
        pending_dirs
        and monotonic() < hard_cap
        and not workflow.shutting_down
        and not workflow.stop_requested.is_set()
        and not workflow.task.should_stop
    ):
        now = monotonic()
        still_waiting: list[Path] = []
        for target_dir in pending_dirs:
            rec = WorkflowRunner.read_workflow_session(target_dir)
            state = str((rec or {}).get("state") or "").strip().lower()
            if state in (
                WorkflowState.RUNNING.value,
                WorkflowState.FAILED.value,
                WorkflowState.COMPLETED.value,
            ):
                continue
            token = _snapshot_inner_lifecycle_progress_token(target_dir)
            prev_token, last_change_at = last_progress[target_dir]
            if token != prev_token:
                last_progress[target_dir] = (token, now)
                still_waiting.append(target_dir)
            elif now - last_change_at < stall_window:
                still_waiting.append(target_dir)
        if not still_waiting:
            break
        pending_dirs = still_waiting
        await asyncio.sleep(0.2)


async def _await_inner_pause_progress_aware(
    inner_dir: Path,
    *,
    stall_grace_seconds: float = 20.0,
    max_wait_seconds: float | None = None,
) -> bool:
    """Wait cooperatively for `inner_dir` to finish pausing as long as shutdown progress advances."""
    hard_ceiling = (
        float(max_wait_seconds)
        if max_wait_seconds is not None
        else max(60.0, float(WorkflowConfig.STOP_TIMEOUT_SECONDS) * 2.0)
    )
    started = monotonic()
    hard_deadline = started + hard_ceiling
    last_token = _snapshot_inner_lifecycle_progress_token(inner_dir)
    last_progress_at = started
    while monotonic() < hard_deadline:
        current = WorkflowRunner.read_workflow_session(inner_dir)
        if (
            current is None
            or str(current.get("state") or "").strip().lower() != WorkflowState.RUNNING.value
        ):
            return True
        now = monotonic()
        token = _snapshot_inner_lifecycle_progress_token(inner_dir)
        if token != last_token:
            last_token = token
            last_progress_at = now
        elif now - last_progress_at >= stall_grace_seconds:
            return False
        await asyncio.sleep(0.2)
    return False


async def stop_managed_inner_sessions(
    workflow: RsiDefaultWorkflow,
    *,
    pause_only: bool = False,
) -> None:
    """Pause (`pause_only=True`) or terminally stop detached managed inner sessions."""
    readonly_refs = workflow.reference_session_directories()
    for ref in tuple(workflow.checkpoint.managed_inner_sessions):
        with suppress(OSError, ValueError, RuntimeError):
            snap = workflow.inner_monitor.snapshot(ref)
            if snap is None or not snap.exists:
                continue
            inner_dir = Path(snap.session_directory).resolve()
            if inner_dir == workflow.session_directory.resolve() or inner_dir in readonly_refs:
                continue
            if pause_only:
                if snap.state != WorkflowState.RUNNING.value:
                    continue
                write_private_text(WorkflowRunner.stop_request_path(inner_dir), "pause\n")
                paused_cleanly = await _await_inner_pause_progress_aware(inner_dir)
                if not paused_cleanly:
                    await WorkflowRunner.stop_workflow_session(
                        snap.session_name,
                        inner_dir.parent,
                        best_effort=True,
                        teardown_leases=False,
                    )
                continue
            if snap.state == WorkflowState.RUNNING.value:
                await stop_session(snap.session_name, inner_dir.parent)
            elif snap.state != WorkflowState.COMPLETED.value:
                inner_cls = WorkflowRunner.resolve_saved_workflow_class(inner_dir)
                target_cls = BaseWorkflow if issubclass(inner_cls, type(workflow)) else inner_cls
                await target_cls.cleanup_stopped_session_resources(
                    inner_dir,
                    reason=f"Outer RSI session {workflow.session_directory.name!r} concluded",
                )


async def cleanup_managed_inner_sessions(
    outer_workflow_cls: type[BaseWorkflow],
    session_directory: Path,
    *,
    reason: str,
    retire: bool = False,
) -> None:
    """Cascade explicit stop/delete resource teardown across managed non-reference inner sessions."""
    for resolved_inner in iter_saved_managed_inner_directories(session_directory):
        stop_detached_recovery_helpers(resolved_inner)
        inner_session = WorkflowRunner.read_workflow_session(resolved_inner)
        if inner_session is None:
            continue
        inner_state = str(inner_session.get("state") or "").strip().lower()
        if inner_state == WorkflowState.COMPLETED.value:
            continue
        if inner_state == WorkflowState.RUNNING.value or bool(inner_session.get("standby_live")):
            stopped_via_manager = False
            with suppress(OSError, ValueError, RuntimeError):
                await stop_session(
                    resolved_inner.name,
                    resolved_inner.parent,
                    honor_binding=False,
                )
                stopped_via_manager = True
            if not stopped_via_manager:
                with suppress(OSError, ValueError, RuntimeError):
                    await WorkflowRunner.stop_workflow_session(
                        resolved_inner.name,
                        resolved_inner.parent,
                        best_effort=True,
                        teardown_leases=False,
                    )
        inner_cls = WorkflowRunner.resolve_saved_workflow_class(resolved_inner, inner_session)
        target_cls = BaseWorkflow if issubclass(inner_cls, outer_workflow_cls) else inner_cls
        await target_cls.cleanup_stopped_session_resources(
            resolved_inner,
            reason=reason,
            retire=retire,
        )


async def finalize_paused_managed_inner_sessions(
    outer_workflow_cls: type[BaseWorkflow],
    session_directory: Path,
    reason: str,
    saved_checkpoint: RsiCheckpoint | None = None,
) -> None:
    """Cascade offline terminal stop across paused managed inner sessions."""
    for resolved_inner in iter_saved_managed_inner_directories(session_directory, saved_checkpoint):
        with suppress(OSError, ValueError, RuntimeError):
            stop_detached_recovery_helpers(resolved_inner)
            inner_session = WorkflowRunner.read_workflow_session(resolved_inner)
            if inner_session is None:
                continue
            inner_state = str(inner_session.get("state") or "").strip().lower()
            if inner_state == WorkflowState.COMPLETED.value:
                continue
            if inner_state == WorkflowState.RUNNING.value or bool(
                inner_session.get("standby_live")
            ):
                write_private_text(
                    WorkflowRunner.stop_request_path(resolved_inner),
                    "finish\n",
                )
                continue
            existing_stop = read_task_stop(resolved_inner)
            if existing_stop is not None and not existing_stop.is_budget_limit:
                WorkflowRunner.stop_request_path(resolved_inner).unlink(missing_ok=True)
                continue
            inner_cls = WorkflowRunner.resolve_saved_workflow_class(resolved_inner, inner_session)
            if issubclass(inner_cls, outer_workflow_cls):
                await BaseWorkflow.finalize_paused_session_stop(resolved_inner, reason)
            else:
                await inner_cls.finalize_paused_session_stop(resolved_inner, reason)
            WorkflowRunner.stop_request_path(resolved_inner).unlink(missing_ok=True)


# ------------------------------------------------------------------
# Private charter-comparison helpers
# ------------------------------------------------------------------


def _same_task_charter_submission(left: TaskSubmission, right: TaskSubmission) -> bool:
    """Return whether two `TaskSubmission` objects carry identical active task-charter clauses."""
    left_comments = [" ".join(c.split()) for c in left.task_comments if c and c.strip()]
    right_comments = [" ".join(c.split()) for c in right.task_comments if c and c.strip()]
    return (
        " ".join(left.goal.split()) == " ".join(right.goal.split())
        and left_comments == right_comments
        and list(left.constraints.stop_conditions) == list(right.constraints.stop_conditions)
        and dict(left.constraints.common_constraints) == dict(right.constraints.common_constraints)
    )


def _inner_owns_independent_task_charter(workflow: RsiDefaultWorkflow, target_inner: Path) -> bool:
    """Return `True` when `target_inner` owns an independent benchmark task charter distinct from outer RSI."""
    if detect_distinct_inner_task_file(workflow) is not None:
        return True
    inner_source_task = WorkflowRunner.runtime_directory(target_inner) / "task" / "source_task.md"
    if inner_source_task.is_file():
        outer_source_candidates = [
            WorkflowRunner.runtime_directory(workflow.session_directory)
            / "task"
            / "source_task.md",
            *([workflow.config.task.expanduser()] if workflow.config.task is not None else []),
        ]
        outer_source = next((p for p in outer_source_candidates if p.is_file()), None)
        if outer_source is None:
            return True
        try:
            inner_src_norm = " ".join(
                inner_source_task.read_text(encoding="utf-8", errors="replace").split()
            )
            outer_src_norm = " ".join(
                outer_source.read_text(encoding="utf-8", errors="replace").split()
            )
            if inner_src_norm and inner_src_norm != outer_src_norm:
                return True
        except (OSError, UnicodeDecodeError) as error:
            logger.warning(
                "Could not compare task source files ({} vs {}); preserving inner charter: {}",
                inner_source_task,
                outer_source,
                error,
            )
            return True

    inner_rev: TaskRevision | None = None
    try:
        inner_task = Task(target_inner, auto_start_clock=False)
        inner_rev = inner_task.current_task
    except (OSError, ValueError, RuntimeError) as error:
        logger.warning(
            "Could not load inner task revisions from {}; preserving inner charter: {}",
            target_inner,
            error,
        )
    if inner_rev is None:
        return True
    outer_revisions = tuple(workflow.task.task_revisions)
    if not outer_revisions:
        return True
    return not any(
        _same_task_charter_submission(inner_rev.task_submission, outer_rev.task_submission)
        for outer_rev in outer_revisions
    )
