# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Watchdog review-turn baseline orchestration, change attribution, and crash-orphan recovery.

Coordinates persisted pre-review snapshots (`baseline_store.py`), write-tool transcript
attribution (`write_attribution.py`), and atomic rollback (`rollback_engine.py`):

    `ensure_pending_watchdog_baseline` (at review `#N` start)
        +-- matching `manifest.json` exists --> reload persisted baseline without overwriting
        +-- fresh review `#N`               --> snapshot mutable files & save portable manifest
    `advance_baseline_before_settlement` (once on first Step-5 entry when concurrent edits occurred)
        --> fold non-`Auditor` teammate writes into baseline & lock `settlement_entered=True`
    `detect_changed_target_mutable_files`
        --> compare live session/Git digests against baseline & attribute only `Auditor` writes
    `rollback_uncommitted_watchdog_mutations` / `rollback_orphaned_watchdog_baseline`
        --> detect `Auditor` changes -> `rollback_unapproved_watchdog_edits` -> clear baseline dir
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.config import WorkflowConfig
from forersi.utils.paths import remove_directory_tree
from forersi.workflow_runtimes.task_pool_workflow import read_operator_intent_revision

from .baseline_store import (
    BASELINE_BACKUPS_DIR_NAME,
    PENDING_BASELINE_DIR_NAME,
    TargetMutableSnapshot,
    clear_pending_watchdog_baseline,
    collect_active_item_ids,
    collect_current_session_digests,
    collect_git_workspace_change_sets,
    collect_reclaimed_retired_workspace_roots,
    current_target_pool_signature,
    has_running_target_workers,
    load_persisted_baseline,
    normalize_rollback_path,
    pending_baseline_directory,
    record_orphan_rollback_feedback,
    save_persisted_baseline,
    snapshot_target_mutable_files,
)
from .rollback_engine import rollback_unapproved_watchdog_edits
from .write_attribution import (
    capture_auditor_transcript_offsets,
    collect_auditor_write_tool_payloads,
    discover_saved_auditor_transcript_files,
    git_head_mutated_in_write_payloads,
    path_referenced_in_write_payloads,
)

if TYPE_CHECKING:
    from ...workflow import SidecarWatchdogWorkflow
    from .agent import AuditorAgent

__all__ = [
    "advance_baseline_before_settlement",
    "collect_auditor_head_reset_roots",
    "detect_changed_target_mutable_files",
    "ensure_pending_watchdog_baseline",
    "rollback_orphaned_watchdog_baseline",
    "rollback_uncommitted_watchdog_mutations",
]


def ensure_pending_watchdog_baseline(
    target_dir: Path,
    *,
    review_number: int,
    workflow: SidecarWatchdogWorkflow,
    auditor: AuditorAgent | None = None,
) -> TargetMutableSnapshot:
    """Load an existing persisted baseline for `(review_number, target_dir)` or capture a fresh one."""
    resolved_target = target_dir.expanduser().resolve()
    baseline_root = pending_baseline_directory(workflow.session_directory)
    existing = load_persisted_baseline(
        baseline_root,
        target_dir=resolved_target,
        sidecar_session_dir=workflow.session_directory,
    )
    if (
        existing is not None
        and existing.review_number == review_number
        and existing.target_directory == str(resolved_target)
    ):
        return existing

    remove_directory_tree(baseline_root, ignore_errors=True)
    backups_dir = baseline_root / BASELINE_BACKUPS_DIR_NAME
    backups_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    captured = snapshot_target_mutable_files(
        resolved_target,
        workflow=workflow,
        auditor=auditor,
        review_number=review_number,
        backup_directory=backups_dir,
    )
    save_persisted_baseline(
        baseline_root,
        captured,
        sidecar_session_dir=workflow.session_directory,
    )
    return captured


def advance_baseline_before_settlement(
    baseline_snapshot: TargetMutableSnapshot,
    target_dir: Path,
    *,
    workflow: SidecarWatchdogWorkflow,
    auditor: AuditorAgent,
) -> TargetMutableSnapshot:
    """Fold concurrent non-`Auditor` teammate writes from Steps 1-4 once, then lock `settlement_entered`.

    Settlement lock flow:
        already `settlement_entered` --> return unchanged
        no concurrent worker/steering activity --> register new transcript offsets -> lock & save
        concurrent activity observed
            --> fresh snapshot + `collect_auditor_write_tool_payloads`
            --> `merge_non_auditor_digests` preserving `Auditor`-owned changes
            --> fold newly settled workspaces & lock `settlement_entered=True` -> save manifest
    """
    if baseline_snapshot.settlement_entered:
        return baseline_snapshot

    resolved_target = target_dir.expanduser().resolve()
    baseline_root = pending_baseline_directory(workflow.session_directory)
    updated_offsets = dict(baseline_snapshot.auditor_transcript_offsets)
    for transcript_path in capture_auditor_transcript_offsets(auditor):
        updated_offsets.setdefault(transcript_path, 0)
    current_intent_revision = read_operator_intent_revision(resolved_target)
    concurrent_activity = (
        baseline_snapshot.workers_active_at_snapshot
        or has_running_target_workers(workflow, resolved_target)
        or current_target_pool_signature(workflow, resolved_target)
        != baseline_snapshot.pool_signature
        or current_intent_revision != baseline_snapshot.parent_steering_revision
    )
    if not concurrent_activity:
        locked = replace(
            baseline_snapshot,
            digests=dict(baseline_snapshot.digests),
            git_workspaces=dict(baseline_snapshot.git_workspaces),
            settlement_entered=True,
            auditor_transcript_offsets=updated_offsets,
        )
        save_persisted_baseline(
            baseline_root,
            locked,
            sidecar_session_dir=workflow.session_directory,
        )
        return locked

    backups_dir = (
        Path(baseline_snapshot.backup_directory)
        if baseline_snapshot.backup_directory
        else baseline_root / BASELINE_BACKUPS_DIR_NAME
    )
    fresh = snapshot_target_mutable_files(
        resolved_target,
        workflow=workflow,
        auditor=auditor,
        review_number=baseline_snapshot.review_number,
        backup_directory=backups_dir,
    )
    write_payloads, _ = collect_auditor_write_tool_payloads(
        auditor,
        updated_offsets,
        sidecar_session_dir=workflow.session_directory,
    )
    reclaimed_non_git_roots = collect_reclaimed_retired_workspace_roots(
        resolved_target,
        workflow=workflow,
        non_git_workspaces=baseline_snapshot.non_git_workspaces,
    )
    merged_digests = merge_non_auditor_digests(
        baseline_snapshot,
        fresh,
        resolved_target=resolved_target,
        workflow=workflow,
        reclaimed_non_git_roots=reclaimed_non_git_roots,
        write_payloads=write_payloads,
    )
    existing_git_roots = tuple(
        Path(raw_root).resolve() for raw_root in baseline_snapshot.git_workspaces
    )
    new_workspace_deleted_git_paths = tuple(
        path
        for path in fresh.deleted_git_paths
        if not any(Path(path).is_relative_to(git_root) for git_root in existing_git_roots)
    )
    surviving_non_git_workspaces = tuple(
        raw_non_git
        for raw_non_git in baseline_snapshot.non_git_workspaces
        if Path(raw_non_git).resolve() not in reclaimed_non_git_roots
    )
    merged_git_workspaces = dict(fresh.git_workspaces)
    for raw_root, baseline_head in baseline_snapshot.git_workspaces.items():
        resolved_git_root = Path(raw_root).resolve()
        fresh_head = fresh.git_workspaces.get(raw_root)
        if (
            fresh_head is not None
            and fresh_head != baseline_head
            and not resolved_git_root.is_relative_to(resolved_target)
            and not git_head_mutated_in_write_payloads(resolved_git_root, write_payloads)
        ):
            merged_git_workspaces[raw_root] = fresh_head
        else:
            merged_git_workspaces[raw_root] = baseline_head
    advanced = TargetMutableSnapshot(
        target_directory=str(resolved_target),
        source_target_directory=baseline_snapshot.source_target_directory or str(resolved_target),
        review_number=baseline_snapshot.review_number,
        backup_directory=str(backups_dir),
        digests=merged_digests,
        git_workspaces=merged_git_workspaces,
        non_git_workspaces=tuple(
            dict.fromkeys((*surviving_non_git_workspaces, *fresh.non_git_workspaces))
        ),
        deleted_git_paths=tuple(
            dict.fromkeys((*baseline_snapshot.deleted_git_paths, *new_workspace_deleted_git_paths))
        ),
        has_workflow_context=True,
        settlement_entered=True,
        parent_steering_revision=fresh.parent_steering_revision,
        workers_active_at_snapshot=True,
        pool_signature=fresh.pool_signature,
        auditor_transcript_offsets=updated_offsets,
    )
    save_persisted_baseline(
        baseline_root,
        advanced,
        sidecar_session_dir=workflow.session_directory,
    )
    return advanced


def detect_changed_target_mutable_files(
    baseline_snapshot: TargetMutableSnapshot | None,
    target_dir: Path,
    *,
    workflow: SidecarWatchdogWorkflow | None = None,
    auditor: AuditorAgent | None = None,
    sidecar_session_dir: Path | None = None,
) -> list[str]:
    """Return sorted `Auditor`-attributable file changes across `<target_dir>` and unleased workspaces.

    Attribution flow:
        diff session digests + Git workspace dirty/HEAD deltas --> `raw_candidates`
            +-- empty --> return `[]`
            +-- `operator_intent.md` with runtime revision bump --> attribute only on write-tool match
            +-- external repo outside `target_dir` with readable transcript --> attribute only on match
            +-- no concurrent workers --> attribute remaining candidates
            +-- concurrent workers active
                --> scan live, offset-recorded, and saved `<sidecar>` `auditors/*` transcripts
                +-- orphan recovery (`auditor=None`) with zero readable transcripts --> fail closed
                +-- readable transcript(s) present
                    --> attribute `.workflow-switch`, unleased in-session workspaces, unchanged
                        `operator_intent.md`, and write/edit/mutating-shell payload matches
    """
    if baseline_snapshot is None:
        return []
    resolved_target = target_dir.expanduser().resolve()
    effective_sidecar_dir = resolve_effective_sidecar_dir(
        baseline_snapshot,
        workflow=workflow,
        sidecar_session_dir=sidecar_session_dir,
    )
    reclaimed_non_git_roots = collect_reclaimed_retired_workspace_roots(
        resolved_target,
        workflow=workflow,
        non_git_workspaces=baseline_snapshot.non_git_workspaces,
    )
    current_digests = collect_current_session_digests(
        resolved_target,
        non_git_workspaces=baseline_snapshot.non_git_workspaces,
    )
    excluded_digest_roots = (
        *(Path(git_root).resolve() for git_root in baseline_snapshot.git_workspaces),
        *reclaimed_non_git_roots,
    )
    baseline_session_keys = {
        key
        for key in baseline_snapshot.digests
        if not any(
            Path(key).is_relative_to(excluded_root) for excluded_root in excluded_digest_roots
        )
    }
    raw_candidates: set[str] = {
        path
        for path in (baseline_session_keys | set(current_digests))
        if baseline_snapshot.digests.get(path) != current_digests.get(path)
    }
    git_changed_paths, head_diff_paths_by_root = collect_git_workspace_change_sets(
        baseline_snapshot
    )
    raw_candidates.update(git_changed_paths)
    if not raw_candidates:
        return []

    current_offsets = capture_auditor_transcript_offsets(auditor)
    saved_transcripts = (
        discover_saved_auditor_transcript_files(effective_sidecar_dir)
        if effective_sidecar_dir is not None
        else ()
    )
    has_live_transcript = bool(
        current_offsets or baseline_snapshot.auditor_transcript_offsets or saved_transcripts
    )
    current_pool = current_target_pool_signature(workflow, resolved_target)
    pool_advanced = (
        baseline_snapshot.has_workflow_context
        and has_live_transcript
        and current_pool != baseline_snapshot.pool_signature
    )
    concurrent_workers_active = baseline_snapshot.workers_active_at_snapshot or (
        baseline_snapshot.has_workflow_context
        and has_live_transcript
        and (
            has_running_target_workers(workflow, resolved_target, allow_snapshot_probe=True)
            or pool_advanced
        )
    )
    current_intent_revision = read_operator_intent_revision(resolved_target)
    steering_changed = current_intent_revision != baseline_snapshot.parent_steering_revision
    _, live_active_item_ids = collect_active_item_ids(resolved_target, workflow=workflow)
    has_external_workspace_candidates = any(
        not Path(path).is_relative_to(resolved_target) for path in raw_candidates
    )
    write_payloads: tuple[str, ...] = ()
    has_readable_transcript = False
    if concurrent_workers_active or steering_changed or has_external_workspace_candidates:
        write_payloads, has_readable_transcript = collect_auditor_write_tool_payloads(
            auditor,
            baseline_snapshot.auditor_transcript_offsets,
            sidecar_session_dir=effective_sidecar_dir,
        )
    fail_closed_orphan = (
        auditor is None and concurrent_workers_active and not has_readable_transcript
    )
    return attribute_target_mutable_candidates(
        raw_candidates,
        baseline_snapshot=baseline_snapshot,
        resolved_target=resolved_target,
        head_diff_paths_by_root=head_diff_paths_by_root,
        live_active_item_ids=live_active_item_ids,
        concurrent_workers_active=concurrent_workers_active,
        steering_changed=steering_changed,
        fail_closed_orphan=fail_closed_orphan,
        write_payloads=write_payloads,
        has_readable_transcript=has_readable_transcript,
    )


def collect_auditor_head_reset_roots(
    baseline_snapshot: TargetMutableSnapshot | None,
    target_dir: Path,
    *,
    workflow: SidecarWatchdogWorkflow | None = None,
    auditor: AuditorAgent | None = None,
    sidecar_session_dir: Path | None = None,
) -> tuple[Path, ...]:
    """Return external Git roots whose `HEAD` mutation is evidenced in `Auditor` write payloads."""
    if baseline_snapshot is None or not baseline_snapshot.git_workspaces:
        return ()
    resolved_target = target_dir.expanduser().resolve()
    external_git_roots = tuple(
        resolved_root
        for raw_root in baseline_snapshot.git_workspaces
        if not (resolved_root := Path(raw_root).resolve()).is_relative_to(resolved_target)
    )
    if not external_git_roots:
        return ()
    effective_sidecar_dir = resolve_effective_sidecar_dir(
        baseline_snapshot,
        workflow=workflow,
        sidecar_session_dir=sidecar_session_dir,
    )
    write_payloads, _ = collect_auditor_write_tool_payloads(
        auditor,
        baseline_snapshot.auditor_transcript_offsets,
        sidecar_session_dir=effective_sidecar_dir,
    )
    return tuple(
        git_root
        for git_root in external_git_roots
        if git_head_mutated_in_write_payloads(git_root, write_payloads)
    )


def rollback_uncommitted_watchdog_mutations(
    workflow: SidecarWatchdogWorkflow,
    target_dir: Path,
    *,
    auditor: AuditorAgent | None = None,
) -> list[str]:
    """Roll back uncommitted `Auditor` edits when a review cycle aborts before settlement."""
    baseline = load_persisted_baseline(
        pending_baseline_directory(workflow.session_directory),
        target_dir=target_dir,
        sidecar_session_dir=workflow.session_directory,
    )
    if baseline is None and auditor is not None:
        baseline = auditor.pre_turn_mutable_snapshot
    if baseline is None:
        return []
    changed_paths = detect_changed_target_mutable_files(
        baseline,
        target_dir,
        workflow=workflow,
        auditor=auditor,
        sidecar_session_dir=workflow.session_directory,
    )
    allowed_head_reset_roots = collect_auditor_head_reset_roots(
        baseline,
        target_dir,
        workflow=workflow,
        auditor=auditor,
        sidecar_session_dir=workflow.session_directory,
    )
    rolled_back = rollback_unapproved_watchdog_edits(
        baseline,
        changed_paths,
        target_dir,
        allowed_head_reset_roots=allowed_head_reset_roots,
    )
    clear_pending_watchdog_baseline(workflow.session_directory)
    if auditor is not None:
        auditor.clear_turn_mutable_snapshot()
    return rolled_back


def rollback_orphaned_watchdog_baseline(
    sidecar_session_dir: Path,
    target_dir: Path | None = None,
    *,
    workflow: SidecarWatchdogWorkflow | None = None,
) -> list[str]:
    """Roll back any crash-orphaned `pending_audit_baseline` left on disk by an interrupted Watchdog.

    Crash-recovery flow:
        load `<sidecar>/runtime/workflow/pending_audit_baseline/manifest.json`
            +-- missing or target absent --> clear baseline dir -> return `[]`
            +-- present --> `detect_changed_target_mutable_files(..., sidecar_session_dir=<sidecar>)`
                            --> `rollback_unapproved_watchdog_edits` -> clear baseline dir
                            --> persist `orphan_notice` into `<sidecar>` checkpoint `pending_feedback`
    """
    resolved_sidecar = sidecar_session_dir.expanduser().resolve()
    baseline_root = pending_baseline_directory(resolved_sidecar)
    baseline = load_persisted_baseline(
        baseline_root,
        target_dir=target_dir,
        sidecar_session_dir=resolved_sidecar,
    )
    if baseline is None:
        return []
    effective_target_raw = target_dir if target_dir is not None else Path(baseline.target_directory)
    if not str(effective_target_raw).strip():
        clear_pending_watchdog_baseline(resolved_sidecar)
        return []
    resolved_target = effective_target_raw.expanduser().resolve()
    if not resolved_target.is_dir():
        clear_pending_watchdog_baseline(resolved_sidecar)
        return []
    changed_paths = detect_changed_target_mutable_files(
        baseline,
        resolved_target,
        workflow=workflow,
        sidecar_session_dir=resolved_sidecar,
    )
    allowed_head_reset_roots = collect_auditor_head_reset_roots(
        baseline,
        resolved_target,
        workflow=workflow,
        sidecar_session_dir=resolved_sidecar,
    )
    rolled_back = rollback_unapproved_watchdog_edits(
        baseline,
        changed_paths,
        resolved_target,
        allowed_head_reset_roots=allowed_head_reset_roots,
    )
    clear_pending_watchdog_baseline(resolved_sidecar)
    if rolled_back:
        record_orphan_rollback_feedback(resolved_sidecar, rolled_back)
    return rolled_back


def attribute_target_mutable_candidates(
    raw_candidates: set[str],
    *,
    baseline_snapshot: TargetMutableSnapshot,
    resolved_target: Path,
    head_diff_paths_by_root: dict[Path, set[str]],
    live_active_item_ids: set[str],
    concurrent_workers_active: bool,
    steering_changed: bool,
    fail_closed_orphan: bool,
    write_payloads: tuple[str, ...],
    has_readable_transcript: bool,
) -> list[str]:
    """Filter `raw_candidates` down to paths attributable to `Auditor` without clobbering concurrent writes."""
    switch_path = str(
        normalize_rollback_path(
            resolved_target / WorkflowConfig.RUNTIME_DIR_NAME / ".workflow-switch"
        )
    )
    intent_path = str(normalize_rollback_path(resolved_target / "shared" / "operator_intent.md"))
    settled_workspace_roots = tuple(
        workspace_root
        for raw_root in (
            *baseline_snapshot.git_workspaces,
            *baseline_snapshot.non_git_workspaces,
        )
        if (workspace_root := Path(raw_root).resolve()).is_relative_to(resolved_target)
        and workspace_root.name.split("-", 1)[0] not in live_active_item_ids
    )
    external_workspace_roots = tuple(
        workspace_root
        for raw_root in (
            *baseline_snapshot.git_workspaces,
            *baseline_snapshot.non_git_workspaces,
        )
        if not (workspace_root := Path(raw_root).resolve()).is_relative_to(resolved_target)
    )
    external_git_roots = {
        workspace_root
        for raw_root in baseline_snapshot.git_workspaces
        if not (workspace_root := Path(raw_root).resolve()).is_relative_to(resolved_target)
    }
    auditor_external_head_diff_paths: set[str] = set()
    if baseline_snapshot.has_workflow_context and has_readable_transcript:
        for external_root in external_git_roots:
            head_diff_paths = head_diff_paths_by_root.get(external_root)
            if head_diff_paths and git_head_mutated_in_write_payloads(
                external_root, write_payloads
            ):
                auditor_external_head_diff_paths.update(head_diff_paths)
    source_target_directory = baseline_snapshot.source_target_directory

    attributed: list[str] = []
    for path in sorted(raw_candidates):
        if path == intent_path and steering_changed:
            if path_referenced_in_write_payloads(
                path,
                resolved_target,
                write_payloads,
                source_target_directory=source_target_directory,
                external_workspace_roots=external_workspace_roots,
            ):
                attributed.append(path)
            continue
        if (
            not Path(path).is_relative_to(resolved_target)
            and baseline_snapshot.has_workflow_context
            and has_readable_transcript
        ):
            if path in auditor_external_head_diff_paths or path_referenced_in_write_payloads(
                path,
                resolved_target,
                write_payloads,
                source_target_directory=source_target_directory,
                external_workspace_roots=external_workspace_roots,
            ):
                attributed.append(path)
            continue
        in_settled_workspace = any(
            Path(path).is_relative_to(workspace_root) for workspace_root in settled_workspace_roots
        )
        if (
            path == switch_path
            or (path == intent_path and not steering_changed)
            or in_settled_workspace
            or not concurrent_workers_active
            or fail_closed_orphan
            or path_referenced_in_write_payloads(
                path,
                resolved_target,
                write_payloads,
                source_target_directory=source_target_directory,
                external_workspace_roots=external_workspace_roots,
            )
        ):
            attributed.append(path)
    return attributed


def merge_non_auditor_digests(
    baseline_snapshot: TargetMutableSnapshot,
    fresh: TargetMutableSnapshot,
    *,
    resolved_target: Path,
    workflow: SidecarWatchdogWorkflow,
    reclaimed_non_git_roots: set[Path],
    write_payloads: tuple[str, ...],
) -> dict[str, str]:
    """Fold concurrent non-`Auditor` file updates into `baseline_snapshot.digests` before Step 5."""
    switch_path = str(
        normalize_rollback_path(
            resolved_target / WorkflowConfig.RUNTIME_DIR_NAME / ".workflow-switch"
        )
    )
    intent_path = str(normalize_rollback_path(resolved_target / "shared" / "operator_intent.md"))
    steering_unchanged = (
        fresh.parent_steering_revision == baseline_snapshot.parent_steering_revision
    )
    _, live_active_item_ids = collect_active_item_ids(resolved_target, workflow=workflow)
    settled_workspace_roots = tuple(
        workspace_root
        for raw_root in (
            *baseline_snapshot.git_workspaces,
            *(
                raw_non_git
                for raw_non_git in baseline_snapshot.non_git_workspaces
                if Path(raw_non_git).resolve() not in reclaimed_non_git_roots
            ),
        )
        if (workspace_root := Path(raw_root).resolve()).is_relative_to(resolved_target)
        and workspace_root.name.split("-", 1)[0] not in live_active_item_ids
    )
    external_workspace_roots = tuple(
        workspace_root
        for raw_root in (
            *baseline_snapshot.git_workspaces,
            *baseline_snapshot.non_git_workspaces,
        )
        if not (workspace_root := Path(raw_root).resolve()).is_relative_to(resolved_target)
    )
    source_target_directory = baseline_snapshot.source_target_directory
    merged_digests = dict(baseline_snapshot.digests)
    for path in sorted(set(baseline_snapshot.digests) | set(fresh.digests)):
        if baseline_snapshot.digests.get(path) == fresh.digests.get(path):
            continue
        in_settled_workspace = any(
            Path(path).is_relative_to(workspace_root) for workspace_root in settled_workspace_roots
        )
        auditor_owned = (
            path == switch_path
            or (path == intent_path and steering_unchanged)
            or in_settled_workspace
            or path_referenced_in_write_payloads(
                path,
                resolved_target,
                write_payloads,
                source_target_directory=source_target_directory,
                external_workspace_roots=external_workspace_roots,
            )
        )
        if auditor_owned:
            continue
        if path in fresh.digests:
            merged_digests[path] = fresh.digests[path]
        else:
            merged_digests.pop(path, None)
    return merged_digests


def resolve_effective_sidecar_dir(
    baseline_snapshot: TargetMutableSnapshot,
    *,
    workflow: SidecarWatchdogWorkflow | None,
    sidecar_session_dir: Path | None,
) -> Path | None:
    """Resolve `<sidecar_session>` owning `baseline_snapshot` for transcript discovery."""
    if sidecar_session_dir is not None:
        return sidecar_session_dir.expanduser().resolve()
    if workflow is not None:
        return workflow.session_directory.resolve()
    if baseline_snapshot.backup_directory:
        backup_path = Path(baseline_snapshot.backup_directory).expanduser().resolve()
        if (
            backup_path.name == BASELINE_BACKUPS_DIR_NAME
            and backup_path.parent.name == PENDING_BASELINE_DIR_NAME
            and backup_path.parent.parent.name == WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
            and backup_path.parent.parent.parent.name == WorkflowConfig.RUNTIME_DIR_NAME
        ):
            return backup_path.parent.parent.parent.parent
    return None
