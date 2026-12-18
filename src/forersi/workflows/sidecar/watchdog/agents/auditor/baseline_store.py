# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Persistent pre-edit baseline store, content hashing, and Git/session diffing for Watchdog."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from collections.abc import Collection, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

from forersi.config import WorkflowConfig
from forersi.utils.paths import remove_directory_tree, replace_path, write_private_text
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS
from forersi.workflow_runtimes.base_agent import AgentState
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    ExplorationPool,
)
from forersi.workflow_runtimes.knowledge_base import (
    IGNORED_KNOWLEDGE_ASSET_NAMES,
    KNOWLEDGE_BASE_DIR_NAME,
)
from forersi.workflow_runtimes.session_location import (
    PORTABLE_BASELINE_WORKSPACE_NAME,
    current_host_name,
)
from forersi.workflow_runtimes.session_monitor import capture_session_snapshot
from forersi.workflow_runtimes.task_pool_workflow import (
    BaseCoordinatorAgent,
    read_operator_intent_revision,
)
from forersi.workflow_runtimes.workspace_provisioning import is_ignored_fingerprint_rel_path

from ...checkpoint import load_watchdog_checkpoint, save_watchdog_checkpoint
from .write_attribution import capture_auditor_transcript_offsets

if TYPE_CHECKING:
    from ...workflow import SidecarWatchdogWorkflow
    from .agent import AuditorAgent

__all__ = [
    "BASELINE_BACKUPS_DIR_NAME",
    "PENDING_BASELINE_DIR_NAME",
    "SYMLINK_DIGEST_PREFIX",
    "TargetMutableSnapshot",
    "clear_pending_watchdog_baseline",
    "collect_active_item_ids",
    "collect_current_session_digests",
    "collect_git_workspace_change_sets",
    "collect_reclaimed_retired_workspace_roots",
    "compute_entry_digest",
    "current_target_pool_signature",
    "has_running_target_workers",
    "load_persisted_baseline",
    "normalize_rollback_path",
    "pending_baseline_directory",
    "read_git_head_commit",
    "record_orphan_rollback_feedback",
    "resolve_watchdog_target_path",
    "save_persisted_baseline",
    "snapshot_target_mutable_files",
]

PENDING_BASELINE_DIR_NAME = "pending_audit_baseline"
BASELINE_MANIFEST_FILENAME = "manifest.json"
BASELINE_BACKUPS_DIR_NAME = "backups"
SYMLINK_DIGEST_PREFIX = "symlink:"


@dataclass(frozen=True, slots=True)
class TargetMutableSnapshot:
    """Crash-safe pre-edit baseline across `<target_session>/{knowledge_base,shared,workspaces}` and `.workflow-switch`."""

    target_directory: str = ""
    source_target_directory: str = ""
    review_number: int = 0
    backup_directory: str = ""
    digests: dict[str, str] = field(default_factory=dict)
    git_workspaces: dict[str, str] = field(default_factory=dict)
    non_git_workspaces: tuple[str, ...] = ()
    deleted_git_paths: tuple[str, ...] = ()
    has_workflow_context: bool = False
    settlement_entered: bool = False
    parent_steering_revision: int = 0
    workers_active_at_snapshot: bool = False
    pool_signature: tuple[tuple[object, ...], ...] = ()
    auditor_transcript_offsets: dict[str, int] = field(default_factory=dict)


def normalize_rollback_path(path: Path) -> Path:
    """Resolve ancestor symlinks of `path` while preserving the leaf entry when `path` is a symlink."""
    expanded = path.expanduser()
    if expanded.is_symlink():
        return expanded.parent.resolve() / expanded.name
    return expanded.resolve()


def resolve_watchdog_target_path(
    raw_path: str,
    *,
    target_dir: Path | None = None,
    preferred_roots: Sequence[Path] = (),
    tracked_paths: Collection[str] = (),
) -> Path:
    """Resolve an absolute, `target_dir`-relative, or `cwd`-relative Watchdog path without dereferencing leaf symlinks."""
    candidate = Path(raw_path.strip()).expanduser()
    if candidate.is_absolute():
        return normalize_rollback_path(candidate)

    ordered_roots: list[Path] = []
    for root in preferred_roots:
        resolved_root = root.expanduser().resolve()
        if resolved_root not in ordered_roots:
            ordered_roots.append(resolved_root)
    if target_dir is not None:
        resolved_target = target_dir.expanduser().resolve()
        if resolved_target not in ordered_roots:
            ordered_roots.append(resolved_target)

    root_candidates = [normalize_rollback_path(root / candidate) for root in ordered_roots]
    cwd_candidate = normalize_rollback_path(candidate)

    for resolved in (*root_candidates, cwd_candidate):
        if resolved.is_symlink() or resolved.exists():
            return resolved
    if tracked_paths:
        for resolved in (*root_candidates, cwd_candidate):
            if str(resolved) in tracked_paths:
                return resolved
    for resolved in (*root_candidates, cwd_candidate):
        if resolved.parent.exists():
            return resolved
    return root_candidates[0] if root_candidates else cwd_candidate


def pending_baseline_directory(sidecar_session_dir: Path) -> Path:
    """Return `<sidecar_session>/runtime/workflow/pending_audit_baseline`."""
    return (
        sidecar_session_dir.expanduser().resolve()
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / PENDING_BASELINE_DIR_NAME
    )


def clear_pending_watchdog_baseline(sidecar_session_dir: Path) -> None:
    """Delete `<sidecar_session>/runtime/workflow/pending_audit_baseline/` once an audit settles."""
    remove_directory_tree(pending_baseline_directory(sidecar_session_dir), ignore_errors=True)


def snapshot_target_mutable_files(
    target_dir: Path,
    *,
    workflow: SidecarWatchdogWorkflow | None = None,
    auditor: AuditorAgent | None = None,
    review_number: int = 0,
    backup_directory: Path | None = None,
) -> TargetMutableSnapshot:
    """Capture digests and full-file disk backups of `<target_dir>` mutable files and unleased workspaces."""
    resolved_target = target_dir.expanduser().resolve()
    effective_backups = backup_directory
    if effective_backups is None:
        base_runtime = (
            workflow.session_directory
            / WorkflowConfig.RUNTIME_DIR_NAME
            / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
            if workflow is not None
            else resolved_target / WorkflowConfig.RUNTIME_DIR_NAME
        )
        effective_backups = base_runtime / PENDING_BASELINE_DIR_NAME / BASELINE_BACKUPS_DIR_NAME
    effective_backups.mkdir(mode=0o700, parents=True, exist_ok=True)

    digests: dict[str, str] = {}
    excluded_messages_dir = (resolved_target / "shared" / "messages").resolve()
    excluded_workgroups_dir = (resolved_target / "shared" / "workgroups").resolve()

    for subtree_name in (KNOWLEDGE_BASE_DIR_NAME, "shared"):
        subtree = (resolved_target / subtree_name).resolve()
        if not subtree.is_dir():
            continue
        for entry in sorted(subtree.rglob("*")):
            if not (entry.is_symlink() or entry.is_file()):
                continue
            resolved_entry = normalize_rollback_path(entry)
            if (
                resolved_entry.is_relative_to(excluded_messages_dir)
                or resolved_entry.is_relative_to(excluded_workgroups_dir)
                or any(part in IGNORED_KNOWLEDGE_ASSET_NAMES for part in resolved_entry.parts)
                or resolved_entry.name.endswith(".pyc")
            ):
                continue
            if resolved_entry.is_symlink():
                digest = compute_entry_digest(resolved_entry)
            else:
                digest = backup_file_blob(resolved_entry, effective_backups)
            if digest is not None:
                digests[str(resolved_entry)] = digest

    switch_file = normalize_rollback_path(
        resolved_target / WorkflowConfig.RUNTIME_DIR_NAME / ".workflow-switch"
    )
    if switch_file.is_symlink():
        digest = compute_entry_digest(switch_file)
        if digest is not None:
            digests[str(switch_file)] = digest
    elif switch_file.is_file():
        digest = backup_file_blob(switch_file, effective_backups)
        if digest is not None:
            digests[str(switch_file)] = digest

    git_workspaces: dict[str, str] = {}
    non_git_workspaces: list[str] = []
    deleted_git_paths: set[str] = set()
    for workspace_dir in collect_unleased_target_workspaces(resolved_target, workflow=workflow):
        if (workspace_dir / ".git").exists():
            head_commit = snapshot_git_workspace_dirty_files(
                workspace_dir,
                backup_directory=effective_backups,
                digests=digests,
                deleted_git_paths=deleted_git_paths,
            )
            if head_commit is not None:
                git_workspaces[str(workspace_dir)] = head_commit
                continue
        non_git_workspaces.append(str(workspace_dir))
        snapshot_non_git_workspace_files(
            workspace_dir,
            backup_directory=effective_backups,
            digests=digests,
        )

    return TargetMutableSnapshot(
        target_directory=str(resolved_target),
        source_target_directory=str(resolved_target),
        review_number=review_number,
        backup_directory=str(effective_backups.resolve()),
        digests=digests,
        git_workspaces=git_workspaces,
        non_git_workspaces=tuple(non_git_workspaces),
        deleted_git_paths=tuple(sorted(deleted_git_paths)),
        has_workflow_context=workflow is not None,
        settlement_entered=False,
        parent_steering_revision=read_operator_intent_revision(resolved_target),
        workers_active_at_snapshot=has_running_target_workers(workflow, resolved_target),
        pool_signature=current_target_pool_signature(workflow, resolved_target),
        auditor_transcript_offsets=capture_auditor_transcript_offsets(auditor),
    )


def load_persisted_baseline(
    baseline_root: Path,
    *,
    target_dir: Path | None = None,
    sidecar_session_dir: Path | None = None,
) -> TargetMutableSnapshot | None:
    """Load `TargetMutableSnapshot` from `<baseline_root>/manifest.json` and expand portable paths."""
    manifest_file = baseline_root / BASELINE_MANIFEST_FILENAME
    if not manifest_file.is_file():
        return None
    try:
        raw = json.loads(manifest_file.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return None
        resolved_sidecar = (
            sidecar_session_dir.expanduser().resolve()
            if sidecar_session_dir is not None
            else baseline_root.expanduser().resolve().parents[2]
        )
        raw_target = str(raw.get("target_directory") or "").strip()
        resolved_target: Path | None = None
        if target_dir is not None:
            resolved_target = target_dir.expanduser().resolve()
        elif resolved_sidecar.parent.name == WorkflowConfig.SUBWORKFLOWS_DIR_NAME:
            resolved_target = resolved_sidecar.parent.parent.resolve()
        elif raw_target:
            resolved_target = Path(raw_target).expanduser().resolve()

        raw_host_name = str(raw.get("host_name") or "").strip()
        host_changed = bool(raw_host_name and raw_host_name != current_host_name())
        relocated_target = bool(
            host_changed
            or (
                raw_target
                and resolved_target is not None
                and Path(raw_target).expanduser().resolve() != resolved_target
            )
        )

        def keep_decoded_path(decoded_path: str) -> bool:
            if not relocated_target or resolved_target is None:
                return True
            try:
                return Path(decoded_path).is_relative_to(resolved_target)
            except OSError:
                return False

        raw_pool = raw.get("pool_signature") or ()
        pool_signature = tuple(tuple(row) for row in raw_pool if isinstance(row, (list, tuple)))
        decoded_digests = {
            decoded_key: str(value)
            for key, value in (raw.get("digests") or {}).items()
            if isinstance(key, str)
            and isinstance(value, str)
            and keep_decoded_path(
                decoded_key := decode_portable_baseline_path(str(key), resolved_target)
            )
        }
        decoded_git_workspaces = {
            decoded_key: str(value)
            for key, value in (raw.get("git_workspaces") or {}).items()
            if isinstance(key, str)
            and isinstance(value, str)
            and keep_decoded_path(
                decoded_key := decode_portable_baseline_path(str(key), resolved_target)
            )
        }
        decoded_non_git_workspaces = tuple(
            decoded_item
            for item in (raw.get("non_git_workspaces") or ())
            if item
            and keep_decoded_path(
                decoded_item := decode_portable_baseline_path(str(item), resolved_target)
            )
        )
        decoded_deleted_git_paths = tuple(
            decoded_item
            for item in (raw.get("deleted_git_paths") or ())
            if item
            and keep_decoded_path(
                decoded_item := decode_portable_baseline_path(str(item), resolved_target)
            )
        )
        return TargetMutableSnapshot(
            target_directory=str(resolved_target) if resolved_target is not None else raw_target,
            source_target_directory=raw_target or (
                str(resolved_target) if resolved_target is not None else ""
            ),
            review_number=int(raw.get("review_number") or 0),
            backup_directory=str((baseline_root / BASELINE_BACKUPS_DIR_NAME).resolve()),
            digests=decoded_digests,
            git_workspaces=decoded_git_workspaces,
            non_git_workspaces=decoded_non_git_workspaces,
            deleted_git_paths=decoded_deleted_git_paths,
            has_workflow_context=bool(raw.get("has_workflow_context", False)),
            settlement_entered=bool(raw.get("settlement_entered", False)),
            parent_steering_revision=int(raw.get("parent_steering_revision") or 0),
            workers_active_at_snapshot=bool(raw.get("workers_active_at_snapshot", False)),
            pool_signature=pool_signature,
            auditor_transcript_offsets={
                decode_portable_baseline_path(str(key), resolved_sidecar): int(value)
                for key, value in (raw.get("auditor_transcript_offsets") or {}).items()
                if isinstance(key, str) and isinstance(value, int)
            },
        )
    except (OSError, UnicodeError, ValueError, TypeError):
        return None


def save_persisted_baseline(
    baseline_root: Path,
    snapshot: TargetMutableSnapshot,
    *,
    sidecar_session_dir: Path | None = None,
) -> None:
    """Atomically write location-independent `snapshot` metadata to `<baseline_root>/manifest.json`."""
    manifest_file = baseline_root / BASELINE_MANIFEST_FILENAME
    resolved_target = (
        Path(snapshot.target_directory).expanduser().resolve()
        if snapshot.target_directory
        else None
    )
    resolved_sidecar = (
        sidecar_session_dir.expanduser().resolve()
        if sidecar_session_dir is not None
        else baseline_root.expanduser().resolve().parents[2]
    )
    payload = {
        "host_name": current_host_name(),
        "target_directory": snapshot.source_target_directory or snapshot.target_directory,
        "review_number": snapshot.review_number,
        "digests": {
            encode_portable_baseline_path(key, resolved_target): value
            for key, value in snapshot.digests.items()
        },
        "git_workspaces": {
            encode_portable_baseline_path(key, resolved_target): value
            for key, value in snapshot.git_workspaces.items()
        },
        "non_git_workspaces": [
            encode_portable_baseline_path(item, resolved_target)
            for item in snapshot.non_git_workspaces
        ],
        "deleted_git_paths": [
            encode_portable_baseline_path(item, resolved_target)
            for item in snapshot.deleted_git_paths
        ],
        "has_workflow_context": snapshot.has_workflow_context,
        "settlement_entered": snapshot.settlement_entered,
        "parent_steering_revision": snapshot.parent_steering_revision,
        "workers_active_at_snapshot": snapshot.workers_active_at_snapshot,
        "pool_signature": [list(entry) for entry in snapshot.pool_signature],
        "auditor_transcript_offsets": {
            encode_portable_baseline_path(key, resolved_sidecar): value
            for key, value in snapshot.auditor_transcript_offsets.items()
        },
    }
    with suppress(OSError):
        write_private_text(manifest_file, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def record_orphan_rollback_feedback(sidecar_session_dir: Path, rolled_back: Sequence[str]) -> None:
    """Persist an orphan-rollback notice into `<sidecar_session_dir>` checkpoint `pending_feedback`."""
    if not rolled_back:
        return
    orphan_notice = (
        "A prior Watchdog audit crashed before blind Checker settlement and its "
        f"uncommitted disk edits were rolled back on startup ({list(rolled_back)}); "
        "re-apply verified repairs in Step 5 if still needed."
    )
    with suppress(OSError, ValueError):
        checkpoint = load_watchdog_checkpoint(sidecar_session_dir)
        existing_feedback = checkpoint.pending_feedback or ""
        if orphan_notice not in existing_feedback:
            checkpoint.pending_feedback = (
                "\n\n".join(part for part in (orphan_notice, existing_feedback) if part) or None
            )
            save_watchdog_checkpoint(sidecar_session_dir, checkpoint)


def compute_entry_digest(entry: Path) -> str | None:
    """Return `"symlink:<target>"` for symlinks or streaming SHA-256 for regular files."""
    if entry.is_symlink():
        with suppress(OSError):
            return f"{SYMLINK_DIGEST_PREFIX}{os.readlink(entry)}"
        return None
    if entry.is_file():
        return stream_file_sha256(entry)
    return None


def collect_active_item_ids(
    target_dir: Path,
    *,
    workflow: SidecarWatchdogWorkflow | None = None,
) -> tuple[ExplorationPool | None, set[str]]:
    """Return `(target_pool, active_or_leased_item_ids)` across companion and standalone modes."""
    active_item_ids: set[str] = set()
    parent = workflow.attached_parent if workflow is not None else None
    pool: ExplorationPool | None = None
    if parent is not None:
        pool = parent.exploration_pool
        experiment_subflow = getattr(parent, "experiments", None)
        if experiment_subflow is not None and hasattr(experiment_subflow, "entries"):
            for item_id, entry in experiment_subflow.entries.items():
                if getattr(entry, "leased_units", ()):
                    active_item_ids.add(str(item_id))
    elif (target_dir / "explorations" / "lineage.sqlite3").is_file():
        with suppress(OSError, ValueError):
            pool = ExplorationPool(target_dir, read_only=True)

    if pool is not None:
        with suppress(OSError, ValueError):
            for item in pool.list():
                if item.status in ACTIVE_EXPLORATION_STATUSES:
                    active_item_ids.add(str(item.exploration_id))
    return pool, active_item_ids


def collect_reclaimed_retired_workspace_roots(
    target_dir: Path,
    *,
    workflow: SidecarWatchdogWorkflow | None = None,
    non_git_workspaces: Sequence[str] = (),
) -> set[Path]:
    """Return missing `non_git_workspaces` whose `ExplorationItem` is `retired` or `rejected`."""
    missing_roots = [
        Path(raw_workspace).resolve()
        for raw_workspace in non_git_workspaces
        if not Path(raw_workspace).is_dir()
    ]
    if not missing_roots:
        return set()
    pool, _ = collect_active_item_ids(target_dir, workflow=workflow)
    if pool is None:
        return set()
    retired_ids: set[str] = set()
    retired_paths: set[Path] = set()
    with suppress(OSError, ValueError):
        for item in pool.list():
            if item.status not in ("retired", "rejected"):
                continue
            if item.exploration_id is not None:
                retired_ids.add(str(item.exploration_id))
            if item.code_workspace_path:
                retired_paths.add(Path(item.code_workspace_path).expanduser().resolve())
    reclaimed: set[Path] = set()
    for workspace_root in missing_roots:
        prefix = workspace_root.name.split("-", 1)[0]
        if workspace_root in retired_paths or prefix in retired_ids:
            reclaimed.add(workspace_root)
    return reclaimed


def read_git_head_commit(workspace_dir: Path) -> str | None:
    """Return resolved `HEAD` commit SHA for `workspace_dir`, or `None` when unavailable."""
    try:
        head_process = subprocess.run(
            ["git", "-C", str(workspace_dir), "rev-parse", "--verify", "HEAD"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if head_process.returncode != 0 or not head_process.stdout.strip():
        return None
    return head_process.stdout.strip()


def collect_current_session_digests(
    resolved_target: Path,
    *,
    non_git_workspaces: Sequence[str] = (),
) -> dict[str, str]:
    """Compute live digests across `<resolved_target>/{knowledge_base,shared,.workflow-switch}` and snapshotted `non_git_workspaces`."""
    digests: dict[str, str] = {}
    excluded_messages_dir = (resolved_target / "shared" / "messages").resolve()
    excluded_workgroups_dir = (resolved_target / "shared" / "workgroups").resolve()

    for subtree_name in (KNOWLEDGE_BASE_DIR_NAME, "shared"):
        subtree = (resolved_target / subtree_name).resolve()
        if not subtree.is_dir():
            continue
        for entry in sorted(subtree.rglob("*")):
            if not (entry.is_symlink() or entry.is_file()):
                continue
            resolved_entry = normalize_rollback_path(entry)
            if (
                resolved_entry.is_relative_to(excluded_messages_dir)
                or resolved_entry.is_relative_to(excluded_workgroups_dir)
                or any(part in IGNORED_KNOWLEDGE_ASSET_NAMES for part in resolved_entry.parts)
                or resolved_entry.name.endswith(".pyc")
            ):
                continue
            digest = compute_entry_digest(resolved_entry)
            if digest is not None:
                digests[str(resolved_entry)] = digest

    switch_file = normalize_rollback_path(
        resolved_target / WorkflowConfig.RUNTIME_DIR_NAME / ".workflow-switch"
    )
    if switch_file.is_symlink() or switch_file.is_file():
        digest = compute_entry_digest(switch_file)
        if digest is not None:
            digests[str(switch_file)] = digest

    for raw_workspace in non_git_workspaces:
        workspace_dir = Path(raw_workspace).resolve()
        if not workspace_dir.is_dir():
            continue
        for entry in sorted(workspace_dir.rglob("*")):
            if not (entry.is_symlink() or entry.is_file()):
                continue
            relative_posix = entry.relative_to(workspace_dir).as_posix()
            if is_ignored_fingerprint_rel_path(relative_posix, untracked=True):
                continue
            resolved_entry = normalize_rollback_path(entry)
            digest = compute_entry_digest(resolved_entry)
            if digest is not None:
                digests[str(resolved_entry)] = digest
    return digests


def collect_git_workspace_change_sets(
    baseline_snapshot: TargetMutableSnapshot,
) -> tuple[set[str], dict[Path, set[str]]]:
    """Return `(all_changed_paths, head_diff_paths_by_root)` across `baseline_snapshot.git_workspaces`."""
    changed: set[str] = set()
    head_diff_paths_by_root: dict[Path, set[str]] = {}
    pre_deleted = set(baseline_snapshot.deleted_git_paths)
    for raw_workspace, baseline_head in baseline_snapshot.git_workspaces.items():
        workspace_dir = Path(raw_workspace).resolve()
        if not workspace_dir.is_dir() or not (workspace_dir / ".git").exists():
            continue
        current_head = read_git_head_commit(workspace_dir)
        if current_head is not None and current_head != baseline_head:
            head_diff_paths: set[str] = set()
            with suppress(OSError, subprocess.SubprocessError):
                diff_process = subprocess.run(
                    [
                        "git",
                        "-C",
                        str(workspace_dir),
                        "diff",
                        "--name-only",
                        "-z",
                        baseline_head,
                        current_head,
                    ],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=15,
                    check=False,
                    creationflags=BACKGROUND_PROCESS_FLAGS,
                )
                if diff_process.returncode == 0:
                    for token in diff_process.stdout.split(b"\x00"):
                        if not token:
                            continue
                        relative_posix = Path(
                            token.decode("utf-8", errors="surrogateescape")
                        ).as_posix()
                        if is_ignored_fingerprint_rel_path(relative_posix, untracked=False):
                            continue
                        normalized_path = str(
                            normalize_rollback_path(workspace_dir / relative_posix)
                        )
                        changed.add(normalized_path)
                        head_diff_paths.add(normalized_path)
            if not head_diff_paths:
                root_key = str(workspace_dir)
                changed.add(root_key)
                head_diff_paths.add(root_key)
            head_diff_paths_by_root[workspace_dir] = head_diff_paths
        try:
            current_dirty = list_git_status_entries(workspace_dir)
        except (OSError, subprocess.SubprocessError):
            continue
        seen_dirty_keys: set[str] = set()
        for relative_posix, status_code in current_dirty:
            full_path = normalize_rollback_path(workspace_dir / relative_posix)
            key = str(full_path)
            seen_dirty_keys.add(key)
            if "D" in status_code and not full_path.exists() and not full_path.is_symlink():
                if key not in pre_deleted:
                    changed.add(key)
                continue
            current_digest = compute_entry_digest(full_path)
            if baseline_snapshot.digests.get(key) != current_digest:
                changed.add(key)
        for prior_key in baseline_snapshot.digests:
            if Path(prior_key).is_relative_to(workspace_dir) and prior_key not in seen_dirty_keys:
                current_digest = compute_entry_digest(Path(prior_key))
                if current_digest != baseline_snapshot.digests[prior_key]:
                    changed.add(prior_key)
        for deleted_key in pre_deleted:
            deleted_path = Path(deleted_key)
            if deleted_path.is_relative_to(workspace_dir) and (
                deleted_path.exists() or deleted_path.is_symlink()
            ):
                changed.add(deleted_key)
    return changed, head_diff_paths_by_root


def has_running_target_workers(
    workflow: SidecarWatchdogWorkflow | None,
    target_dir: Path,
    *,
    allow_snapshot_probe: bool = False,
) -> bool:
    """Return `True` when the monitored target session currently has active worker agents or leases."""
    parent = workflow.attached_parent if workflow is not None else None
    if parent is not None:
        if any(
            member.state == AgentState.RUNNING
            for member in tuple(parent.agent_scheduler.active_agents)
            if not isinstance(member, BaseCoordinatorAgent)
        ):
            return True
        experiment_subflow = getattr(parent, "experiments", None)
        return bool(
            experiment_subflow is not None
            and any(entry.leased_units for entry in experiment_subflow.entries.values())
        )
    if workflow is None and not allow_snapshot_probe:
        return False
    snapshot = capture_session_snapshot(target_dir.parent, target_dir.name)
    return bool(
        snapshot.state == "running"
        or snapshot.live_running_agents > 0
        or snapshot.experimenting_items > 0
    )


def current_target_pool_signature(
    workflow: SidecarWatchdogWorkflow | None,
    target_dir: Path,
) -> tuple[tuple[object, ...], ...]:
    """Capture node statuses and measurement counts across companion or standalone target pools."""
    parent = workflow.attached_parent if workflow is not None else None
    if parent is not None:
        pool: ExplorationPool | None = parent.exploration_pool
    elif (target_dir / "explorations" / "lineage.sqlite3").is_file():
        try:
            pool = ExplorationPool(target_dir, read_only=True)
        except (OSError, ValueError):
            pool = None
    else:
        pool = None
    if pool is None:
        return ()
    with suppress(OSError, ValueError):
        return tuple(
            (item.exploration_id, item.status, len(item.measurements)) for item in pool.list()
        )
    return ()


def encode_portable_baseline_path(raw_path: str, base_dir: Path | None) -> str:
    """Encode `raw_path` relative to `base_dir` (POSIX) without dereferencing leaf symlinks."""
    if not raw_path or base_dir is None:
        return raw_path
    normalized_base = str(base_dir.expanduser().resolve()).replace("\\", "/").rstrip("/")
    normalized_raw = raw_path.replace("\\", "/")
    if normalized_raw == normalized_base:
        return "."
    prefix = normalized_base + "/"
    if normalized_raw.startswith(prefix):
        return normalized_raw[len(prefix) :]
    if os.name == "nt" and normalized_raw.lower().startswith(prefix.lower()):
        return normalized_raw[len(prefix) :]
    return raw_path


def decode_portable_baseline_path(encoded_path: str, base_dir: Path | None) -> str:
    """Expand a portable relative POSIX path against `base_dir`, preserving leaf symlinks."""
    if not encoded_path or base_dir is None:
        return encoded_path
    candidate = Path(encoded_path)
    if candidate.is_absolute() or (
        len(encoded_path) >= 2 and encoded_path[0].isalpha() and encoded_path[1] == ":"
    ):
        return encoded_path
    resolved_base = base_dir.expanduser().resolve()
    expanded = resolved_base if encoded_path == "." else (resolved_base / encoded_path)
    return str(normalize_rollback_path(expanded))


def stream_file_sha256(file_path: Path) -> str | None:
    """Compute SHA-256 of `file_path` in streaming chunks without loading large files into RAM."""
    try:
        with file_path.open("rb") as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest()
    except OSError:
        return None


def backup_file_blob(source_file: Path, backup_directory: Path) -> str | None:
    """Hash `source_file` and persist one deduplicated rollback blob at `<backup_directory>/<sha256>`."""
    digest = stream_file_sha256(source_file)
    if digest is None:
        return None
    blob_path = backup_directory / digest
    if blob_path.is_file():
        return digest
    backup_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with NamedTemporaryFile(mode="wb", dir=backup_directory, delete=False) as temporary:
            temporary_path = Path(temporary.name)
        shutil.copy2(source_file, temporary_path)
        replace_path(temporary_path, blob_path)
        return digest
    except OSError:
        return None
    finally:
        if temporary_path is not None:
            with suppress(OSError):
                temporary_path.unlink(missing_ok=True)


def collect_unleased_target_workspaces(
    target_dir: Path,
    *,
    workflow: SidecarWatchdogWorkflow | None = None,
) -> tuple[Path, ...]:
    """Return settled/unleased `#0` and live candidate workspace directories eligible for Watchdog repair/rollback."""
    pool, active_item_ids = collect_active_item_ids(target_dir, workflow=workflow)
    excluded_item_ids = set(active_item_ids)
    workspaces: list[Path] = []
    if pool is not None:
        with suppress(OSError, ValueError):
            for item in pool.list():
                if item.status in ("retired", "rejected"):
                    if item.exploration_id is not None:
                        excluded_item_ids.add(str(item.exploration_id))
                    continue
                if not item.code_workspace_path or item.exploration_id in excluded_item_ids:
                    continue
                resolved_workspace = Path(item.code_workspace_path).expanduser().resolve()
                if resolved_workspace.is_dir() and resolved_workspace not in workspaces:
                    workspaces.append(resolved_workspace)
    workspaces_root = (target_dir / WorkflowConfig.WORKSPACES_DIR_NAME).resolve()
    if workspaces_root.is_dir():
        with suppress(OSError):
            for child in sorted(workspaces_root.iterdir()):
                if child.is_dir() and not child.is_symlink():
                    resolved_child = child.resolve()
                    if resolved_child.name == PORTABLE_BASELINE_WORKSPACE_NAME:
                        continue
                    prefix = resolved_child.name.split("-", 1)[0]
                    if prefix not in excluded_item_ids and resolved_child not in workspaces:
                        workspaces.append(resolved_child)
    return tuple(workspaces)


def snapshot_git_workspace_dirty_files(
    workspace_dir: Path,
    *,
    backup_directory: Path,
    digests: dict[str, str],
    deleted_git_paths: set[str],
) -> str | None:
    """Record `HEAD` commit and stage rollback blobs for any dirty/untracked files in `workspace_dir`."""
    head_commit = read_git_head_commit(workspace_dir)
    if head_commit is None:
        return None
    try:
        for relative_posix, status_code in list_git_status_entries(workspace_dir):
            full_path = normalize_rollback_path(workspace_dir / relative_posix)
            if not full_path.is_relative_to(workspace_dir):
                continue
            if "D" in status_code and not full_path.exists() and not full_path.is_symlink():
                deleted_git_paths.add(str(full_path))
                continue
            if full_path.is_symlink():
                digest = compute_entry_digest(full_path)
                if digest is not None:
                    digests[str(full_path)] = digest
            elif full_path.is_file():
                digest = backup_file_blob(full_path, backup_directory)
                if digest is not None:
                    digests[str(full_path)] = digest
        return head_commit
    except (OSError, subprocess.SubprocessError):
        return None


def list_git_status_entries(workspace_dir: Path) -> list[tuple[str, str]]:
    """Return `(relative_posix_path, two_char_status)` entries from `git status --porcelain=v1 -z`."""
    status_process = subprocess.run(
        [
            "git",
            "-C",
            str(workspace_dir),
            "status",
            "--porcelain=v1",
            "-z",
            "--untracked-files=all",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=15,
        check=True,
        creationflags=BACKGROUND_PROCESS_FLAGS,
    )
    entries: list[tuple[str, str]] = []
    tokens = status_process.stdout.split(b"\x00")
    index = 0
    while index < len(tokens):
        token = tokens[index]
        index += 1
        if len(token) < 4:
            continue
        status_code = token[:2].decode("ascii", errors="replace")
        raw_relative = token[3:].decode("utf-8", errors="surrogateescape")
        old_relative: str | None = None
        if status_code[0] in {"R", "C"} and index < len(tokens):
            old_relative = tokens[index].decode("utf-8", errors="surrogateescape")
            index += 1
        relative_posix = Path(raw_relative).as_posix()
        if not is_ignored_fingerprint_rel_path(relative_posix, untracked=(status_code == "??")):
            entries.append((relative_posix, status_code))
        if status_code[0] == "R" and old_relative:
            old_posix = Path(old_relative).as_posix()
            if not is_ignored_fingerprint_rel_path(old_posix, untracked=False):
                entries.append((old_posix, "D "))
    return entries


def snapshot_non_git_workspace_files(
    workspace_dir: Path,
    *,
    backup_directory: Path,
    digests: dict[str, str],
) -> None:
    """Hash and backup files and symlinks inside a non-Git workspace directory."""
    for entry in sorted(workspace_dir.rglob("*")):
        if not (entry.is_symlink() or entry.is_file()):
            continue
        relative_posix = entry.relative_to(workspace_dir).as_posix()
        if is_ignored_fingerprint_rel_path(relative_posix, untracked=True):
            continue
        resolved_entry = normalize_rollback_path(entry)
        if resolved_entry.is_symlink():
            digest = compute_entry_digest(resolved_entry)
        else:
            digest = backup_file_blob(resolved_entry, backup_directory)
        if digest is not None:
            digests[str(resolved_entry)] = digest
