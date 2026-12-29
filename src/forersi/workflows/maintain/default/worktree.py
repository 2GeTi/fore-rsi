# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Git worktree provisioning, base-revision/diff-ledger queries, and worktree hygiene for `forersi-maintain`."""

from __future__ import annotations

import re
import subprocess
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from mcp.server.mcpserver.exceptions import ToolError

from forersi.reporting import BASELINE_ID
from forersi.utils.paths import safe_expanduser
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.workflow_check.hygiene import (
    check_workflow_hygiene,
    find_stray_build_artifacts,
)
from forersi.workflow_runtimes.workspaces.hotspots import write_codebase_hotspots
from forersi.workflow_runtimes.workspaces.provisioning import (
    acquire_git_worktree_lock,
    is_git_working_tree_dirty,
    provision_workspace_checkout,
    resolve_git_common_dir,
)
from forersi.workflows.rsi.change_ledger import (
    WorkspaceChangeLedger,
    collect_git_worktree_files,
    compute_workspace_change_ledger,
    run_git_query,
)

if TYPE_CHECKING:
    from .tools import MaintainerAgent
    from .workflow import ForersiMaintainWorkflow

__all__ = [
    "compute_candidate_change_ledger",
    "discover_git_changed_paths",
    "enforce_evolve_worktree_cleanliness",
    "find_pool_item_for_worktree",
    "provision_candidate_git_worktree",
    "refresh_maintenance_codebase_hotspots",
    "require_maintenance_candidate_item",
    "reset_maintenance_worktree_to_base",
    "resolve_active_maintainer_worktree",
    "resolve_authoritative_hotspot_root",
    "resolve_git_repository_root",
    "resolve_parent_worktree_path",
    "resolve_worktree_base_revision",
    "slugify_candidate_name",
]

SLUG_CLEAN_RE = re.compile(r"[^a-z0-9]+")


# ------------------------------------------------------------------
# Read-only repository, worktree, parent, and diff-ledger queries
# ------------------------------------------------------------------


def resolve_git_repository_root(candidate_path: Path) -> Path:
    """Resolve `candidate_path` to its enclosing Git repository top-level directory."""
    resolved = candidate_path.expanduser().resolve()
    if not resolved.exists():
        raise ToolError(f"Repository path does not exist: {resolved}")
    top = run_git_query(resolved, ["rev-parse", "--show-toplevel"]).strip()
    if not top:
        raise ToolError(f"`{resolved}` is not inside a Git repository.")
    return Path(top).resolve()


def require_maintenance_candidate_item(
    workflow: ForersiMaintainWorkflow,
    candidate_id: str,
) -> ExplorationItem:
    """Look up `candidate_id` in `workflow.exploration_pool` or raise a `ToolError`."""
    try:
        return workflow.exploration_pool.get(candidate_id)
    except FileNotFoundError as error:
        existing_ids = [item.exploration_id for item in workflow.exploration_pool.list()]
        raise ToolError(
            f"Candidate #{candidate_id} not found (existing IDs: {existing_ids})."
        ) from error


def find_pool_item_for_worktree(
    workflow: ForersiMaintainWorkflow,
    worktree_base: Path,
) -> ExplorationItem | None:
    """Look up the exploration pool item whose `code_workspace_path` matches `worktree_base`."""
    resolved = worktree_base.expanduser().resolve()
    return next(
        (
            entry
            for entry in workflow.exploration_pool.list()
            if entry.code_workspace_path and Path(entry.code_workspace_path).resolve() == resolved
        ),
        None,
    )


def resolve_active_maintainer_worktree(maintainer: MaintainerAgent) -> Path:
    """Resolve the active candidate worktree directory (or fallback repository root) on disk."""
    cid = (
        maintainer.current_execution.candidate_id
        if maintainer.current_execution is not None
        else maintainer.active_candidate_id
    )
    if cid:
        try:
            item = maintainer.workflow.exploration_pool.get(cid.strip().lstrip("#"))
            if item.code_workspace_path and Path(item.code_workspace_path).is_dir():
                return Path(item.code_workspace_path).resolve()
        except FileNotFoundError:
            pass
    if (
        maintainer.workflow.checkpoint.repository_root
        and (expanded_repo := safe_expanduser(maintainer.workflow.checkpoint.repository_root))
        is not None
    ):
        repo = expanded_repo.resolve()
        if repo.is_dir():
            return repo
    return Path.cwd().resolve()


def resolve_authoritative_hotspot_root(
    workflow: ForersiMaintainWorkflow,
    maintainer: MaintainerAgent | None = None,
) -> Path | None:
    """Resolve the single authoritative source checkout for `shared/codebase_hotspots.md`.

    Priority order across the full candidate lifecycle (creation, promotion, hard-reset, retirement,
    Watchdog kick/demotion):
      1. Current active non-retired candidate worktree (when valid on disk).
      2. Latest `mature` derived (`#1+`) candidate worktree in `ExplorationPool` (when valid on disk).
      3. Authoritative `checkpoint.repository_root` (or `#0` baseline checkout, else `Path.cwd()`).
    """
    active_cid = (
        (
            maintainer.current_execution.candidate_id
            if (maintainer is not None and maintainer.current_execution is not None)
            else None
        )
        or (maintainer.active_candidate_id if maintainer is not None else None)
        or workflow.checkpoint.active_candidate_id
        or ""
    )
    clean_active = active_cid.strip().lstrip("#")
    if clean_active and clean_active != BASELINE_ID:
        with suppress(FileNotFoundError):
            active_item = workflow.exploration_pool.get(clean_active)
            if (
                active_item.status != "retired"
                and active_item.code_workspace_path
                and Path(active_item.code_workspace_path).is_dir()
            ):
                return Path(active_item.code_workspace_path).resolve()

    for item in reversed(workflow.exploration_pool.list()):
        if (
            item.exploration_id != BASELINE_ID
            and item.status == "mature"
            and item.code_workspace_path
            and Path(item.code_workspace_path).is_dir()
        ):
            return Path(item.code_workspace_path).resolve()

    if (
        workflow.checkpoint.repository_root
        and (expanded_repo := safe_expanduser(workflow.checkpoint.repository_root)) is not None
    ):
        repo = expanded_repo.resolve()
        if repo.is_dir():
            return repo

    with suppress(FileNotFoundError):
        base_item = workflow.exploration_pool.get(BASELINE_ID)
        if base_item.code_workspace_path and Path(base_item.code_workspace_path).is_dir():
            return Path(base_item.code_workspace_path).resolve()

    cwd = Path.cwd().resolve()
    return cwd if cwd.is_dir() else None


def refresh_maintenance_codebase_hotspots(
    workflow: ForersiMaintainWorkflow,
    maintainer: MaintainerAgent | None = None,
) -> Path | None:
    """Refresh `<session>/shared/codebase_hotspots.md` from `resolve_authoritative_hotspot_root`."""
    hotspot_root = resolve_authoritative_hotspot_root(workflow, maintainer)
    if hotspot_root is None:
        return None
    return write_codebase_hotspots(hotspot_root, workflow.shared_directory)


def resolve_parent_worktree_path(
    workflow: ForersiMaintainWorkflow,
    worktree_base: Path,
    candidate_item: ExplorationItem | None = None,
) -> Path | None:
    """Resolve a derived (`#1+`) parent worktree checkout directory, omitting `#0` host `repository_root`."""
    resolved_wt = worktree_base.expanduser().resolve()
    item = candidate_item or find_pool_item_for_worktree(workflow, resolved_wt)
    if item is not None:
        ordered_parents = list(item.parent_exploration_ids)
        if item.provisioned_from_parent_id and item.provisioned_from_parent_id in ordered_parents:
            ordered_parents = [
                item.provisioned_from_parent_id,
                *(pid for pid in ordered_parents if pid != item.provisioned_from_parent_id),
            ]
        for pid in ordered_parents:
            if pid == BASELINE_ID:
                continue
            try:
                parent_item = workflow.exploration_pool.get(pid)
            except FileNotFoundError:
                continue
            if parent_item.code_workspace_path and Path(parent_item.code_workspace_path).is_dir():
                resolved_parent = Path(parent_item.code_workspace_path).resolve()
                if resolved_parent != resolved_wt:
                    return resolved_parent
    return None


def resolve_worktree_base_revision(
    workflow: ForersiMaintainWorkflow,
    worktree_base: Path,
    candidate_item: ExplorationItem | None = None,
) -> str | None:
    """Resolve the base Git revision against which `worktree_base` is diffed."""
    resolved_wt = worktree_base.expanduser().resolve()
    item = candidate_item or find_pool_item_for_worktree(workflow, resolved_wt)
    cur_head = (
        run_git_query(resolved_wt, ["rev-parse", "HEAD"]).strip()
        if (resolved_wt / ".git").exists()
        else ""
    )
    recorded = (
        workflow.checkpoint.candidate_base_revisions.get(item.exploration_id, "").strip()
        if item is not None and item.exploration_id is not None
        else ""
    )
    if workflow.checkpoint.active_mode == "review_pr" and (not recorded or recorded == cur_head):
        for ref_name in ("origin/main", "main"):
            merge_base = run_git_query(resolved_wt, ["merge-base", ref_name, "HEAD"]).strip()
            if merge_base and merge_base != cur_head:
                return merge_base
        if (
            workflow.checkpoint.repository_root
            and (expanded_repo := safe_expanduser(workflow.checkpoint.repository_root)) is not None
        ):
            repo_path = expanded_repo.resolve()
            repo_head = run_git_query(repo_path, ["rev-parse", "HEAD"]).strip()
            if repo_head and repo_head != cur_head:
                return (
                    run_git_query(resolved_wt, ["merge-base", repo_head, "HEAD"]).strip()
                    or repo_head
                )
    if recorded:
        return recorded
    parent = resolve_parent_worktree_path(workflow, resolved_wt, item)
    if parent is not None and (parent / ".git").exists():
        parent_sha = run_git_query(parent, ["rev-parse", "HEAD"]).strip()
        if parent_sha:
            return parent_sha
    if (
        workflow.checkpoint.repository_root
        and (expanded_repo := safe_expanduser(workflow.checkpoint.repository_root)) is not None
    ):
        repo_path = expanded_repo.resolve()
        if (repo_path / ".git").exists():
            return run_git_query(repo_path, ["rev-parse", "HEAD"]).strip() or None
    return None


def discover_git_changed_paths(
    root_directory: Path,
    git_base: str | None = None,
    *,
    parent_directory: Path | None = None,
) -> list[Path]:
    """Return existing modified, added, or untracked files under `root_directory` via `git`."""
    resolved_root = root_directory.expanduser().resolve()
    if parent_directory is not None and parent_directory.is_dir():
        resolved_parent = parent_directory.expanduser().resolve()
        if (
            resolved_parent != resolved_root
            and (resolved_parent / ".git").exists()
            and is_git_working_tree_dirty(resolved_parent)
        ):
            parent_map = collect_git_worktree_files(resolved_parent)
            child_map = collect_git_worktree_files(resolved_root)
            return sorted(
                (resolved_root / rel).resolve()
                for rel in (set(parent_map) | set(child_map))
                if parent_map.get(rel) != child_map.get(rel) and (resolved_root / rel).is_file()
            )
    git_queries: list[list[str]] = []
    if git_base:
        git_queries.append(["diff", "--name-only", git_base])
    git_queries.append(["diff", "--name-only", "HEAD"])
    git_queries.append(["ls-files", "--others", "--exclude-standard"])

    discovered: set[Path] = set()
    for args in git_queries:
        for line in run_git_query(resolved_root, args).splitlines():
            cleaned_line = line.strip()
            if not cleaned_line:
                continue
            cand = (resolved_root / cleaned_line).resolve()
            if cand.is_file():
                discovered.add(cand)
    return sorted(discovered)


def compute_candidate_change_ledger(
    workflow: ForersiMaintainWorkflow,
    worktree_dir: Path,
    candidate_item: ExplorationItem | None = None,
) -> tuple[str | None, Path | None, WorkspaceChangeLedger]:
    """Resolve candidate base revision, parent worktree, and objective diff ledger in one call."""
    base_rev = resolve_worktree_base_revision(workflow, worktree_dir, candidate_item)
    parent_wt = resolve_parent_worktree_path(workflow, worktree_dir, candidate_item)
    ledger = compute_workspace_change_ledger(
        worktree_dir,
        base_directory=parent_wt,
        git_base=base_rev,
    )
    return base_rev, parent_wt, ledger


def enforce_evolve_worktree_cleanliness(
    worktree_base: Path,
    *,
    target_paths: Sequence[str] | None,
    expected_deleted: Sequence[str],
    check_hygiene: bool = True,
    check_stray: bool = True,
) -> None:
    """Enforce mechanical workflow hygiene and absence of stray build artifacts in `worktree_base`."""
    if check_hygiene:
        hygiene_report = check_workflow_hygiene(
            worktree_base,
            target_paths=list(target_paths) if target_paths else None,
            expected_deleted_paths=list(expected_deleted),
        )
        if hygiene_report.violations:
            raise ToolError(f"Mechanical hygiene checks failed: {list(hygiene_report.violations)}")
    if check_stray:
        stray = find_stray_build_artifacts(worktree_base)
        if stray:
            raise ToolError(
                f"Remove temporary packaging/build artifacts before submitting ({stray})."
            )


# ------------------------------------------------------------------
# Worktree provisioning, reset mutations, and pure slug formatting
# ------------------------------------------------------------------


def provision_candidate_git_worktree(
    *,
    repository_root: Path,
    worktree_dir: Path,
    git_revision: str,
    chosen_primary: str,
    parent_workspace: Path,
) -> None:
    """Materialize `worktree_dir` from a derived parent checkout or detached `git worktree add`."""
    if chosen_primary != BASELINE_ID and parent_workspace.is_dir():
        if git_revision != "HEAD":
            if is_git_working_tree_dirty(parent_workspace):
                raise ToolError(
                    f"Refusing explicit `git_revision={git_revision!r}` on non-baseline parent "
                    f"#{chosen_primary} (`{parent_workspace}`) because it has uncommitted edits; "
                    "keep `git_revision='HEAD'` to inherit the parent worktree, or anchor to "
                    f"baseline `#{BASELINE_ID}`."
                )
            resolved_target = run_git_query(
                repository_root, ["rev-parse", f"{git_revision}^{{commit}}"]
            ).strip()
            if not resolved_target:
                raise ToolError(
                    f"Unknown or invalid `git_revision` {git_revision!r} in `{repository_root}`."
                )
            parent_head = run_git_query(parent_workspace, ["rev-parse", "HEAD"]).strip()
            if parent_head and resolved_target != parent_head:
                raise ToolError(
                    f"Explicit `git_revision={git_revision!r}` ({resolved_target[:12]}) conflicts "
                    f"with non-baseline parent #{chosen_primary} HEAD ({parent_head[:12]}); "
                    "keep `git_revision='HEAD'` to build on the parent worktree, or anchor to "
                    f"baseline `#{BASELINE_ID}`."
                )
        if not provision_workspace_checkout(
            parent_workspace, worktree_dir, overwrite_non_empty=True
        ):
            raise ToolError(f"Failed to provision candidate worktree from `{parent_workspace}`.")
        return

    lock_target = resolve_git_common_dir(repository_root) or repository_root
    with acquire_git_worktree_lock(lock_target):
        subprocess.run(
            ["git", "-C", str(repository_root), "worktree", "prune"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=False,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        proc = subprocess.run(
            [
                "git",
                "-C",
                str(repository_root),
                "worktree",
                "add",
                "--detach",
                str(worktree_dir),
                git_revision,
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            check=False,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise ToolError(f"`git worktree add` failed for {git_revision!r}: {detail}")


def reset_maintenance_worktree_to_base(
    worktree_path: Path,
    *,
    parent_base: Path | None = None,
    git_base: str | None = None,
) -> None:
    """Hard-reset a misdirected/bloated candidate Git worktree back to its clean parent or base commit."""
    resolved_wt = worktree_path.expanduser().resolve()
    if not resolved_wt.is_dir():
        return
    resolved_parent = (
        parent_base.expanduser().resolve()
        if parent_base is not None and parent_base.is_dir()
        else None
    )
    if (
        resolved_parent is not None
        and resolved_parent != resolved_wt
        and (not (resolved_wt / ".git").exists() or is_git_working_tree_dirty(resolved_parent))
    ):
        provision_workspace_checkout(resolved_parent, resolved_wt, overwrite_non_empty=True)
        return
    if (resolved_wt / ".git").exists():
        parent_head = (
            run_git_query(resolved_parent, ["rev-parse", "HEAD"]).strip()
            if resolved_parent is not None and (resolved_parent / ".git").exists()
            else ""
        )
        rev = (git_base or "").strip() or parent_head or "HEAD"
        for cmd in (["reset", "--hard", rev], ["clean", "-fdx"]):
            subprocess.run(
                ["git", "-C", str(resolved_wt), *cmd],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
                check=False,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )


def slugify_candidate_name(name: str) -> str:
    """Normalize `name` into a clean directory suffix for `<id>-<slug>` candidate worktrees."""
    return SLUG_CLEAN_RE.sub("-", name.lower()).strip("-")[:36].strip("-") or "maintenance-change"
