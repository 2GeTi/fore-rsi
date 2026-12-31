# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Git worktree provisioning, diff ledger, archival, hygiene, and `upstream_issues.md` helpers."""

from __future__ import annotations

import asyncio
import re
import subprocess
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from mcp.server.mcpserver.exceptions import ToolError

from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.utils.paths import write_private_text
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.knowledge.shared_docs import (
    UPSTREAM_ISSUES_FILENAME,
    resolve_session_brief_path,
)
from forersi.workflow_runtimes.workflow_check.hygiene import (
    check_workflow_hygiene,
    find_stray_build_artifacts,
)
from forersi.workflow_runtimes.workspaces.change_ledger import (
    WorkspaceChangeLedger,
    compute_workspace_change_ledger,
    run_git_query,
)
from forersi.workflow_runtimes.workspaces.patches import archive_retired_workspace
from forersi.workflow_runtimes.workspaces.provisioning import (
    acquire_git_worktree_lock,
    compute_workspace_fingerprint,
    is_git_working_tree_dirty,
    provision_workspace_checkout,
    remove_provisioned_workspace,
    resolve_git_common_dir,
)

if TYPE_CHECKING:
    from .tools import MaintainerAgent
    from .workflow import ForersiMaintainWorkflow

__all__ = [
    "archive_and_retire_candidate",
    "compute_candidate_change_ledger",
    "discover_upstream_issues_paths",
    "enforce_worktree_cleanliness",
    "provision_candidate_git_worktree",
    "prune_upstream_issue_lines",
    "remote_git_push_policy_env",
    "require_maintenance_candidate_item",
    "reset_maintenance_worktree_to_base",
    "resolve_git_repository_root",
    "resolve_parent_worktree_path",
    "resolve_worktree_base_revision",
    "slugify_candidate_name",
    "sync_remote_git_push_policy",
]

_SLUG_CLEAN_RE = re.compile(r"[^a-z0-9]+")
_GIT_PUSH_POLICY_FILENAME = "maintain_git_policy.gitconfig"
_BLOCKED_GIT_PUSH_CONFIG = (
    "# Managed by ForeRSI (`allow_remote_pr_actions=False`): block remote `git push` without\n"
    "# mutating the repository's `.git/config`, while keeping `git fetch`/`pull`/`clone` intact.\n"
    '[url "forersi-remote-push-disabled://"]\n'
    "\tpushInsteadOf = https://\n"
    "\tpushInsteadOf = http://\n"
    "\tpushInsteadOf = ssh://\n"
    "\tpushInsteadOf = git://\n"
    "\tpushInsteadOf = git@\n"
)
_ALLOWED_GIT_PUSH_CONFIG = (
    "# Managed by ForeRSI (`allow_remote_pr_actions=True`): remote `git push` authorized.\n"
)


def sync_remote_git_push_policy(session_directory: Path, *, allow_remote_pr_actions: bool) -> Path:
    """Atomically write the session-local Git include policy enforcing `allow_remote_pr_actions`."""
    policy_path = (
        session_directory.expanduser().resolve()
        / WorkflowConfig.RUNTIME_DIR_NAME
        / _GIT_PUSH_POLICY_FILENAME
    )
    write_private_text(
        policy_path,
        _ALLOWED_GIT_PUSH_CONFIG if allow_remote_pr_actions else _BLOCKED_GIT_PUSH_CONFIG,
    )
    return policy_path


def remote_git_push_policy_env(
    session_directory: Path, *, allow_remote_pr_actions: bool
) -> dict[str, str]:
    """Return `GIT_CONFIG_*` env vars binding Maintainer git calls to the live session push policy."""
    policy_path = sync_remote_git_push_policy(
        session_directory, allow_remote_pr_actions=allow_remote_pr_actions
    )
    return {
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": "include.path",
        "GIT_CONFIG_VALUE_0": str(policy_path),
    }


def _run_git(
    cwd: Path, args: Sequence[str], *, timeout: int = 30
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(cwd), *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
        creationflags=BACKGROUND_PROCESS_FLAGS,
    )


def resolve_git_repository_root(candidate_path: Path) -> Path:
    resolved = candidate_path.expanduser().resolve()
    if not resolved.exists():
        raise ToolError(f"Repository path does not exist: {resolved}")
    if not (top := run_git_query(resolved, ["rev-parse", "--show-toplevel"]).strip()):
        raise ToolError(f"`{resolved}` is not inside a Git repository.")
    return Path(top).resolve()


def require_maintenance_candidate_item(
    workflow: ForersiMaintainWorkflow, candidate_id: str
) -> ExplorationItem:
    try:
        return workflow.exploration_pool.get(candidate_id)
    except FileNotFoundError as error:
        ids = [it.exploration_id for it in workflow.exploration_pool.list()]
        raise ToolError(f"Candidate #{candidate_id} not found (existing: {ids}).") from error


def discover_upstream_issues_paths(
    workflow: ForersiMaintainWorkflow, repository_root: Path | None = None
) -> list[Path]:
    """Locate `upstream_issues.md` across the active session, references, and repository root."""
    candidates = [
        resolve_session_brief_path(workflow.session_directory, UPSTREAM_ISSUES_FILENAME),
    ]
    if repository_root is not None:
        candidates.append(repository_root / UPSTREAM_ISSUES_FILENAME)
    for ref in workflow.reference_sessions:
        candidates.append(resolve_session_brief_path(ref.directory, UPSTREAM_ISSUES_FILENAME))
    found: list[Path] = []
    for cand in candidates:
        if (resolved := cand.expanduser().resolve()).is_file() and resolved not in found:
            found.append(resolved)
    return found


def prune_upstream_issue_lines(issues_file: Path, match_substrings: Sequence[str]) -> int:
    """Remove fixed or falsified bullet entries or `###` blocks matching any substring from `issues_file`."""
    resolved = issues_file.expanduser().resolve()
    if not resolved.is_file():
        raise ToolError(f"`upstream_issues.md` does not exist: {resolved}")
    needles = [s.strip().lower() for s in match_substrings if s and s.strip()]
    if not needles:
        raise ToolError(
            "Provide at least one non-empty substring to prune from `upstream_issues.md`."
        )
    lines = resolved.read_text(encoding="utf-8").splitlines()
    kept: list[str] = []
    removed = 0
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        if line.lstrip().startswith("### "):
            end = idx + 1
            while end < len(lines) and not lines[end].lstrip().startswith("#"):
                end += 1
            block = lines[idx:end]
            if any(needle in block_line.lower() for block_line in block for needle in needles):
                while kept and not kept[-1].strip():
                    kept.pop()
                removed += 1
            else:
                kept.extend(block)
            idx = end
            continue
        if line.lstrip().startswith(("-", "*")) and any(n in line.lower() for n in needles):
            removed += 1
        else:
            kept.append(line)
        idx += 1
    if removed > 0:
        write_private_text(resolved, "\n".join(kept).rstrip() + "\n")
    return removed


def resolve_parent_worktree_path(
    workflow: ForersiMaintainWorkflow, worktree_base: Path, candidate_item: ExplorationItem
) -> Path | None:
    resolved_wt = worktree_base.expanduser().resolve()
    if candidate_item.provisioned_from_parent_id == BASELINE_ID:
        return None
    ordered_parent_ids = list(
        dict.fromkeys(
            pid
            for pid in (
                candidate_item.provisioned_from_parent_id,
                *candidate_item.parent_exploration_ids,
            )
            if pid
        )
    )
    for pid in ordered_parent_ids:
        if pid == BASELINE_ID:
            continue
        with suppress(FileNotFoundError):
            parent = workflow.exploration_pool.get(pid)
            if (
                parent.code_workspace_path
                and Path(parent.code_workspace_path).is_dir()
                and (rp := Path(parent.code_workspace_path).resolve()) != resolved_wt
            ):
                return rp
    return None


def resolve_worktree_base_revision(
    workflow: ForersiMaintainWorkflow, worktree_base: Path, candidate_item: ExplorationItem
) -> str | None:
    if candidate_item.exploration_id and (
        rec := workflow.checkpoint.candidate_base_revisions.get(
            candidate_item.exploration_id, ""
        ).strip()
    ):
        return rec
    parent = resolve_parent_worktree_path(workflow, worktree_base, candidate_item)
    if (
        parent
        and (parent / ".git").exists()
        and (sha := run_git_query(parent, ["rev-parse", "HEAD"]).strip())
    ):
        return sha
    if (
        workflow.checkpoint.repository_root
        and ((repo := Path(workflow.checkpoint.repository_root).resolve()) / ".git").exists()
    ):
        return run_git_query(repo, ["rev-parse", "HEAD"]).strip() or None
    return None


def compute_candidate_change_ledger(
    workflow: ForersiMaintainWorkflow, worktree_dir: Path, candidate_item: ExplorationItem
) -> tuple[str | None, Path | None, WorkspaceChangeLedger]:
    base_rev = resolve_worktree_base_revision(workflow, worktree_dir, candidate_item)
    parent_wt = resolve_parent_worktree_path(workflow, worktree_dir, candidate_item)
    return (
        base_rev,
        parent_wt,
        compute_workspace_change_ledger(worktree_dir, base_directory=parent_wt, git_base=base_rev),
    )


def enforce_worktree_cleanliness(worktree_base: Path) -> None:
    if (hygiene := check_workflow_hygiene(worktree_base)).violations:
        raise ToolError(f"Worktree hygiene checks failed: {list(hygiene.violations)}")
    if stray := find_stray_build_artifacts(worktree_base):
        raise ToolError(f"Remove temporary build/packaging artifacts before submitting: {stray}")


def provision_candidate_git_worktree(
    *,
    repository_root: Path,
    worktree_dir: Path,
    git_revision: str,
    chosen_primary: str,
    parent_workspace: Path,
) -> None:
    """Materialize `worktree_dir` from a derived parent checkout or detached `git worktree add`."""
    if git_revision == "HEAD" and chosen_primary != BASELINE_ID and parent_workspace.is_dir():
        if not provision_workspace_checkout(
            parent_workspace, worktree_dir, overwrite_non_empty=True
        ):
            raise ToolError(f"Failed to provision candidate worktree from `{parent_workspace}`.")
        return
    with acquire_git_worktree_lock(resolve_git_common_dir(repository_root) or repository_root):
        _run_git(repository_root, ["worktree", "prune"], timeout=15)
        proc = _run_git(
            repository_root,
            ["worktree", "add", "--detach", str(worktree_dir), git_revision],
            timeout=60,
        )
    if proc.returncode != 0:
        raise ToolError(
            f"`git worktree add` failed for {git_revision!r}: {(proc.stderr or proc.stdout).strip()}"
        )


def reset_maintenance_worktree_to_base(
    worktree_path: Path, *, parent_base: Path | None = None, git_base: str | None = None
) -> None:
    """Hard-reset a rejected candidate Git worktree back to its clean parent or base commit."""
    resolved_wt = worktree_path.expanduser().resolve()
    if not resolved_wt.is_dir():
        return
    rp = parent_base.expanduser().resolve() if parent_base and parent_base.is_dir() else None
    if (
        rp
        and rp != resolved_wt
        and (not (resolved_wt / ".git").exists() or is_git_working_tree_dirty(rp))
    ):
        provision_workspace_checkout(rp, resolved_wt, overwrite_non_empty=True)
        return
    if (resolved_wt / ".git").exists():
        reset_proc = _run_git(resolved_wt, ["reset", "--hard", (git_base or "").strip() or "HEAD"])
        if reset_proc.returncode != 0:
            raise RuntimeError(
                f"`git reset --hard` failed in `{resolved_wt}`: "
                f"{(reset_proc.stderr or reset_proc.stdout).strip()}"
            )
        clean_proc = _run_git(resolved_wt, ["clean", "-fdx"])
        if clean_proc.returncode != 0:
            raise RuntimeError(
                f"`git clean -fdx` failed in `{resolved_wt}`: "
                f"{(clean_proc.stderr or clean_proc.stdout).strip()}"
            )


async def archive_and_retire_candidate(
    workflow: ForersiMaintainWorkflow,
    candidate_id: str,
    *,
    reason: str,
    experiment_summary: str | None = None,
    maintainer: MaintainerAgent | None = None,
) -> None:
    """Archive `workspace.patch`, remove worktree checkout, and mark candidate `retired`."""
    cid = candidate_id.strip()
    if cid and (
        workflow.checkpoint.blind_check_candidate_id == cid
        or (
            maintainer is not None
            and maintainer.awaiting_blind_check
            and maintainer.blind_check_candidate_id == cid
        )
    ):
        return
    if workflow.checkpoint.active_candidate_id == cid:
        workflow.checkpoint.active_candidate_id = None
    if maintainer is not None and maintainer.active_candidate_id == cid:
        maintainer.active_candidate_id = None
    if not cid or cid == BASELINE_ID:
        return
    with suppress(FileNotFoundError):
        cand = workflow.exploration_pool.get(cid)
        if cand.status in ("mature", "retired"):
            return
        base_repo = (
            Path(workflow.checkpoint.repository_root)
            if workflow.checkpoint.repository_root
            and Path(workflow.checkpoint.repository_root).is_dir()
            else None
        )
        retired_fp: str | None = None
        if cand.code_workspace_path and Path(cand.code_workspace_path).is_dir():
            wt = Path(cand.code_workspace_path)
            retired_fp = await asyncio.to_thread(compute_workspace_fingerprint, wt)
            patch = workflow.exploration_pool.item_directory(cid) / "workspace.patch"
            parent = (
                await asyncio.to_thread(resolve_parent_worktree_path, workflow, wt, cand)
                or base_repo
            )
            await asyncio.to_thread(archive_retired_workspace, wt, patch, base_checkout=parent)
            await asyncio.to_thread(remove_provisioned_workspace, wt, base_repo)
        workflow.exploration_pool.update(
            cid,
            status="retired",
            verified_workspace_fingerprint=retired_fp or cand.verified_workspace_fingerprint,
            experiment_result="failed",
            experiment_summary=experiment_summary or "Retired maintenance candidate.",
            branch_stop_reason=reason,
            analysis_summary=reason,
        )
    workflow.save_checkpoint()


def slugify_candidate_name(name: str) -> str:
    return _SLUG_CLEAN_RE.sub("-", name.lower()).strip("-")[:36].strip("-") or "maintenance-change"
