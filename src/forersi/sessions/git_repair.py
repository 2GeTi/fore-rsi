# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Relocated Git worktree repair, standalone materialization, and `workspace.patch` remapping.

Single-owner module invoked by `forersi.sessions.portability.relocation.rebase_relocated_session_directory` whenever a
session directory moves across hosts or sibling paths so dangling `.git` worktree pointers, Git
fingerprints in `explorations/lineage.sqlite3`, and `# base-git-head:` headers in archived
`workspace.patch` files remain self-consistent without losing child edits or parent ancestry.
"""

from __future__ import annotations

import json
import re
import sqlite3
import subprocess
from contextlib import closing, suppress
from pathlib import Path

from loguru import logger

from forersi.config import WorkflowConfig
from forersi.sessions.location import (
    PORTABLE_BASELINE_WORKSPACE_NAME,
    is_inside,
)
from forersi.utils.paths import remove_directory_tree, write_private_bytes, write_private_text
from forersi.workflow_runtimes.exploration_pool.git_lineage import (
    hydrate_relocated_git_lineage_refs,
    iter_lineage_ancestor_ids,
    rotate_isolated_session_lineage_namespace,
)
from forersi.workflow_runtimes.workspaces.provisioning import (
    compute_workspace_fingerprint,
    is_ignored_fingerprint_rel_path,
    resolve_git_head,
    run_git,
    same_directory,
)

__all__ = ["repair_relocated_git_workspaces"]

REPOS_WORKTREE_RE = re.compile(r"[/\\]repos[/\\]([^/\\]+)[/\\]\.git[/\\]worktrees[/\\]([^/\\]+)$")
SESSION_WORKTREE_RE = re.compile(
    r"[/\\]workspaces[/\\]([^/\\]+)[/\\]\.git[/\\]worktrees[/\\]([^/\\]+)$"
)


def repair_relocated_git_workspaces(
    session_root: Path,
    *,
    cache_dir: Path,
    isolate_external_worktrees: bool = False,
) -> bool:
    """Re-link or materialize `.git` metadata for relocated `workspaces/*` checkouts.

    Preserves parent-child Git ancestry when converting dangling or isolated worktrees: `#0` and
    `mature` parents commit their baseline snapshot first, while active/child checkouts anchor their
    `HEAD` onto their parent's commit so `git diff HEAD` and `workspace.patch` retain child edits.
    Returns `True` only when every re-link, materialization, patch-head remap, and SQLite
    fingerprint refresh completed without error so callers never stamp `.host-location.json` over
    partially repaired workspaces.

    Repair pipeline:
        read `lineage.sqlite3` parent topology --> scan `workspaces/*/.git` file pointers
            +-- points inside `<session>/workspaces/<base>/.git/worktrees/<wt>` --> re-link locally
            +-- points to valid live admin dir not owned elsewhere              --> update `gitdir`
            +-- matches `<cache_dir>/repos/<repo>/.git/worktrees/<wt>`          --> re-link cache
            +-- dangling or isolated external worktree                          --> queue materialize
        sort dangling checkouts top-down by `(ancestor_depth, mature_tier, name)`
            --> `materialize_standalone_git_workspace` (backup pointer, fetch parent `HEAD`, commit)
            --> `remap_relocated_workspace_patch_heads` (align `# base-git-head:` headers)
            --> `rebase_materialized_workspace_fingerprints` (refresh SQLite `git:` hashes)
    """
    workspaces_root = session_root / WorkflowConfig.WORKSPACES_DIR_NAME
    if not workspaces_root.is_dir():
        if isolate_external_worktrees:
            try:
                rotate_isolated_session_lineage_namespace(session_root)
            except (OSError, subprocess.SubprocessError, ValueError) as error:
                logger.warning(
                    "Failed to rotate isolated Git lineage namespace for {}: {}",
                    session_root,
                    error,
                )
                return False
        return True
    lineage_rows = read_sqlite_exploration_lineage(session_root)
    if lineage_rows is None:
        return False
    topology = build_workspace_topology(lineage_rows)
    dangling_workspaces: list[Path] = []
    failed_workspaces: set[Path] = set()
    all_ok = True

    try:
        workspace_entries = sorted(workspaces_root.iterdir())
    except OSError as error:
        logger.warning("Failed to list workspaces under {}: {}", workspaces_root, error)
        return False

    for workspace_dir in workspace_entries:
        if not workspace_dir.is_dir() or workspace_dir.is_symlink():
            continue
        dot_git = workspace_dir / ".git"
        if not dot_git.is_file():
            continue
        resolved_workspace = workspace_dir.resolve()
        try:
            raw_pointer = dot_git.read_text(encoding="utf-8", errors="replace").strip()
        except OSError as error:
            logger.warning("Failed to read Git pointer {}: {}", dot_git, error)
            failed_workspaces.add(resolved_workspace)
            all_ok = False
            continue
        if not raw_pointer.startswith("gitdir:"):
            continue
        old_target = raw_pointer.removeprefix("gitdir:").strip()
        resolved_dot_git = dot_git.resolve()
        normalized_target = old_target.replace("\\", "/")

        session_worktree_match = SESSION_WORKTREE_RE.search(normalized_target)
        if session_worktree_match is not None:
            base_workspace_name, worktree_name = (
                session_worktree_match.group(1),
                session_worktree_match.group(2),
            )
            local_worktree = (
                workspaces_root / base_workspace_name / ".git" / "worktrees" / worktree_name
            ).resolve()
            if local_worktree.is_dir():
                try:
                    write_private_text(dot_git, f"gitdir: {local_worktree}\n")
                    write_private_text(local_worktree / "gitdir", f"{resolved_dot_git}\n")
                except OSError as error:
                    logger.warning(
                        "Failed to re-link local worktree pointer {} -> {}: {}",
                        dot_git,
                        local_worktree,
                        error,
                    )
                    failed_workspaces.add(resolved_workspace)
                    all_ok = False
                continue

        target_path = (
            (workspace_dir / old_target).resolve()
            if not Path(old_target).is_absolute()
            else Path(old_target)
        )
        if (
            target_path.is_dir()
            and (not isolate_external_worktrees or is_inside(target_path, session_root))
            and not worktree_admin_owned_elsewhere(target_path, resolved_dot_git)
        ):
            back_pointer = target_path / "gitdir"
            if back_pointer.is_file():
                try:
                    write_private_text(back_pointer, f"{resolved_dot_git}\n")
                except OSError as error:
                    logger.warning(
                        "Failed to update worktree back-pointer {}: {}",
                        back_pointer,
                        error,
                    )
                    failed_workspaces.add(resolved_workspace)
                    all_ok = False
            continue

        worktree_match = REPOS_WORKTREE_RE.search(normalized_target)
        if not isolate_external_worktrees and worktree_match is not None:
            repository_name, worktree_name = worktree_match.group(1), worktree_match.group(2)
            local_worktree = (
                cache_dir / "repos" / repository_name / ".git" / "worktrees" / worktree_name
            ).resolve()
            if local_worktree.is_dir() and not worktree_admin_owned_elsewhere(
                local_worktree, resolved_dot_git
            ):
                try:
                    write_private_text(dot_git, f"gitdir: {local_worktree}\n")
                    write_private_text(local_worktree / "gitdir", f"{resolved_dot_git}\n")
                except OSError as error:
                    logger.warning(
                        "Failed to re-link cache worktree pointer {} -> {}: {}",
                        dot_git,
                        local_worktree,
                        error,
                    )
                    failed_workspaces.add(resolved_workspace)
                    all_ok = False
                continue

        dangling_workspaces.append(resolved_workspace)

    referenced_parents = {
        parent_dir for _, parent_dir in topology.values() if parent_dir is not None
    }

    def workspace_ancestor_depth(candidate: Path) -> int:
        depth = 0
        seen: set[Path] = {candidate}
        current = candidate
        while True:
            _, parent_dir = topology.get(current, ("", None))
            if parent_dir is None or parent_dir in seen:
                return depth
            seen.add(parent_dir)
            depth += 1
            current = parent_dir

    def workspace_priority(candidate: Path) -> tuple[int, int, str]:
        status_value, parent_dir = topology.get(candidate, ("", None))
        depth = workspace_ancestor_depth(candidate)
        tier = 0 if (parent_dir is None or status_value == "mature") else 1
        return (depth, tier, candidate.name)

    pending_dangling: set[Path] = set(dangling_workspaces)
    materialized_dirs: list[Path] = []

    def has_blocked_ancestor(candidate: Path) -> bool:
        seen: set[Path] = {candidate}
        current = candidate
        while True:
            _, ancestor = topology.get(current, ("", None))
            if ancestor is None or ancestor in seen:
                return False
            if (
                ancestor in failed_workspaces
                or ancestor in pending_dangling
                or ((ancestor / ".git").is_file() and resolve_git_head(ancestor) is None)
            ):
                return True
            seen.add(ancestor)
            current = ancestor

    for workspace_dir in sorted(dangling_workspaces, key=workspace_priority):
        status_value, parent_dir = topology.get(workspace_dir, ("", None))
        if has_blocked_ancestor(workspace_dir):
            logger.warning(
                "Deferring standalone Git materialization for {} because an ancestor workspace "
                "was not materialized yet; preserving its .git pointer for retry.",
                workspace_dir,
            )
            failed_workspaces.add(workspace_dir)
            all_ok = False
            continue
        materialized_ok = materialize_standalone_git_workspace(
            workspace_dir,
            parent_workspace=parent_dir,
            commit_snapshot=(
                status_value == "mature"
                or parent_dir is None
                or workspace_dir in referenced_parents
            ),
        )
        if materialized_ok:
            pending_dangling.discard(workspace_dir)
            materialized_dirs.append(workspace_dir)
        else:
            failed_workspaces.add(workspace_dir)
            all_ok = False

    if not failed_workspaces:
        primary_standalone_common = select_primary_standalone_common_dir(
            session_root, workspaces_root
        )
        if primary_standalone_common is not None:
            try:
                hydrate_relocated_git_lineage_refs(session_root, (primary_standalone_common,))
            except (OSError, subprocess.SubprocessError, ValueError) as error:
                logger.warning(
                    "Failed to hydrate relocated Git lineage refs for {}: {}",
                    session_root,
                    error,
                )
                all_ok = False
        if isolate_external_worktrees:
            try:
                rotate_isolated_session_lineage_namespace(
                    session_root,
                    local_common_dirs=(
                        (primary_standalone_common,)
                        if primary_standalone_common is not None
                        else ()
                    ),
                )
            except (OSError, subprocess.SubprocessError, ValueError) as error:
                logger.warning(
                    "Failed to rotate isolated Git lineage namespace for {}: {}",
                    session_root,
                    error,
                )
                all_ok = False

    if materialized_dirs:
        if not remap_relocated_workspace_patch_heads(session_root, materialized_dirs, lineage_rows):
            all_ok = False
        if not rebase_materialized_workspace_fingerprints(session_root, set(materialized_dirs)):
            all_ok = False
    return all_ok


# ------------------------------------------------------------------
# Stage helpers: SQLite topology, standalone Git init, and patch remapping
# ------------------------------------------------------------------


def read_sqlite_exploration_lineage(
    session_root: Path,
) -> dict[str, tuple[str, list[str], Path | None]] | None:
    """Read `{exploration_id: (status, ordered_parent_ids, existing_workspace_dir)}` from SQLite.

    Returns `{}` when `lineage.sqlite3` does not exist yet, and `None` when the existing database
    cannot be read so callers fail closed instead of flattening parent ancestry.
    """
    database_path = session_root / "explorations" / "lineage.sqlite3"
    if not database_path.is_file():
        return {}
    by_id: dict[str, tuple[str, list[str], Path | None]] = {}
    try:
        with closing(sqlite3.connect(database_path, timeout=5.0)) as connection:
            columns = {
                str(row[1])
                for row in connection.execute("PRAGMA table_info(explorations)").fetchall()
            }
            select_columns = (
                "exploration_id, status, parent_exploration_ids, provisioned_from_parent_id, code_workspace_path"
                if "provisioned_from_parent_id" in columns
                else "exploration_id, status, parent_exploration_ids, NULL, code_workspace_path"
            )
            rows = connection.execute(f"SELECT {select_columns} FROM explorations").fetchall()
        for raw_id, raw_status, raw_parents, raw_provisioned_parent, raw_workspace in rows:
            parent_ids: list[str] = []
            if isinstance(raw_provisioned_parent, str) and raw_provisioned_parent.strip():
                parent_ids.append(raw_provisioned_parent.strip())
            if isinstance(raw_parents, str) and raw_parents.strip():
                with suppress(json.JSONDecodeError):
                    parsed_parents = json.loads(raw_parents)
                    if isinstance(parsed_parents, list):
                        for parent_entry in parsed_parents:
                            cleaned_parent = str(parent_entry).strip()
                            if cleaned_parent and cleaned_parent not in parent_ids:
                                parent_ids.append(cleaned_parent)
            workspace_dir: Path | None = None
            if raw_workspace:
                candidate = Path(str(raw_workspace))
                if candidate.is_dir():
                    workspace_dir = candidate.resolve()
            by_id[str(raw_id)] = (str(raw_status or ""), parent_ids, workspace_dir)
    except sqlite3.Error as error:
        logger.warning(
            "Failed to read exploration lineage from {} during Git workspace repair: {}",
            database_path,
            error,
        )
        return None
    return by_id


def build_workspace_topology(
    lineage_rows: dict[str, tuple[str, list[str], Path | None]],
) -> dict[Path, tuple[str, Path | None]]:
    """Map each existing `<workspace_dir>` to `(status, parent_workspace_dir)`."""
    topology: dict[Path, tuple[str, Path | None]] = {}
    baseline_dir = lineage_rows["0"][2] if "0" in lineage_rows else None
    for _, (status_value, parent_ids, workspace_dir) in lineage_rows.items():
        if workspace_dir is None:
            continue
        parent_dir: Path | None = None
        for parent_id in parent_ids:
            parent_entry = lineage_rows.get(parent_id)
            if parent_entry is not None and parent_entry[2] is not None:
                parent_dir = parent_entry[2]
                break
        if parent_dir is None and baseline_dir is not None and baseline_dir != workspace_dir:
            parent_dir = baseline_dir
        topology[workspace_dir] = (status_value, parent_dir)
    return topology


def select_primary_standalone_common_dir(
    session_root: Path,
    workspaces_root: Path,
) -> Path | None:
    """Return the primary standalone `.git` directory (`#0` / `0-portable` / first local repo)."""
    database_path = session_root / "explorations" / "lineage.sqlite3"
    if database_path.is_file():
        with (
            suppress(sqlite3.Error, OSError),
            closing(sqlite3.connect(database_path, timeout=5.0)) as connection,
        ):
            row = connection.execute(
                "SELECT code_workspace_path FROM explorations WHERE exploration_id = '0'"
            ).fetchone()
            if row and isinstance(row[0], str) and row[0].strip():
                baseline_ws = Path(row[0].strip())
                if (
                    baseline_ws.is_dir()
                    and not baseline_ws.is_symlink()
                    and is_inside(baseline_ws, session_root)
                    and (baseline_ws / ".git").is_dir()
                ):
                    return (baseline_ws / ".git").resolve()
    portable_base = workspaces_root / PORTABLE_BASELINE_WORKSPACE_NAME
    if (
        portable_base.is_dir()
        and not portable_base.is_symlink()
        and (portable_base / ".git").is_dir()
    ):
        return (portable_base / ".git").resolve()
    for workspace_dir in sorted(workspaces_root.iterdir()):
        if (
            workspace_dir.is_dir()
            and not workspace_dir.is_symlink()
            and (workspace_dir / ".git").is_dir()
        ):
            return (workspace_dir / ".git").resolve()
    return None


def worktree_admin_owned_elsewhere(worktree_admin_dir: Path, resolved_dot_git: Path) -> bool:
    """Return `True` when `worktree_admin_dir / 'gitdir'` still points to another live checkout."""
    back_pointer = worktree_admin_dir / "gitdir"
    if not back_pointer.is_file():
        return False
    try:
        raw_owner = back_pointer.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return False
    if not raw_owner:
        return False
    owner_path = (
        (worktree_admin_dir / raw_owner).resolve()
        if not Path(raw_owner).is_absolute()
        else Path(raw_owner).resolve()
    )
    return owner_path.is_file() and not same_directory(owner_path, resolved_dot_git)


def materialize_standalone_git_workspace(
    workspace_dir: Path,
    *,
    parent_workspace: Path | None,
    commit_snapshot: bool,
) -> bool:
    """Initialize `workspace_dir` as a standalone Git repo anchored on `parent_workspace` if available.

    Restores the original `.git` pointer file and cleans up any partial `.git/` directory if any
    Git step fails or leaves the repository without a valid `HEAD`, returning `False` so callers
    never stamp relocation complete over a broken checkout.

    Materialization flow:
        backup dangling `.git` file --> unlink `.git` --> `git init -q`
            +-- standalone parent `.git/` exists --> `git fetch parent HEAD` -> `git reset --mixed FETCH_HEAD`
            +-- `commit_snapshot` or unanchored
                --> stage tracked updates (`git add -u`) + non-ignored untracked files
                --> `git commit -qm "Materialize portable workspace snapshot" --allow-empty`
            +-- verify `resolve_git_head(workspace_dir)` is non-None --> return `True`
        [any OSError / SubprocessError / missing HEAD]
            --> remove partial `.git/` & restore backed-up `.git` file --> log warning & return `False`
    """
    dot_git = workspace_dir / ".git"
    original_pointer: str | None = None
    if dot_git.is_file():
        try:
            original_pointer = dot_git.read_text(encoding="utf-8", errors="replace")
        except OSError as error:
            logger.warning(
                "Failed to back up original .git pointer before materializing {}: {}",
                workspace_dir,
                error,
            )
            return False

    try:
        parent_has_git = (
            parent_workspace is not None
            and parent_workspace != workspace_dir
            and (parent_workspace / ".git").exists()
        )
        parent_head = (
            resolve_git_head(parent_workspace)
            if parent_has_git and parent_workspace is not None
            else None
        )
        if (
            parent_has_git
            and parent_workspace is not None
            and parent_head is None
            and ((parent_workspace / ".git").is_file() or not commit_snapshot)
        ):
            raise RuntimeError(
                f"Parent workspace {parent_workspace} has unmaterialized or HEAD-less .git metadata"
            )
        dot_git.unlink(missing_ok=True)
        run_git(workspace_dir, ["init", "-q"], timeout=15, check=True)
        anchored_on_parent = False
        if parent_workspace is not None and parent_head is not None:
            fetch_result = run_git(
                workspace_dir,
                ["fetch", "-q", str(parent_workspace), "HEAD"],
                timeout=30,
            )
            if fetch_result.returncode != 0:
                raise RuntimeError(
                    f"git fetch from parent workspace {parent_workspace} failed "
                    f"(exit {fetch_result.returncode})"
                )
            reset_result = run_git(
                workspace_dir,
                ["reset", "--mixed", "-q", "FETCH_HEAD"],
                timeout=15,
            )
            if reset_result.returncode != 0:
                raise RuntimeError(
                    f"git reset --mixed FETCH_HEAD against {parent_workspace} failed "
                    f"(exit {reset_result.returncode})"
                )
            anchored_on_parent = True
        if commit_snapshot or not anchored_on_parent:
            if anchored_on_parent:
                run_git(workspace_dir, ["add", "-u"], timeout=30, check=True)
            status_proc = run_git(
                workspace_dir,
                ["status", "--porcelain=v1", "-z", "--untracked-files=all"],
                timeout=30,
                check=True,
                binary=True,
            )
            untracked_to_stage = [
                raw_path
                for token in status_proc.stdout.split(b"\x00")
                if len(token) >= 4
                and token[:2] == b"??"
                and not is_ignored_fingerprint_rel_path(
                    Path(
                        (raw_path := token[3:]).decode("utf-8", errors="surrogateescape")
                    ).as_posix(),
                    untracked=True,
                )
            ]
            if untracked_to_stage:
                run_git(
                    workspace_dir,
                    ["add", "--pathspec-from-file=-", "--pathspec-file-nul"],
                    git_flags=("--literal-pathspecs",),
                    input_bytes=b"\x00".join(untracked_to_stage) + b"\x00",
                    timeout=30,
                    check=True,
                    binary=True,
                )
            run_git(
                workspace_dir,
                ["commit", "-qm", "Materialize portable workspace snapshot", "--allow-empty"],
                git_flags=("-c", "user.name=ForeRSI", "-c", "user.email=forersi@localhost"),
                timeout=30,
                check=True,
            )
        if resolve_git_head(workspace_dir) is None:
            raise RuntimeError("Materialized standalone repository has no valid HEAD commit")
        return True
    except (OSError, subprocess.SubprocessError, RuntimeError) as error:
        if dot_git.is_dir() and not dot_git.is_symlink():
            remove_directory_tree(dot_git, ignore_errors=True)
        if original_pointer is not None and not dot_git.exists():
            try:
                write_private_text(dot_git, original_pointer)
            except OSError as restore_error:
                logger.error(
                    "Failed to restore original .git pointer for {} after materialization error: {}",
                    workspace_dir,
                    restore_error,
                )
        logger.warning(
            "Failed to materialize standalone Git workspace {}: {}",
            workspace_dir,
            error,
        )
        return False


def rebase_materialized_workspace_fingerprints(
    session_root: Path,
    materialized_workspaces: set[Path],
) -> bool:
    """Refresh stored `git:` fingerprints after materializing dangling relocated Git worktrees."""
    database_path = session_root / "explorations" / "lineage.sqlite3"
    if not database_path.is_file():
        return True
    try:
        with closing(sqlite3.connect(database_path, timeout=5.0)) as connection:
            columns = {
                str(row[1])
                for row in connection.execute("PRAGMA table_info(explorations)").fetchall()
            }
            if (
                "submitted_workspace_fingerprint" not in columns
                or "verified_workspace_fingerprint" not in columns
            ):
                return True
            rows = connection.execute(
                "SELECT exploration_id, code_workspace_path, "
                "submitted_workspace_fingerprint, verified_workspace_fingerprint "
                "FROM explorations "
                "WHERE code_workspace_path IS NOT NULL AND code_workspace_path != ''"
            ).fetchall()
            updates: list[tuple[str | None, str | None, str]] = []
            for raw_id, raw_workspace, raw_submitted, raw_verified in rows:
                workspace_path = Path(str(raw_workspace)).resolve()
                if workspace_path not in materialized_workspaces or not workspace_path.is_dir():
                    continue
                submitted_fingerprint = (
                    str(raw_submitted) if isinstance(raw_submitted, str) else None
                )
                verified_fingerprint = str(raw_verified) if isinstance(raw_verified, str) else None
                if not (
                    (submitted_fingerprint and submitted_fingerprint.startswith("git:"))
                    or (verified_fingerprint and verified_fingerprint.startswith("git:"))
                ):
                    continue
                new_fingerprint = compute_workspace_fingerprint(workspace_path)
                if new_fingerprint is None or not new_fingerprint.startswith("git:"):
                    continue
                next_submitted = submitted_fingerprint
                next_verified = verified_fingerprint
                if verified_fingerprint and verified_fingerprint.startswith("git:"):
                    next_verified = new_fingerprint
                    if submitted_fingerprint == verified_fingerprint:
                        next_submitted = new_fingerprint
                elif (
                    verified_fingerprint is None
                    and submitted_fingerprint
                    and submitted_fingerprint.startswith("git:")
                ):
                    next_submitted = new_fingerprint
                if next_submitted != submitted_fingerprint or next_verified != verified_fingerprint:
                    updates.append((next_submitted, next_verified, str(raw_id)))
            if updates:
                connection.executemany(
                    "UPDATE explorations "
                    "SET submitted_workspace_fingerprint = ?, verified_workspace_fingerprint = ? "
                    "WHERE exploration_id = ?",
                    updates,
                )
                connection.commit()
        return True
    except sqlite3.Error as error:
        logger.warning("Failed to rebase SQLite fingerprints for {}: {}", database_path, error)
        return False


def remap_relocated_workspace_patch_heads(
    session_root: Path,
    materialized_dirs: list[Path],
    lineage_rows: dict[str, tuple[str, list[str], Path | None]],
) -> bool:
    """Update `# base-git-head:` in `explorations/*/workspace.patch` after materializing parent Git snapshots.

    Remapping flow:
        collect new `HEAD` SHAs for materialized checkouts & lineage parent edges
            --> scan `explorations/*/workspace.patch` headers (`# base-git-parent-id:`, `# base-git-head:`)
            --> BFS over hinted parent -> lineage ancestors -> `#0` baseline
                +-- `patch_applies_on_git_ancestor` (`git apply --check`) succeeds
                    --> rewrite `# base-git-head: <chosen_head>` atomically
    """
    explorations_root = session_root / "explorations"
    if not lineage_rows or not explorations_root.is_dir():
        return True
    materialized_set = {path.resolve() for path in materialized_dirs}
    new_heads_by_id: dict[str, tuple[Path, str]] = {}
    parents_by_id: dict[str, list[str]] = {}
    for item_id, (_, ordered_parents, workspace_path) in lineage_rows.items():
        parents_by_id[item_id] = ordered_parents
        if (
            workspace_path is None
            or workspace_path not in materialized_set
            or not (workspace_path / ".git").is_dir()
        ):
            continue
        if (head_sha := resolve_git_head(workspace_path)) is not None:
            new_heads_by_id[item_id] = (workspace_path, head_sha)
    if not new_heads_by_id:
        return True

    all_ok = True
    for patch_file in sorted(explorations_root.glob("*/workspace.patch")):
        if patch_file.is_symlink():
            continue
        try:
            raw_patch = patch_file.read_bytes()
            lines = raw_patch.splitlines(keepends=True)
            hinted_parent_id: str | None = None
            head_line_index: int | None = None
            has_git_snapshot_header = False
            is_clean_patch = False
            diff_start_index: int | None = None
            for index, raw_line in enumerate(lines):
                if raw_line.startswith(b"diff --git "):
                    diff_start_index = index
                    break
                stripped_line = raw_line.decode("utf-8", errors="replace").strip()
                if stripped_line.startswith(
                    ("# git-snapshot-ref:", "# git-snapshot-commit:", "# git-parent-ref:")
                ):
                    has_git_snapshot_header = True
                elif stripped_line.startswith(("# base-git-parent-id:", "# base-parent-id:")):
                    hinted_parent_id = stripped_line.split(":", 1)[1].strip() or None
                elif stripped_line.startswith("# base-git-head:"):
                    head_line_index = index
                elif stripped_line == "# clean-checkout: true":
                    is_clean_patch = True
            if head_line_index is None or has_git_snapshot_header:
                continue

            item_prefix = patch_file.parent.name.split("-", 1)[0].strip()
            initial_candidates = [
                *([hinted_parent_id] if hinted_parent_id else []),
                *parents_by_id.get(item_prefix, ()),
            ]
            diff_body = b"".join(lines[diff_start_index:]) if diff_start_index is not None else b""
            chosen_head: str | None = None
            for ancestor_id in iter_lineage_ancestor_ids(
                item_prefix if item_prefix in parents_by_id else None,
                initial_candidates,
                lambda aid: parents_by_id.get(aid, ()),
            ):
                if ancestor_id in new_heads_by_id:
                    ancestor_checkout, ancestor_head = new_heads_by_id[ancestor_id]
                    if patch_applies_on_git_ancestor(
                        ancestor_checkout,
                        is_clean_patch=is_clean_patch,
                        diff_body=diff_body,
                    ):
                        chosen_head = ancestor_head
                        break

            expected_head_line = f"# base-git-head: {chosen_head}".encode()
            if chosen_head is not None and lines[head_line_index].strip() != expected_head_line:
                lines[head_line_index] = expected_head_line + b"\n"
                write_private_bytes(patch_file, b"".join(lines))
        except OSError as error:
            logger.warning("Failed to remap workspace patch head for {}: {}", patch_file, error)
            all_ok = False
    return all_ok


def patch_applies_on_git_ancestor(
    ancestor_checkout: Path,
    *,
    is_clean_patch: bool,
    diff_body: bytes,
) -> bool:
    """Return `True` when `diff_body` (or a clean-checkout header) applies onto `ancestor_checkout`."""
    if is_clean_patch and not diff_body:
        return True
    if not diff_body:
        return False
    from forersi.workflow_runtimes.workspaces.patches import run_archived_patch

    check_result = run_archived_patch(ancestor_checkout, diff_body, check_only=True)
    return check_result.returncode == 0
