# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Relocated Git worktree repair, standalone materialization, and `workspace.patch` remapping.

Single-owner module invoked by `session_portability.rebase_relocated_session_directory` whenever a
session directory moves across hosts or sibling paths so dangling `.git` worktree pointers, Git
fingerprints in `explorations/lineage.sqlite3`, and `# base-git-head:` headers in archived
`workspace.patch` files remain self-consistent without losing child edits or parent ancestry.
"""

from __future__ import annotations

import json
import re
import sqlite3
import subprocess
from collections import deque
from contextlib import closing, suppress
from pathlib import Path

from loguru import logger

from forersi.config import WorkflowConfig
from forersi.utils.paths import write_private_text
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS
from forersi.workflow_runtimes.git_lineage import (
    hydrate_relocated_git_lineage_refs,
    rotate_isolated_session_lineage_namespace,
)
from forersi.workflow_runtimes.session_location import (
    PORTABLE_BASELINE_WORKSPACE_NAME,
    is_inside,
)
from forersi.workflow_runtimes.workspace_provisioning import (
    compute_workspace_fingerprint,
    is_ignored_fingerprint_rel_path,
    same_directory,
)

__all__ = [
    "repair_relocated_git_workspaces",
]

REPOS_WORKTREE_RE = re.compile(r"[/\\]repos[/\\]([^/\\]+)[/\\]\.git[/\\]worktrees[/\\]([^/\\]+)$")
SESSION_WORKTREE_RE = re.compile(
    r"[/\\]workspaces[/\\]([^/\\]+)[/\\]\.git[/\\]worktrees[/\\]([^/\\]+)$"
)


def repair_relocated_git_workspaces(
    session_root: Path,
    *,
    cache_dir: Path,
    isolate_external_worktrees: bool = False,
) -> None:
    """Re-link or materialize `.git` metadata for relocated `workspaces/*` checkouts.

    Preserves parent-child Git ancestry when converting dangling or isolated worktrees: `#0` and
    `mature` parents commit their baseline snapshot first, while active/child checkouts anchor their
    `HEAD` onto their parent's commit so `git diff HEAD` and `workspace.patch` retain child edits.

    Repair pipeline:
        read `lineage.sqlite3` parent topology --> scan `workspaces/*/.git` file pointers
            +-- points inside `<session>/workspaces/<base>/.git/worktrees/<wt>` --> re-link locally
            +-- points to valid live admin dir not owned elsewhere              --> update `gitdir`
            +-- matches `<cache_dir>/repos/<repo>/.git/worktrees/<wt>`          --> re-link cache
            +-- dangling or isolated external worktree                          --> queue materialize
        sort dangling checkouts top-down by `(ancestor_depth, mature_tier, name)`
            --> `materialize_standalone_git_workspace` (fetch parent `HEAD`, commit parents/mature)
            --> `remap_relocated_workspace_patch_heads` (align `# base-git-head:` headers)
            --> `rebase_materialized_workspace_fingerprints` (refresh SQLite `git:` hashes)
    """
    workspaces_root = session_root / WorkflowConfig.WORKSPACES_DIR_NAME
    if not workspaces_root.is_dir():
        if isolate_external_worktrees:
            rotate_isolated_session_lineage_namespace(session_root)
        return
    topology = read_lineage_workspace_topology(session_root)
    dangling_workspaces: list[Path] = []

    for workspace_dir in sorted(workspaces_root.iterdir()):
        if not workspace_dir.is_dir() or workspace_dir.is_symlink():
            continue
        dot_git = workspace_dir / ".git"
        if not dot_git.is_file():
            continue
        try:
            raw_pointer = dot_git.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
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
                with suppress(OSError):
                    write_private_text(dot_git, f"gitdir: {local_worktree}\n")
                    write_private_text(local_worktree / "gitdir", f"{resolved_dot_git}\n")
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
                with suppress(OSError):
                    write_private_text(back_pointer, f"{resolved_dot_git}\n")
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
                with suppress(OSError):
                    write_private_text(dot_git, f"gitdir: {local_worktree}\n")
                    write_private_text(local_worktree / "gitdir", f"{resolved_dot_git}\n")
                continue

        dangling_workspaces.append(workspace_dir.resolve())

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

    materialized_dirs: list[Path] = []
    for workspace_dir in sorted(dangling_workspaces, key=workspace_priority):
        status_value, parent_dir = topology.get(workspace_dir, ("", None))
        materialize_standalone_git_workspace(
            workspace_dir,
            parent_workspace=parent_dir,
            commit_snapshot=(
                status_value == "mature"
                or parent_dir is None
                or workspace_dir in referenced_parents
            ),
        )
        materialized_dirs.append(workspace_dir)

    primary_standalone_common = select_primary_standalone_common_dir(session_root, workspaces_root)
    if primary_standalone_common is not None:
        hydrate_relocated_git_lineage_refs(session_root, (primary_standalone_common,))
    if isolate_external_worktrees:
        rotate_isolated_session_lineage_namespace(
            session_root,
            local_common_dirs=(
                (primary_standalone_common,) if primary_standalone_common is not None else ()
            ),
        )

    if materialized_dirs:
        remap_relocated_workspace_patch_heads(session_root, materialized_dirs)
        rebase_materialized_workspace_fingerprints(session_root, set(materialized_dirs))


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


def read_lineage_workspace_topology(
    session_root: Path,
) -> dict[Path, tuple[str, Path | None]]:
    """Map `<workspace_dir>` to `(status, parent_workspace_dir)` from `explorations/lineage.sqlite3`."""
    database_path = session_root / "explorations" / "lineage.sqlite3"
    if not database_path.is_file():
        return {}
    by_id: dict[str, tuple[str, list[str], Path]] = {}
    try:
        with closing(sqlite3.connect(database_path, timeout=5.0)) as connection:
            columns = {
                str(row[1])
                for row in connection.execute("PRAGMA table_info(explorations)").fetchall()
            }
            has_provisioned_column = "provisioned_from_parent_id" in columns
            select_columns = (
                "exploration_id, status, parent_exploration_ids, provisioned_from_parent_id, code_workspace_path"
                if has_provisioned_column
                else "exploration_id, status, parent_exploration_ids, NULL, code_workspace_path"
            )
            rows = connection.execute(
                f"SELECT {select_columns} "
                "FROM explorations WHERE code_workspace_path IS NOT NULL AND code_workspace_path != ''"
            ).fetchall()
        for raw_id, raw_status, raw_parents, raw_provisioned_parent, raw_workspace in rows:
            workspace_path = Path(str(raw_workspace))
            if not workspace_path.is_dir():
                continue
            parent_ids: list[str] = []
            if isinstance(raw_provisioned_parent, str) and raw_provisioned_parent.strip():
                parent_ids.append(raw_provisioned_parent.strip())
            if isinstance(raw_parents, str) and raw_parents.strip():
                with suppress(json.JSONDecodeError):
                    parsed_parents = json.loads(raw_parents)
                    if isinstance(parsed_parents, list):
                        for parent_id in parsed_parents:
                            cleaned_parent_id = str(parent_id).strip()
                            if cleaned_parent_id and cleaned_parent_id not in parent_ids:
                                parent_ids.append(cleaned_parent_id)
            by_id[str(raw_id)] = (str(raw_status or ""), parent_ids, workspace_path.resolve())
    except sqlite3.Error:
        return {}

    topology: dict[Path, tuple[str, Path | None]] = {}
    for _, (status_value, parent_ids, workspace_dir) in by_id.items():
        parent_dir: Path | None = None
        for parent_id in parent_ids:
            if parent_id in by_id:
                parent_dir = by_id[parent_id][2]
                break
        if parent_dir is None and "0" in by_id and by_id["0"][2] != workspace_dir:
            parent_dir = by_id["0"][2]
        topology[workspace_dir] = (status_value, parent_dir)
    return topology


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
) -> None:
    """Initialize `workspace_dir` as a standalone Git repo anchored on `parent_workspace` if available.

    Materialization flow:
        unlink dangling `.git` file --> `git init -q`
            +-- standalone parent `.git/` exists --> `git fetch parent HEAD` -> `git reset --mixed FETCH_HEAD`
            +-- `commit_snapshot` or unanchored
                --> stage tracked updates (`git add -u`) + non-ignored untracked files
                --> `git commit -qm "Materialize portable workspace snapshot" --allow-empty`
            +-- active child anchored on parent --> leave child edits unstaged over parent `HEAD`
    """
    dot_git = workspace_dir / ".git"
    with suppress(OSError, subprocess.SubprocessError):
        dot_git.unlink(missing_ok=True)
        subprocess.run(
            ["git", "-C", str(workspace_dir), "init", "-q"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=15,
            check=True,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        anchored_on_parent = False
        if (
            parent_workspace is not None
            and parent_workspace != workspace_dir
            and (parent_workspace / ".git").is_dir()
        ):
            fetch_result = subprocess.run(
                ["git", "-C", str(workspace_dir), "fetch", "-q", str(parent_workspace), "HEAD"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=30,
                check=False,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
            if fetch_result.returncode == 0:
                reset_result = subprocess.run(
                    ["git", "-C", str(workspace_dir), "reset", "--mixed", "-q", "FETCH_HEAD"],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=15,
                    check=False,
                    creationflags=BACKGROUND_PROCESS_FLAGS,
                )
                anchored_on_parent = reset_result.returncode == 0
        if commit_snapshot or not anchored_on_parent:
            if anchored_on_parent:
                subprocess.run(
                    ["git", "-C", str(workspace_dir), "add", "-u"],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=30,
                    check=True,
                    creationflags=BACKGROUND_PROCESS_FLAGS,
                )
            status_proc = subprocess.run(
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
                timeout=30,
                check=True,
                creationflags=BACKGROUND_PROCESS_FLAGS,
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
                subprocess.run(
                    [
                        "git",
                        "--literal-pathspecs",
                        "-C",
                        str(workspace_dir),
                        "add",
                        "--pathspec-from-file=-",
                        "--pathspec-file-nul",
                    ],
                    input=b"\x00".join(untracked_to_stage) + b"\x00",
                    capture_output=True,
                    timeout=30,
                    check=True,
                    creationflags=BACKGROUND_PROCESS_FLAGS,
                )
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(workspace_dir),
                    "-c",
                    "user.name=ForeRSI",
                    "-c",
                    "user.email=forersi@localhost",
                    "commit",
                    "-qm",
                    "Materialize portable workspace snapshot",
                    "--allow-empty",
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=30,
                check=True,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )


def rebase_materialized_workspace_fingerprints(
    session_root: Path,
    materialized_workspaces: set[Path],
) -> None:
    """Refresh stored `git:` fingerprints after materializing dangling relocated Git worktrees."""
    database_path = session_root / "explorations" / "lineage.sqlite3"
    if not database_path.is_file():
        return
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
                return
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
    except sqlite3.Error as error:
        logger.debug("Skipping SQLite fingerprint rebase for {}: {}", database_path, error)


def remap_relocated_workspace_patch_heads(
    session_root: Path,
    materialized_dirs: list[Path],
) -> None:
    """Update `# base-git-head:` in `explorations/*/workspace.patch` after materializing parent Git snapshots.

    Remapping flow:
        collect new `HEAD` SHAs for materialized checkouts & lineage parent edges
            --> scan `explorations/*/workspace.patch` headers (`# base-git-parent-id:`, `# base-git-head:`)
            --> BFS over hinted parent -> lineage ancestors -> `#0` baseline
                +-- `patch_applies_on_git_ancestor` (`git apply --check`) succeeds
                    --> rewrite `# base-git-head: <chosen_head>` atomically
    """
    database_path = session_root / "explorations" / "lineage.sqlite3"
    explorations_root = session_root / "explorations"
    if not database_path.is_file() or not explorations_root.is_dir():
        return
    materialized_set = {path.resolve() for path in materialized_dirs}
    new_heads_by_id: dict[str, tuple[Path, str]] = {}
    parents_by_id: dict[str, list[str]] = {}
    with suppress(sqlite3.Error):
        with closing(sqlite3.connect(database_path, timeout=5.0)) as connection:
            columns = {
                str(row[1])
                for row in connection.execute("PRAGMA table_info(explorations)").fetchall()
            }
            select_columns = (
                "exploration_id, parent_exploration_ids, provisioned_from_parent_id, code_workspace_path"
                if "provisioned_from_parent_id" in columns
                else "exploration_id, parent_exploration_ids, NULL, code_workspace_path"
            )
            rows = connection.execute(f"SELECT {select_columns} FROM explorations").fetchall()
        for raw_id, raw_parents, raw_provisioned_parent, raw_workspace in rows:
            item_id = str(raw_id)
            ordered_parents: list[str] = []
            if isinstance(raw_provisioned_parent, str) and raw_provisioned_parent.strip():
                ordered_parents.append(raw_provisioned_parent.strip())
            if isinstance(raw_parents, str) and raw_parents.strip():
                with suppress(json.JSONDecodeError):
                    parsed_parents = json.loads(raw_parents)
                    if isinstance(parsed_parents, list):
                        for parent_entry in parsed_parents:
                            cleaned_parent = str(parent_entry).strip()
                            if cleaned_parent and cleaned_parent not in ordered_parents:
                                ordered_parents.append(cleaned_parent)
            parents_by_id[item_id] = ordered_parents
            if not raw_workspace:
                continue
            workspace_path = Path(str(raw_workspace)).resolve()
            if workspace_path not in materialized_set or not (workspace_path / ".git").is_dir():
                continue
            with suppress(OSError, subprocess.SubprocessError):
                head_result = subprocess.run(
                    ["git", "-C", str(workspace_path), "rev-parse", "HEAD"],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                    creationflags=BACKGROUND_PROCESS_FLAGS,
                )
                if head_result.returncode == 0 and head_result.stdout.strip():
                    new_heads_by_id[item_id] = (workspace_path, head_result.stdout.strip())
    if not new_heads_by_id:
        return

    for patch_file in sorted(explorations_root.glob("*/workspace.patch")):
        if patch_file.is_symlink():
            continue
        with suppress(OSError, UnicodeError):
            raw_patch = patch_file.read_text(encoding="utf-8")
            lines = raw_patch.splitlines(keepends=True)
            hinted_parent_id: str | None = None
            head_line_index: int | None = None
            has_git_snapshot_header = False
            is_clean_patch = False
            diff_start_index: int | None = None
            for index, line in enumerate(lines):
                if line.startswith("diff --git "):
                    diff_start_index = index
                    break
                stripped_line = line.strip()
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
            candidate_queue: deque[str] = deque()
            if hinted_parent_id:
                candidate_queue.append(hinted_parent_id)
            for lineage_parent in parents_by_id.get(item_prefix, ()):
                if lineage_parent not in candidate_queue:
                    candidate_queue.append(lineage_parent)
            visited_ids: set[str] = {item_prefix} if item_prefix in parents_by_id else set()
            chosen_head: str | None = None
            diff_body = "".join(lines[diff_start_index:]) if diff_start_index is not None else ""

            while candidate_queue:
                ancestor_id = candidate_queue.popleft()
                if ancestor_id in visited_ids:
                    continue
                visited_ids.add(ancestor_id)
                if ancestor_id in new_heads_by_id:
                    ancestor_checkout, ancestor_head = new_heads_by_id[ancestor_id]
                    if patch_applies_on_git_ancestor(
                        ancestor_checkout,
                        is_clean_patch=is_clean_patch,
                        diff_body=diff_body,
                    ):
                        chosen_head = ancestor_head
                        break
                for grandparent_id in parents_by_id.get(ancestor_id, ()):
                    if grandparent_id not in visited_ids:
                        candidate_queue.append(grandparent_id)
            if chosen_head is None and "0" not in visited_ids and "0" in new_heads_by_id:
                baseline_checkout, baseline_head = new_heads_by_id["0"]
                if patch_applies_on_git_ancestor(
                    baseline_checkout,
                    is_clean_patch=is_clean_patch,
                    diff_body=diff_body,
                ):
                    chosen_head = baseline_head

            if (
                chosen_head is not None
                and lines[head_line_index].strip() != f"# base-git-head: {chosen_head}"
            ):
                lines[head_line_index] = f"# base-git-head: {chosen_head}\n"
                write_private_text(patch_file, "".join(lines))


def patch_applies_on_git_ancestor(
    ancestor_checkout: Path,
    *,
    is_clean_patch: bool,
    diff_body: str,
) -> bool:
    """Return `True` when `diff_body` (or a clean-checkout header) applies onto `ancestor_checkout`."""
    if is_clean_patch and not diff_body:
        return True
    if not diff_body:
        return False
    check_result = subprocess.run(
        [
            "git",
            "-C",
            str(ancestor_checkout),
            "apply",
            "--check",
            "--whitespace=nowarn",
            "-",
        ],
        input=diff_body,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=15,
        check=False,
        creationflags=BACKGROUND_PROCESS_FLAGS,
    )
    return check_result.returncode == 0
