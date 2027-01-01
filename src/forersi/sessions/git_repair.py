# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Relocated Git worktree repair, standalone materialization, and `workspace.patch` remapping."""

from __future__ import annotations

import json
import re
import sqlite3
import subprocess
from contextlib import closing, suppress
from pathlib import Path
from urllib.parse import unquote

from loguru import logger

from forersi.config import WorkflowConfig
from forersi.sessions.location import PORTABLE_BASELINE_WORKSPACE_NAME, is_inside
from forersi.utils.paths import write_private_bytes, write_private_text
from forersi.workflow_runtimes.exploration_pool.git_lineage import (
    hydrate_relocated_git_lineage_refs,
    iter_lineage_ancestor_ids,
    rotate_isolated_session_lineage_namespace,
)
from forersi.workflow_runtimes.workspaces.provisioning import (
    compute_workspace_fingerprint,
    resolve_git_head,
    run_git,
    same_directory,
)

__all__ = ["repair_relocated_git_workspaces"]

_REPOS_WORKTREE_RE = re.compile(r"[/\\]repos[/\\]([^/\\]+)[/\\]\.git[/\\]worktrees[/\\]([^/\\]+)$")
_SESSION_WORKTREE_RE = re.compile(
    r"[/\\]workspaces[/\\]([^/\\]+)[/\\]\.git[/\\]worktrees[/\\]([^/\\]+)$"
)
# Only pure cache/venv directories are skipped when materializing an unanchored standalone repo;
# never blindly skip `build/`, `target/`, or `dist/` because tracked source files may live there (#35).
_STANDALONE_SKIP_DIRS = frozenset(
    {
        ".git",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "venv",
        "node_modules",
        ".cache",
        ".tox",
        ".nox",
    }
)


def repair_relocated_git_workspaces(
    session_root: Path,
    *,
    cache_dir: Path,
    isolate_external_worktrees: bool = False,
) -> bool:
    """Re-link or materialize `.git` metadata for relocated `workspaces/*` checkouts.

    Returns `True` only when every `.git` rewrite, standalone init, patch remap, and SQLite
    fingerprint update succeeded cleanly so callers never stamp `.host-location.json` over a
    partial failure (#52).
    """
    workspaces_root = session_root / WorkflowConfig.WORKSPACES_DIR_NAME
    if not workspaces_root.is_dir():
        if isolate_external_worktrees:
            rotate_isolated_session_lineage_namespace(session_root)
        return True

    lineage_rows = _read_sqlite_exploration_lineage(session_root)
    topology = _build_workspace_topology(lineage_rows)
    dangling_workspaces: list[Path] = []
    repair_ok = True

    for workspace_dir in sorted(workspaces_root.iterdir()):
        if not workspace_dir.is_dir() or workspace_dir.is_symlink():
            continue
        dot_git = workspace_dir / ".git"
        if not dot_git.is_file():
            continue
        try:
            raw_pointer = dot_git.read_text(encoding="utf-8", errors="replace").strip()
        except OSError as error:
            logger.warning("Failed reading {}: {}", dot_git, error)
            repair_ok = False
            continue
        if not raw_pointer.startswith("gitdir:"):
            continue
        old_target = raw_pointer.removeprefix("gitdir:").strip()
        resolved_dot_git = dot_git.resolve()
        normalized_target = old_target.replace("\\", "/")

        if (session_match := _SESSION_WORKTREE_RE.search(normalized_target)) is not None:
            local_wt = (
                workspaces_root
                / session_match.group(1)
                / ".git"
                / "worktrees"
                / session_match.group(2)
            ).resolve()
            if local_wt.is_dir():
                try:
                    write_private_text(dot_git, f"gitdir: {local_wt}\n")
                    write_private_text(local_wt / "gitdir", f"{resolved_dot_git}\n")
                except OSError as error:
                    logger.warning("Failed relinking local worktree {}: {}", dot_git, error)
                    repair_ok = False
                continue

        target_path = (
            (workspace_dir / old_target).resolve()
            if not Path(old_target).is_absolute()
            else Path(old_target)
        )
        if (
            target_path.is_dir()
            and (not isolate_external_worktrees or is_inside(target_path, session_root))
            and not _worktree_admin_owned_elsewhere(target_path, resolved_dot_git)
        ):
            back_pointer = target_path / "gitdir"
            if back_pointer.is_file():
                try:
                    write_private_text(back_pointer, f"{resolved_dot_git}\n")
                except OSError as error:
                    logger.warning("Failed updating worktree backlink {}: {}", back_pointer, error)
                    repair_ok = False
            continue

        if (
            not isolate_external_worktrees
            and (repo_match := _REPOS_WORKTREE_RE.search(normalized_target)) is not None
        ):
            local_wt = (
                cache_dir
                / "repos"
                / repo_match.group(1)
                / ".git"
                / "worktrees"
                / repo_match.group(2)
            ).resolve()
            if local_wt.is_dir() and not _worktree_admin_owned_elsewhere(
                local_wt, resolved_dot_git
            ):
                try:
                    write_private_text(dot_git, f"gitdir: {local_wt}\n")
                    write_private_text(local_wt / "gitdir", f"{resolved_dot_git}\n")
                except OSError as error:
                    logger.warning("Failed relinking cache worktree {}: {}", dot_git, error)
                    repair_ok = False
                continue

        dangling_workspaces.append(workspace_dir.resolve())

    referenced_parents = {p for _, p in topology.values() if p is not None}

    def workspace_priority(candidate: Path) -> tuple[int, int, str]:
        depth, seen, cur = 0, {candidate}, candidate
        while (parent := topology.get(cur, ("", None))[1]) is not None and parent not in seen:
            seen.add(parent)
            depth += 1
            cur = parent
        status_value, parent_dir = topology.get(candidate, ("", None))
        return (
            depth,
            0 if (parent_dir is None or status_value in ("mature", "reference")) else 1,
            candidate.name,
        )

    materialized_dirs: list[Path] = []
    for workspace_dir in sorted(dangling_workspaces, key=workspace_priority):
        status_value, parent_dir = topology.get(workspace_dir, ("", None))
        if _materialize_standalone_git_workspace(
            workspace_dir,
            parent_workspace=parent_dir,
            commit_snapshot=(
                status_value in ("mature", "reference")
                or parent_dir is None
                or workspace_dir in referenced_parents
            ),
        ):
            materialized_dirs.append(workspace_dir)
        else:
            repair_ok = False

    primary_common = _select_primary_standalone_common_dir(session_root, workspaces_root)
    if primary_common is not None:
        hydrate_relocated_git_lineage_refs(session_root, (primary_common,))
    if isolate_external_worktrees:
        rotate_isolated_session_lineage_namespace(
            session_root,
            local_common_dirs=((primary_common,) if primary_common is not None else ()),
        )

    if materialized_dirs:
        if not _remap_relocated_workspace_patch_heads(
            session_root, materialized_dirs, lineage_rows
        ):
            repair_ok = False
        if not _rebase_materialized_workspace_fingerprints(session_root, set(materialized_dirs)):
            repair_ok = False
    return repair_ok


def _read_sqlite_exploration_lineage(
    session_root: Path,
) -> dict[str, tuple[str, list[str], Path | None]]:
    """Read `{exploration_id: (status, ordered_parent_ids, existing_workspace_dir)}` from SQLite."""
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
            prov_col = (
                "provisioned_from_parent_id" if "provisioned_from_parent_id" in columns else "NULL"
            )
            rows = connection.execute(
                f"SELECT exploration_id, status, parent_exploration_ids, {prov_col}, "
                "code_workspace_path FROM explorations"
            ).fetchall()
        for raw_id, raw_status, raw_parents, raw_prov, raw_ws in rows:
            parent_ids: list[str] = []
            if isinstance(raw_prov, str) and raw_prov.strip():
                parent_ids.append(raw_prov.strip())
            if isinstance(raw_parents, str) and raw_parents.strip():
                with suppress(json.JSONDecodeError):
                    parsed = json.loads(raw_parents)
                    if isinstance(parsed, list):
                        for entry in parsed:
                            cleaned = str(entry).strip()
                            if cleaned and cleaned not in parent_ids:
                                parent_ids.append(cleaned)
            ws_dir = Path(str(raw_ws)).resolve() if raw_ws and Path(str(raw_ws)).is_dir() else None
            by_id[str(raw_id)] = (str(raw_status or ""), parent_ids, ws_dir)
    except sqlite3.Error:
        return {}
    return by_id


def _build_workspace_topology(
    lineage_rows: dict[str, tuple[str, list[str], Path | None]],
) -> dict[Path, tuple[str, Path | None]]:
    """Map each existing `<workspace_dir>` to `(status, parent_workspace_dir)`."""
    topology: dict[Path, tuple[str, Path | None]] = {}
    baseline_dir = lineage_rows["0"][2] if "0" in lineage_rows else None
    for status_value, parent_ids, ws_dir in lineage_rows.values():
        if ws_dir is None:
            continue
        parent_dir = next(
            (
                lineage_rows[pid][2]
                for pid in parent_ids
                if pid in lineage_rows and lineage_rows[pid][2] is not None
            ),
            baseline_dir if baseline_dir != ws_dir else None,
        )
        topology[ws_dir] = (status_value, parent_dir)
    return topology


def _select_primary_standalone_common_dir(session_root: Path, workspaces_root: Path) -> Path | None:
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
                ws = Path(row[0].strip())
                if (
                    ws.is_dir()
                    and not ws.is_symlink()
                    and is_inside(ws, session_root)
                    and (ws / ".git").is_dir()
                ):
                    return (ws / ".git").resolve()
    for cand in (
        workspaces_root / PORTABLE_BASELINE_WORKSPACE_NAME,
        *sorted(workspaces_root.iterdir()),
    ):
        if cand.is_dir() and not cand.is_symlink() and (cand / ".git").is_dir():
            return (cand / ".git").resolve()
    return None


def _worktree_admin_owned_elsewhere(admin_dir: Path, resolved_dot_git: Path) -> bool:
    """Return `True` when `admin_dir / 'gitdir'` still points to another live checkout."""
    back_pointer = admin_dir / "gitdir"
    if not back_pointer.is_file():
        return False
    try:
        raw_owner = back_pointer.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return False
    if not raw_owner:
        return False
    owner_path = (
        (admin_dir / raw_owner).resolve()
        if not Path(raw_owner).is_absolute()
        else Path(raw_owner).resolve()
    )
    return owner_path.is_file() and not same_directory(owner_path, resolved_dot_git)


def _materialize_standalone_git_workspace(
    workspace_dir: Path,
    *,
    parent_workspace: Path | None,
    commit_snapshot: bool,
) -> bool:
    """Initialize `workspace_dir` as a standalone Git repo anchored on `parent_workspace` if available."""
    try:
        (workspace_dir / ".git").unlink(missing_ok=True)
        run_git(workspace_dir, ["init", "-q"], timeout=15, check=True)
        anchored = False
        if (
            parent_workspace is not None
            and parent_workspace != workspace_dir
            and (parent_workspace / ".git").is_dir()
            and run_git(
                workspace_dir, ["fetch", "-q", str(parent_workspace), "HEAD"], timeout=30
            ).returncode
            == 0
        ):
            anchored = (
                run_git(
                    workspace_dir, ["reset", "--mixed", "-q", "FETCH_HEAD"], timeout=15
                ).returncode
                == 0
            )
        if commit_snapshot or not anchored:
            if anchored:
                run_git(workspace_dir, ["add", "-u"], timeout=30, check=True)
            # Honors `.gitignore` automatically; never blindly strips `build/target/dist` (#35).
            status_proc = run_git(
                workspace_dir,
                ["status", "--porcelain=v1", "-z", "--untracked-files=all"],
                timeout=30,
                check=True,
                binary=True,
            )
            untracked_to_stage = [
                token[3:]
                for token in status_proc.stdout.split(b"\x00")
                if len(token) >= 4
                and token[:2] == b"??"
                and not any(
                    part in _STANDALONE_SKIP_DIRS
                    for part in Path(token[3:].decode("utf-8", errors="surrogateescape")).parts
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
                [
                    "commit",
                    "-qm",
                    "Materialize portable workspace snapshot",
                    "--allow-empty",
                    "--no-gpg-sign",
                    "--no-verify",
                ],
                git_flags=("-c", "user.name=ForeRSI", "-c", "user.email=forersi@localhost"),
                timeout=30,
                check=True,
            )
        return True
    except (OSError, subprocess.SubprocessError) as error:
        logger.warning("Failed materializing standalone Git workspace {}: {}", workspace_dir, error)
        return False


def _rebase_materialized_workspace_fingerprints(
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
            for raw_id, raw_ws, raw_sub, raw_ver in rows:
                ws_path = Path(str(raw_ws)).resolve()
                if ws_path not in materialized_workspaces or not ws_path.is_dir():
                    continue
                sub_fp = str(raw_sub) if isinstance(raw_sub, str) else None
                ver_fp = str(raw_ver) if isinstance(raw_ver, str) else None
                if not (
                    (sub_fp and sub_fp.startswith("git:")) or (ver_fp and ver_fp.startswith("git:"))
                ):
                    continue
                new_fp = compute_workspace_fingerprint(ws_path)
                if not new_fp or not new_fp.startswith("git:"):
                    continue
                next_sub, next_ver = sub_fp, ver_fp
                if ver_fp and ver_fp.startswith("git:"):
                    next_ver = new_fp
                    if sub_fp == ver_fp:
                        next_sub = new_fp
                elif ver_fp is None and sub_fp and sub_fp.startswith("git:"):
                    next_sub = new_fp
                if next_sub != sub_fp or next_ver != ver_fp:
                    updates.append((next_sub, next_ver, str(raw_id)))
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
        logger.warning("Failed SQLite fingerprint rebase for {}: {}", database_path, error)
        return False


def _remap_relocated_workspace_patch_heads(
    session_root: Path,
    materialized_dirs: list[Path],
    lineage_rows: dict[str, tuple[str, list[str], Path | None]],
) -> bool:
    """Update `# base-git-head:` in `explorations/*/workspace.patch` after materializing parents."""
    explorations_root = session_root / "explorations"
    if not lineage_rows or not explorations_root.is_dir():
        return True
    materialized_set = {path.resolve() for path in materialized_dirs}
    new_heads: dict[str, tuple[Path, str]] = {}
    parents_by_id: dict[str, list[str]] = {}
    for item_id, (_, ordered_parents, ws_path) in lineage_rows.items():
        parents_by_id[item_id] = ordered_parents
        if (
            ws_path is not None
            and ws_path in materialized_set
            and (ws_path / ".git").is_dir()
            and (head_sha := resolve_git_head(ws_path)) is not None
        ):
            new_heads[item_id] = (ws_path, head_sha)
    if not new_heads:
        return True

    remap_ok = True
    for patch_file in sorted(explorations_root.glob("*/workspace.patch")):
        if patch_file.is_symlink():
            continue
        try:
            lines = patch_file.read_bytes().splitlines(keepends=True)
            hinted_parent: str | None = None
            head_idx: int | None = None
            has_snapshot_hdr = is_clean = False
            diff_start: int | None = None
            for idx, raw_line in enumerate(lines):
                if raw_line.startswith(b"diff --git "):
                    diff_start = idx
                    break
                stripped = raw_line.decode("utf-8", errors="replace").strip()
                if stripped.startswith(
                    ("# git-snapshot-ref:", "# git-snapshot-commit:", "# git-parent-ref:")
                ):
                    has_snapshot_hdr = True
                elif stripped.startswith(("# base-git-parent-id:", "# base-parent-id:")):
                    hinted_parent = stripped.split(":", 1)[1].strip() or None
                elif stripped.startswith("# base-git-head:"):
                    head_idx = idx
                elif stripped == "# clean-checkout: true":
                    is_clean = True
            if head_idx is None or has_snapshot_hdr:
                continue

            item_id = unquote(patch_file.parent.name).strip()
            candidates = [
                *([hinted_parent] if hinted_parent else []),
                *parents_by_id.get(item_id, ()),
            ]
            diff_body = b"".join(lines[diff_start:]) if diff_start is not None else b""
            chosen_head: str | None = None
            for aid in iter_lineage_ancestor_ids(
                item_id if item_id in parents_by_id else None,
                candidates,
                lambda k: parents_by_id.get(k, ()),
            ):
                if aid in new_heads:
                    anc_checkout, anc_head = new_heads[aid]
                    if _patch_applies_on_git_ancestor(
                        anc_checkout, is_clean_patch=is_clean, diff_body=diff_body
                    ):
                        chosen_head = anc_head
                        break

            expected_line = f"# base-git-head: {chosen_head}".encode()
            if chosen_head is not None and lines[head_idx].strip() != expected_line:
                lines[head_idx] = expected_line + b"\n"
                write_private_bytes(patch_file, b"".join(lines))
        except OSError as error:
            logger.warning("Failed remapping patch head in {}: {}", patch_file, error)
            remap_ok = False
    return remap_ok


def _patch_applies_on_git_ancestor(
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

    return run_archived_patch(ancestor_checkout, diff_body, check_only=True).returncode == 0
