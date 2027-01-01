# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Workflow-neutral mechanical hygiene checks (orphan dirs, build debris, syntax, `__all__`)."""

from __future__ import annotations

import ast
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

__all__ = [
    "EXCLUDED_WALK_DIRECTORIES",
    "WorkflowHygieneReport",
    "check_workflow_hygiene",
    "find_stray_build_artifacts",
    "has_excluded_directory",
]

EXCLUDED_WALK_DIRECTORIES: frozenset[str] = frozenset(
    {
        ".git",
        ".mypy_cache",
        ".nox",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        ".venv",
        ".zig-cache",
        "_site",
        "__pycache__",
        "build",
        "cache",
        "dist",
        "local",
        "node_modules",
        "outputs",
        "target",
        "tmp",
        "vendor",
        "venv",
    }
)


@dataclass(frozen=True, slots=True)
class WorkflowHygieneReport:
    """Result of workflow-neutral mechanical hygiene checks under `root_directory`."""

    root_directory: str
    inspected_paths: tuple[str, ...]
    violations: tuple[str, ...]


def has_excluded_directory(path: Path, *, relative_to: Path) -> bool:
    """Return `True` when any segment below `relative_to` matches `EXCLUDED_WALK_DIRECTORIES`."""
    parts = path.relative_to(relative_to).parts if path.is_relative_to(relative_to) else path.parts
    return any(part in EXCLUDED_WALK_DIRECTORIES for part in parts)


def find_stray_build_artifacts(worktree_root: Path) -> list[str]:
    """Return relative names of leftover build/packaging directories in `worktree_root`."""
    root = worktree_root.expanduser().resolve()
    if not root.is_dir():
        return []
    candidates = ["dist", "build", "_site", "terminal/vendor/libghostty-vt/.zig-cache"]
    if not (os.environ.get("CI") or os.environ.get("GITHUB_ACTIONS") == "true"):
        candidates.append("terminal/target")
    stray = [name for name in candidates if (root / name).exists()]
    stray.extend(path.name for path in sorted(root.glob("*.egg-info")))
    src_dir = root / "src"
    if src_dir.is_dir():
        stray.extend(f"src/{path.name}" for path in sorted(src_dir.glob("*.egg-info")))
    return stray


def check_workflow_hygiene(
    root_directory: Path,
    *,
    target_paths: Sequence[str | Path] | None = None,
    expected_deleted_paths: Sequence[str | Path] = (),
    knowledge_source: Literal["builtin", "session"] = "builtin",
) -> WorkflowHygieneReport:
    """Check orphan `__pycache__` dirs, deletions, knowledge trees, `.py`/`.j2` syntax, and `__all__`."""
    import jinja2

    root = root_directory.expanduser().resolve()
    entries = [
        expanded.resolve()
        if (expanded := Path(entry).expanduser()).is_absolute()
        else (root / expanded).resolve()
        for entry in (target_paths or (root,))
    ]
    violations: list[str] = []

    for raw_deleted in (str(entry).strip() for entry in expected_deleted_paths):
        if not raw_deleted or (" " in raw_deleted and "/" not in raw_deleted):
            continue
        expanded_deleted = Path(raw_deleted).expanduser()
        candidate = (
            expanded_deleted.resolve()
            if expanded_deleted.is_absolute()
            else (root / expanded_deleted).resolve()
        )
        if candidate.exists() and candidate.is_relative_to(root):
            relative = candidate.relative_to(root).as_posix()
            violations.append(f"`{relative}` was listed for deletion but still exists.")

    src_package_dir = root / "src" / "forersi"
    ghost_base = src_package_dir if src_package_dir.is_dir() else root
    for current_root, dirnames, _filenames in os.walk(ghost_base, followlinks=False):
        dirnames.sort()
        directory = Path(current_root)
        has_pycache_child = "__pycache__" in dirnames and (directory / "__pycache__").is_dir()
        dirnames[:] = [name for name in dirnames if name not in EXCLUDED_WALK_DIRECTORIES]
        if (
            directory == ghost_base
            or not has_pycache_child
            or has_excluded_directory(directory, relative_to=ghost_base)
        ):
            continue
        if not _directory_has_real_file(directory):
            relative_ghost = (
                directory.relative_to(root).as_posix()
                if directory.is_relative_to(root)
                else str(directory)
            )
            violations.append(f"`{relative_ghost}` is an empty/__pycache__-only ghost directory.")

    knowledge_roots: set[Path] = set()
    source_files: list[Path] = []
    for entry_path in entries:
        if entry_path.is_file():
            source_files.append(entry_path)
            if outer_kb := _find_enclosing_knowledge_package_root(
                entry_path.parent, relative_base=root
            ):
                knowledge_roots.add(outer_kb)
            if entry_path.name == "workflow.py":
                sibling_knowledge = entry_path.parent / "knowledge"
                if _is_knowledge_root(sibling_knowledge, relative_base=root):
                    knowledge_roots.add(sibling_knowledge.resolve())
        elif entry_path.is_dir():
            relative_base = root if entry_path.is_relative_to(root) else entry_path
            if outer_kb := _find_enclosing_knowledge_package_root(
                entry_path, relative_base=relative_base
            ):
                knowledge_roots.add(outer_kb)
            elif _is_knowledge_root(entry_path, relative_base=relative_base):
                knowledge_roots.add(entry_path.resolve())
            if has_excluded_directory(entry_path, relative_to=relative_base):
                continue
            for current_root, dirnames, filenames in os.walk(entry_path, followlinks=False):
                dirnames[:] = sorted(
                    name for name in dirnames if name not in EXCLUDED_WALK_DIRECTORIES
                )
                current_dir = Path(current_root)
                for filename in sorted(filenames):
                    if filename == "index.md":
                        if _is_knowledge_root(current_dir, relative_base=relative_base):
                            knowledge_roots.add(current_dir.resolve())
                    elif filename == "workflow.py":
                        candidate_kb = current_dir / "knowledge"
                        if _is_knowledge_root(candidate_kb, relative_base=relative_base):
                            knowledge_roots.add(candidate_kb.resolve())
                    if filename.endswith((".py", ".j2")):
                        candidate_file = current_dir / filename
                        if candidate_file.is_file() and not has_excluded_directory(
                            candidate_file, relative_to=relative_base
                        ):
                            source_files.append(candidate_file.resolve())

    if knowledge_roots:
        from forersi.workflow_runtimes.knowledge.store import (
            is_multi_package_collection_dir,
            validate_knowledge_tree,
        )

        # Keep only outermost package roots (drop nested recursive `<topic>/index.md` subdirs).
        outer_roots = [
            kb
            for kb in sorted(knowledge_roots)
            if not is_multi_package_collection_dir(kb)
            and not any(
                other != kb
                and not is_multi_package_collection_dir(other)
                and kb.is_relative_to(other)
                for other in knowledge_roots
            )
        ]
        for knowledge_root in outer_roots:
            try:
                validate_knowledge_tree(knowledge_root, source=knowledge_source)
            except (OSError, UnicodeError, ValueError) as error:
                relative_kb = (
                    knowledge_root.relative_to(root).as_posix()
                    if knowledge_root.is_relative_to(root)
                    else str(knowledge_root)
                )
                violations.append(f"Invalid knowledge tree `{relative_kb}`: {error}")

    jinja_env = jinja2.Environment()
    inspected: list[str] = []
    for file_path in dict.fromkeys(source_files):
        relative_path = (
            file_path.relative_to(root).as_posix()
            if file_path.is_relative_to(root)
            else str(file_path)
        )
        if "/vendor/" in f"/{relative_path}" or relative_path.startswith("terminal/vendor/"):
            continue
        inspected.append(relative_path)
        try:
            source_text = file_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        if file_path.suffix == ".j2":
            try:
                jinja_env.parse(source_text)
            except jinja2.TemplateSyntaxError as error:
                violations.append(
                    f"`{relative_path}:{error.lineno}` invalid Jinja2 syntax: {error.message}"
                )
        elif file_path.suffix == ".py":
            try:
                tree = ast.parse(source_text)
            except SyntaxError as error:
                violations.append(
                    f"`{relative_path}:{error.lineno}` Python SyntaxError: {error.msg}"
                )
                continue
            if not any(file_path.is_relative_to(kb_root) for kb_root in knowledge_roots):
                _check_dunder_all_exports(relative_path, tree, violations)

    return WorkflowHygieneReport(str(root), tuple(inspected), tuple(violations))


def _directory_has_real_file(directory: Path) -> bool:
    """Return `True` when `directory` holds any non-bytecode file outside `__pycache__`."""
    for current_root, dirnames, filenames in os.walk(directory, followlinks=False):
        dirnames[:] = [name for name in dirnames if name != "__pycache__"]
        current_dir = Path(current_root)
        for filename in filenames:
            if (
                not filename.endswith((".pyc", ".pyo", ".DS_Store"))
                and (current_dir / filename).is_file()
            ):
                return True
    return False


def _find_enclosing_knowledge_package_root(
    directory: Path,
    *,
    relative_base: Path,
) -> Path | None:
    """Climb from `directory` to the outermost non-collection knowledge package root inside `relative_base`."""
    from forersi.workflow_runtimes.knowledge.store import is_multi_package_collection_dir

    outer: Path | None = None
    cur = directory.resolve()
    while cur.is_relative_to(relative_base):
        if is_multi_package_collection_dir(cur):
            break
        if _is_knowledge_root(cur, relative_base=relative_base):
            outer = cur
        if cur == relative_base or cur.parent == cur:
            break
        cur = cur.parent
    return outer


def _is_knowledge_root(directory: Path, *, relative_base: Path) -> bool:
    if (
        not directory.is_dir()
        or directory.is_symlink()
        or "templates" in (directory.name, directory.parent.name)
        or has_excluded_directory(directory, relative_to=relative_base)
    ):
        return False
    return (directory / "index.md").is_file() or (
        directory.name == "knowledge" and (directory.parent / "workflow.py").is_file()
    )


def _check_dunder_all_exports(
    relative_path: str,
    tree: ast.Module,
    violations: list[str],
) -> None:
    declared: list[tuple[int, str]] = []
    defined: set[str] = set()
    statement_stack: list[Sequence[ast.stmt]] = [tree.body]
    while statement_stack:
        for node in statement_stack.pop():
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.name == "__getattr__":
                    return
                defined.add(node.name)
            elif isinstance(node, ast.TypeAlias):
                defined.add(node.name.id)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                if isinstance(node, ast.ImportFrom) and any(
                    alias.name == "*" for alias in node.names
                ):
                    return
                defined.update(alias.asname or alias.name.split(".", 1)[0] for alias in node.names)
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        defined.add(target.id)
                        if target.id == "__all__" and isinstance(node.value, (ast.List, ast.Tuple)):
                            declared.extend(
                                (element.lineno, element.value)
                                for element in node.value.elts
                                if isinstance(element, ast.Constant)
                                and isinstance(element.value, str)
                            )
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                defined.add(node.target.id)
            elif isinstance(node, (ast.If, ast.Try, ast.TryStar, ast.With, ast.AsyncWith)):
                statement_stack.extend(
                    branch
                    for attr in ("body", "orelse", "finalbody")
                    if (branch := getattr(node, attr, None))
                )
                for handler in getattr(node, "handlers", ()):
                    if handler.name:
                        defined.add(handler.name)
                    statement_stack.append(handler.body)
                defined.update(
                    item.optional_vars.id
                    for item in getattr(node, "items", ())
                    if isinstance(item.optional_vars, ast.Name)
                )
    violations.extend(
        f"`{relative_path}:{lineno}` exports `{symbol}` in `__all__` without a top-level definition or import."
        for lineno, symbol in declared
        if symbol not in defined
    )
