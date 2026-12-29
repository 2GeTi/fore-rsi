# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Workflow-neutral mechanical hygiene checks shared across layers.

Validates strictly exact syntax and structural invariants without style heuristics:
  - Python AST syntax (`ast.parse`), static `__all__` export resolution, and PEP 8 cross-module `_private` import boundaries
  - Jinja2 `.j2` template syntax (`jinja2.Environment.parse`)
  - `knowledge/` 9-section Markdown & relative-link parity (`validate_knowledge_tree`)
  - Orphan `.pyc` bytecode files and empty `__pycache__`-only ghost directories, plus stray build directories
"""

from __future__ import annotations

import ast
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from forersi.utils.paths import safe_expanduser

__all__ = [
    "EXCLUDED_WALK_DIRECTORIES",
    "WorkflowHygieneReport",
    "check_workflow_hygiene",
    "find_stray_build_artifacts",
    "has_excluded_directory",
]

KNOWLEDGE_DIR_NAME = "knowledge"
INDEX_FILENAME = "index.md"
EXCLUDED_WALK_DIRECTORIES: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "_site",
        "__pycache__",
        "build",
        "dist",
        "target",
        "node_modules",
        "vendor",
        "outputs",
        "cache",
        "local",
        "tmp",
    }
)


@dataclass(frozen=True, slots=True)
class WorkflowHygieneReport:
    """Result of workflow-neutral mechanical hygiene checks under `root_directory`."""

    root_directory: str
    inspected_paths: tuple[str, ...]
    violations: tuple[str, ...]


def has_excluded_directory(path: Path, *, relative_to: Path) -> bool:
    """Return `True` when any path segment below `relative_to` matches `EXCLUDED_WALK_DIRECTORIES`."""
    rel_parts = (
        path.relative_to(relative_to).parts if path.is_relative_to(relative_to) else path.parts
    )
    return any(part in EXCLUDED_WALK_DIRECTORIES for part in rel_parts)


def find_stray_build_artifacts(worktree_root: Path) -> list[str]:
    """Return relative names of leftover temporary build/packaging directories in `worktree_root`."""
    resolved = worktree_root.expanduser().resolve()
    if not resolved.is_dir():
        return []
    candidates = ["dist", "build", "_site", "terminal/vendor/libghostty-vt/.zig-cache"]
    if not (bool(os.environ.get("CI")) or os.environ.get("GITHUB_ACTIONS") == "true"):
        candidates.append("terminal/target")
    stray = [name for name in candidates if (resolved / name).exists()]
    stray.extend(p.name for p in sorted(resolved.glob("*.egg-info")))
    src_dir = resolved / "src"
    if src_dir.is_dir():
        stray.extend(f"src/{p.name}" for p in sorted(src_dir.glob("*.egg-info")))
    return stray


def check_workflow_hygiene(
    root_directory: Path,
    *,
    target_paths: Sequence[str | Path] | None = None,
    expected_deleted_paths: Sequence[str | Path] = (),
    knowledge_source: Literal["builtin", "session"] = "builtin",
) -> WorkflowHygieneReport:
    """Run workflow-neutral syntax, `__all__`, Jinja2, knowledge-tree, and ghost-dir checks."""
    resolved_root = root_directory.expanduser().resolve()
    files = _resolve_targets(resolved_root, target_paths=target_paths)
    violations: list[str] = []

    for deleted_entry in expected_deleted_paths:
        raw = str(deleted_entry).strip()
        if not raw or (" " in raw and "/" not in raw):
            continue
        cand = safe_expanduser(raw)
        if cand is None:
            continue
        cand = cand.resolve() if cand.is_absolute() else (resolved_root / cand).resolve()
        if cand.exists() and cand.is_relative_to(resolved_root):
            violations.append(
                f"`{cand.relative_to(resolved_root).as_posix()}` was listed for deletion but still exists."
            )

    ghost_root = resolved_root / "src" / "forersi"
    scan_root = ghost_root if ghost_root.is_dir() else resolved_root
    for ghost_dir in _find_pycache_ghost_dirs(scan_root, relative_to=resolved_root):
        violations.append(f"`{ghost_dir}` is an empty/__pycache__-only ghost directory.")
    for orphan_pyc in _find_orphan_pyc_files(scan_root, relative_to=resolved_root):
        violations.append(
            f"`{orphan_pyc}` is an orphan bytecode file whose source `.py` module was removed."
        )

    kb_roots = _discover_knowledge_roots(resolved_root, target_paths=target_paths, files=files)
    if kb_roots:
        from forersi.workflow_runtimes.knowledge.publication import validate_knowledge_tree

        for kb_root in kb_roots:
            rel_kb = (
                kb_root.relative_to(resolved_root).as_posix()
                if kb_root.is_relative_to(resolved_root)
                else str(kb_root)
            )
            try:
                validate_knowledge_tree(kb_root, source=knowledge_source)
            except (OSError, UnicodeError, ValueError) as error:
                violations.append(f"Invalid knowledge tree `{rel_kb}`: {error}")

    import jinja2

    jinja_env = jinja2.Environment()
    inspected: list[str] = []
    for file_path in files:
        if not file_path.is_file():
            continue
        rel_path = (
            file_path.relative_to(resolved_root).as_posix()
            if file_path.is_relative_to(resolved_root)
            else str(file_path)
        )
        if "/vendor/" in f"/{rel_path}" or rel_path.startswith("terminal/vendor/"):
            continue
        inspected.append(rel_path)
        try:
            source_text = file_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue

        if file_path.suffix == ".j2":
            try:
                jinja_env.parse(source_text)
            except jinja2.TemplateSyntaxError as error:
                violations.append(
                    f"`{rel_path}:{error.lineno}` invalid Jinja2 syntax: {error.message}"
                )
        elif file_path.suffix == ".py":
            try:
                tree = ast.parse(source_text)
            except SyntaxError as error:
                violations.append(f"`{rel_path}:{error.lineno}` Python SyntaxError: {error.msg}")
                continue
            if not any(file_path.is_relative_to(kb) for kb in kb_roots):
                _check_dunder_all_exports(rel_path, tree, violations=violations)
                if rel_path.startswith("src/forersi/"):
                    _check_cross_module_private_imports(rel_path, tree, violations=violations)

    return WorkflowHygieneReport(
        root_directory=str(resolved_root),
        inspected_paths=tuple(inspected),
        violations=tuple(violations),
    )


def _check_dunder_all_exports(rel_path: str, tree: ast.Module, *, violations: list[str]) -> None:
    declared_all: list[tuple[int, str]] = []
    defined: set[str] = set()
    has_getattr = False
    has_star = False

    def collect(stmts: Sequence[ast.stmt]) -> None:
        nonlocal has_getattr, has_star
        for node in stmts:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                defined.add(node.name)
                if node.name == "__getattr__":
                    has_getattr = True
            elif isinstance(node, ast.ClassDef):
                defined.add(node.name)
            elif isinstance(node, ast.TypeAlias):
                defined.add(node.name.id)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    defined.add(alias.asname or alias.name.split(".", 1)[0])
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name == "*":
                        has_star = True
                        return
                    defined.add(alias.asname or alias.name)
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        defined.add(target.id)
                        if target.id == "__all__" and isinstance(node.value, (ast.List, ast.Tuple)):
                            for elt in node.value.elts:
                                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                                    declared_all.append((elt.lineno, elt.value))
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                defined.add(node.target.id)
            elif isinstance(node, ast.If):
                collect(node.body)
                collect(node.orelse)
            elif isinstance(node, (ast.Try, ast.TryStar)):
                collect(node.body)
                for handler in node.handlers:
                    if handler.name:
                        defined.add(handler.name)
                    collect(handler.body)
                collect(node.orelse)
                collect(node.finalbody)
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    if isinstance(item.optional_vars, ast.Name):
                        defined.add(item.optional_vars.id)
                collect(node.body)

    collect(tree.body)
    if has_getattr or has_star or not declared_all:
        return
    for lineno, symbol in declared_all:
        if symbol not in defined:
            violations.append(
                f"`{rel_path}:{lineno}` exports `{symbol}` in `__all__` without a top-level definition or import."
            )


def _check_cross_module_private_imports(
    rel_path: str,
    tree: ast.Module,
    *,
    violations: list[str],
) -> None:
    """Flag cross-module imports of PEP 8 `_private` symbols and first-party `_private` modules."""

    def _private_module_segments(module_name: str) -> list[str]:
        return [
            segment
            for segment in module_name.split(".")
            if segment.startswith("_") and not segment.startswith("__")
        ]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".", 1)[0] != "forersi":
                    continue
                if private_segments := _private_module_segments(alias.name):
                    violations.append(
                        f"`{rel_path}:{node.lineno}` imports private module `{alias.name}` "
                        f"(private segment `{private_segments[0]}`); promote shared modules to "
                        "a public module name without a leading underscore."
                    )
            continue
        if not isinstance(node, ast.ImportFrom):
            continue
        if node.module is None and node.level == 0:
            continue
        source_mod = f"{'.' * node.level}{node.module or ''}"
        is_first_party = node.level > 0 or (
            node.module is not None and node.module.split(".", 1)[0] == "forersi"
        )
        if (
            is_first_party
            and node.module
            and (private_segments := _private_module_segments(node.module))
        ):
            violations.append(
                f"`{rel_path}:{node.lineno}` imports from private module `{source_mod}` "
                f"(private segment `{private_segments[0]}`); promote shared modules to "
                "a public module name without a leading underscore."
            )
        for alias in node.names:
            name = alias.name
            if not name.startswith("_") or name.startswith("__"):
                continue
            violations.append(
                f"`{rel_path}:{node.lineno}` imports private symbol `{name}` from `{source_mod}`; "
                "promote shared helpers to public symbols in the owning module's `__all__`."
            )


def _find_orphan_pyc_files(scan_root: Path, *, relative_to: Path) -> list[str]:
    """Return `.pyc` files inside `__pycache__/` whose corresponding sibling `.py` file no longer exists."""
    resolved_scan = scan_root.expanduser().resolve()
    if not resolved_scan.is_dir():
        return []
    orphans: list[str] = []
    for pyc_file in sorted(resolved_scan.rglob("*.pyc")):
        if not pyc_file.is_file() or pyc_file.parent.name != "__pycache__":
            continue
        parent_parts = pyc_file.parent.parent.relative_to(resolved_scan).parts
        if any(part in EXCLUDED_WALK_DIRECTORIES for part in parent_parts):
            continue
        module_stem = pyc_file.name.split(".", 1)[0]
        if not module_stem:
            continue
        sibling_py = pyc_file.parent.parent / f"{module_stem}.py"
        if not sibling_py.is_file():
            orphans.append(
                pyc_file.relative_to(relative_to).as_posix()
                if pyc_file.is_relative_to(relative_to)
                else str(pyc_file)
            )
    return orphans


def _find_pycache_ghost_dirs(scan_root: Path, *, relative_to: Path) -> list[str]:
    resolved_scan = scan_root.expanduser().resolve()
    if not resolved_scan.is_dir():
        return []
    ghosts: list[str] = []
    for directory in sorted(resolved_scan.rglob("*")):
        rel_parts = directory.relative_to(resolved_scan).parts
        if (
            not directory.is_dir()
            or directory.name == "__pycache__"
            or "__pycache__" in rel_parts
            or any(part in EXCLUDED_WALK_DIRECTORIES for part in rel_parts)
        ):
            continue
        has_cache = any(entry.name == "__pycache__" for entry in directory.iterdir())
        if not has_cache:
            continue
        non_cache = [
            entry
            for entry in directory.rglob("*")
            if entry.is_file()
            and "__pycache__" not in entry.relative_to(directory).parts
            and not entry.name.endswith((".pyc", ".pyo", ".DS_Store"))
        ]
        if not non_cache:
            ghosts.append(
                directory.relative_to(relative_to).as_posix()
                if directory.is_relative_to(relative_to)
                else str(directory)
            )
    return ghosts


def _is_kb_root(directory: Path, *, rel_base: Path) -> bool:
    if (
        not directory.is_dir()
        or directory.is_symlink()
        or "templates" in (directory.name, directory.parent.name)
        or has_excluded_directory(directory, relative_to=rel_base)
    ):
        return False
    return (directory / INDEX_FILENAME).is_file() or (
        directory.name == KNOWLEDGE_DIR_NAME and (directory.parent / "workflow.py").is_file()
    )


def _discover_knowledge_roots(
    resolved_root: Path,
    *,
    target_paths: Sequence[str | Path] | None,
    files: Sequence[Path],
) -> list[Path]:
    discovered: set[Path] = set()

    def scan_subtree(base_dir: Path, *, rel_base: Path) -> None:
        if _is_kb_root(base_dir, rel_base=rel_base):
            discovered.add(base_dir.resolve())
        for idx in sorted(base_dir.rglob(INDEX_FILENAME)):
            if _is_kb_root(idx.parent, rel_base=rel_base):
                discovered.add(idx.parent.resolve())
        for wf in sorted(base_dir.rglob("workflow.py")):
            wf_kb = wf.parent / KNOWLEDGE_DIR_NAME
            if _is_kb_root(wf_kb, rel_base=rel_base):
                discovered.add(wf_kb.resolve())

    if target_paths:
        for entry in target_paths:
            cand = safe_expanduser(entry)
            if cand is None:
                continue
            cand = cand.resolve() if cand.is_absolute() else (resolved_root / cand).resolve()
            if cand.is_dir():
                scan_subtree(
                    cand, rel_base=resolved_root if cand.is_relative_to(resolved_root) else cand
                )
            elif cand.is_file():
                rel_base = resolved_root if cand.is_relative_to(resolved_root) else cand.parent
                for anc in cand.parents:
                    if _is_kb_root(anc, rel_base=rel_base) and (
                        anc.is_relative_to(resolved_root) or anc.is_relative_to(rel_base)
                    ):
                        discovered.add(anc.resolve())
                        break
    else:
        scan_subtree(resolved_root, rel_base=resolved_root)

    for fp in files:
        for anc in (fp, *fp.parents):
            if anc.is_relative_to(resolved_root) and _is_kb_root(anc, rel_base=resolved_root):
                discovered.add(anc.resolve())
                break
    return sorted(discovered)


def _resolve_targets(
    root_directory: Path, *, target_paths: Sequence[str | Path] | None
) -> list[Path]:
    def is_target(p: Path, *, rel_base: Path) -> bool:
        return (
            p.is_file()
            and p.suffix in {".py", ".j2"}
            and not has_excluded_directory(p, relative_to=rel_base)
        )

    if target_paths:
        out: list[Path] = []
        for entry in target_paths:
            cand = safe_expanduser(entry)
            if cand is None:
                continue
            cand = cand.resolve() if cand.is_absolute() else (root_directory / cand).resolve()
            if cand.is_file():
                out.append(cand)
            elif cand.is_dir():
                rel_base = root_directory if cand.is_relative_to(root_directory) else cand
                out.extend(
                    c.resolve() for c in sorted(cand.rglob("*")) if is_target(c, rel_base=rel_base)
                )
        return list(dict.fromkeys(out))
    return [
        c.resolve()
        for c in sorted(root_directory.rglob("*"))
        if is_target(c, rel_base=root_directory)
    ]
