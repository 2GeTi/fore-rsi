# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Deterministic craft invariant verifier and AST structural telemetry for Layer 2 and Layer 3.

Turns ForeRSI's maintenance, module-decomposition, and code-quality standards into runtime checks
shared across three execution surfaces:

1. Layer-2 `RsiDefaultWorkflow` (`SupervisorAgent` post-edit audit + blind `CheckerAgent` Pass 1).
2. Layer-3 `ForersiMaintainWorkflow` (`MaintainerAgent` architecture/craft audits + blind `CheckerAgent` Passes 2–3).
3. Standalone `/forersi-maintain` skill runs (`python -m forersi.workflows.maintain.craft_audit`).
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import jinja2

from forersi.utils.process import BACKGROUND_PROCESS_FLAGS
from forersi.workflow_runtimes.knowledge_base import KNOWLEDGE_BASE_DIR_NAME
from forersi.workflow_runtimes.knowledge_trees import validate_knowledge_tree

__all__ = [
    "ALLOWED_FRAMEWORK_PRIVATE_METHODS",
    "CRYPTIC_IDENTIFIER_NAMES",
    "CraftAuditReport",
    "ModuleStructureObservation",
    "audit_fore_rsi_craft",
    "discover_git_changed_paths",
]

ALLOWED_FRAMEWORK_PRIVATE_METHODS: frozenset[str] = frozenset(
    {
        "_broker_event",
        "_on_app_blur",
        "_on_app_focus",
        "_on_click",
        "_on_compose",
        "_on_key",
        "_on_mount",
        "_on_mouse_down",
        "_on_mouse_move",
        "_on_mouse_scroll_down",
        "_on_mouse_scroll_up",
        "_on_mouse_up",
        "_on_resize",
        "_on_unmount",
        "_set_pointer_shape",
    }
)
CRYPTIC_IDENTIFIER_NAMES: frozenset[str] = frozenset(
    {
        "ag",
        "cur",
        "hb",
        "mdl_lbl",
        "pkey",
        "sdir",
        "tp_str",
        "wg",
    }
)
LIFECYCLE_ENTRY_PREFIXES: tuple[str, ...] = (
    "activate_",
    "ensure_",
    "execute_",
    "export_",
    "import_",
    "mount_",
    "prepare_",
    "rebase_",
    "review_",
    "run_",
    "spawn_",
    "start_",
    "sync_",
)
RUST_ITEM_RE = re.compile(
    r"^(?P<vis>pub(?:\([^)]+\))?\s+)?(?:async\s+)?(?:unsafe\s+)?(?P<kind>fn|struct|enum)\s+(?P<name>[A-Za-z0-9_]+)"
)
INLINE_CODE_SPAN_RE = re.compile(r"`[^`]*`")
VALUE_CLASS_BASES: frozenset[str] = frozenset(
    {"BaseModel", "Enum", "IntEnum", "NamedTuple", "Protocol", "StrEnum", "TypedDict"}
)


@dataclass(frozen=True, slots=True)
class ModuleStructureObservation:
    """AST/structural reading-order, ownership, and cohesion telemetry for one `.py` or `.rs` module."""

    path: str
    effective_code_lines: int
    top_level_symbols: tuple[str, ...]
    advisories: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CraftAuditReport:
    """Combined hard invariant violations and per-module structural observations."""

    root_directory: str
    inspected_paths: tuple[str, ...]
    hard_violations: tuple[str, ...]
    module_observations: tuple[ModuleStructureObservation, ...]

    @property
    def advisory_count(self) -> int:
        """Return total number of structural/decomposition advisories across inspected modules."""
        return sum(len(observation.advisories) for observation in self.module_observations)

    def format_markdown_summary(self, *, max_modules: int = 30) -> str:
        """Render a concise per-file structural & craft pre-check summary for audit prompts and CLI output."""
        lines: list[str] = [
            f"Inspected files: {len(self.inspected_paths)} | "
            f"Hard violations: {len(self.hard_violations)} | "
            f"Structural advisories: {self.advisory_count}",
            "Note: AST pre-check floor only (0 violations/advisories NEVER proves clean architecture or correctness — "
            "read the underlying .py/.rs/.j2 source files and git diff directly).",
        ]
        if self.hard_violations:
            lines.append("Hard violations (must reach 0 before promotion):")
            for violation in self.hard_violations[:25]:
                lines.append(f"  - [VIOLATION] {violation}")
        flagged_modules = [obs for obs in self.module_observations if obs.advisories]
        clean_modules = [obs for obs in self.module_observations if not obs.advisories]
        for observation in (*flagged_modules, *clean_modules)[:max_modules]:
            preview = ", ".join(observation.top_level_symbols[:6])
            if len(observation.top_level_symbols) > 6:
                preview += f", ... (+{len(observation.top_level_symbols) - 6})"
            lines.append(
                f"  - `{observation.path}` ({observation.effective_code_lines} effective lines): "
                f"[{preview or 'declarations only'}]"
            )
            for advisory in observation.advisories:
                lines.append(f"      * [ADVISORY] {advisory}")
        return "\n".join(lines)


def audit_fore_rsi_craft(
    root_directory: Path,
    *,
    target_paths: Sequence[str | Path] | None = None,
    expected_deleted_paths: Sequence[str | Path] = (),
    git_base: str | None = None,
) -> CraftAuditReport:
    """Verify deterministic craft invariants and collect AST structural telemetry under `root_directory`.

    Audit flow:
        resolve `target_paths` (explicit list, `git diff` vs `git_base`, or directory walk)
          --> verify `expected_deleted_paths` no longer exist & scan for `__pycache__`-only ghost folders
          --> check bilingual `*.md` / `*_zh.md` sync when `git_base` is provided
          --> validate `knowledge_base/` trees (`validate_knowledge_tree`) & `.j2` template syntax
          --> inspect `.py` ASTs & `.rs` modules for SPDX headers, `_foo` bans, top-down symbol order,
              1-line forwarding shells, reverse `TYPE_CHECKING` host imports, parallel `dict` params,
              cryptic short names, and lifecycle ASCII flow diagrams
          --> return `CraftAuditReport(hard_violations, module_observations)`
    """
    resolved_root = root_directory.expanduser().resolve()
    is_fore_rsi_repo = (resolved_root / "src" / "forersi").is_dir()

    candidate_files = resolve_audit_targets(
        resolved_root,
        target_paths=target_paths,
        git_base=git_base,
    )
    hard_violations: list[str] = []
    module_observations: list[ModuleStructureObservation] = []

    for deleted_entry in expected_deleted_paths:
        raw_deleted = str(deleted_entry).strip()
        if not raw_deleted or (" " in raw_deleted and "/" not in raw_deleted):
            continue
        deleted_candidate = Path(raw_deleted).expanduser()
        if not deleted_candidate.is_absolute():
            deleted_candidate = (resolved_root / deleted_candidate).resolve()
        if deleted_candidate.exists() and deleted_candidate.is_relative_to(resolved_root):
            rel_deleted = deleted_candidate.relative_to(resolved_root).as_posix()
            hard_violations.append(
                f"`{rel_deleted}` was listed for deletion but still exists on disk."
            )

    for ghost_dir in find_pycache_ghost_directories(
        resolved_root, is_fore_rsi_repo=is_fore_rsi_repo
    ):
        hard_violations.append(
            f"`{ghost_dir}` is an empty/__pycache__-only ghost directory left behind after move/delete."
        )

    if git_base and is_fore_rsi_repo:
        bilingual_violations, bilingual_advisories = check_bilingual_markdown_sync(
            resolved_root,
            candidate_files,
        )
        hard_violations.extend(bilingual_violations)
    else:
        bilingual_advisories = {}

    checked_kb_roots: set[Path] = set()
    if not is_fore_rsi_repo:
        direct_kb = resolved_root / KNOWLEDGE_BASE_DIR_NAME
        if direct_kb.is_dir() and direct_kb.parent.name != "templates":
            checked_kb_roots.add(direct_kb.resolve())
    for file_path in candidate_files:
        for ancestor in (file_path, *file_path.parents):
            if (
                ancestor.name == KNOWLEDGE_BASE_DIR_NAME
                and ancestor.is_dir()
                and ancestor.parent.name != "templates"
            ):
                if ancestor.is_relative_to(resolved_root):
                    checked_kb_roots.add(ancestor.resolve())
                break
    for kb_root in sorted(checked_kb_roots):
        rel_kb = kb_root.relative_to(resolved_root).as_posix()
        try:
            validate_knowledge_tree(kb_root, source="builtin")
        except Exception as error:
            hard_violations.append(f"Invalid knowledge tree `{rel_kb}`: {error}")

    jinja_environment = jinja2.Environment()
    inspected_rel_paths: list[str] = []
    for file_path in candidate_files:
        if not file_path.is_file():
            continue
        rel_path = (
            file_path.relative_to(resolved_root).as_posix()
            if file_path.is_relative_to(resolved_root)
            else str(file_path)
        )
        if "/vendor/" in f"/{rel_path}" or rel_path.startswith("terminal/vendor/"):
            continue
        inspected_rel_paths.append(rel_path)

        try:
            source_text = file_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue

        if file_path.suffix == ".j2":
            try:
                jinja_environment.parse(source_text)
            except jinja2.TemplateSyntaxError as error:
                hard_violations.append(
                    f"`{rel_path}:{error.lineno}` invalid Jinja2 syntax: {error.message}"
                )
            continue

        if file_path.suffix == ".md":
            audit_markdown_document(
                rel_path,
                source_text,
                is_fore_rsi_repo=is_fore_rsi_repo,
                hard_violations=hard_violations,
            )
            if rel_path in bilingual_advisories:
                module_observations.append(
                    ModuleStructureObservation(
                        path=rel_path,
                        effective_code_lines=len(source_text.splitlines()),
                        top_level_symbols=(),
                        advisories=(bilingual_advisories[rel_path],),
                    )
                )
            continue

        if file_path.suffix == ".py":
            observation = inspect_python_module(
                rel_path,
                source_text,
                enforce_spdx=is_fore_rsi_repo and rel_path.startswith(("src/forersi/", "scripts/")),
                hard_violations=hard_violations,
            )
            module_observations.append(observation)
            continue

        if file_path.suffix == ".rs":
            observation = inspect_rust_module(
                rel_path,
                source_text,
                enforce_spdx=is_fore_rsi_repo
                and rel_path.startswith("terminal/src/client/shell/sidebar_fore_rsi/"),
                hard_violations=hard_violations,
            )
            module_observations.append(observation)

    return CraftAuditReport(
        root_directory=str(resolved_root),
        inspected_paths=tuple(inspected_rel_paths),
        hard_violations=tuple(hard_violations),
        module_observations=tuple(module_observations),
    )


def discover_git_changed_paths(root_directory: Path, git_base: str | None = None) -> list[Path]:
    """Return existing modified/added/untracked files inside `root_directory` via `git`."""
    discovered: set[Path] = set()
    diff_commands: list[list[str]] = []
    if git_base:
        diff_commands.append(["git", "-C", str(root_directory), "diff", "--name-only", git_base])
    diff_commands.extend(
        [
            ["git", "-C", str(root_directory), "diff", "--name-only", "HEAD"],
            ["git", "-C", str(root_directory), "ls-files", "--others", "--exclude-standard"],
        ]
    )
    for command in diff_commands:
        completed = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        if completed.returncode != 0:
            continue
        for raw_line in completed.stdout.splitlines():
            cleaned = raw_line.strip()
            if cleaned:
                candidate = (root_directory / cleaned).resolve()
                if candidate.is_file():
                    discovered.add(candidate)
    return sorted(discovered)


def resolve_audit_targets(
    root_directory: Path,
    *,
    target_paths: Sequence[str | Path] | None,
    git_base: str | None,
) -> list[Path]:
    """Resolve explicit `target_paths`, Git diff paths, or directory tree files for auditing."""
    if target_paths:
        resolved_targets: list[Path] = []
        for entry in target_paths:
            candidate = Path(entry).expanduser()
            if not candidate.is_absolute():
                candidate = (root_directory / candidate).resolve()
            else:
                candidate = candidate.resolve()
            if candidate.is_file():
                resolved_targets.append(candidate)
            elif candidate.is_dir():
                for child in sorted(candidate.rglob("*")):
                    if (
                        child.is_file()
                        and "__pycache__" not in child.parts
                        and not child.name.endswith(".local.md")
                        and not (
                            child.is_relative_to(root_directory)
                            and child.relative_to(root_directory)
                            .as_posix()
                            .startswith("tasks/local/")
                        )
                    ):
                        resolved_targets.append(child.resolve())
        return list(dict.fromkeys(resolved_targets))

    if (root_directory / ".git").exists():
        git_paths = discover_git_changed_paths(root_directory, git_base=git_base)
        if git_paths or git_base:
            return git_paths

    walked: list[Path] = []
    for child in sorted(root_directory.rglob("*")):
        if not child.is_file() or child.name.endswith(".local.md"):
            continue
        if child.is_relative_to(root_directory) and child.relative_to(
            root_directory
        ).as_posix().startswith("tasks/local/"):
            continue
        if any(
            part
            in {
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
            }
            for part in child.parts
        ):
            continue
        if child.suffix in {".py", ".rs", ".j2", ".md"}:
            walked.append(child.resolve())
    return walked


def inspect_python_module(
    rel_path: str,
    source_text: str,
    *,
    enforce_spdx: bool,
    hard_violations: list[str],
) -> ModuleStructureObservation:
    """Inspect one Python module for hard craft violations and structural decomposition advisories."""
    advisories: list[str] = []
    header_window = "\n".join(source_text.splitlines()[:8])
    if "SPDX-License-Identifier: Apache-2.0" not in header_window:
        if enforce_spdx:
            hard_violations.append(
                f"`{rel_path}` is missing `# SPDX-License-Identifier: Apache-2.0` header."
            )
        else:
            advisories.append("Missing `# SPDX-License-Identifier: Apache-2.0` header.")

    in_knowledge_base = f"/{KNOWLEDGE_BASE_DIR_NAME}/" in f"/{rel_path}"
    in_standalone_script = rel_path.startswith("scripts/") or in_knowledge_base
    effective_lines = count_python_effective_lines(source_text)
    if effective_lines > 300 and not in_standalone_script:
        advisories.append(
            f"Module has {effective_lines} effective code lines (>300); verify responsibilities "
            "share a single state/decision owner without mechanical fragmentation."
        )

    try:
        tree = ast.parse(source_text)
    except SyntaxError as error:
        hard_violations.append(f"`{rel_path}:{error.lineno}` Python SyntaxError: {error.msg}")
        return ModuleStructureObservation(rel_path, effective_lines, (), tuple(advisories))

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            name = node.name
            if (
                name.startswith("_")
                and not (name.startswith("__") and name.endswith("__"))
                and name not in ALLOWED_FRAMEWORK_PRIVATE_METHODS
                and not in_knowledge_base
            ):
                hard_violations.append(
                    f"`{rel_path}:{node.lineno}` defines leading-underscore function/method "
                    f"`{name}` (use direct domain names and `__all__`)."
                )

    top_symbols: list[str] = []
    first_helper_before_primary_class: str | None = None
    seen_primary_class = False
    primary_classes: list[tuple[int, str]] = []
    helper_functions_seen: list[tuple[int, str]] = []

    for node in tree.body:
        if (
            isinstance(node, ast.If)
            and is_type_checking_guard(node.test)
            and not (
                "/agents/" in f"/{rel_path}"
                or "/subflows/" in f"/{rel_path}"
                or rel_path.startswith(("agents/", "subflows/"))
                or rel_path.endswith("__init__.py")
            )
        ):
            for child in ast.walk(node):
                if isinstance(child, ast.ImportFrom) and child.level >= 1 and child.module:
                    advisories.append(
                        f"Line {child.lineno}: relative `TYPE_CHECKING` import from `.{child.module}` "
                        "indicates potential reverse host coupling (`host -> helper -> host`)."
                    )

        if isinstance(node, ast.ClassDef):
            doc = ast.get_docstring(node) or ""
            ascii_tag = " [ASCII]" if has_ascii_diagram(doc) else ""
            top_symbols.append(f"class {node.name}{ascii_tag}")
            if is_primary_state_class(node):
                primary_classes.append((node.lineno, node.name))
                if helper_functions_seen and first_helper_before_primary_class is None:
                    first_helper_line, first_helper_name = helper_functions_seen[0]
                    first_helper_before_primary_class = (
                        f"Helper `{first_helper_name}` (line {first_helper_line}) appears above "
                        f"primary class `{node.name}` (line {node.lineno}); place primary classes first."
                    )
                seen_primary_class = True
            inspect_class_methods(node, advisories=advisories)

        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            doc = ast.get_docstring(node) or ""
            ascii_tag = " [ASCII]" if has_ascii_diagram(doc) else ""
            prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
            top_symbols.append(f"{prefix} {node.name}{ascii_tag}")
            if not seen_primary_class and not in_standalone_script:
                helper_functions_seen.append((node.lineno, node.name))
            inspect_function_craft(
                node,
                is_method=False,
                in_script=in_standalone_script,
                advisories=advisories,
            )

    if first_helper_before_primary_class is not None:
        advisories.insert(0, first_helper_before_primary_class)

    return ModuleStructureObservation(
        path=rel_path,
        effective_code_lines=effective_lines,
        top_level_symbols=tuple(top_symbols),
        advisories=tuple(advisories),
    )


def inspect_class_methods(
    class_node: ast.ClassDef,
    *,
    advisories: list[str],
) -> None:
    """Check methods on `class_node` for 1-line thin forwarding shells and craft signals."""
    thin_wrappers: list[str] = []
    for item in class_node.body:
        if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        inspect_function_craft(item, is_method=True, in_script=False, advisories=advisories)
        if any(
            isinstance(dec, ast.Name) and dec.id in {"property", "abstractmethod", "overload"}
            for dec in item.decorator_list
        ):
            continue
        body_stmts = strip_docstring_statement(item.body)
        if len(body_stmts) == 1 and isinstance(body_stmts[0], ast.Return):
            ret_val = body_stmts[0].value
            if isinstance(ret_val, ast.Await):
                ret_val = ret_val.value
            if (
                isinstance(ret_val, ast.Call)
                and isinstance(ret_val.func, ast.Name)
                and ret_val.args
                and isinstance(ret_val.args[0], ast.Name)
                and ret_val.args[0].id == "self"
            ):
                thin_wrappers.append(
                    f"`{class_node.name}.{item.name}` -> `{ret_val.func.id}(self, ...)`"
                )
    if len(thin_wrappers) >= 2:
        advisories.append(
            f"Thin 1-line `self`-forwarding wrapper methods detected ({', '.join(thin_wrappers[:4])}); "
            "avoid ping-pong forwarding shells."
        )


def inspect_function_craft(
    func_node: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    is_method: bool,
    in_script: bool,
    advisories: list[str],
) -> None:
    """Check function parameter design, naming clarity, size, and lifecycle ASCII flow diagrams."""
    if in_script:
        return
    all_args = [
        *func_node.args.posonlyargs,
        *func_node.args.args,
        *func_node.args.kwonlyargs,
    ]
    dict_param_names: list[str] = []
    cryptic_params: list[str] = []
    for arg in all_args:
        if arg.arg in CRYPTIC_IDENTIFIER_NAMES:
            cryptic_params.append(arg.arg)
        if arg.annotation is not None and is_mutable_dict_annotation(arg.annotation):
            dict_param_names.append(arg.arg)
    if len(dict_param_names) >= 3:
        advisories.append(
            f"`{func_node.name}` (line {func_node.lineno}) accepts {len(dict_param_names)} `dict` "
            f"parameters ({', '.join(dict_param_names[:4])}); encapsulate shared state in one class."
        )
    if cryptic_params:
        advisories.append(
            f"`{func_node.name}` (line {func_node.lineno}) uses abbreviated parameter name(s) "
            f"{cryptic_params}; prefer complete domain names."
        )

    span_lines = max(0, (func_node.end_lineno or func_node.lineno) - func_node.lineno + 1)
    if span_lines > 180:
        advisories.append(
            f"`{func_node.name}` (line {func_node.lineno}) spans {span_lines} lines; verify stage cohesion."
        )
    if (
        not is_method
        and span_lines >= 45
        and func_node.name.startswith(LIFECYCLE_ENTRY_PREFIXES)
        and not has_ascii_diagram(ast.get_docstring(func_node) or "")
    ):
        advisories.append(
            f"Multi-stage lifecycle function `{func_node.name}` (line {func_node.lineno}) lacks an "
            "ASCII flow diagram (`-->`, `+--`, `+->`) in its docstring."
        )


def inspect_rust_module(
    rel_path: str,
    source_text: str,
    *,
    enforce_spdx: bool,
    hard_violations: list[str],
) -> ModuleStructureObservation:
    """Inspect one Rust module for SPDX headers, top-down public-first ordering, and size."""
    advisories: list[str] = []
    header_window = "\n".join(source_text.splitlines()[:8])
    if enforce_spdx and "SPDX-License-Identifier: Apache-2.0" not in header_window:
        hard_violations.append(
            f"`{rel_path}` is missing `// SPDX-License-Identifier: Apache-2.0` header."
        )

    effective_lines = sum(
        1
        for raw_line in source_text.splitlines()
        if (stripped := raw_line.strip()) and not stripped.startswith("//")
    )
    if effective_lines > 1200 and "/tests/" not in f"/{rel_path}":
        advisories.append(
            f"Rust module has {effective_lines} effective code lines; verify whether orthogonal "
            "responsibilities belong in a `<module>/{{mod.rs, ...}}` directory package."
        )

    top_symbols: list[str] = []
    first_private_fn: tuple[int, str] | None = None
    order_advisory_recorded = False
    in_test_cfg = False
    for lineno, raw_line in enumerate(source_text.splitlines(), 1):
        if raw_line.strip() == "#[cfg(test)]":
            in_test_cfg = True
            continue
        match = RUST_ITEM_RE.match(raw_line)
        if match is None:
            continue
        vis = (match.group("vis") or "").strip()
        kind = match.group("kind")
        name = match.group("name")
        label = f"{vis + ' ' if vis else ''}{kind} {name}"
        top_symbols.append(label)
        if kind == "fn" and not in_test_cfg:
            if not vis:
                if first_private_fn is None:
                    first_private_fn = (lineno, name)
            elif first_private_fn is not None and not order_advisory_recorded:
                priv_line, priv_name = first_private_fn
                advisories.append(
                    f"Private helper `fn {priv_name}` (line {priv_line}) appears above public entry "
                    f"`{vis} fn {name}` (line {lineno}); place primary entry functions at the top."
                )
                order_advisory_recorded = True
        in_test_cfg = False

    return ModuleStructureObservation(
        path=rel_path,
        effective_code_lines=effective_lines,
        top_level_symbols=tuple(top_symbols),
        advisories=tuple(advisories),
    )


def audit_markdown_document(
    rel_path: str,
    source_text: str,
    *,
    is_fore_rsi_repo: bool,
    hard_violations: list[str],
) -> None:
    """Check repository Markdown documentation for SPDX headers (`docs/*.md`) and `**` bold emphasis."""
    if (
        not is_fore_rsi_repo
        or rel_path.startswith("tasks/local/")
        or rel_path.endswith(".local.md")
    ):
        return
    is_repo_doc = rel_path in {
        "AGENTS.md",
        "CONTRIBUTING.md",
        "CONTRIBUTING_zh.md",
        "README.md",
        "README_zh.md",
    } or rel_path.startswith(("docs/", "tasks/", ".agents/skills/forersi-maintain/"))
    if not is_repo_doc:
        return
    if rel_path.startswith("docs/") and "SPDX-License-Identifier: Apache-2.0" not in "\n".join(
        source_text.splitlines()[:8]
    ):
        hard_violations.append(
            f"`{rel_path}` is missing `<!-- SPDX-License-Identifier: Apache-2.0 -->` header."
        )

    in_code_fence = False
    for lineno, raw_line in enumerate(source_text.splitlines(), 1):
        if raw_line.lstrip().startswith("```"):
            in_code_fence = not in_code_fence
            continue
        if in_code_fence or "**" not in raw_line:
            continue
        without_code_spans = INLINE_CODE_SPAN_RE.sub("", raw_line)
        if "**" in without_code_spans:
            hard_violations.append(
                f"`{rel_path}:{lineno}` uses `**` bold emphasis in repository documentation."
            )
            break


def check_bilingual_markdown_sync(
    root_directory: Path,
    changed_files: Sequence[Path],
) -> tuple[list[str], dict[str, str]]:
    """Check bilingual Markdown pairs (`*.md` and `*_zh.md`) for missing files vs one-sided edits."""
    changed_set = {path.resolve() for path in changed_files}
    violations: list[str] = []
    advisories: dict[str, str] = {}
    for file_path in changed_files:
        if file_path.suffix != ".md" or not file_path.is_relative_to(root_directory):
            continue
        rel_path = file_path.relative_to(root_directory).as_posix()
        if not (
            rel_path in {"README.md", "README_zh.md", "CONTRIBUTING.md", "CONTRIBUTING_zh.md"}
            or rel_path.startswith(("docs/", "tasks/"))
        ):
            continue
        if file_path.name.endswith("_zh.md"):
            counterpart = file_path.with_name(f"{file_path.name.removesuffix('_zh.md')}.md")
        else:
            counterpart = file_path.with_name(f"{file_path.stem}_zh.md")
        rel_counterpart = counterpart.relative_to(root_directory).as_posix()
        if not counterpart.is_file():
            if rel_path.startswith("docs/"):
                violations.append(
                    f"`{rel_path}` is missing its bilingual counterpart file `{rel_counterpart}`."
                )
        elif counterpart.resolve() not in changed_set:
            advisories[rel_path] = (
                f"Modified without touching `{rel_counterpart}`; verify commands, flags, and "
                "behavior stay aligned across English and Chinese."
            )
    return list(dict.fromkeys(violations)), advisories


def find_pycache_ghost_directories(
    root_directory: Path,
    *,
    is_fore_rsi_repo: bool,
) -> list[str]:
    """Return relative paths of directories that contain only `__pycache__` / `.pyc` artifacts."""
    scan_root = root_directory / "src" / "forersi" if is_fore_rsi_repo else root_directory
    if not scan_root.is_dir():
        return []
    ghosts: list[str] = []
    for directory in sorted(scan_root.rglob("*")):
        if (
            not directory.is_dir()
            or directory.name == "__pycache__"
            or "__pycache__" in directory.parts
        ):
            continue
        non_cache_entries = [
            entry
            for entry in directory.rglob("*")
            if entry.is_file()
            and "__pycache__" not in entry.parts
            and not entry.name.endswith((".pyc", ".pyo", ".DS_Store"))
        ]
        has_cache = any(entry.name == "__pycache__" for entry in directory.iterdir())
        if has_cache and not non_cache_entries:
            ghosts.append(directory.relative_to(root_directory).as_posix())
    return ghosts


def count_python_effective_lines(source_text: str) -> int:
    """Count non-blank, non-comment, non-docstring lines in `source_text`."""
    docstring_lines: set[int] = set()
    try:
        tree = ast.parse(source_text)
        for node in ast.walk(tree):
            if (
                isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                and node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                expr = node.body[0]
                for line_num in range(expr.lineno, (expr.end_lineno or expr.lineno) + 1):
                    docstring_lines.add(line_num)
    except SyntaxError:
        pass

    count = 0
    for lineno, raw_line in enumerate(source_text.splitlines(), 1):
        if lineno in docstring_lines:
            continue
        stripped = raw_line.strip()
        if stripped and not stripped.startswith("#"):
            count += 1
    return count


def is_primary_state_class(class_node: ast.ClassDef) -> bool:
    """Return `True` when `class_node` is a behavior/state-owning class rather than a pure schema/dataclass."""
    for decorator in class_node.decorator_list:
        dec_target = decorator.func if isinstance(decorator, ast.Call) else decorator
        if isinstance(dec_target, ast.Name) and dec_target.id == "dataclass":
            has_non_dunder_methods = any(
                isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                and not (item.name.startswith("__") and item.name.endswith("__"))
                and not any(
                    isinstance(d, ast.Name) and d.id == "property" for d in item.decorator_list
                )
                for item in class_node.body
            )
            return has_non_dunder_methods
    for base in class_node.bases:
        base_name = (
            base.id
            if isinstance(base, ast.Name)
            else (base.attr if isinstance(base, ast.Attribute) else "")
        )
        if base_name in VALUE_CLASS_BASES or base_name.endswith(("Error", "Exception")):
            return False
    return any(
        isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) for item in class_node.body
    )


def is_type_checking_guard(test_node: ast.expr) -> bool:
    """Return `True` when `test_node` is `TYPE_CHECKING` or `typing.TYPE_CHECKING`."""
    if isinstance(test_node, ast.Name):
        return test_node.id == "TYPE_CHECKING"
    if isinstance(test_node, ast.Attribute):
        return test_node.attr == "TYPE_CHECKING"
    return False


def is_mutable_dict_annotation(annotation: ast.expr) -> bool:
    """Return `True` when `annotation` starts with `dict` or `dict[...]`."""
    target = annotation.value if isinstance(annotation, ast.Subscript) else annotation
    return isinstance(target, ast.Name) and target.id in {"dict", "Dict"}


def strip_docstring_statement(statements: list[ast.stmt]) -> list[ast.stmt]:
    """Return `statements` with any leading docstring expression removed."""
    if (
        statements
        and isinstance(statements[0], ast.Expr)
        and isinstance(statements[0].value, ast.Constant)
        and isinstance(statements[0].value.value, str)
    ):
        return statements[1:]
    return statements


def has_ascii_diagram(docstring: str) -> bool:
    """Return `True` when `docstring` includes an ASCII flow arrow (`-->`, `+--`, `+->`)."""
    return "-->" in docstring or "+--" in docstring or "+->" in docstring


def run_craft_audit_cli(argv: Sequence[str] | None = None) -> int:
    """Execute `audit_fore_rsi_craft` from the command line for `/forersi-maintain` skill runs.

    CLI flow:
        parse `--root` / `--base` / `--json` / `--strict` / `paths`
          --> `audit_fore_rsi_craft(...)` --> write JSON or Markdown summary --> exit 1 on `--strict` violations
    """
    parser = argparse.ArgumentParser(
        prog="python -m forersi.workflows.maintain.craft_audit",
        description="Run ForeRSI deterministic craft checks and AST structural decomposition telemetry.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="Root repository or candidate workflow directory (default: cwd).",
    )
    parser.add_argument(
        "--base",
        type=str,
        default=None,
        help="Optional Git base ref (for example `origin/main`) to scope changed files and check EN/ZH doc sync.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit full JSON report instead of Markdown summary.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 when any hard violation is detected.",
    )
    parser.add_argument(
        "paths",
        nargs="*",
        help="Optional explicit relative or absolute file/directory paths to audit.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    report = audit_fore_rsi_craft(
        args.root,
        target_paths=args.paths or None,
        git_base=args.base,
    )
    if args.json:
        sys.stdout.write(json.dumps(asdict(report), indent=2, ensure_ascii=False) + "\n")
    else:
        sys.stdout.write(report.format_markdown_summary(max_modules=60) + "\n")
    if args.strict and report.hard_violations:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(run_craft_audit_cli())
