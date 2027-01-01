# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Discover, validate, and instantiate built-in, plugin, directory, and file workflows.

`cli/validation.py` and `sessions/host.py` resolve `--workflow` values through
`discover_builtin_workflows()` and `load_workflow_class()` before allocating terminal or session
resources, then call `create_workflow_runner()` inside the detached workflow host process. Every
built-in workflow declares its own `workflow_name` on its `BaseWorkflow` subclass in
`src/forersi/workflows/**/workflow.py` and is discovered via lightweight AST scanning (`<1ms`)
without hard-coded name tables or heavy runtime imports.
"""

from __future__ import annotations

import ast
import functools
import gc
import importlib.util
import inspect
import itertools
import json
import os
import re
import shutil
import sys
import types
import weakref
from collections.abc import Collection
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.machinery import ModuleSpec
from importlib.metadata import entry_points
from pathlib import Path
from pkgutil import resolve_name
from typing import TYPE_CHECKING

from forersi.config import Config, WorkflowConfig
from forersi.sessions.location import (
    looks_like_workflow_path_spec,
    split_workflow_spec_class_suffix,
)
from forersi.utils.paths import (
    AGENT_ACCESSIBLE_DIR_MODE,
    exclusive_file_lock,
    read_json_object,
    read_jsonl_objects,
    resolve_project_path,
    write_private_text,
)
from forersi.workflow_runtimes.knowledge.store import KNOWLEDGE_DIR_NAME

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow
    from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

__all__ = [
    "BUILTIN_WORKFLOWS_ROOT",
    "append_workflow_transition_history",
    "archive_prior_session_workflow",
    "canonicalize_workflow_spec",
    "collect_workflow_files",
    "companion_sidecar_workflow_name",
    "copy_workflow_tree",
    "create_workflow_runner",
    "discover_builtin_workflows",
    "evict_dynamic_workflow_package",
    "load_workflow_class",
    "load_workflow_class_from_directory",
    "read_active_workflow_state",
    "scan_workflow_file_name",
    "validate_saved_workflow_session",
    "validate_workflow_spec",
    "workflow_requires_agent_runtime",
    "workflow_supports_standby",
]

WORKFLOW_ENTRY_POINT_GROUP = "forersi.workflows"
DYNAMIC_MODULE_SEQ = itertools.count(1)
DYNAMIC_WORKFLOW_PACKAGE_PREFIX = "forersi_workflow_pkg_"
MAX_RETAINED_WORKFLOW_ARCHIVES = 5
SLUG_CLEAN_RE = re.compile(r"[^A-Za-z0-9_]+")
ARCHIVE_SEQ_PREFIX_RE = re.compile(r"^(\d+)(?:-|$)")


@dataclass(frozen=True, slots=True)
class _DynamicWorkflowPackageRecord:
    """Weak reference and non-builtin snapshot roots tracked for one dynamically imported workflow."""

    cls_ref: weakref.ReferenceType[type[BaseWorkflow]]
    snapshot_dirs: tuple[Path, ...]


BUILTIN_WORKFLOWS_ROOT = (Path(__file__).resolve().parents[1] / "workflows").resolve()
LOADED_DYNAMIC_WORKFLOW_PACKAGES: dict[str, _DynamicWorkflowPackageRecord] = {}

SKIPPED_WORKFLOW_COPY_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".DS_Store",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "venv",
        "build",
        "dist",
    }
)


@dataclass(frozen=True, slots=True)
class BuiltinWorkflowDeclaration:
    """Self-declared workflow identity scanned from a built-in `workflows/**/workflow.py` module."""

    workflow_name: str
    class_name: str
    target: str
    package_dir: Path
    checkpoint_module: str | None
    supports_standby: bool = True
    requires_agent_runtime: bool = True


@dataclass(frozen=True, slots=True)
class ParsedWorkflowClassNode:
    """Intermediate AST class record used while resolving cross-file built-in inheritance."""

    class_name: str
    module_qual: str
    package_dir: Path
    base_names: tuple[str, ...]
    workflow_name: str | None
    supports_standby: bool | None
    has_agent_roles: bool | None
    imported_symbols: tuple[tuple[str, str, str], ...] = ()


def discover_builtin_workflows(
    root: Path | None = None,
) -> dict[str, BuiltinWorkflowDeclaration]:
    """Discover all built-in workflows by AST-scanning self-declared `workflow_name` attributes.

    Caches the AST scan per resolved `root` (defaulting to `BUILTIN_WORKFLOWS_ROOT`) and returns a
    fresh `dict` copy so callers never re-scan `workflows/**/workflow.py` or mutate cached entries.
    """
    resolved_root = root.expanduser().resolve() if root is not None else BUILTIN_WORKFLOWS_ROOT
    return dict(_scan_builtin_workflows_cached(resolved_root))


@functools.cache
def _scan_builtin_workflows_cached(
    resolved_root: Path,
) -> tuple[tuple[str, BuiltinWorkflowDeclaration], ...]:
    """AST-scan `resolved_root/**/workflow.py` once per process and cache immutable pairs."""
    if not resolved_root.is_dir():
        return ()

    parsed_by_qual: dict[tuple[str, str], ParsedWorkflowClassNode] = {}
    parsed_by_name: dict[str, list[ParsedWorkflowClassNode]] = {}
    ordered_nodes: list[ParsedWorkflowClassNode] = []
    src_root = resolved_root.parents[1] if len(resolved_root.parents) >= 2 else resolved_root.parent

    for wf_file in sorted(resolved_root.rglob("workflow.py")):
        if wf_file.is_symlink() or any(
            part in SKIPPED_WORKFLOW_COPY_NAMES for part in wf_file.relative_to(resolved_root).parts
        ):
            continue
        rel_parts = wf_file.relative_to(src_root).with_suffix("").parts
        module_qual = ".".join(rel_parts)
        for node in parse_workflow_file_classes(
            wf_file,
            module_qual=module_qual,
            package_dir=wf_file.parent.resolve(),
        ):
            ordered_nodes.append(node)
            parsed_by_qual[(node.module_qual, node.class_name)] = node
            parsed_by_name.setdefault(node.class_name, []).append(node)

    def resolve_base_node(
        cls_node: ParsedWorkflowClassNode,
        base_name: str,
    ) -> ParsedWorkflowClassNode | None:
        if (same_mod := parsed_by_qual.get((cls_node.module_qual, base_name))) is not None:
            return same_mod
        for local_name, target_mod, original_name in cls_node.imported_symbols:
            if local_name == base_name:
                if (imported := parsed_by_qual.get((target_mod, original_name))) is not None:
                    return imported
                if (
                    imported_wf := parsed_by_qual.get((f"{target_mod}.workflow", original_name))
                ) is not None:
                    return imported_wf
        matches = parsed_by_name.get(base_name, ())
        return matches[0] if len(matches) == 1 else None

    def resolve_standby_opt(
        cls_node: ParsedWorkflowClassNode,
        seen: frozenset[tuple[str, str]] = frozenset(),
    ) -> bool | None:
        if cls_node.supports_standby is not None:
            return cls_node.supports_standby
        node_key = (cls_node.module_qual, cls_node.class_name)
        next_seen = seen | {node_key}
        for base in cls_node.base_names:
            if base in ("TaskPoolWorkflow", "LeadCheckerPoolWorkflow", "KnowledgeWorkflowBase"):
                return True
            if base == "BaseWorkflow":
                return False
            parent = resolve_base_node(cls_node, base)
            if parent is not None and (parent.module_qual, parent.class_name) not in next_seen:
                resolved = resolve_standby_opt(parent, next_seen)
                if resolved is not None:
                    return resolved
        return None

    def resolve_standby(cls_node: ParsedWorkflowClassNode) -> bool:
        return bool(resolve_standby_opt(cls_node))

    def resolve_requires_runtime_opt(
        cls_node: ParsedWorkflowClassNode,
        seen: frozenset[tuple[str, str]] = frozenset(),
    ) -> bool | None:
        if cls_node.has_agent_roles is not None:
            return cls_node.has_agent_roles
        node_key = (cls_node.module_qual, cls_node.class_name)
        next_seen = seen | {node_key}
        for base in cls_node.base_names:
            parent = resolve_base_node(cls_node, base)
            if parent is not None and (parent.module_qual, parent.class_name) not in next_seen:
                resolved = resolve_requires_runtime_opt(parent, next_seen)
                if resolved is not None:
                    return resolved
        return None

    def resolve_requires_runtime(cls_node: ParsedWorkflowClassNode) -> bool:
        resolved = resolve_requires_runtime_opt(cls_node)
        return resolved if resolved is not None else True

    def resolve_checkpoint_module(
        cls_node: ParsedWorkflowClassNode,
        seen: frozenset[tuple[str, str]] = frozenset(),
    ) -> str | None:
        ckpt_py = cls_node.package_dir / "checkpoint.py"
        if ckpt_py.is_file() and file_defines_function(ckpt_py, "load_checkpoint"):
            pkg_qual = cls_node.module_qual.rpartition(".")[0]
            return f"{pkg_qual}.checkpoint:load_checkpoint"
        node_key = (cls_node.module_qual, cls_node.class_name)
        next_seen = seen | {node_key}
        for base in cls_node.base_names:
            parent = resolve_base_node(cls_node, base)
            if parent is not None and (parent.module_qual, parent.class_name) not in next_seen:
                found = resolve_checkpoint_module(parent, next_seen)
                if found is not None:
                    return found
        return None

    discovered: dict[str, BuiltinWorkflowDeclaration] = {}
    for cls_node in ordered_nodes:
        if not cls_node.workflow_name:
            continue
        wf_name = cls_node.workflow_name
        target = f"{cls_node.module_qual}:{cls_node.class_name}"
        prior = discovered.get(wf_name)
        if prior is not None and prior.target != target:
            raise RuntimeError(
                f"Duplicate built-in workflow_name {wf_name!r} declared by {prior.target} and {target}."
            )
        discovered[wf_name] = BuiltinWorkflowDeclaration(
            workflow_name=wf_name,
            class_name=cls_node.class_name,
            target=target,
            package_dir=cls_node.package_dir,
            checkpoint_module=resolve_checkpoint_module(cls_node),
            supports_standby=resolve_standby(cls_node),
            requires_agent_runtime=resolve_requires_runtime(cls_node),
        )
    return tuple(discovered.items())


def scan_workflow_file_name(workflow_file: Path) -> str | None:
    """Extract the self-declared `workflow_name` string literal from `workflow_file`, if present."""
    if not workflow_file.is_file():
        return None
    classes = parse_workflow_file_classes(
        workflow_file,
        module_qual=workflow_file.stem,
        package_dir=workflow_file.parent,
    )
    for cls_node in reversed(classes):
        if cls_node.workflow_name:
            return cls_node.workflow_name
    return None


def create_workflow_runner(
    config: Config,
    *,
    resume: bool = False,
    standby: bool = False,
    auto_resume_configured: bool = False,
    elastic_slots_configured: bool = False,
) -> WorkflowRunner:
    """Resolve `config.workflow.workflow_name` and build the session's `WorkflowRunner`.

    Called by the detached session host (`sessions/host.py`) to run or resume the selected
    workflow inside `<output_dir>/<session>/`.
    """
    from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

    canonical = canonicalize_workflow_spec(config.workflow.workflow_name)
    config.workflow.workflow_name = canonical
    return WorkflowRunner(
        workflow_class=load_workflow_class(canonical),
        workflow_config=config.workflow,
        session_name=config.session,
        output_dir=config.output_dir,
        cache_dir=config.cache_dir,
        resume=resume,
        standby=standby,
        workflow_spec=canonical,
        auto_resume_configured=auto_resume_configured,
        elastic_slots_configured=elastic_slots_configured,
        cli_cost_budget=config.budget,
        cli_time_budget=config.timeout,
    )


def canonicalize_workflow_spec(workflow_spec: str) -> str:
    """Normalize built-in names, workflow directories, `.py` files, and `module:ClassName` specs."""
    spec = workflow_spec.strip()
    if spec in discover_builtin_workflows():
        return spec

    raw_path, class_suffix = split_workflow_spec_class_suffix(spec)
    candidate = Path(raw_path).expanduser()
    if looks_like_workflow_path_spec(raw_path) or (
        candidate.is_dir() and (candidate / "workflow.py").is_file()
    ):
        resolved_file = resolve_workflow_source_file(candidate, original_spec=workflow_spec)
        return f"{resolved_file}{class_suffix}"
    return spec


def validate_workflow_spec(workflow_spec: str) -> None:
    """Verify `workflow_spec` names a built-in, plugin, directory, `.py`, or `module:ClassName` workflow.

    Called by `cli/validation.py` and `sessions/host.py` on the foreground launcher so built-in
    workflows succeed without importing full workflow and MCP runtime dependencies twice.
    """
    spec = canonicalize_workflow_spec(workflow_spec)
    if spec in discover_builtin_workflows():
        return
    load_workflow_class(spec)


def workflow_supports_standby(workflow_spec: str) -> bool:
    """Return `supports_standby` for `workflow_spec` without importing built-in workflow modules."""
    spec = canonicalize_workflow_spec(workflow_spec)
    builtins = discover_builtin_workflows()
    if (decl := builtins.get(spec)) is not None:
        return decl.supports_standby
    return load_workflow_class(spec).supports_standby


def workflow_requires_agent_runtime(workflow_spec: str) -> bool:
    """Return True when `workflow_spec` registers at least one native CLI agent role."""
    spec = canonicalize_workflow_spec(workflow_spec)
    builtins = discover_builtin_workflows()
    if (decl := builtins.get(spec)) is not None:
        return decl.requires_agent_runtime
    return bool(load_workflow_class(spec).agent_roles)


def validate_saved_workflow_session(workflow_spec: str, session_directory: Path) -> None:
    """Validate persisted stores for `session_directory` without unnecessary runtime imports."""
    spec = canonicalize_workflow_spec(workflow_spec)
    decl = discover_builtin_workflows().get(spec)
    if decl is not None and decl.checkpoint_module is not None:
        from forersi.workflow_runtimes.base_workflow import BaseWorkflow

        BaseWorkflow.validate_saved_session(session_directory)
        load_ckpt = resolve_name(decl.checkpoint_module)
        try:
            load_ckpt(session_directory)
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise ValueError(
                f"Session {session_directory.name!r} uses an incompatible or corrupted saved format "
                f"and cannot be opened ({error}); delete it with "
                f"'forersi delete --session {session_directory.name}' or choose a new session name."
            ) from error
        return
    load_workflow_class(spec).validate_saved_session(session_directory)


def load_workflow_class(workflow_spec: str) -> type[BaseWorkflow]:
    """Resolve `workflow_spec` by built-in name, directory, `.py` file, `module:ClassName`, or plugin.

    Resolution order:
        workflow dir / `.py`    --> `canonicalize_workflow_spec` -> `load_workflow_class_from_file`
        `<file.py>:ClassName`   --> `load_workflow_class_from_file`
        `module:ClassName`      --> add cwd & project root to `sys.path` --> `pkgutil.resolve_name`
        built-in name           --> `discover_builtin_workflows()[spec]` --> `pkgutil.resolve_name`
        plugin name             --> `entry_points(group="forersi.workflows")` --> `plugin.load()`
            --> verify concrete `BaseWorkflow` subclass with non-empty `workflow_name`
    """
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow

    spec = canonicalize_workflow_spec(workflow_spec)
    builtins = discover_builtin_workflows()
    target: object
    module_or_path, class_suffix = split_workflow_spec_class_suffix(spec)
    class_name = class_suffix.removeprefix(":")
    has_class_suffix = bool(class_suffix)
    if has_class_suffix and module_or_path.endswith(".py"):
        target = load_workflow_class_from_file(Path(module_or_path), class_name)
    elif spec.endswith(".py"):
        target = load_workflow_class_from_file(Path(spec))
    elif has_class_suffix:
        ensure_project_import_paths()
        try:
            target = resolve_name(spec)
        except (ImportError, AttributeError, ValueError) as error:
            raise ValueError(f"Cannot load workflow {workflow_spec!r}: {error}") from error
    elif (decl := builtins.get(spec)) is not None:
        target = resolve_name(decl.target)
    else:
        plugins = {item.name: item for item in entry_points(group=WORKFLOW_ENTRY_POINT_GROUP)}
        plugin = plugins.get(spec)
        if plugin is not None:
            target = plugin.load()
        else:
            available = ", ".join(available_workflow_names())
            raise ValueError(
                f"Unknown workflow {workflow_spec!r}. "
                f"Available workflows: {available} (or pass a workflow directory, path/workflow.py, or module:ClassName)."
            )

    if (
        not inspect.isclass(target)
        or not issubclass(target, BaseWorkflow)
        or inspect.isabstract(target)
    ):
        raise ValueError(
            f"Workflow {workflow_spec!r} must resolve to a concrete BaseWorkflow subclass."
        )
    if not target.workflow_name or not target.workflow_name.strip():
        raise ValueError(f"Workflow {target.__name__} must define a non-empty workflow_name.")
    return target


def load_workflow_class_from_directory(
    directory: Path,
    class_name: str = "",
) -> type[BaseWorkflow]:
    """Load `<directory>/workflow.py` in an isolated package namespace and bind sibling assets."""
    resolved_dir = directory.expanduser().resolve()
    workflow_file = resolved_dir / "workflow.py"
    if not workflow_file.is_file():
        raise ValueError(f"Workflow directory {resolved_dir} does not contain workflow.py.")
    return load_workflow_class_from_file(workflow_file, class_name)


def _remove_package_from_sys_modules(pkg_name: str) -> int:
    """Remove `pkg_name` and all `pkg_name.*` entries from `sys.modules`."""
    keys = [key for key in list(sys.modules) if key == pkg_name or key.startswith(f"{pkg_name}.")]
    for key in keys:
        sys.modules.pop(key, None)
    return len(keys)


def load_workflow_class_from_file(
    workflow_file: Path,
    class_name: str = "",
) -> type[BaseWorkflow]:
    """Import `workflow_file` under a fresh synthetic package namespace and return its workflow class.

    Mounting `<dir>/workflow.py` inside a synthetic package (`submodule_search_locations=[dir]`)
    allows relative imports (`from .helpers import ...`) across sibling modules while isolating
    multiple candidate workflow directories or live hot-reload snapshots in `sys.modules`.
    """
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow

    resolved_file = workflow_file.expanduser().resolve()
    if not resolved_file.is_file():
        raise ValueError(f"Workflow file does not exist: {resolved_file}")

    package_dir = resolved_file.parent
    evict_unreferenced_dynamic_workflow_packages()
    slug = SLUG_CLEAN_RE.sub("_", package_dir.name).strip("_") or "custom"
    seq = next(DYNAMIC_MODULE_SEQ)
    pkg_name = f"{DYNAMIC_WORKFLOW_PACKAGE_PREFIX}{slug}_{seq}"
    mod_name = f"{pkg_name}.{resolved_file.stem}"

    ensure_project_import_paths()
    init_py = package_dir / "__init__.py"
    try:
        if init_py.is_file() and resolved_file != init_py:
            pkg_spec = importlib.util.spec_from_file_location(
                pkg_name,
                init_py,
                submodule_search_locations=[str(package_dir)],
            )
            if pkg_spec is None or pkg_spec.loader is None:
                raise ValueError(f"Cannot load package __init__.py from {init_py}.")
            pkg_module = importlib.util.module_from_spec(pkg_spec)
            pkg_module.__path__ = [str(package_dir)]
            pkg_module.__package__ = pkg_name
            sys.modules[pkg_name] = pkg_module
            try:
                pkg_spec.loader.exec_module(pkg_module)
            except Exception as error:
                raise ValueError(f"Cannot import workflow package {init_py}: {error}") from error
        else:
            pkg_spec = ModuleSpec(pkg_name, None, is_package=True)
            pkg_spec.submodule_search_locations = [str(package_dir)]
            pkg_module = types.ModuleType(pkg_name)
            pkg_module.__path__ = [str(package_dir)]
            pkg_module.__package__ = pkg_name
            pkg_module.__spec__ = pkg_spec
            sys.modules[pkg_name] = pkg_module

        file_spec = importlib.util.spec_from_file_location(mod_name, resolved_file)
        if file_spec is None or file_spec.loader is None:
            raise ValueError(f"Cannot load Python module from {resolved_file}.")
        module = importlib.util.module_from_spec(file_spec)
        module.__package__ = pkg_name
        sys.modules[mod_name] = module
        try:
            file_spec.loader.exec_module(module)
        except Exception as error:
            raise ValueError(f"Cannot import workflow file {resolved_file}: {error}") from error

        if class_name:
            target = getattr(module, class_name, None)
            if target is None:
                raise ValueError(
                    f"Workflow file {resolved_file} does not define class {class_name!r}."
                )
        else:
            candidates = [
                obj
                for _, obj in inspect.getmembers(module, inspect.isclass)
                if issubclass(obj, BaseWorkflow)
                and not inspect.isabstract(obj)
                and obj is not BaseWorkflow
                and obj.__module__ == module.__name__
            ]
            if not candidates:
                raise ValueError(
                    f"Workflow file {resolved_file} does not define a concrete BaseWorkflow subclass."
                )
            leaf_candidates = [
                cls
                for cls in candidates
                if not any(other is not cls and issubclass(other, cls) for other in candidates)
            ]
            if len(leaf_candidates) > 1:
                names = ", ".join(cls.__name__ for cls in leaf_candidates)
                raise ValueError(
                    f"Workflow file {resolved_file} defines multiple workflow classes ({names}); "
                    f"specify `{resolved_file}:ClassName`."
                )
            target = leaf_candidates[0]

        if (
            not inspect.isclass(target)
            or not issubclass(target, BaseWorkflow)
            or inspect.isabstract(target)
        ):
            raise ValueError(
                f"Workflow {resolved_file}:{class_name or getattr(target, '__name__', '')} "
                "must be a concrete BaseWorkflow subclass."
            )

        target_module = getattr(target, "__module__", "")
        if target_module != module.__name__ and not target_module.startswith(f"{pkg_name}."):
            # Isolate imported external/built-in workflow classes in a fresh subclass owned by
            # `module.__name__` so `bind_directory_workflow_assets` never mutates a built-in class.
            target = type(
                target.__name__,
                (target,),
                {"__module__": module.__name__, "__doc__": target.__doc__},
            )
            setattr(module, target.__name__, target)

        if resolved_file.name == "workflow.py":
            bind_directory_workflow_assets(target, package_dir)
        dynamic_snapshot_dirs = tuple(
            dict.fromkeys(
                candidate_dir
                for candidate_dir in (
                    package_dir,
                    *(Path(p).expanduser().resolve() for p in getattr(target, "prompts_dirs", ())),
                )
                if not candidate_dir.is_relative_to(BUILTIN_WORKFLOWS_ROOT)
            )
        )
        if dynamic_snapshot_dirs:
            from forersi.utils.prompt_renderer import invalidate_prompt_template_snapshots

            invalidate_prompt_template_snapshots(dynamic_snapshot_dirs)
        LOADED_DYNAMIC_WORKFLOW_PACKAGES[pkg_name] = _DynamicWorkflowPackageRecord(
            cls_ref=weakref.ref(target),
            snapshot_dirs=dynamic_snapshot_dirs,
        )
        return target
    except BaseException:
        _remove_package_from_sys_modules(pkg_name)
        raise


def dynamic_package_name_for_class(workflow_cls: type[BaseWorkflow]) -> str | None:
    """Return the synthetic `forersi_workflow_pkg_*` root package owning `workflow_cls`, if any."""
    module_name = getattr(workflow_cls, "__module__", "")
    if not isinstance(module_name, str) or not module_name.startswith(
        DYNAMIC_WORKFLOW_PACKAGE_PREFIX
    ):
        return None
    return module_name.partition(".")[0]


def _is_cell_internal_to_package(
    cell: types.CellType,
    *,
    pkg_dicts: set[int],
    parent_referrers_id: int,
) -> bool:
    """Return True when `cell` is referenced only by functions whose globals live inside `pkg_dicts`."""
    cell_owners = gc.get_referrers(cell)
    cell_owners_id = id(cell_owners)
    for owner in cell_owners:
        if id(owner) == parent_referrers_id or isinstance(owner, types.FrameType):
            continue
        if not isinstance(owner, tuple):
            return False
        owner_refs = gc.get_referrers(owner)
        for fn in owner_refs:
            if id(fn) == cell_owners_id or isinstance(fn, types.FrameType):
                continue
            if not (isinstance(fn, types.FunctionType) and id(fn.__globals__) in pkg_dicts):
                return False
    return True


def is_dynamic_workflow_package_referenced(
    pkg_name: str,
    target_cls: type[BaseWorkflow] | None = None,
    *,
    ignore_referrers: Collection[object] = (),
) -> bool:
    """Return `True` when any live caller, instance, subclass, or submodule user outside `pkg_name` holds it."""
    if target_cls is not None and target_cls.__subclasses__():
        return True
    pkg_modules = [
        module
        for name, module in list(sys.modules.items())
        if name == pkg_name or name.startswith(f"{pkg_name}.")
    ]
    if not pkg_modules:
        return False
    pkg_dicts = {id(module.__dict__) for module in pkg_modules if hasattr(module, "__dict__")}
    pkg_ids = {id(module) for module in pkg_modules}
    internal_classes: list[type] = []
    internal_class_ids: set[int] = set()
    internal_class_meta_ids: set[int] = set()
    for module in pkg_modules:
        for val in module.__dict__.values():
            if isinstance(val, type):
                val_mod = getattr(val, "__module__", "")
                if val_mod == pkg_name or val_mod.startswith(f"{pkg_name}."):
                    internal_classes.append(val)
                    internal_class_ids.add(id(val))
                    internal_class_meta_ids.add(id(val.__mro__))
                    # `type.__dict__` yields a fresh `mappingproxy`; capture the real underlying
                    # class dict via `gc.get_referents(val)` so methods bound to `val` don't
                    # register as external referrers.
                    for referent in gc.get_referents(val):
                        if isinstance(referent, dict):
                            internal_class_meta_ids.add(id(referent))
    if any(cls.__subclasses__() for cls in internal_classes):
        return True

    ignored_ids = (
        pkg_dicts
        | pkg_ids
        | internal_class_ids
        | internal_class_meta_ids
        | {id(sys.modules), id(pkg_modules), id(internal_classes), id(ignore_referrers)}
        | {id(obj) for obj in ignore_referrers}
    )
    if target_cls is not None:
        ignored_ids |= {id(target_cls), id(target_cls.__mro__)}
        for referent in gc.get_referents(target_cls):
            if isinstance(referent, dict):
                ignored_ids.add(id(referent))

    internal_frames = {
        "is_dynamic_workflow_package_referenced",
        "evict_dynamic_workflow_package",
        "evict_unreferenced_dynamic_workflow_packages",
        "_has_external_referrers",
    }
    active_list_ids: set[int] = set()
    visited_fn_ids: set[int] = set()

    def _has_external_referrers(obj: object, *, owner_cls: type | None = None) -> bool:
        referrers = gc.get_referrers(obj)
        referrers_id = id(referrers)
        active_list_ids.add(referrers_id)
        try:
            for ref in referrers:
                ref_id = id(ref)
                if ref_id in ignored_ids or ref_id in active_list_ids:
                    continue
                if owner_cls is not None:
                    if getattr(ref, "__objclass__", None) is owner_cls:
                        continue
                    if isinstance(ref, tuple) and ref == owner_cls.__mro__:
                        continue
                if isinstance(ref, types.FrameType):
                    if ref.f_code.co_name in internal_frames:
                        continue
                    return True
                if isinstance(ref, types.CellType):
                    if _is_cell_internal_to_package(
                        ref,
                        pkg_dicts=pkg_dicts,
                        parent_referrers_id=referrers_id,
                    ):
                        continue
                    return True
                if isinstance(ref, types.FunctionType) and id(ref.__globals__) in pkg_dicts:
                    if ref_id in visited_fn_ids:
                        continue
                    visited_fn_ids.add(ref_id)
                    if _has_external_referrers(ref):
                        return True
                    continue
                if isinstance(ref, types.MethodType) and id(ref.__func__.__globals__) in pkg_dicts:
                    return True
                return True
            return False
        finally:
            active_list_ids.discard(referrers_id)

    if target_cls is not None and _has_external_referrers(target_cls, owner_cls=target_cls):
        return True
    for cls in internal_classes:
        if cls is not target_cls and _has_external_referrers(cls, owner_cls=cls):
            return True
    for module in pkg_modules:
        if _has_external_referrers(module):
            return True
        if hasattr(module, "__dict__") and _has_external_referrers(module.__dict__):
            return True

    # In CPython 3.12+/3.13, fast-local frame slots are not returned by `gc.get_referrers`;
    # scan live stack frames across threads so an active caller holding a submodule, class,
    # function, method, or instance prevents premature eviction.
    watched_ids = (
        pkg_ids
        | pkg_dicts
        | internal_class_ids
        | ({id(target_cls)} if target_cls is not None else set())
    )
    ignored_value_ids = {id(obj) for obj in ignore_referrers}
    for top_frame in sys._current_frames().values():
        frame: types.FrameType | None = top_frame
        while frame is not None:
            if frame.f_code.co_name not in internal_frames:
                if id(frame.f_globals) in pkg_dicts:
                    return True
                for val in frame.f_locals.values():
                    val_id = id(val)
                    if val_id in ignored_value_ids:
                        continue
                    if val_id in watched_ids or id(type(val)) in internal_class_ids:
                        return True
                    if isinstance(val, types.FunctionType) and id(val.__globals__) in pkg_dicts:
                        return True
                    if (
                        isinstance(val, types.MethodType)
                        and id(val.__func__.__globals__) in pkg_dicts
                    ):
                        return True
            frame = frame.f_back
    return False


def pop_dynamic_package_modules(pkg_name: str) -> int:
    """Remove `pkg_name` and all `pkg_name.*` submodules from `sys.modules` and release stale snapshots."""
    record = LOADED_DYNAMIC_WORKFLOW_PACKAGES.pop(pkg_name, None)
    removed_count = _remove_package_from_sys_modules(pkg_name)
    if record is not None and record.snapshot_dirs:
        active_dirs = tuple(
            active_dir
            for remaining in LOADED_DYNAMIC_WORKFLOW_PACKAGES.values()
            for active_dir in remaining.snapshot_dirs
        )
        stale_dirs = tuple(
            candidate_dir
            for candidate_dir in record.snapshot_dirs
            if not candidate_dir.is_relative_to(BUILTIN_WORKFLOWS_ROOT)
            and not any(
                candidate_dir == active_dir
                or candidate_dir.is_relative_to(active_dir)
                or active_dir.is_relative_to(candidate_dir)
                for active_dir in active_dirs
            )
        )
        if stale_dirs:
            from forersi.utils.prompt_renderer import invalidate_prompt_template_snapshots

            invalidate_prompt_template_snapshots(stale_dirs)
    return removed_count


def evict_dynamic_workflow_package(
    workflow_cls: type[BaseWorkflow],
    *,
    force: bool = False,
    ignore_referrers: Collection[object] = (),
) -> int:
    """Evict `workflow_cls`'s synthetic `forersi_workflow_pkg_*` modules from `sys.modules` when unused."""
    pkg_name = dynamic_package_name_for_class(workflow_cls)
    if pkg_name is None:
        return 0
    if not force and is_dynamic_workflow_package_referenced(
        pkg_name,
        workflow_cls,
        ignore_referrers=ignore_referrers,
    ):
        return 0
    return pop_dynamic_package_modules(pkg_name)


def evict_unreferenced_dynamic_workflow_packages() -> int:
    """Evict superseded `forersi_workflow_pkg_*` packages from `sys.modules` with zero external references."""
    evicted = 0
    for pkg_name, record in list(LOADED_DYNAMIC_WORKFLOW_PACKAGES.items()):
        target_cls = record.cls_ref()
        if not is_dynamic_workflow_package_referenced(pkg_name, target_cls):
            evicted += pop_dynamic_package_modules(pkg_name)
    return evicted


COMPANION_ROLE_WORKFLOW_NAMES: dict[str, str] = {
    "Checker": "sidecar-checker",
    "Watchdog": "sidecar-watchdog",
    "Knowledge": "sidecar-knowledge-live",
}


def companion_sidecar_workflow_name(role_name: str) -> str:
    """Resolve the built-in sidecar workflow name owning `companion_role_names` entry `role_name`."""
    cleaned = role_name.strip()
    if cleaned in COMPANION_ROLE_WORKFLOW_NAMES:
        return COMPANION_ROLE_WORKFLOW_NAMES[cleaned]
    return f"sidecar-{cleaned.lower()}"


def bind_directory_workflow_assets(
    workflow_cls: type[BaseWorkflow],
    package_dir: Path,
) -> None:
    """Attach `<package_dir>/prompts` and `<package_dir>/knowledge` onto `workflow_cls`."""
    workflow_cls.workflow_package_dir = package_dir
    prompts_dir = (package_dir / "prompts").resolve()
    if prompts_dir.is_dir():
        inherited_prompts = tuple(
            Path(p).resolve() for p in getattr(workflow_cls, "prompts_dirs", ())
        )
        if prompts_dir not in inherited_prompts:
            workflow_cls.prompts_dirs = (prompts_dir, *inherited_prompts)

    kb_dir = (package_dir / KNOWLEDGE_DIR_NAME).resolve()
    if kb_dir.is_dir():
        inherited_kb = tuple(Path(p).resolve() for p in getattr(workflow_cls, "knowledge_dirs", ()))
        if kb_dir not in inherited_kb:
            workflow_cls.knowledge_dirs = (kb_dir, *inherited_kb)


def resolve_workflow_source_file(candidate: Path, *, original_spec: str) -> Path:
    """Resolve `candidate` as either `<dir>/workflow.py` or a direct `.py` file path."""
    resolved = candidate.resolve()
    if resolved.is_dir():
        workflow_py = resolved / "workflow.py"
        if workflow_py.is_file():
            return workflow_py.resolve()
        raise ValueError(
            f"Workflow directory {original_spec!r} ({resolved}) does not contain workflow.py."
        )
    if resolved.is_file() and resolved.suffix == ".py":
        return resolved
    raise ValueError(
        f"Workflow path {original_spec!r} ({resolved}) does not exist as a workflow directory or .py file."
    )


def available_workflow_names() -> list[str]:
    """Return sorted built-in and entry-point workflow names for CLI error messages."""
    plugins = {item.name for item in entry_points(group=WORKFLOW_ENTRY_POINT_GROUP)}
    return sorted({*discover_builtin_workflows(), *plugins})


def ensure_project_import_paths() -> None:
    """Ensure cwd and the ForeRSI checkout root are importable for `module:ClassName` specs."""
    for raw_path in (str(Path.cwd()), str(resolve_project_path(Path(".")))):
        if raw_path not in sys.path:
            sys.path.insert(0, raw_path)


def _workflow_transition_target_key(
    spec: str | Path,
    *,
    base_dir: Path,
) -> str:
    """Normalize a workflow transition endpoint into a comparable directory or canonical spec key."""
    resolved_dir = resolve_local_workflow_directory(spec, base_dir=base_dir)
    if resolved_dir is not None:
        return str(resolved_dir)
    cleaned = str(spec).strip()
    if cleaned:
        with suppress(OSError, ValueError):
            return canonicalize_workflow_spec(cleaned)
    return cleaned


def archive_prior_session_workflow(
    session_dir: Path,
    next_workflow_spec: str | Path,
    *,
    action: str,
    switched_at_elapsed_seconds: float | None = None,
) -> dict[str, object] | None:
    """Archive `session_dir`'s previously active local workflow directory before switching or reloading.

    Inspects `<session>/runtime/active_workflow.json` and `<session>/runtime/workflow.json` to
    locate the previously active workflow spec. When that spec differs from `next_workflow_spec`,
    snapshots any local workflow directory under `<session>/runtime/workflow_archive/<seq>-<slug>/`
    and appends provenance to `<session>/runtime/workflow_archive/history.jsonl`. Deduplicates
    consecutive identical transitions so a hot-switch followed by host reload logs only once.
    """
    if not session_dir.is_dir():
        return None
    next_spec_str = str(next_workflow_spec).strip()
    if not next_spec_str:
        return None

    runtime_dir = session_dir / WorkflowConfig.RUNTIME_DIR_NAME
    archive_root = runtime_dir / "workflow_archive"
    archive_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with exclusive_file_lock(archive_root / ".workflow-archive.lock"):
        prev_spec = detect_active_session_workflow_spec(session_dir)
        if not prev_spec:
            return None

        prev_dir = resolve_local_workflow_directory(prev_spec, base_dir=session_dir)
        next_dir = resolve_local_workflow_directory(next_workflow_spec, base_dir=session_dir)
        prev_key = _workflow_transition_target_key(prev_spec, base_dir=session_dir)
        next_key = _workflow_transition_target_key(next_workflow_spec, base_dir=session_dir)
        if prev_key == next_key:
            return None

        history_path = archive_root / "history.jsonl"
        history_entries = read_jsonl_objects(history_path)
        if history_entries:
            last = history_entries[-1]
            last_prev = str(last.get("previous_workflow_spec") or "").strip()
            last_next = str(last.get("next_workflow_dir") or "").strip()
            if (
                last_prev
                and last_next
                and _workflow_transition_target_key(last_prev, base_dir=session_dir) == prev_key
                and _workflow_transition_target_key(last_next, base_dir=session_dir) == next_key
            ):
                return None

        existing_archives = sorted(
            (
                entry
                for entry in archive_root.iterdir()
                if entry.is_dir() and not entry.is_symlink()
            ),
            key=lambda entry: (parse_archive_sequence(entry.name), entry.name),
        )
        max_seq = max(
            (parse_archive_sequence(entry.name) for entry in existing_archives), default=0
        )
        for parsed in history_entries:
            raw_seq = parsed.get("sequence")
            if isinstance(raw_seq, int) and not isinstance(raw_seq, bool):
                max_seq = max(max_seq, raw_seq)
        seq = max_seq + 1
        archived_dir_str: str | None = None
        if prev_dir is not None:
            if existing_archives and workflow_trees_equal(existing_archives[-1], prev_dir):
                archived_dir_str = str(existing_archives[-1])
            else:
                slug = sanitize_archive_slug(prev_dir.name)
                dest_dir = archive_root / f"{seq:03d}-{slug}"
                copy_workflow_tree(prev_dir, dest_dir)
                archived_dir_str = str(dest_dir)
                existing_archives.append(dest_dir)
                prune_workflow_archive_directories(existing_archives)

        switched_at_elapsed: float | None = (
            round(float(switched_at_elapsed_seconds), 3)
            if switched_at_elapsed_seconds is not None and switched_at_elapsed_seconds >= 0
            else None
        )
        if switched_at_elapsed is None:
            parsed_elapsed = read_json_object(runtime_dir / "task" / "elapsed.json")
            if parsed_elapsed is not None:
                raw_elapsed = parsed_elapsed.get("elapsed_seconds")
                if (
                    isinstance(raw_elapsed, int | float)
                    and not isinstance(raw_elapsed, bool)
                    and raw_elapsed >= 0
                ):
                    switched_at_elapsed = round(float(raw_elapsed), 3)

        entry: dict[str, object] = {
            "sequence": seq,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "action": action,
            "previous_workflow_spec": prev_spec,
            "archived_workflow_dir": archived_dir_str,
            "next_workflow_dir": str(next_dir) if next_dir is not None else next_spec_str,
            "switched_at_elapsed_seconds": switched_at_elapsed,
        }
        line = json.dumps(entry, ensure_ascii=False)
        prior = ""
        if history_path.is_file():
            with suppress(OSError, UnicodeError):
                prior = history_path.read_text(encoding="utf-8")
        merged = f"{prior.rstrip()}\n{line}\n" if prior.strip() else f"{line}\n"
        write_private_text(history_path, merged, newline="\n")
        return entry


def append_workflow_transition_history(
    session_dir: Path,
    *,
    action: str,
    previous_workflow_spec: str,
    next_workflow_spec: str,
    switched_at_elapsed_seconds: float | None = None,
) -> None:
    """Append a lightweight transition boundary (such as `"rollback"`) to `workflow_archive/history.jsonl`."""
    if not session_dir.is_dir() or not previous_workflow_spec.strip():
        return
    archive_root = session_dir / WorkflowConfig.RUNTIME_DIR_NAME / "workflow_archive"
    archive_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with exclusive_file_lock(archive_root / ".workflow-archive.lock"):
        history_path = archive_root / "history.jsonl"
        prior = ""
        if history_path.is_file():
            with suppress(OSError, UnicodeError):
                prior = history_path.read_text(encoding="utf-8")
        entry: dict[str, object] = {
            "sequence": None,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "action": action,
            "previous_workflow_spec": previous_workflow_spec.strip(),
            "archived_workflow_dir": None,
            "next_workflow_dir": next_workflow_spec.strip(),
            "switched_at_elapsed_seconds": (
                round(float(switched_at_elapsed_seconds), 3)
                if switched_at_elapsed_seconds is not None and switched_at_elapsed_seconds >= 0
                else None
            ),
        }
        line = json.dumps(entry, ensure_ascii=False)
        merged = f"{prior.rstrip()}\n{line}\n" if prior.strip() else f"{line}\n"
        write_private_text(history_path, merged, newline="\n")


def read_active_workflow_state(
    session_dir: Path,
) -> tuple[str | None, str | None, str | None]:
    """Read `<session>/runtime/active_workflow.json` as `(status, effective_dir, error)`."""
    parsed_active = read_json_object(
        session_dir / WorkflowConfig.RUNTIME_DIR_NAME / "active_workflow.json"
    )
    if parsed_active is None:
        return None, None, None
    status = str(parsed_active.get("status") or "").strip() or None
    raw_dir = (
        parsed_active.get("workflow_dir")
        if status == "active"
        else parsed_active.get("fallback_dir")
    )
    effective_dir = raw_dir.strip() if isinstance(raw_dir, str) and raw_dir.strip() else None
    raw_err = parsed_active.get("error")
    error = raw_err.strip() if isinstance(raw_err, str) and raw_err.strip() else None
    return status, effective_dir, error


def detect_active_session_workflow_spec(session_dir: Path) -> str | None:
    """Return the currently active overlay directory or workflow spec recorded in `session_dir`."""
    _, effective_dir, _ = read_active_workflow_state(session_dir)
    if effective_dir is not None:
        return effective_dir
    runtime_dir = session_dir / WorkflowConfig.RUNTIME_DIR_NAME
    parsed_record = read_json_object(runtime_dir / WorkflowConfig.SESSION_RECORD_NAME)
    if parsed_record is not None:
        for key in ("workflow_spec", "workflow_name"):
            val = parsed_record.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return None


def resolve_local_workflow_directory(
    spec: str | Path,
    *,
    base_dir: Path | None = None,
) -> Path | None:
    """Resolve `spec` (`<dir>`, `<dir>/workflow.py`, or `<dir>/workflow.py:Class`) to `<dir>` when local."""
    if isinstance(spec, Path):
        expanded = spec.expanduser()
        if expanded.is_dir():
            return expanded.resolve()
        if expanded.is_file() and expanded.name == "workflow.py":
            return expanded.resolve().parent
        return None
    cleaned = spec.strip()
    if not cleaned or cleaned in discover_builtin_workflows():
        return None
    raw_path, _ = split_workflow_spec_class_suffix(cleaned)
    candidate = Path(raw_path).expanduser()
    if not candidate.is_absolute() and base_dir is not None and (base_dir / candidate).exists():
        candidate = base_dir / candidate
    if candidate.is_dir() and (candidate / "workflow.py").is_file():
        return candidate.resolve()
    if candidate.is_file() and candidate.name == "workflow.py":
        return candidate.resolve().parent
    return None


def workflow_trees_equal(left_dir: Path, right_dir: Path) -> bool:
    """Return `True` when `left_dir` and `right_dir` contain identical non-skipped workflow files."""
    if not left_dir.is_dir() or not right_dir.is_dir():
        return False
    return collect_workflow_files(left_dir) == collect_workflow_files(right_dir)


def collect_workflow_files(root_dir: Path) -> dict[str, bytes]:
    """Read all regular non-skipped workflow files under `root_dir` keyed by relative POSIX path."""
    resolved_root = root_dir.resolve()
    collected: dict[str, bytes] = {}
    if not resolved_root.is_dir():
        return collected
    for dirpath, dirnames, filenames in os.walk(resolved_root, followlinks=False):
        current = Path(dirpath)
        dirnames[:] = sorted(
            name
            for name in dirnames
            if name not in SKIPPED_WORKFLOW_COPY_NAMES
            and not name.endswith((".pyc", ".pyo"))
            and not (current / name).is_symlink()
        )
        for filename in sorted(filenames):
            if filename in SKIPPED_WORKFLOW_COPY_NAMES or filename.endswith((".pyc", ".pyo")):
                continue
            candidate = current / filename
            if candidate.is_symlink() or not candidate.is_file():
                continue
            rel_posix = candidate.relative_to(resolved_root).as_posix()
            with suppress(OSError):
                collected[rel_posix] = candidate.read_bytes()
    return collected


def copy_workflow_tree(source_dir: Path, destination_dir: Path) -> None:
    """Copy a clean workflow directory tree into `destination_dir`, skipping caches and VCS metadata."""
    destination_dir.mkdir(mode=AGENT_ACCESSIBLE_DIR_MODE, parents=True, exist_ok=True)
    for entry in sorted(source_dir.iterdir()):
        if entry.name in SKIPPED_WORKFLOW_COPY_NAMES or entry.name.endswith((".pyc", ".pyo")):
            continue
        if entry.is_symlink():
            continue
        target = destination_dir / entry.name
        if entry.is_dir():
            shutil.copytree(
                entry,
                target,
                symlinks=False,
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns(
                    *SKIPPED_WORKFLOW_COPY_NAMES,
                    "*.pyc",
                    "*.pyo",
                ),
            )
        elif entry.is_file():
            shutil.copy2(entry, target)


def parse_archive_sequence(directory_name: str) -> int:
    """Extract the leading monotonic integer prefix from an archive directory name, or `0`."""
    matched = ARCHIVE_SEQ_PREFIX_RE.match(directory_name)
    return int(matched.group(1)) if matched else 0


def prune_workflow_archive_directories(ordered_archives: list[Path]) -> None:
    """Retain the initial `#0` baseline archive plus the latest `MAX_RETAINED_WORKFLOW_ARCHIVES` snapshots."""
    max_total = MAX_RETAINED_WORKFLOW_ARCHIVES + 1
    if len(ordered_archives) <= max_total:
        return
    keep: set[Path] = {ordered_archives[0], *ordered_archives[-MAX_RETAINED_WORKFLOW_ARCHIVES:]}
    for archive_dir in ordered_archives:
        if archive_dir not in keep:
            shutil.rmtree(archive_dir, ignore_errors=True)


def sanitize_archive_slug(raw_name: str) -> str:
    """Convert `raw_name` into a compact filesystem-safe archive directory slug."""
    chars = [ch if ch.isalnum() or ch in ("-", "_") else "-" for ch in raw_name.strip()]
    collapsed = "".join(chars).strip("-")
    return collapsed[:40] or "workflow"


def _resolve_import_from_module(
    current_module_qual: str,
    node: ast.ImportFrom,
) -> str:
    """Resolve an `ast.ImportFrom` statement to its fully qualified module name."""
    if node.level == 0:
        return node.module or ""
    parts = current_module_qual.split(".")
    parent_parts = parts[: -node.level] if node.level <= len(parts) else []
    if node.module:
        return ".".join([*parent_parts, node.module])
    return ".".join(parent_parts)


def parse_workflow_file_classes(
    workflow_file: Path,
    *,
    module_qual: str,
    package_dir: Path,
) -> list[ParsedWorkflowClassNode]:
    """Parse top-level class declarations from `workflow_file` via Python `ast` without importing."""
    try:
        tree = ast.parse(workflow_file.read_text(encoding="utf-8"), filename=str(workflow_file))
    except (OSError, UnicodeError, SyntaxError):
        return []

    imported_symbols_list: list[tuple[str, str, str]] = []
    for stmt in tree.body:
        if isinstance(stmt, ast.ImportFrom):
            resolved_mod = _resolve_import_from_module(module_qual, stmt)
            if not resolved_mod:
                continue
            for alias in stmt.names:
                if alias.name == "*":
                    continue
                local_name = alias.asname or alias.name
                imported_symbols_list.append((local_name, resolved_mod, alias.name))
    imported_symbols = tuple(imported_symbols_list)

    results: list[ParsedWorkflowClassNode] = []
    for stmt in tree.body:
        if not isinstance(stmt, ast.ClassDef):
            continue
        base_names: list[str] = []
        for base in stmt.bases:
            unwrapped = base.value if isinstance(base, ast.Subscript) else base
            if isinstance(unwrapped, ast.Name):
                base_names.append(unwrapped.id)
            elif isinstance(unwrapped, ast.Attribute):
                base_names.append(unwrapped.attr)
        if not base_names:
            continue

        declared_name: str | None = None
        declared_standby: bool | None = None
        has_roles: bool | None = None
        for member in stmt.body:
            attr_name: str | None = None
            value_node: ast.expr | None = None
            if (
                isinstance(member, ast.Assign)
                and len(member.targets) == 1
                and isinstance(member.targets[0], ast.Name)
            ):
                attr_name = member.targets[0].id
                value_node = member.value
            elif isinstance(member, ast.AnnAssign) and isinstance(member.target, ast.Name):
                attr_name = member.target.id
                value_node = member.value
            if attr_name is None or value_node is None:
                continue
            if (
                attr_name == "workflow_name"
                and isinstance(value_node, ast.Constant)
                and isinstance(value_node.value, str)
                and value_node.value.strip()
            ):
                declared_name = value_node.value.strip()
            elif (
                attr_name == "supports_standby"
                and isinstance(value_node, ast.Constant)
                and isinstance(value_node.value, bool)
            ):
                declared_standby = value_node.value
            elif attr_name == "agent_roles" and isinstance(value_node, ast.Dict):
                has_roles = len(value_node.keys) > 0

        results.append(
            ParsedWorkflowClassNode(
                class_name=stmt.name,
                module_qual=module_qual,
                package_dir=package_dir,
                base_names=tuple(base_names),
                workflow_name=declared_name,
                supports_standby=declared_standby,
                has_agent_roles=has_roles,
                imported_symbols=imported_symbols,
            )
        )
    return results


def file_defines_function(python_file: Path, function_name: str) -> bool:
    """Return True when `python_file` defines a top-level `def <function_name>(...)`."""
    try:
        tree = ast.parse(python_file.read_text(encoding="utf-8"), filename=str(python_file))
    except (OSError, UnicodeError, SyntaxError):
        return False
    return any(
        isinstance(stmt, ast.FunctionDef) and stmt.name == function_name for stmt in tree.body
    )
