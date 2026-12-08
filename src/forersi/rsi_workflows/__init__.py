# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Discover, validate, and instantiate built-in, plugin, directory, and file RSI workflows.

`cli/validation.py` and `sessions/host.py` resolve `--workflow` values through
`load_workflow_class()` before allocating terminal or session resources, then call
`create_workflow_runner()` inside the detached workflow host process. Any workflow directory
containing `workflow.py` (with optional sibling `.py` modules, `prompts/`, and `knowledge_base/`)
loads directly without wrapper manifests.
"""

from __future__ import annotations

import importlib.util
import inspect
import itertools
import re
import sys
import types
from importlib.machinery import ModuleSpec
from importlib.metadata import entry_points
from pathlib import Path
from pkgutil import resolve_name
from typing import TYPE_CHECKING

from forersi.config import Config
from forersi.utils.paths import resolve_project_path
from forersi.workflow_runtimes.knowledge_base import KNOWLEDGE_BASE_DIR_NAME

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow
    from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

WORKFLOW_ENTRY_POINT_GROUP = "forersi.workflows"
DYNAMIC_MODULE_SEQ = itertools.count(1)
SLUG_CLEAN_RE = re.compile(r"[^A-Za-z0-9_]+")

BUILTIN_WORKFLOWS = {
    "default": "forersi.rsi_workflows.default.workflow:DefaultWorkflow",
    "inference": "forersi.rsi_workflows.inference.workflow:InferenceWorkflow",
    "meta-default": "forersi.rsi_workflows.meta_default.workflow:DefaultMetaWorkflow",
}
BUILTIN_STANDBY_SUPPORT = {
    "default": True,
    "inference": True,
    "meta-default": True,
}


def create_workflow_runner(
    config: Config,
    *,
    resume: bool = False,
    standby: bool = False,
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
    )


def canonicalize_workflow_spec(workflow_spec: str) -> str:
    """Normalize built-in names, workflow directories, `.py` files, and `module:ClassName` specs."""
    spec = workflow_spec.strip()
    if spec in BUILTIN_WORKFLOWS:
        return spec

    module_or_path, sep, class_name = spec.rpartition(":")
    has_class_suffix = bool(
        sep
        and "/" not in class_name
        and "\\" not in class_name
        and not (len(module_or_path) == 1 and module_or_path.isalpha())
    )
    raw_path = module_or_path if has_class_suffix else spec
    explicit_class = class_name if has_class_suffix else ""
    looks_like_path = (
        raw_path.endswith(".py")
        or "/" in raw_path
        or "\\" in raw_path
        or raw_path.startswith((".", "~"))
    )
    candidate = Path(raw_path).expanduser()
    if looks_like_path or (candidate.is_dir() and (candidate / "workflow.py").is_file()):
        resolved_file = resolve_workflow_source_file(candidate, original_spec=workflow_spec)
        if explicit_class:
            return f"{resolved_file}:{explicit_class}"
        return str(resolved_file)
    return spec


def validate_workflow_spec(workflow_spec: str) -> None:
    """Verify `workflow_spec` names a built-in, plugin, directory, `.py`, or `module:ClassName` workflow.

    Called by `cli/validation.py` and `sessions/host.py` on the foreground launcher so built-in
    workflows succeed without importing full workflow and MCP runtime dependencies twice.
    """
    spec = canonicalize_workflow_spec(workflow_spec)
    if spec in BUILTIN_WORKFLOWS:
        return
    load_workflow_class(spec)


def workflow_supports_standby(workflow_spec: str) -> bool:
    """Return `supports_standby` for `workflow_spec` without importing built-in workflow modules."""
    spec = canonicalize_workflow_spec(workflow_spec)
    if spec in BUILTIN_STANDBY_SUPPORT:
        return BUILTIN_STANDBY_SUPPORT[spec]
    return load_workflow_class(spec).supports_standby


def workflow_requires_agent_runtime(workflow_spec: str) -> bool:
    """Return True when `workflow_spec` registers at least one native CLI agent role."""
    spec = canonicalize_workflow_spec(workflow_spec)
    if spec in BUILTIN_WORKFLOWS:
        return True
    return bool(load_workflow_class(spec).agent_roles)


def validate_saved_workflow_session(workflow_spec: str, session_directory: Path) -> None:
    """Validate persisted stores for `session_directory` using `workflow_spec`'s workflow class."""
    load_workflow_class(workflow_spec).validate_saved_session(session_directory)


def load_workflow_class(workflow_spec: str) -> type[BaseWorkflow]:
    """Resolve `workflow_spec` by built-in name, directory, `.py` file, `module:ClassName`, or plugin.

    Resolution order:
        workflow dir / `.py`    --> `canonicalize_workflow_spec` -> `load_workflow_class_from_file`
        `<file.py>:ClassName`   --> `load_workflow_class_from_file`
        `module:ClassName`      --> add cwd & project root to `sys.path` --> `pkgutil.resolve_name`
        built-in name           --> `BUILTIN_WORKFLOWS[spec]`            --> `pkgutil.resolve_name`
        plugin name             --> `entry_points(group="forersi.workflows")` --> `plugin.load()`
            --> verify concrete `BaseWorkflow` subclass with non-empty `workflow_name`
    """
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow

    spec = canonicalize_workflow_spec(workflow_spec)
    target: object
    module_or_path, sep, class_name = spec.rpartition(":")
    has_class_suffix = bool(
        sep
        and "/" not in class_name
        and "\\" not in class_name
        and not (len(module_or_path) == 1 and module_or_path.isalpha())
    )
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
    elif spec in BUILTIN_WORKFLOWS:
        target = resolve_name(BUILTIN_WORKFLOWS[spec])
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
    slug = SLUG_CLEAN_RE.sub("_", package_dir.name).strip("_") or "custom"
    seq = next(DYNAMIC_MODULE_SEQ)
    pkg_name = f"forersi_workflow_pkg_{slug}_{seq}"
    mod_name = f"{pkg_name}.{resolved_file.stem}"

    ensure_project_import_paths()
    init_py = package_dir / "__init__.py"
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
            for key in [k for k in sys.modules if k == pkg_name or k.startswith(f"{pkg_name}.")]:
                sys.modules.pop(key, None)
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
        sys.modules.pop(pkg_name, None)
        raise ValueError(f"Cannot load Python module from {resolved_file}.")
    module = importlib.util.module_from_spec(file_spec)
    module.__package__ = pkg_name
    sys.modules[mod_name] = module
    try:
        file_spec.loader.exec_module(module)
    except Exception as error:
        for key in [k for k in sys.modules if k == pkg_name or k.startswith(f"{pkg_name}.")]:
            sys.modules.pop(key, None)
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

    if resolved_file.name == "workflow.py":
        bind_directory_workflow_assets(target, package_dir)
    return target


def bind_directory_workflow_assets(
    workflow_cls: type[BaseWorkflow],
    package_dir: Path,
) -> None:
    """Attach `<package_dir>/prompts` and `<package_dir>/knowledge_base` onto `workflow_cls`."""
    workflow_cls.workflow_package_dir = package_dir  # type: ignore[attr-defined]
    prompts_dir = (package_dir / "prompts").resolve()
    if prompts_dir.is_dir():
        inherited_prompts = tuple(
            Path(p).resolve() for p in getattr(workflow_cls, "prompts_dirs", ())
        )
        if prompts_dir not in inherited_prompts:
            workflow_cls.prompts_dirs = (prompts_dir, *inherited_prompts)  # type: ignore[attr-defined]

    kb_dir = (package_dir / KNOWLEDGE_BASE_DIR_NAME).resolve()
    if kb_dir.is_dir():
        inherited_kb = tuple(
            Path(p).resolve() for p in getattr(workflow_cls, "knowledge_base_dirs", ())
        )
        if kb_dir not in inherited_kb:
            workflow_cls.knowledge_base_dirs = (kb_dir, *inherited_kb)  # type: ignore[attr-defined]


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
    return sorted({*BUILTIN_WORKFLOWS, *plugins})


def ensure_project_import_paths() -> None:
    """Ensure cwd and the ForeRSI checkout root are importable for `module:ClassName` specs."""
    for raw_path in (str(Path.cwd()), str(resolve_project_path(Path(".")))):
        if raw_path not in sys.path:
            sys.path.insert(0, raw_path)
