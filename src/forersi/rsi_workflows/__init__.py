# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Discover, validate, and instantiate built-in, plugin, and local RSI workflows.

`cli/validation.py` and `sessions/host.py` resolve `--workflow` values through
`load_workflow_class()` before allocating terminal or session resources, then call
`create_workflow_runner()` inside the detached workflow host process.
"""

from __future__ import annotations

import inspect
import re
import sys
from importlib.metadata import entry_points
from pathlib import Path
from pkgutil import resolve_name
from typing import TYPE_CHECKING

from forersi.config import Config
from forersi.utils.paths import resolve_project_path

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow
    from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

WORKFLOW_ENTRY_POINT_GROUP = "forersi.workflows"
LEGACY_WORKFLOW_ENTRY_POINT_GROUP = "fore_rsi.workflows"
META_ALIAS_RE = re.compile(r"^meta-([A-Za-z0-9_-]+)$")

BUILTIN_WORKFLOWS = {
    "default": "forersi.rsi_workflows.default.workflow:DefaultWorkflow",
    "inference": "forersi.rsi_workflows.inference.workflow:InferenceWorkflow",
    "meta_default": "forersi.rsi_workflows.meta.workflow:MetaDefaultWorkflow",
    "meta_inference": "forersi.rsi_workflows.meta.workflow:MetaInferenceWorkflow",
}
BUILTIN_STANDBY_SUPPORT = {
    "default": True,
    "inference": True,
    "meta_default": True,
    "meta_inference": True,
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
    """Normalize `meta-<name>` aliases and resolve workflow directory or `.py` file paths."""
    spec = workflow_spec.strip()
    module_or_path, sep, class_name = spec.rpartition(":")
    has_class_suffix = bool(
        sep
        and "/" not in class_name
        and "\\" not in class_name
        and not (len(module_or_path) == 1 and module_or_path.isalpha())
    )
    if has_class_suffix:
        if module_or_path.endswith(".py"):
            resolved = Path(module_or_path).expanduser().resolve()
            return f"{resolved}:{class_name}"
        if module_or_path == "fore_rsi" or module_or_path.startswith("fore_rsi."):
            remapped = "forersi" + module_or_path.removeprefix("fore_rsi")
            return f"{remapped}:{class_name}"
        return spec
    if spec in BUILTIN_WORKFLOWS:
        return spec
    looks_like_path = (
        spec.endswith(".py")
        or "/" in spec
        or "\\" in spec
        or spec.startswith((".", "~"))
    )
    candidate = Path(spec).expanduser()
    if looks_like_path or (
        candidate.is_dir()
        and ((candidate / "manifest.json").is_file() or (candidate / "workflow.py").is_file())
    ):
        from forersi.workflow_runtimes.meta_workflow_store import (
            resolve_workflow_path_spec,
        )

        resolved_spec = resolve_workflow_path_spec(spec)
        if resolved_spec is not None:
            return resolved_spec
    if match := META_ALIAS_RE.fullmatch(spec):
        return f"meta_{match[1].replace('-', '_')}"
    return spec


def validate_workflow_spec(workflow_spec: str) -> None:
    """Verify `workflow_spec` names a built-in, plugin, `module:ClassName`, or `file.py:ClassName` workflow.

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


def validate_saved_workflow_session(workflow_spec: str, session_directory: Path) -> None:
    """Validate persisted stores for `session_directory` using `workflow_spec`'s workflow class."""
    load_workflow_class(workflow_spec).validate_saved_session(session_directory)


def load_workflow_class(workflow_spec: str) -> type[BaseWorkflow]:
    """Resolve `workflow_spec` by name, directory, `module:ClassName`, or `file.py:ClassName`.

    Resolution order:
        workflow dir / `.py`  --> `canonicalize_workflow_spec` -> `<file.py>:ClassName`
        `<file.py>:ClassName` --> `load_workflow_class_from_file`
        `module:ClassName`    --> add cwd & project root to `sys.path` --> `pkgutil.resolve_name`
        built-in name         --> `BUILTIN_WORKFLOWS[spec]`            --> `pkgutil.resolve_name`
        `meta_<base>`         --> wrap `load_workflow_class(<base>)` via `build_meta_workflow_class`
        plugin name           --> `entry_points(group="forersi.workflows")` --> `plugin.load()`
            --> verify concrete `BaseWorkflow` subclass with non-empty `workflow_name`
    """
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow

    spec = canonicalize_workflow_spec(workflow_spec)
    target: object
    # Stage 1: Resolve `<file.py>:ClassName`, `module:ClassName`, built-in alias, `meta_<base>`, or plugin.
    if ":" in spec:
        module_or_path, _, class_name = spec.rpartition(":")
        if module_or_path.endswith(".py"):
            from forersi.workflow_runtimes.meta_workflow_store import (
                load_workflow_class_from_file,
            )

            target = load_workflow_class_from_file(Path(module_or_path), class_name)
        else:
            ensure_project_import_paths()
            try:
                target = resolve_name(spec)
            except (ImportError, AttributeError, ValueError) as error:
                raise ValueError(f"Cannot load workflow {workflow_spec!r}: {error}") from error
    elif spec in BUILTIN_WORKFLOWS:
        target = resolve_name(BUILTIN_WORKFLOWS[spec])
    else:
        plugins = {
            item.name: item
            for group in (LEGACY_WORKFLOW_ENTRY_POINT_GROUP, WORKFLOW_ENTRY_POINT_GROUP)
            for item in entry_points(group=group)
        }
        plugin = plugins.get(spec)
        if plugin is not None:
            target = plugin.load()
        elif spec.startswith("meta_") and len(spec) > 5:
            from forersi.rsi_workflows.default.workflow import DefaultWorkflow
            from forersi.rsi_workflows.meta.workflow import build_meta_workflow_class

            base_cls = load_workflow_class(spec.removeprefix("meta_"))
            if not issubclass(base_cls, DefaultWorkflow):
                raise ValueError(
                    f"Meta-workflow {workflow_spec!r} requires a DefaultWorkflow-compatible base class."
                )
            target = build_meta_workflow_class(base_cls)
        else:
            available = ", ".join(available_workflow_names())
            raise ValueError(
                f"Unknown workflow {workflow_spec!r}. "
                f"Available workflows: {available} (or pass a meta_workflow directory, path/workflow.py, or module:ClassName)."
            )

    # Stage 2: Enforce concrete `BaseWorkflow` subclass and required `workflow_name` identifier.
    if not isinstance(target, type) or not issubclass(target, BaseWorkflow) or inspect.isabstract(target):
        raise ValueError(f"Workflow {workflow_spec!r} must resolve to a concrete BaseWorkflow subclass.")
    declared_name = getattr(target, "workflow_name", None)
    if not isinstance(declared_name, str) or not declared_name.strip():
        raise ValueError(f"Workflow class {target.__qualname__} must define a non-empty 'workflow_name'.")
    return target


def available_workflow_names() -> list[str]:
    """Return sorted names of built-in workflows and installed workflow entry points."""
    discovered = set(BUILTIN_WORKFLOWS)
    for group in (LEGACY_WORKFLOW_ENTRY_POINT_GROUP, WORKFLOW_ENTRY_POINT_GROUP):
        for item in entry_points(group=group):
            discovered.add(item.name)
    return sorted(discovered)


def ensure_project_import_paths() -> None:
    """Prepend the working directory and repository root to `sys.path` for local `module:ClassName` specs."""
    for directory in (Path.cwd().resolve(), resolve_project_path(Path("."))):
        entry = str(directory)
        if entry not in sys.path:
            sys.path.insert(0, entry)
