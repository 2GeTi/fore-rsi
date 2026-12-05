# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Discover, validate, and instantiate built-in, plugin, and local RSI workflows.

`cli/validation.py` and `sessions/host.py` resolve `--workflow` values through
`load_workflow_class()` before allocating terminal or session resources, then call
`create_workflow_runner()` inside the detached workflow host process.
"""

from __future__ import annotations

import inspect
import sys
from importlib.metadata import entry_points
from pathlib import Path
from pkgutil import resolve_name
from typing import TYPE_CHECKING

from fore_rsi.config import Config
from fore_rsi.utils.paths import resolve_project_path

if TYPE_CHECKING:
    from fore_rsi.workflow_runtimes.base_workflow import BaseWorkflow
    from fore_rsi.workflow_runtimes.workflow_runner import WorkflowRunner

WORKFLOW_ENTRY_POINT_GROUP = "fore_rsi.workflows"

BUILTIN_WORKFLOWS = {
    "default": "fore_rsi.rsi_workflows.default.workflow:DefaultWorkflow",
    "inference": "fore_rsi.rsi_workflows.inference.workflow:InferenceWorkflow",
}
BUILTIN_STANDBY_SUPPORT = {
    "default": True,
    "inference": True,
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
    from fore_rsi.workflow_runtimes.workflow_runner import WorkflowRunner

    return WorkflowRunner(
        workflow_class=load_workflow_class(config.workflow.workflow_name),
        workflow_config=config.workflow,
        session_name=config.session,
        output_dir=config.output_dir,
        cache_dir=config.cache_dir,
        resume=resume,
        standby=standby,
        workflow_spec=config.workflow.workflow_name,
    )


def validate_workflow_spec(workflow_spec: str) -> None:
    """Verify `workflow_spec` names a built-in, plugin, or `module:ClassName` workflow.

    Called by `cli/validation.py` and `sessions/host.py` on the foreground launcher so built-in
    workflows succeed without importing full workflow and MCP runtime dependencies twice.
    """
    if workflow_spec in BUILTIN_WORKFLOWS:
        return
    load_workflow_class(workflow_spec)


def workflow_supports_standby(workflow_spec: str) -> bool:
    """Return `supports_standby` for `workflow_spec` without importing built-in workflow modules."""
    if workflow_spec in BUILTIN_STANDBY_SUPPORT:
        return BUILTIN_STANDBY_SUPPORT[workflow_spec]
    return load_workflow_class(workflow_spec).supports_standby


def validate_saved_workflow_session(workflow_spec: str, session_directory: Path) -> None:
    """Validate persisted stores for `session_directory` using `workflow_spec`'s workflow class."""
    load_workflow_class(workflow_spec).validate_saved_session(session_directory)


def load_workflow_class(workflow_spec: str) -> type[BaseWorkflow]:
    """Resolve `workflow_spec` by registered name or `module:ClassName` and verify `BaseWorkflow` contracts.

    Called by `validate_workflow_spec` for custom/plugin targets and by `create_workflow_runner`
    inside the detached host so invalid workflow specs fail before creating session state.

    Resolution order:
        `module:ClassName` --> add cwd & project root to `sys.path` --> `pkgutil.resolve_name`
        built-in name      --> `BUILTIN_WORKFLOWS[workflow_spec]`   --> `pkgutil.resolve_name`
        plugin name        --> `entry_points(group="fore_rsi.workflows")` --> `plugin.load()`
            --> verify concrete `BaseWorkflow` subclass with non-empty `workflow_name`
    """
    from fore_rsi.workflow_runtimes.base_workflow import BaseWorkflow

    target: object
    # Stage 1: Resolve explicit `module:ClassName`, built-in alias, or installed entry point.
    if ":" in workflow_spec:
        ensure_project_import_paths()
        try:
            target = resolve_name(workflow_spec)
        except (ImportError, AttributeError, ValueError) as error:
            raise ValueError(f"Cannot load workflow {workflow_spec!r}: {error}") from error
    elif workflow_spec in BUILTIN_WORKFLOWS:
        target = resolve_name(BUILTIN_WORKFLOWS[workflow_spec])
    else:
        plugins = {item.name: item for item in entry_points(group=WORKFLOW_ENTRY_POINT_GROUP)}
        plugin = plugins.get(workflow_spec)
        if plugin is None:
            available = ", ".join(available_workflow_names())
            raise ValueError(
                f"Unknown workflow {workflow_spec!r}. "
                f"Available workflows: {available} (or pass module:ClassName)."
            )
        target = plugin.load()

    # Stage 2: Enforce concrete `BaseWorkflow` subclass and required `workflow_name` identifier.
    if not isinstance(target, type) or not issubclass(target, BaseWorkflow) or inspect.isabstract(target):
        raise ValueError(f"Workflow {workflow_spec!r} must resolve to a concrete BaseWorkflow subclass.")
    declared_name = getattr(target, "workflow_name", None)
    if not isinstance(declared_name, str) or not declared_name.strip():
        raise ValueError(f"Workflow class {target.__qualname__} must define a non-empty 'workflow_name'.")
    return target


def available_workflow_names() -> list[str]:
    """Return sorted names of built-in workflows and installed `fore_rsi.workflows` entry points."""
    discovered = set(BUILTIN_WORKFLOWS)
    for item in entry_points(group=WORKFLOW_ENTRY_POINT_GROUP):
        discovered.add(item.name)
    return sorted(discovered)


def ensure_project_import_paths() -> None:
    """Prepend the working directory and repository root to `sys.path` for local `module:ClassName` specs."""
    for directory in (Path.cwd().resolve(), resolve_project_path(Path("."))):
        entry = str(directory)
        if entry not in sys.path:
            sys.path.insert(0, entry)
