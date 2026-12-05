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
    workflow inside `<output_dir>/<session>/`. When `meta:<meta_workflow_dir>` seeds a new
    session from an existing evolved workflow package, copies that package into the new session's
    `revisions/v0/` snapshot and records the self-contained `meta_<base>` spec in `workflow.json`.
    """
    from forersi.rsi_workflows.meta.workflow import MetaWorkflowMixin
    from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

    canonical = canonicalize_workflow_spec(config.workflow.workflow_name)
    seed_target = resolve_meta_seed_package(canonical) if not resume else None
    if seed_target is not None:
        base_meta_spec, seed_pkg_dir, seeded_from = seed_target
        canonical = canonicalize_workflow_spec(base_meta_spec)
    config.workflow.workflow_name = canonical
    runner = WorkflowRunner(
        workflow_class=load_workflow_class(canonical),
        workflow_config=config.workflow,
        session_name=config.session,
        output_dir=config.output_dir,
        cache_dir=config.cache_dir,
        resume=resume,
        standby=standby,
        workflow_spec=canonical,
    )
    if seed_target is not None and isinstance(runner.workflow, MetaWorkflowMixin):
        _, seed_pkg_dir, seeded_from = seed_target
        seeded_manifest = runner.workflow.meta_store.seed_from_package(
            seed_pkg_dir, seeded_from=seeded_from
        )
        runner.workflow.mount_evolved_package(seeded_manifest)
    return runner


def canonicalize_workflow_spec(workflow_spec: str) -> str:
    """Normalize `meta:<spec>` / `meta-<name>` aliases and resolve workflow directory or `.py` paths."""
    spec = workflow_spec.strip()
    if spec.startswith("meta:"):
        inner = spec[5:].strip()
        if not inner:
            raise ValueError(
                "Workflow 'meta:' prefix requires a target workflow name, directory, or module:ClassName."
            )
        canonical_inner = canonicalize_workflow_spec(inner)
        if canonical_inner in BUILTIN_WORKFLOWS and not canonical_inner.startswith("meta_"):
            return f"meta_{canonical_inner}"
        if canonical_inner.startswith(("meta_", "meta:")):
            return canonical_inner
        return f"meta:{canonical_inner}"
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
    # Stage 1: Resolve `meta:<spec>`, `<file.py>:ClassName`, `module:ClassName`, built-in, `meta_<base>`, or plugin.
    if spec.startswith("meta:"):
        from forersi.rsi_workflows.default.workflow import DefaultWorkflow
        from forersi.rsi_workflows.meta.workflow import build_meta_workflow_class

        seed_target = resolve_meta_seed_package(spec)
        if seed_target is not None:
            base_meta_spec, seed_pkg_dir, _ = seed_target
            meta_cls = load_workflow_class(base_meta_spec)
            base_cls = getattr(meta_cls, "base_workflow_cls", DefaultWorkflow)
            _, _, seed_class_name = spec[5:].rpartition(":")
            from forersi.workflow_runtimes.meta_workflow_store import (
                load_workflow_class_from_file,
            )

            seed_cls = load_workflow_class_from_file(
                seed_pkg_dir / "workflow.py", seed_class_name
            )
            if not issubclass(seed_cls, base_cls):
                raise ValueError(
                    f"Evolved workflow {seed_pkg_dir / 'workflow.py'} must subclass {base_cls.__name__}."
                )
            target = meta_cls
        else:
            base_cls = load_workflow_class(spec[5:])
            if not issubclass(base_cls, DefaultWorkflow):
                raise ValueError(
                    f"Meta-workflow {workflow_spec!r} requires a DefaultWorkflow-compatible base class."
                )
            if base_cls.__module__.startswith("forersi_dynamic_"):
                raise ValueError(
                    f"Meta-workflow {workflow_spec!r} requires an importable Python package/module "
                    "(`meta:package.module:ClassName`) or a `meta_workflow` directory."
                )
            target = build_meta_workflow_class(base_cls)
    elif ":" in spec:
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
        plugins = {item.name: item for item in entry_points(group=WORKFLOW_ENTRY_POINT_GROUP)}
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
    """Return sorted names of built-in workflows and installed `forersi.workflows` entry points."""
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


def resolve_meta_seed_package(canonical_spec: str) -> tuple[str, Path, str] | None:
    """Resolve `meta:<path/to/workflow.py:ClassName>` inside a `meta_workflow` store to `(base_meta_spec, pkg_dir, label)`."""
    if not canonical_spec.startswith("meta:"):
        return None
    inner = canonical_spec[5:]
    module_or_path, sep, _ = inner.rpartition(":")
    if not sep or not module_or_path.endswith(".py"):
        return None
    wf_file = Path(module_or_path).expanduser().resolve()
    from forersi.workflow_runtimes.meta_workflow_store import read_enclosing_manifest

    manifest = read_enclosing_manifest(wf_file.parent)
    if manifest is None:
        return None
    base_name = manifest.base_workflow_name
    plugins = {item.name for item in entry_points(group=WORKFLOW_ENTRY_POINT_GROUP)}
    if base_name in BUILTIN_WORKFLOWS or base_name in plugins:
        base_meta_spec = f"meta_{base_name}"
    else:
        base_meta_spec = f"meta:{manifest.base_import_module}:{manifest.base_class_name}"
    meta_root = (
        wf_file.parent.parent.parent
        if wf_file.parent.parent.name == "revisions"
        else wf_file.parent.parent
    )
    sess_name = meta_root.parent.name or meta_root.name
    rev_tag = f"v{manifest.revision}" if manifest.revision >= 1 else "v0"
    return (base_meta_spec, wf_file.parent, f"{sess_name} ({rev_tag})")
