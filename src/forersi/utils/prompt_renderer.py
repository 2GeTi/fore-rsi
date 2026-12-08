# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Jinja2 template rendering and section-joining helpers for agent prompts and reports."""

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path


def render_prompt(
    template_path: str | Path,
    context: Mapping[str, object] | None = None,
) -> str:
    """Render Jinja2 template `template_path` as plain text with `StrictUndefined` checking.

    Called by workflow role agents (Coordinator, Explorer, Checker, Experimenter, Watchdog) and
    `reporting.task_report.write_task_report`. Resolves `{% include %}` and `{% extends %}`
    relative to `template_path`'s parent directory, disables HTML autoescaping for Markdown/code
    prompts, and raises `jinja2.UndefinedError` immediately if any template variable is missing.
    """
    path = Path(template_path)
    return render_prompt_from_dirs(path.name, (path.parent,), context)


def build_prompt_environment(search_dirs: Sequence[str | Path]):
    """Build a `StrictUndefined` Jinja2 `Environment` mounting `task_workflows` and `rsi_workflows`."""
    from jinja2 import (
        ChoiceLoader,
        Environment,
        FileSystemLoader,
        PrefixLoader,
        StrictUndefined,
    )

    paths = [Path(directory).resolve() for directory in search_dirs if Path(directory).is_dir()]
    forersi_root = Path(__file__).resolve().parents[1]
    task_workflows_root = (forersi_root / "task_workflows").resolve()
    rsi_workflows_root = (forersi_root / "rsi_workflows").resolve()

    prefixed: dict[str, FileSystemLoader] = {}
    for path in paths:
        if not path.parent.name:
            continue
        if path.is_relative_to(rsi_workflows_root):
            slug = path.parent.name.replace("_", "-")
            prefixed[f"rsi-{slug}"] = FileSystemLoader(path)
            prefixed[f"rsi_{path.parent.name}"] = FileSystemLoader(path)
        else:
            prefixed[path.parent.name] = FileSystemLoader(path)

    if task_workflows_root.is_dir():
        for pkg_dir in sorted(task_workflows_root.iterdir()):
            builtin_prompts = pkg_dir / "prompts"
            if pkg_dir.is_dir() and builtin_prompts.is_dir():
                loader = FileSystemLoader(builtin_prompts)
                prefixed[pkg_dir.name] = loader
                prefixed[pkg_dir.name.replace("_", "-")] = loader
    if rsi_workflows_root.is_dir():
        for pkg_dir in sorted(rsi_workflows_root.iterdir()):
            builtin_prompts = pkg_dir / "prompts"
            if pkg_dir.is_dir() and builtin_prompts.is_dir():
                loader = FileSystemLoader(builtin_prompts)
                slug = pkg_dir.name.replace("_", "-")
                prefixed[f"rsi-{slug}"] = loader
                prefixed[f"rsi_{pkg_dir.name}"] = loader
    return Environment(
        loader=ChoiceLoader([FileSystemLoader(paths), PrefixLoader(prefixed)]),
        undefined=StrictUndefined,
        autoescape=False,
        keep_trailing_newline=True,
    )


def render_prompt_from_dirs(
    template_name: str,
    search_dirs: Sequence[str | Path],
    context: Mapping[str, object] | None = None,
) -> str:
    """Render `template_name` from `search_dirs` with `<workflow>/...` base-template inheritance.

    Called by `DefaultWorkflow.render_role_prompt`, `DefaultRsiWorkflow.render_role_prompt`, and
    `render_prompt`. Searches `search_dirs` in priority order and mounts built-in task workflows
    under `<name>/...` (`default/...`, `inference/...`) and built-in RSI workflows under
    `rsi-<name>/...` (`rsi-default/...`).
    """
    environment = build_prompt_environment(search_dirs)
    return environment.get_template(template_name).render(context or {})


def merge_prompts(prompts: Iterable[str]) -> str:
    """Join non-empty rendered prompt blocks with `\n\n`, trimming surrounding whitespace.

    Called by workflow role agents when combining shared guidelines with step-specific instructions.
    """
    return "\n\n".join(prompt.strip() for prompt in prompts if prompt.strip())
