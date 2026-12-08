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


def render_prompt_from_dirs(
    template_name: str,
    search_dirs: Sequence[str | Path],
    context: Mapping[str, object] | None = None,
) -> str:
    """Render `template_name` from `search_dirs` with `<workflow>/...` base-template inheritance.

    Called by `DefaultWorkflow.render_role_prompt` (and `render_prompt`). Searches `search_dirs`
    in priority order and mounts each `<workflow>/prompts` directory under its parent package
    prefix (such as `default/...`), allowing domain workflows like `InferenceWorkflow` to write
    `{% extends "default/<role>/<step>.j2" %}` and override only domain-specific `{% block %}`s.
    """
    from jinja2 import (
        ChoiceLoader,
        Environment,
        FileSystemLoader,
        PrefixLoader,
        StrictUndefined,
    )

    paths = [Path(directory).resolve() for directory in search_dirs]
    prefixed = {
        path.parent.name: FileSystemLoader(path)
        for path in paths
        if path.parent.name
    }
    builtin_workflows_root = Path(__file__).resolve().parents[1] / "rsi_workflows"
    if builtin_workflows_root.is_dir():
        for pkg_dir in sorted(builtin_workflows_root.iterdir()):
            builtin_prompts = pkg_dir / "prompts"
            if pkg_dir.is_dir() and builtin_prompts.is_dir():
                loader = FileSystemLoader(builtin_prompts)
                prefixed[pkg_dir.name] = loader
                prefixed[pkg_dir.name.replace("_", "-")] = loader
    environment = Environment(
        loader=ChoiceLoader([FileSystemLoader(paths), PrefixLoader(prefixed)]),
        undefined=StrictUndefined,
        autoescape=False,
        keep_trailing_newline=True,
    )
    return environment.get_template(template_name).render(context or {})


def merge_prompts(prompts: Iterable[str]) -> str:
    """Join non-empty rendered prompt blocks with `\n\n`, trimming surrounding whitespace.

    Called by workflow role agents when combining shared guidelines with step-specific instructions.
    """
    return "\n\n".join(prompt.strip() for prompt in prompts if prompt.strip())
