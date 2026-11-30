# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Jinja2 template rendering and section-joining helpers for agent prompts and reports."""

from collections.abc import Iterable, Mapping
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined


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
    environment = Environment(
        loader=FileSystemLoader(path.parent),
        undefined=StrictUndefined,
        autoescape=False,
        keep_trailing_newline=True,
    )
    return environment.get_template(path.name).render(context or {})


def merge_prompts(prompts: Iterable[str]) -> str:
    """Join non-empty rendered prompt blocks with `\n\n`, trimming surrounding whitespace.

    Called by workflow role agents when combining shared guidelines with step-specific instructions.
    """
    return "\n\n".join(prompt.strip() for prompt in prompts if prompt.strip())
