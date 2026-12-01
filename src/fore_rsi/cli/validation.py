# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Validate CLI subcommand and option combinations before session execution."""

import sys
from collections.abc import Sequence
from pathlib import Path

from fore_rsi.config import Config

NEW_SESSION_ONLY_OPTIONS = frozenset({
    "--workflow",
    "--task",
    "--harness",
})

RESUME_OVERRIDE_OPTIONS = frozenset({
    "--cache-dir",
    "--model",
    "--effort",
    "--max-attempts",
    "--max-rounds-without-progress",
})

RUN_ONLY_OPTIONS = NEW_SESSION_ONLY_OPTIONS | RESUME_OVERRIDE_OPTIONS

__all__ = [
    "NEW_SESSION_ONLY_OPTIONS",
    "RESUME_OVERRIDE_OPTIONS",
    "RUN_ONLY_OPTIONS",
    "supplied_option_names",
    "validate_config",
]


def validate_config(config: Config, arguments: Sequence[str]) -> None:
    """Validate cross-option constraints on `config`, exiting with status 2 on usage errors.

    Called by `fore_rsi.cli.parser.parse_args`. Infers `session_action = "run"` whenever
    startup-only flags (`--task`, `--workflow`, `--harness`, etc.) are supplied without an
    explicit subcommand so those flags never silently open an already-existing saved session.
    """
    supplied_options = supplied_option_names(arguments)
    run_options = supplied_options & RUN_ONLY_OPTIONS
    new_only_options = supplied_options & NEW_SESSION_ONLY_OPTIONS

    # Stage 1: check subcommand vs flag compatibility and session name syntax.
    if config.session_action is None and run_options:
        config.session_action = "run"
    if config.session_action == "resume" and new_only_options:
        options_list = ", ".join(sorted(new_only_options))
        print(f"fore-rsi: resume does not accept {options_list}.", file=sys.stderr)
        raise SystemExit(2)
    if config.session_action not in (None, "run", "resume") and run_options:
        options_list = ", ".join(sorted(run_options))
        print(f"fore-rsi: {config.session_action} does not accept {options_list}.", file=sys.stderr)
        raise SystemExit(2)

    if config.session_action == "list" and config.session is not None:
        print("fore-rsi: list does not accept --session.", file=sys.stderr)
        raise SystemExit(2)

    if config.session_action in {"stop", "delete"} and config.session is None:
        print(f"fore-rsi: {config.session_action} requires --session NAME.", file=sys.stderr)
        raise SystemExit(2)

    if config.session is not None and (
        config.session in {"", ".", ".."} or Path(config.session).name != config.session
    ):
        print("fore-rsi: --session must be a single directory name.", file=sys.stderr)
        raise SystemExit(2)

    # Stage 2: verify task file existence and pluggable workflow / harness names early.
    if config.workflow.task is not None:
        config.workflow.task = config.workflow.task.expanduser()
        if not config.workflow.task.is_file():
            print(f"fore-rsi: Task file not found: {config.workflow.task}", file=sys.stderr)
            raise SystemExit(2)

    if "--workflow" in supplied_options:
        from fore_rsi.rsi_workflows import load_workflow_class

        try:
            load_workflow_class(config.workflow.workflow_name)
        except ValueError as error:
            print(f"fore-rsi: {error}", file=sys.stderr)
            raise SystemExit(2) from None

    if config.workflow.harness is not None:
        from fore_rsi.agent_runtimes import get_agent_runtime_class

        try:
            get_agent_runtime_class(config.workflow.harness)
        except ValueError as error:
            print(f"fore-rsi: {error}", file=sys.stderr)
            raise SystemExit(2) from None


def supplied_option_names(arguments: Sequence[str]) -> set[str]:
    """Return normalized `--flag` names supplied in `arguments` before `--`."""
    names: set[str] = set()
    for argument in arguments:
        if argument == "--":
            break
        if argument.startswith("-"):
            names.add(argument.partition("=")[0].replace("_", "-"))
    return names
