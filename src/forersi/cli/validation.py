# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Validate CLI subcommand and option combinations before session execution."""

import sys
from collections.abc import Sequence
from pathlib import Path

from forersi.config import Config

NEW_SESSION_ONLY_OPTIONS = frozenset(
    {
        "--task",
        "--harness",
        "--reference",
    }
)

RESUME_OVERRIDE_OPTIONS = frozenset(
    {
        "--workflow",
        "--cache-dir",
        "--model",
        "--effort",
        "--max-attempts",
        "--max-rounds-without-progress",
        "--elastic-slots",
        "--no-elastic-slots",
        "--auto-resume-on-quota-reset",
        "--no-auto-resume-on-quota-reset",
    }
)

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

    Called by `forersi.cli.parser.parse_args`. Preserves `session_action = None` when the
    positional command is omitted so `main` can reopen an existing session when re-running its
    matching launch command while rejecting conflicting `--workflow` / `--task` / `--harness` flags.
    """
    supplied_options = supplied_option_names(arguments)
    run_options = supplied_options & RUN_ONLY_OPTIONS
    new_only_options = supplied_options & NEW_SESSION_ONLY_OPTIONS

    # Stage 1: check subcommand vs flag compatibility and session name syntax.
    if config.session_action == "resume" and new_only_options:
        options_list = ", ".join(sorted(new_only_options))
        print(f"forersi: resume does not accept {options_list}.", file=sys.stderr)
        raise SystemExit(2)
    if config.session_action not in (None, "run", "resume") and (
        (run_options - {"--cache-dir"} if config.session_action == "import" else run_options)
        or "--detach" in supplied_options
    ):
        allowed_extra = {"--cache-dir"} if config.session_action == "import" else set()
        rejected = sorted((run_options - allowed_extra) | ({"--detach"} & supplied_options))
        options_list = ", ".join(rejected)
        print(f"forersi: {config.session_action} does not accept {options_list}.", file=sys.stderr)
        raise SystemExit(2)
    if "--archive" in supplied_options and config.session_action not in {"export", "import"}:
        print("forersi: --archive is only valid with 'export' or 'import'.", file=sys.stderr)
        raise SystemExit(2)

    if config.session_action == "list" and config.session is not None:
        print("forersi: list does not accept --session.", file=sys.stderr)
        raise SystemExit(2)

    if config.session_action in {"stop", "delete", "export"} and config.session is None:
        print(f"forersi: {config.session_action} requires --session NAME.", file=sys.stderr)
        raise SystemExit(2)
    if config.session_action == "import" and config.archive is None:
        print("forersi: import requires --archive PATH.", file=sys.stderr)
        raise SystemExit(2)

    if config.ssh is not None:
        cleaned_ssh = config.ssh.strip()
        if not cleaned_ssh or cleaned_ssh.startswith("-"):
            print("forersi: --ssh requires a valid host target.", file=sys.stderr)
            raise SystemExit(2)
        config.ssh = cleaned_ssh
        if config.session_action in {"run", "delete", "export", "import"}:
            print(
                f"forersi: {config.session_action} does not accept --ssh.",
                file=sys.stderr,
            )
            raise SystemExit(2)
        if run_options:
            options_list = ", ".join(sorted(run_options))
            print(f"forersi: --ssh does not accept {options_list}.", file=sys.stderr)
            raise SystemExit(2)
        if config.detach and config.session_action != "resume":
            print("forersi: --ssh only accepts --detach with 'resume'.", file=sys.stderr)
            raise SystemExit(2)

    if config.session is not None and (
        config.session in {"", ".", ".."} or Path(config.session).name != config.session
    ):
        print("forersi: --session must be a single directory name.", file=sys.stderr)
        raise SystemExit(2)

    target_session = config.session if config.session is not None else Config.DEFAULT_SESSION_NAME
    for ref_name in config.workflow.references:
        if ref_name in {"", ".", ".."} or Path(ref_name).name != ref_name:
            print(
                f"forersi: --reference {ref_name!r} must be a single session directory name.",
                file=sys.stderr,
            )
            raise SystemExit(2)
        if ref_name == target_session:
            print(
                f"forersi: --reference cannot point to the current session {target_session!r}.",
                file=sys.stderr,
            )
            raise SystemExit(2)

    # Stage 2: verify task file existence and pluggable workflow / harness names early.
    if config.workflow.task is not None:
        config.workflow.task = config.workflow.task.expanduser()
        if not config.workflow.task.is_file():
            print(f"forersi: Task file not found: {config.workflow.task}", file=sys.stderr)
            raise SystemExit(2)

    if "--workflow" in supplied_options:
        from forersi.workflow_runtimes.loader import (
            canonicalize_workflow_spec,
            validate_workflow_spec,
        )

        try:
            config.workflow.workflow_name = canonicalize_workflow_spec(
                config.workflow.workflow_name
            )
            validate_workflow_spec(config.workflow.workflow_name)
        except ValueError as error:
            print(f"forersi: {error}", file=sys.stderr)
            raise SystemExit(2) from None

    if config.workflow.harness is not None:
        from forersi.agent_runtimes import canonical_harness_name

        try:
            canonical_harness_name(config.workflow.harness)
        except ValueError as error:
            print(f"forersi: {error}", file=sys.stderr)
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
