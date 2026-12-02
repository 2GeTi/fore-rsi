# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Parse `fore-rsi` command-line arguments into a validated `Config` instance."""

import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from importlib.metadata import version
from typing import Annotated

from fore_rsi.cli.validation import validate_config
from fore_rsi.config import Config


def parse_args(args: Sequence[str] | None = None) -> Config:
    """Parse CLI tokens, handle `--help` / `--version`, and return a validated `Config`.

    Called by `fore_rsi.main.main` and `fore_rsi.sessions.host.run_interactive_host`.
    Exits with status 0 for `--help` or `--version`, and status 2 for invalid flag combinations.
    """
    arguments = coalesce_repeated_option(
        list(args) if args is not None else sys.argv[1:],
        "--reference",
    )
    if arguments == ["--version"]:
        print(f"fore-rsi {version('fore-rsi')}")
        raise SystemExit(0)

    import tyro

    import fore_rsi.config as config_module

    config_module.Positional = tyro.conf.Positional  # type: ignore[attr-defined]
    config_module.arg = tyro.conf.arg  # type: ignore[attr-defined]

    @dataclass
    class CommandLineOptions:
        """Top-level Tyro CLI schema wrapping `--version` alongside `Config`."""

        # Show the installed ForeRSI version and exit.
        version: Annotated[bool, tyro.conf.arg(help_behavior_hint="")] = False
        options: Annotated[Config, tyro.conf.arg(name="")] = field(default_factory=Config)

    command_line = tyro.cli(
        CommandLineOptions,
        prog="fore-rsi",
        description="Run agent teams with feedback-driven workflows.",
        args=arguments,
        config=(tyro.conf.DisallowNone, tyro.conf.FlagCreatePairsOff),
    )
    if command_line.version:
        print(f"fore-rsi {version('fore-rsi')}")
        raise SystemExit(0)

    validate_config(command_line.options, arguments)
    return command_line.options


def coalesce_repeated_option(arguments: list[str], option_name: str) -> list[str]:
    """Merge repeated multi-value `option_name` occurrences so both `--reference a b` and `--reference a --reference b` work."""
    normalized_target = option_name.replace("_", "-")
    groups: list[tuple[int, int, list[str]]] = []
    idx = 0
    limit = len(arguments)
    while idx < limit:
        token = arguments[idx]
        if token == "--":
            break
        normalized = token.replace("_", "-")
        if normalized == normalized_target:
            start = idx
            idx += 1
            values: list[str] = []
            while idx < limit and arguments[idx] != "--" and not arguments[idx].startswith("-"):
                values.append(arguments[idx])
                idx += 1
            if values:
                groups.append((start, idx, values))
            continue
        if normalized.startswith(f"{normalized_target}="):
            value = token.partition("=")[2]
            if value:
                groups.append((idx, idx + 1, [value]))
            idx += 1
            continue
        idx += 1

    if len(groups) <= 1:
        return arguments

    merged_values = [value for _, _, values in groups for value in values]
    first_start = groups[0][0]
    span_by_start = {start: end for start, end, _ in groups}
    result: list[str] = []
    cursor = 0
    while cursor < limit:
        if cursor in span_by_start:
            if cursor == first_start:
                result.extend((option_name, *merged_values))
            cursor = span_by_start[cursor]
        else:
            result.append(arguments[cursor])
            cursor += 1
    return result
