# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Session-scoped store and ordered publication index for Watchdog Markdown reports."""

from __future__ import annotations

import json
from pathlib import Path

from fore_rsi.utils.paths import write_private_text


class WatchdogReports:
    """Own per-review working directories and `<session>/watchdog_reports/published.json`.

    Publication lifecycle:
        start_review(member_name, number) --> create `<member>-review-<number>/`
            --> Watchdog writes Markdown report inside its assigned directory
            --> publish(report_path, review_directory) --> validate & append to `published.json`
            --> list() --> return existing `.md` reports in publication order for viewers & future reviews
    """

    def __init__(self, session_directory: Path) -> None:
        """Bind `<session_directory>/watchdog_reports` without touching disk on construction.

        Instantiated by `WatchdogAgent` for writing and by `WorkProgressApp` for read-only
        inspection so opening a session viewer never creates directories in saved sessions.
        """
        self.directory = session_directory.resolve() / "watchdog_reports"
        self.index = self.directory / "published.json"

    def start_review(self, member_name: str, number: int) -> Path:
        """Create and return an isolated `<member_name>-review-<number>` directory for one review turn.

        Called by `WatchdogAgent.review_progress` before prompting the Watchdog; rejects
        names that traverse outside `self.directory` and reuses an unpublished directory if
        an earlier run interrupted mid-review.
        """
        directory = self.directory / f"{member_name}-review-{number}"
        if directory.resolve() != directory or directory.parent != self.directory:
            raise ValueError(f"Invalid Watchdog review directory: {directory}")
        prefix = f"{directory.name}/"
        if any(name.startswith(prefix) for name in self.published_names()):
            raise FileExistsError(
                f"Watchdog review directory already has a published report: {directory}"
            )
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        return directory

    def publish(self, report_path: Path, review_directory: Path) -> Path:
        """Validate a non-empty Markdown report inside `review_directory` and record it in `published.json`.

        Called by the `submit_watchdog_report` MCP tool and returns the resolved report path.
        """
        # Stage 1: Verify the path is an absolute, non-empty `.md` file inside `review_directory`.
        if not report_path.is_absolute():
            raise ValueError("Submit the absolute path of the report you wrote.")
        path = report_path.resolve()
        if not (
            path.is_relative_to(review_directory)
            and path.is_relative_to(self.directory)
            and path.suffix.lower() == ".md"
            and path.is_file()
        ):
            raise ValueError(f"Write a Markdown report under {review_directory} before submitting its path.")
        if not path.read_text(encoding="utf-8").strip():
            raise ValueError("Write the review findings before submitting an empty report.")

        # Stage 2: Append the relative POSIX path once to `published.json`.
        names = self.published_names()
        name = path.relative_to(self.directory).as_posix()
        if name in names:
            raise ValueError("This report has already been published.")
        names.append(name)
        write_private_text(self.index, json.dumps(names, ensure_ascii=False, indent=2) + "\n")
        return path

    def list(self) -> list[Path]:
        """Return resolved paths of published `.md` reports in submission order, skipping missing/linked files.

        Consumed by `WatchdogAgent.review_progress` (prior review context) and `WorkProgressApp`.
        """
        paths = (self.directory / name for name in self.published_names())
        return [
            path
            for path in paths
            if path.is_relative_to(self.directory)
            and path.resolve() == path
            and path.suffix.lower() == ".md"
            and path.is_file()
        ]

    def published_names(self) -> list[str]:
        """Read relative report paths from `published.json`, returning `[]` before the first report."""
        if self.index.resolve().parent != self.directory:
            raise ValueError("The report index must belong to this session's watchdog_reports directory.")
        try:
            return json.loads(self.index.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return []
