# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Session-wide shared architecture profiles, runbooks, Roofline breakdowns, and microbenchmarks."""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from fore_rsi.config import WorkflowConfig

__all__ = [
    "SHARED_DIR_NAME",
    "SharedDocCategory",
    "SharedDocEntry",
    "SharedDocs",
]

SHARED_DIR_NAME = "shared"
MAX_SHARED_PREVIEW_BYTES = 512 * 1024
TEXT_EXTENSIONS = frozenset(
    {".md", ".markdown", ".json", ".py", ".sh", ".toml", ".yaml", ".yml", ".txt", ".csv"}
)

type SharedDocCategory = Literal["architecture", "profiles", "benchmarks"]


@dataclass(frozen=True, slots=True)
class SharedDocEntry:
    """Metadata and disk location for one cross-node shared document, profile, or script."""

    key: str
    title: str
    summary: str
    category: SharedDocCategory
    badge: str
    path: Path
    root: Path
    is_markdown: bool


class SharedDocs:
    """Manage `<session>/shared/` (`target_profile.md`, `experiment_runbook.md`, `profiles/`, `benchmarks/`).

    Provides backwards-compatible fallback discovery over `<session>/runtime/workflow/` so sessions
    created before `<session>/shared/` (or resumed across upgrades) expose their architecture profile
    and experiment runbook immediately in `Work progress -> Shared & profiles`.
    """

    def __init__(self, session_directory: Path) -> None:
        """Bind `<session>/shared/` subdirectories and legacy `runtime/workflow/` fallback root."""
        self.session_directory = session_directory.resolve()
        self.directory = self.session_directory / SHARED_DIR_NAME
        self.profiles_dir = self.directory / "profiles"
        self.benchmarks_dir = self.directory / "benchmarks"
        self.legacy_workflow_dir = (
            self.session_directory
            / WorkflowConfig.RUNTIME_DIR_NAME
            / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        )

    def resolve_or_migrate_doc(self, filename: str) -> Path:
        """Return `<session>/shared/<filename>`, seeding from legacy `runtime/workflow/<filename>` if present."""
        target = (self.directory / filename).resolve()
        legacy = (self.legacy_workflow_dir / filename).resolve()
        if not target.exists() and legacy.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(legacy, target)
        return target

    def list_entries(self) -> list[SharedDocEntry]:
        """List readable shared profiles, runbooks, and benchmark scripts ordered by category."""
        entries: list[SharedDocEntry] = []
        seen_names: set[str] = set()

        if self.directory.is_dir():
            candidates = sorted(
                (p for p in self.directory.rglob("*") if p.is_file()),
                key=lambda p: shared_sort_key(p.relative_to(self.directory)),
            )
            for path in candidates:
                resolved = path.resolve()
                if not resolved.is_relative_to(self.directory):
                    continue
                rel = resolved.relative_to(self.directory)
                if any(part.startswith(".") or part == "__pycache__" for part in rel.parts):
                    continue
                if resolved.suffix.lower() not in TEXT_EXTENSIONS:
                    continue
                try:
                    size = resolved.stat().st_size
                except OSError:
                    continue
                if size == 0 or size > MAX_SHARED_PREVIEW_BYTES:
                    continue
                rel_posix = rel.as_posix()
                seen_names.add(rel_posix)
                entries.append(
                    build_shared_entry(
                        key=f"shared/{rel_posix}",
                        rel_posix=rel_posix,
                        badge=f"shared/{rel_posix} · {format_byte_size(size)}",
                        path=resolved,
                        root=self.directory,
                    )
                )

        # Fallback for pre-`shared/` sessions whose profile/runbook lives in `runtime/workflow/`.
        for legacy_name in ("target_profile.md", "experiment_runbook.md"):
            if legacy_name in seen_names:
                continue
            legacy_path = (self.legacy_workflow_dir / legacy_name).resolve()
            if not legacy_path.is_file() or not legacy_path.is_relative_to(self.legacy_workflow_dir):
                continue
            try:
                size = legacy_path.stat().st_size
            except OSError:
                continue
            if size == 0 or size > MAX_SHARED_PREVIEW_BYTES:
                continue
            entries.append(
                build_shared_entry(
                    key=f"legacy/{legacy_name}",
                    rel_posix=legacy_name,
                    badge=f"runtime/workflow/{legacy_name} · {format_byte_size(size)}",
                    path=legacy_path,
                    root=self.legacy_workflow_dir,
                )
            )

        category_rank = {"architecture": 0, "profiles": 1, "benchmarks": 2}
        entries.sort(key=lambda e: (category_rank[e.category], shared_sort_key(Path(e.key))))
        return entries


def shared_sort_key(rel_path: Path) -> tuple[int, str]:
    """Place `target_profile.md` and `experiment_runbook.md` ahead of alphabetical subpaths."""
    posix = rel_path.as_posix()
    if posix.endswith("target_profile.md"):
        return (0, posix)
    if posix.endswith("experiment_runbook.md"):
        return (1, posix)
    return (2, posix)


def classify_shared_category(rel_posix: str) -> SharedDocCategory:
    """Classify a relative path inside `shared/` into one of three UI sections."""
    if rel_posix in ("target_profile.md", "experiment_runbook.md"):
        return "architecture"
    if rel_posix.startswith("profiles/") or "profile" in rel_posix.lower() or "roofline" in rel_posix.lower():
        return "profiles"
    return "benchmarks"


def build_shared_entry(
    *,
    key: str,
    rel_posix: str,
    badge: str,
    path: Path,
    root: Path,
) -> SharedDocEntry:
    """Extract human-friendly title and lead summary from a Markdown or code/data file."""
    suffix = path.suffix.lower()
    is_markdown = suffix in (".md", ".markdown")
    title = path.name
    summary = ""
    try:
        head = path.read_text(encoding="utf-8", errors="replace")[:4096]
    except OSError:
        head = ""
    if is_markdown and head:
        lines = [line.strip() for line in head.splitlines()]
        for line in lines:
            if line.startswith("#"):
                heading = re.sub(r"^#+\s*", "", line).strip()
                if heading:
                    title = heading
                    break
        body_lines: list[str] = []
        for line in lines:
            if not line or line.startswith(("#", "|", "```", "---", "<!--")):
                if body_lines:
                    break
                continue
            cleaned = re.sub(r"^\s*(?:[-*+]|\d+\.)\s+", "", line)
            body_lines.append(cleaned)
            if sum(len(part) for part in body_lines) >= 160:
                break
        summary = " ".join(" ".join(body_lines).replace("`", "").split())
    elif head:
        for line in head.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#!"):
                continue
            if stripped.startswith(("#", "//", '"""', "'''")):
                cleaned = stripped.lstrip("#/\"' ").rstrip("\"' ")
                if cleaned and "SPDX-" not in cleaned:
                    summary = cleaned
                    break
            else:
                summary = stripped[:140]
                break

    return SharedDocEntry(
        key=key,
        title=title,
        summary=summary,
        category=classify_shared_category(rel_posix),
        badge=badge,
        path=path,
        root=root,
        is_markdown=is_markdown,
    )


def format_byte_size(num_bytes: int) -> str:
    """Format byte size compactly (`840 B`, `18.2 KB`)."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    return f"{num_bytes / 1024:.1f} KB"
