# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Session-wide cross-workgroup message space stored under `<session>/shared/`."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "SHARED_DIR_NAME",
    "SharedDocEntry",
    "SharedDocs",
]

SHARED_DIR_NAME = "shared"
MAX_SHARED_PREVIEW_BYTES = 512 * 1024
TEXT_EXTENSIONS = frozenset(
    {".md", ".markdown", ".json", ".py", ".sh", ".toml", ".yaml", ".yml", ".txt", ".csv"}
)
SHELL_WRAPPER_EXTENSIONS = frozenset({".sh", ".bash", ".ps1", ".cmd", ".bat"})
PER_ITEM_WRAPPER_RE = re.compile(r"(?:^|[_.-])item[_-]?\d+(?:[_.-]|$)", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class SharedDocEntry:
    """Metadata and disk location for one readable file in `<session>/shared/`."""

    key: str
    title: str
    summary: str
    group: str
    badge: str
    path: Path
    root: Path
    is_markdown: bool


class SharedDocs:
    """Manage `<session>/shared/`, the workflow-neutral cross-workgroup message space."""

    def __init__(self, session_directory: Path) -> None:
        """Bind `<session>/shared/` for `session_directory`."""
        self.session_directory = session_directory.resolve()
        self.directory = self.session_directory / SHARED_DIR_NAME

    def list_entries(self) -> list[SharedDocEntry]:
        """List readable files in `<session>/shared/` grouped neutrally by top-level directory."""
        entries: list[SharedDocEntry] = []

        if self.directory.is_dir():
            candidates = sorted(
                (p for p in self.directory.rglob("*") if p.is_file()),
                key=lambda p: p.relative_to(self.directory).as_posix(),
            )
            for path in candidates:
                resolved = path.resolve()
                if not resolved.is_relative_to(self.directory):
                    continue
                rel = resolved.relative_to(self.directory)
                if any(part.startswith(".") or part == "__pycache__" for part in rel.parts):
                    continue
                suffix = resolved.suffix.lower()
                if suffix not in TEXT_EXTENSIONS:
                    continue
                if suffix in SHELL_WRAPPER_EXTENSIONS and PER_ITEM_WRAPPER_RE.search(resolved.stem):
                    continue
                try:
                    size = resolved.stat().st_size
                except OSError:
                    continue
                if size == 0 or size > MAX_SHARED_PREVIEW_BYTES:
                    continue
                rel_posix = rel.as_posix()
                group = rel.parts[0] if len(rel.parts) > 1 else ""
                entries.append(
                    build_shared_entry(
                        key=f"shared/{rel_posix}",
                        group=group,
                        badge=f"shared/{rel_posix} · {format_byte_size(size)}",
                        path=resolved,
                        root=self.directory,
                    )
                )

        entries.sort(key=lambda e: (0 if e.group == "" else 1, e.group, e.key))
        return entries


def build_shared_entry(
    *,
    key: str,
    group: str,
    badge: str,
    path: Path,
    root: Path,
) -> SharedDocEntry:
    """Extract human-friendly title and lead summary from a Markdown or text file."""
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
        group=group,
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
