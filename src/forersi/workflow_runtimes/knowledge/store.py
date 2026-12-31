# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Recursive arbitrary-depth 9-section Markdown knowledge store, path/link safety validator, and incremental mirror.

Layout for every knowledge package (`knowledge/<pkg>/`, `local/knowledge/<pkg>/`, `<session>/knowledge/`):

    <root>/
    ├── index.md                     # Lists direct subdirs (recursive card counts + overviews) & direct cards
    └── <domain>/
        ├── index.md                 # Compact index for `<domain>/`
        └── <topic>/
            ├── index.md             # Compact index for `<domain>/<topic>/`
            ├── <slug>.md            # 9-section Markdown article (frontmatter-free)
            └── <slug>/              # Optional companion dir (sibling `<slug>.md` exists; never indexed)

Reads accept arbitrary-depth recursive trees, classic two-level `<category>/<slug>.md` trees, and
legacy flat `<root>/index.md` packages. `rebuild_knowledge_index()` writes compact per-directory
`index.md` files (or a collection index for multi-package roots) and supports $O(\\text{depth})$
incremental rebuilds via `dirty_paths`. Validation guards path safety (no symlinks, no root escape,
no public local-path leaks) and link existence across full trees or `dirty_paths`.
"""

from __future__ import annotations

import ctypes
import difflib
import errno
import json
import os
import re
import secrets
import shutil
import sys
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

from forersi.utils.math_text import contains_cjk
from forersi.utils.paths import (
    remove_directory_tree,
    replace_path,
    write_private_bytes,
    write_private_text,
)

__all__ = [
    "FENCE_RE",
    "HTML_COMMENT_RE",
    "IGNORED_KNOWLEDGE_ASSET_NAMES",
    "INDEX_FILENAME",
    "KNOWLEDGE_DIR_NAME",
    "LOCAL_OVERLAY_SNAPSHOT_PREFIX",
    "CompanionAsset",
    "KnowledgeEntry",
    "KnowledgeStore",
    "KnowledgeTurnDiff",
    "cleanup_knowledge_bytecode_artifacts",
    "copy_knowledge_tree",
    "diff_knowledge_snapshots",
    "discover_effective_session_knowledge_roots",
    "discover_persisted_session_knowledge_roots",
    "find_enclosing_companion_card",
    "infer_knowledge_tree_visibility",
    "initialize_empty_knowledge_tree",
    "is_companion_overlay_only_dir",
    "is_multi_package_collection_dir",
    "knowledge_template_path",
    "list_knowledge_companion_files",
    "locate_public_knowledge_anchor",
    "mirror_companion_overlay_tree",
    "mirror_knowledge_tree",
    "parse_knowledge_markdown",
    "prune_orphan_companion_overlays",
    "read_snapshot_package_provenance",
    "rebuild_knowledge_index",
    "resolve_session_knowledge_directory",
    "resolve_sibling_local_overlay_dir",
    "resolve_sibling_local_overlay_path",
    "restore_knowledge_files",
    "snapshot_knowledge_files",
    "stat_knowledge_files",
    "validate_companion_overlay_tree",
    "validate_knowledge_markdown",
    "validate_knowledge_tree",
]

KNOWLEDGE_DIR_NAME = "knowledge"
INDEX_FILENAME = "index.md"
LOCAL_OVERLAY_SNAPSHOT_PREFIX = "@local/"
_TEMPLATES_DIR = (Path(__file__).resolve().parent / "templates").resolve()

KNOWLEDGE_SECTIONS_EN: tuple[str, ...] = (
    "Background and Motivation",
    "Applicability",
    "Principles and Analysis",
    "Method and Implementation",
    "Experimental Setup",
    "Results and Boundaries",
    "Pitfalls and Troubleshooting",
    "Related Work",
    "References",
)
KNOWLEDGE_SECTIONS_ZH: tuple[str, ...] = (
    "背景与动机",
    "适用场景",
    "原理与分析",
    "方法与实现",
    "实验环境与任务设定",
    "效果与边界",
    "常见坑与排查",
    "相关工作与知识关联",
    "参考资料",
)
IGNORED_KNOWLEDGE_ASSET_NAMES: frozenset[str] = frozenset(
    {".DS_Store", "__pycache__", ".mypy_cache", ".pytest_cache", ".ruff_cache"}
)
_GENERIC_INDEX_TITLES: frozenset[str] = frozenset({"Knowledge Index", "知识索引"})
_COLLECTION_INDEX_TITLES: frozenset[str] = frozenset({"Knowledge Packages", "知识包总览"})

_SLUG_SEGMENT_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_INDEX_TOP_HEADING_RE = re.compile(r"^#\s+(.+?)\s*$")
_INDEX_CATEGORY_HEADING_RE = re.compile(r"^##\s+(.+?)\s*$")
_HIERARCHICAL_INDEX_BULLET_RE = re.compile(
    r"^[-*]\s+\[(.+?)\]\((?:\./)?([a-z0-9][a-z0-9-]*/index\.md)\)"
    r"(?:\s*[（(](\d+)\s*(?:cards?|articles?|张卡|篇)[^)）]*[)）])?"
    r"(?:\s*[:：]\s*(.+?))?\s*$"
)
_COLLECTION_INDEX_BULLET_RE = re.compile(
    r"^[-*]\s+\[.+?\]\((?:\./)?[a-z0-9][a-z0-9-]*/index\.md\)"
    r"\s*[（(]\d+\s*(?:cards?|articles?)\s*,\s*\d+\s*categor(?:y|ies)|"
    r"^[-*]\s+\[.+?\]\((?:\./)?[a-z0-9][a-z0-9-]*/index\.md\)"
    r"\s*[（(]\d+\s*张卡[，,]\s*\d+\s*个大类"
)
_CATEGORY_INDEX_BULLET_RE = re.compile(
    r"^[-*]\s+\[(.+?)\]\((?:\./)?([a-z0-9][a-z0-9-]*\.md)\)(?:\s*[:：]\s*(.+?))?\s*$"
)
_LEGACY_FLAT_BULLET_RE = re.compile(
    r"^[-*]\s+\[(.+?)\]\((?:\./)?([a-z0-9][a-z0-9-]*(?:/[a-z0-9][a-z0-9-]*)+\.md)\)"
    r"(?:\s*[:：]\s*(.+?))?\s*$"
)
FENCE_RE = re.compile(r"^(`{3,}|~{3,})")
_HTML_COMMENT_RE = re.compile(r"<!--(?:[^<-]++|<(?!!--)|-(?!->))*+-->", re.DOTALL)
_LEADING_HTML_COMMENT_RE = re.compile(
    rf"^\ufeff?({_HTML_COMMENT_RE.pattern})[ \t]*\r?\n",
    re.DOTALL,
)
HTML_COMMENT_RE = _HTML_COMMENT_RE
_YAML_FRONTMATTER_RE = re.compile(r"^---[ \t]*\r?\n")
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_MARKDOWN_LINK_RE = re.compile(r"!?\[[^\[\]\n]*\]\(([^()\s]+)(?:\s+[\"'][^\"']*[\"'])?\)")
_INLINE_REL_LINK_RE = re.compile(
    r"`((?:\.\./[a-z0-9][a-z0-9-]*/[a-z0-9][a-z0-9_.-]*(?:/[A-Za-z0-9_.-]+)*)"
    r"|(?:\./[a-z0-9][a-z0-9-]*/[A-Za-z0-9_./-]+))`"
)
_PUBLIC_LOCAL_PATH_LEAK_RE = re.compile(
    r"(?:"
    r"(?<![A-Za-z0-9_])(?:/Users/[A-Za-z0-9._-]+/|/home/[A-Za-z0-9._-]+/|/private/var/folders/|/var/folders/|/export/[A-Za-z0-9._-]+/|/mnt/[A-Za-z0-9._-]+/|/data/[A-Za-z0-9._-]+/|/scratch/[A-Za-z0-9._-]+/)"
    r"|(?<![A-Za-z0-9_:])[A-Za-z]:(?:\\|/)(?!/)[A-Za-z0-9._-]+(?:\\|/)"
    r"|(?<![A-Za-z0-9_.-])outputs/[A-Za-z0-9._-]+/"
    r"|(?<![A-Za-z0-9_.-])local/(?:knowledge|skills)/[a-z0-9_-]+/"
    r"|(?<![A-Za-z0-9_.-])cache/(?:repos|literature)/[A-Za-z0-9._-]+"
    r")"
)

_MAX_SUMMARY_CHARS = 360
_MAX_CATEGORY_OVERVIEW_CHARS = 180
_MAX_ASSET_FILE_BYTES = 2 * 1024 * 1024
_MAX_ENTRY_ASSETS_BYTES = 16 * 1024 * 1024

type _CompanionAssetOrigin = Literal["public", "local", "session"]
type _KnowledgePackageOrigin = Literal["session", "local", "project", "user", "builtin", "explicit"]
type _KnowledgeTreeVisibility = Literal["auto", "public", "private", "session"]


@dataclass(frozen=True, slots=True)
class CompanionAsset:
    """Metadata, off-thread file stats, and containment root for one `<category>/<slug>/` file."""

    relative_path: str
    path: Path
    containment_root: Path
    origin: _CompanionAssetOrigin
    mtime_ns: int = 0
    size_bytes: int = 0
    line_count: int | None = 0


@dataclass(frozen=True, slots=True)
class KnowledgeEntry:
    """Metadata, resolved path, and pre-scanned companion assets for one 9-section article."""

    category: str
    category_title: str
    slug: str
    title: str
    summary: str
    path: Path
    source: Literal["session", "builtin"]
    package_name: str = ""
    package_origin: _KnowledgePackageOrigin = "builtin"
    companion_assets: tuple[CompanionAsset, ...] = ()

    @property
    def relative_path(self) -> str:
        """Return `<category>/<slug>.md` relative to its knowledge package root."""
        return f"{self.category}/{self.slug}.md"

    @property
    def unique_key(self) -> str:
        """Return a collision-free disclosure key across session and multi-package entries."""
        scope = f"{self.source}:{self.package_name}" if self.package_name else self.source
        return f"{scope}:{self.relative_path}"

    @property
    def assets_directory(self) -> Path:
        """Return the optional companion `<category>/<slug>/` directory beside `self.path`."""
        return self.path.with_suffix("")


@dataclass(frozen=True, slots=True)
class KnowledgeTurnDiff:
    """In-memory snapshot comparison produced after a `Knowledge` turn settles."""

    added: tuple[str, ...]
    modified: tuple[str, ...]
    removed: tuple[str, ...]
    cards_before: int
    cards_after: int
    added_lines: int
    removed_lines: int
    unified_diff: str

    @property
    def has_changes(self) -> bool:
        """Return whether any card or companion file changed relative to `before_files`."""
        return bool(self.added or self.modified or self.removed)

    @property
    def net_lines_delta(self) -> int:
        """Return net line-count delta (`added_lines - removed_lines`)."""
        return self.added_lines - self.removed_lines


class KnowledgeStore:
    """Read-only view over `<session>/knowledge/` and mounted `<session>/runtime/knowledge/*` packages."""

    def __init__(
        self,
        session_directory: Path,
        *,
        directory: Path | None = None,
        package_roots: Sequence[Path] | None = None,
        on_update: Callable[[], None] | None = None,
    ) -> None:
        self.session_directory = session_directory.expanduser().resolve()
        self.directory = (
            directory.expanduser().resolve()
            if directory is not None
            else (self.session_directory / KNOWLEDGE_DIR_NAME)
        )
        resolved_roots = (
            discover_persisted_session_knowledge_roots(self.session_directory)
            if package_roots is None
            else package_roots
        )
        self.package_roots: tuple[Path, ...] = tuple(
            dict.fromkeys(Path(root).expanduser().resolve() for root in resolved_roots)
        )
        self.on_update = on_update

    @property
    def session_index_path(self) -> Path:
        """Return `<session>/knowledge/index.md`."""
        return self.directory / INDEX_FILENAME

    def active_package_index_paths(self) -> list[Path]:
        """Return mounted `<package_root>/index.md` paths containing at least one indexed article."""
        return [
            root / INDEX_FILENAME
            for root in self.package_roots
            if _read_indexed_entries(root, source="builtin")
        ]

    def session_signature(self) -> tuple[tuple[str, int, int], ...]:
        """Return a deterministic `(rel_path, mtime_ns, size)` signature for `<session>/knowledge/`."""
        return _tree_signature(self.directory, prefix="session")

    def combined_signature(self) -> tuple[tuple[str, int, int], ...]:
        """Return a deterministic signature covering `<session>/knowledge/`, mounted packages, and overlays."""
        rows: list[tuple[str, int, int]] = list(self.session_signature())
        seen_manifests: set[Path] = set()
        for root in self.package_roots:
            pkg = root.expanduser().resolve().name
            rows.extend(_tree_signature(root, prefix=f"pkg:{pkg}"))
            manifest_file = root.parent / "manifest.json"
            if manifest_file not in seen_manifests:
                seen_manifests.add(manifest_file)
                with suppress(OSError):
                    if not manifest_file.is_symlink() and manifest_file.is_file():
                        st = manifest_file.stat()
                        rows.append((f"manifest:{root.parent.name}", st.st_mtime_ns, st.st_size))
            if overlay_dir := resolve_sibling_local_overlay_dir(root):
                rows.extend(_tree_signature(overlay_dir, prefix=f"overlay:{pkg}"))
        return tuple(rows)

    def list_session(self) -> list[KnowledgeEntry]:
        """Return published session `KnowledgeEntry` items from `<session>/knowledge/`."""
        return _read_indexed_entries(self.directory, source="session")

    def list_packages(self) -> list[KnowledgeEntry]:
        """Return mounted package `KnowledgeEntry` items across `self.package_roots`."""
        seen: set[tuple[str, str]] = set()
        entries: list[KnowledgeEntry] = []
        for root in self.package_roots:
            for entry in _read_indexed_entries(root, source="builtin"):
                key = (entry.package_name, entry.relative_path)
                if key not in seen:
                    seen.add(key)
                    entries.append(entry)
        return entries

    def list_all(self) -> list[KnowledgeEntry]:
        """Return session entries followed by mounted package entries."""
        session_entries = self.list_session()
        seen_paths = {entry.path for entry in session_entries}
        return [
            *session_entries,
            *(e for e in self.list_packages() if e.path not in seen_paths),
        ]


# ------------------------------------------------------------------
# Markdown parsing, two-level index rebuild, and path/link safety
# ------------------------------------------------------------------


def knowledge_template_path(*, language: Literal["en", "zh"] = "en") -> Path:
    """Return the packaged 9-section Markdown reference template path in `'en'` or `'zh'`."""
    if language not in ("en", "zh"):
        raise ValueError(f"Invalid template language {language!r}; expected 'en' or 'zh'.")
    return _TEMPLATES_DIR / f"article{'_zh' if language == 'zh' else ''}.md"


def parse_knowledge_markdown(
    markdown_text: str,
    *,
    source_label: str = "<markdown>",
) -> tuple[str, str, list[tuple[str, str]]]:
    """Parse `(title, lead_paragraph, [(h2_heading, body), ...])` while rejecting YAML frontmatter."""
    without_bom = markdown_text.lstrip("\ufeff")
    stripped_leading = _HTML_COMMENT_RE.sub("", without_bom).lstrip("\r\n ")
    if not stripped_leading:
        raise ValueError(f"{source_label}: knowledge article is empty.")
    if _YAML_FRONTMATTER_RE.match(stripped_leading):
        raise ValueError(
            f"{source_label}: YAML frontmatter (`---`) is not allowed; start directly with `# <Title>`."
        )

    cleaned = _HTML_COMMENT_RE.sub("", without_bom).strip()
    title: str | None = None
    lead_lines: list[str] = []
    sections: list[tuple[str, list[str]]] = []
    active_fence: str | None = None

    for raw_line in cleaned.splitlines():
        stripped = raw_line.strip()
        if m_fence := FENCE_RE.match(stripped):
            marker = m_fence.group(1)
            if active_fence is None:
                active_fence = marker[0] * len(marker)
            elif stripped.startswith(active_fence[0]) and len(marker) >= len(active_fence):
                active_fence = None
            if sections:
                sections[-1][1].append(raw_line)
            continue
        if active_fence is None:
            if raw_line.startswith("# ") and not raw_line.startswith("## ") and title is None:
                title = raw_line[2:].strip()
                continue
            if raw_line.startswith("## ") and not raw_line.startswith("### ") and title is not None:
                sections.append((raw_line[3:].strip(), []))
                continue
        if title is not None:
            (sections[-1][1] if sections else lead_lines).append(raw_line)

    if not title:
        raise ValueError(f"{source_label}: missing top-level `# <Title>` heading.")
    return (
        title,
        "\n".join(lead_lines).strip(),
        [(heading, "\n".join(lines).strip()) for heading, lines in sections],
    )


def extract_lead_summary(lead_paragraph: str) -> str:
    """Collapse the opening lead paragraph below `# <Title>` into a single-line index summary."""
    lines = [
        line.strip()
        for line in lead_paragraph.splitlines()
        if line.strip() and not line.lstrip().startswith((">", "<!--", "```"))
    ]
    collapsed = " ".join(" ".join(lines).split())
    if len(collapsed) <= _MAX_SUMMARY_CHARS:
        return collapsed
    return collapsed[: _MAX_SUMMARY_CHARS - 1].rsplit(" ", 1)[0].rstrip(",;:") + "…"


def validate_knowledge_markdown(
    markdown_text: str,
    *,
    source_label: str = "<markdown>",
) -> tuple[str, str]:
    """Parse `# <Title>` and opening lead summary without brittle prose-style regexes."""
    title, lead, sections = parse_knowledge_markdown(markdown_text, source_label=source_label)
    lead_summary = extract_lead_summary(lead) or (
        extract_lead_summary(sections[0][1]) if sections else ""
    )
    return " ".join(title.split()), lead_summary


@dataclass(frozen=True, slots=True)
class _DirIndexSummary:
    """Compact summary returned bottom-up when building per-directory `index.md` files."""

    slug: str
    heading: str
    card_count: int
    overview: str
    has_cjk: bool


def is_multi_package_collection_dir(directory: Path) -> bool:
    """Return `True` when `directory` is a collection of standalone child knowledge packages."""
    if not directory.is_dir() or directory.is_symlink():
        return False
    index_file = directory / INDEX_FILENAME
    if index_file.is_file() and not index_file.is_symlink():
        with suppress(OSError, UnicodeError):
            raw = _HTML_COMMENT_RE.sub("", index_file.read_text(encoding="utf-8").lstrip("\ufeff"))
            checked = 0
            for raw_line in raw.splitlines():
                stripped = raw_line.strip()
                if not stripped:
                    continue
                checked += 1
                if (
                    (m_top := _INDEX_TOP_HEADING_RE.match(raw_line))
                    and not raw_line.startswith("## ")
                    and m_top.group(1).strip() in _COLLECTION_INDEX_TITLES
                ):
                    return True
                if _COLLECTION_INDEX_BULLET_RE.match(raw_line):
                    return True
                if checked >= 40:
                    break
        return False

    # Without a root `index.md`, only treat explicit collection roots (top-level `knowledge/`
    # container outside session/workflow leaf packages, or a directory carrying a collection
    # `README.md`) as multi-package collections so a 3+-level single package missing its root
    # `index.md` is never misclassified as a collection.
    is_collection_container = (
        directory.name == KNOWLEDGE_DIR_NAME
        and not (directory.parent / "workflow.py").is_file()
        and not (directory.parent / "runtime").is_dir()
    ) or (directory / "README.md").is_file()
    if not is_collection_container:
        return False

    has_child_packages = False
    with suppress(OSError):
        with os.scandir(directory) as it:
            entries = list(it)
        for entry in entries:
            if entry.name.startswith(".") or entry.name in IGNORED_KNOWLEDGE_ASSET_NAMES:
                continue
            if entry.is_symlink():
                continue
            if entry.is_file(follow_symlinks=False):
                if (
                    entry.name.endswith(".md")
                    and entry.name != INDEX_FILENAME
                    and not entry.name.upper().startswith("README")
                ):
                    return False
                continue
            if not entry.is_dir(follow_symlinks=False):
                continue
            child = Path(entry.path)
            has_direct_cards = False
            child_has_index = False
            with suppress(OSError), os.scandir(child) as child_it:
                for sub in child_it:
                    if sub.is_symlink():
                        continue
                    if sub.is_file(follow_symlinks=False) and sub.name.endswith(".md"):
                        if sub.name == INDEX_FILENAME:
                            child_has_index = True
                        else:
                            has_direct_cards = True
                            break
            if has_direct_cards:
                return False
            if child_has_index:
                has_child_packages = True
    return has_child_packages


def find_enclosing_companion_card(path: Path, resolved_root: Path) -> Path | None:
    """Return the owning `<dir>/<slug>.md` card if `path` sits inside a companion `<slug>/` subtree."""
    if not path.is_relative_to(resolved_root) or path == resolved_root:
        return None
    cur = path if (path.is_dir() and not path.is_symlink()) else path.parent
    enclosing_card: Path | None = None
    while cur != resolved_root and cur.is_relative_to(resolved_root):
        sibling_card = cur.parent / f"{cur.name}.md"
        if sibling_card.is_file() and not sibling_card.is_symlink():
            enclosing_card = sibling_card.resolve(strict=False)
        cur = cur.parent
    return enclosing_card


def _scan_dir_direct(directory: Path) -> tuple[list[Path], list[Path]]:
    """Scan one directory via `os.scandir`, separating direct `<slug>.md` cards from topic subdirs.

    Any child directory `<slug>/` with a sibling `<slug>.md` in `directory` is treated strictly as
    a companion directory and omitted from `topic_subdirs`.
    """
    card_files: list[Path] = []
    candidate_dirs: list[Path] = []
    with suppress(OSError), os.scandir(directory) as it:
        for entry in it:
            name = entry.name
            if name.startswith(".") or name in IGNORED_KNOWLEDGE_ASSET_NAMES:
                continue
            if entry.is_symlink():
                continue
            if entry.is_file(follow_symlinks=False):
                if name.endswith(".md") and name != INDEX_FILENAME:
                    card_files.append(Path(entry.path))
            elif entry.is_dir(follow_symlinks=False):
                candidate_dirs.append(Path(entry.path))
    card_files.sort(key=lambda p: p.name)
    card_stems = {p.stem for p in card_files}
    topic_subdirs = sorted(
        (d for d in candidate_dirs if d.name not in card_stems),
        key=lambda p: p.name,
    )
    return card_files, topic_subdirs


def _normalize_dirty_paths(
    resolved_root: Path,
    dirty_paths: Iterable[Path | str],
) -> tuple[set[Path], set[Path]]:
    """Return `(affected_topic_dirs, normalized_dirty_paths)` strictly inside `resolved_root`."""
    affected_dirs: set[Path] = set()
    normalized_targets: set[Path] = set()
    for raw in dirty_paths:
        raw_path = Path(raw)
        candidate = (
            raw_path.expanduser().resolve(strict=False)
            if raw_path.is_absolute()
            else (resolved_root / raw_path).resolve(strict=False)
        )
        if not candidate.is_relative_to(resolved_root):
            continue
        normalized_targets.add(candidate)
        if candidate == resolved_root:
            affected_dirs.add(resolved_root)
            continue
        owner_card = find_enclosing_companion_card(candidate, resolved_root)
        if owner_card is not None:
            cur = owner_card.parent
        else:
            cur = (
                candidate
                if (candidate.is_dir() and not candidate.is_symlink())
                else candidate.parent
            )
        walk = cur
        while walk.is_relative_to(resolved_root):
            affected_dirs.add(walk)
            if walk == resolved_root:
                break
            walk = walk.parent
    return affected_dirs, normalized_targets


def _render_and_write_dir_index(
    directory: Path,
    *,
    is_root: bool,
    subdir_summaries: Sequence[_DirIndexSummary],
    direct_cards: Sequence[tuple[str, str, str]],
    leading_comment: str,
    heading: str,
    lead_line: str,
    has_cjk: bool,
) -> _DirIndexSummary:
    """Atomically write `directory/index.md` listing direct subdirs and direct cards."""
    lines: list[str] = [leading_comment, ""] if leading_comment else []
    lines.append(f"# {heading}")
    if lead_line:
        lines.extend(("", lead_line))
    if subdir_summaries or direct_cards:
        lines.append("")
    for sub in subdir_summaries:
        count_label = (
            f"{sub.card_count} 张卡"
            if has_cjk
            else ("1 card" if sub.card_count == 1 else f"{sub.card_count} cards")
        )
        lines.append(
            f"- [{sub.heading}]({sub.slug}/{INDEX_FILENAME}) ({count_label})"
            f"{f': {sub.overview}' if sub.overview else ''}"
        )
    lines.extend(
        f"- [{art_title}]({filename}){f': {art_summary}' if art_summary else ''}"
        for filename, art_title, art_summary in direct_cards
    )
    index_path = directory / INDEX_FILENAME
    write_private_text(index_path, "\n".join(lines).rstrip() + "\n")
    with suppress(OSError):
        index_path.chmod(0o644)

    total_cards = sum(sub.card_count for sub in subdir_summaries) + len(direct_cards)
    overview = lead_line or _synthesize_directory_overview(subdir_summaries, direct_cards)
    return _DirIndexSummary(
        slug="" if is_root else directory.name,
        heading=heading,
        card_count=total_cards,
        overview=overview,
        has_cjk=has_cjk,
    )


def _rebuild_single_dir(
    directory: Path,
    *,
    resolved_root: Path,
    is_root: bool,
    title_override: str | None = None,
    leading_comment_fallback: str = "",
    parent_heading_hint: str | None = None,
    parent_overview_hint: str = "",
    legacy_cat_titles: Mapping[str, str] | None = None,
    rebuilt_summaries: Mapping[Path, _DirIndexSummary | None] | None = None,
) -> _DirIndexSummary | None:
    """Build `directory/index.md` using either full recursion or $O(1)$ cached sibling reuse."""
    if not directory.is_dir() or directory.is_symlink():
        return None
    dir_index = directory / INDEX_FILENAME
    existing_comment, existing_heading, existing_lead, existing_subdirs, existing_legacy_cats = (
        _read_existing_dir_index_metadata(dir_index)
    )
    eff_comment = existing_comment or leading_comment_fallback
    merged_legacy_cats = dict(legacy_cat_titles or {})
    merged_legacy_cats.update(existing_legacy_cats)

    card_files, topic_subdirs = _scan_dir_direct(directory)
    subdir_summaries: list[_DirIndexSummary] = []
    for sub_dir in topic_subdirs:
        if rebuilt_summaries is not None:
            if sub_dir in rebuilt_summaries:
                if (sub_sum := rebuilt_summaries[sub_dir]) is not None:
                    subdir_summaries.append(sub_sum)
                continue
            cached = existing_subdirs.get(sub_dir.name)
            sub_idx = sub_dir / INDEX_FILENAME
            if (
                cached is not None
                and cached[1] is not None
                and sub_idx.is_file()
                and not sub_idx.is_symlink()
            ):
                s_title, s_count, s_overview = cached
                assert s_count is not None
                subdir_summaries.append(
                    _DirIndexSummary(
                        slug=sub_dir.name,
                        heading=s_title,
                        card_count=s_count,
                        overview=s_overview,
                        has_cjk=contains_cjk(s_title) or contains_cjk(s_overview),
                    )
                )
                continue

        sub_hint_title, _, sub_hint_overview = existing_subdirs.get(sub_dir.name, (None, None, ""))
        if not sub_hint_title and merged_legacy_cats:
            rel_sub = sub_dir.relative_to(resolved_root).as_posix()
            sub_hint_title = merged_legacy_cats.get(rel_sub)
        sub_summary = _rebuild_single_dir(
            sub_dir,
            resolved_root=resolved_root,
            is_root=False,
            leading_comment_fallback=eff_comment,
            parent_heading_hint=sub_hint_title,
            parent_overview_hint=sub_hint_overview,
            legacy_cat_titles=merged_legacy_cats,
            rebuilt_summaries=None,
        )
        if sub_summary is not None:
            subdir_summaries.append(sub_summary)

    direct_cards: list[tuple[str, str, str]] = []
    dir_has_cjk = any(s.has_cjk for s in subdir_summaries)
    if not is_root and card_files:
        rel_cat = directory.relative_to(resolved_root).as_posix()
        for md_file in card_files:
            _validate_category_and_slug(rel_cat, md_file.stem, root=resolved_root)
            art_title, art_summary = validate_knowledge_markdown(
                md_file.read_text(encoding="utf-8"),
                source_label=str(md_file),
            )
            if contains_cjk(art_title) or contains_cjk(art_summary):
                dir_has_cjk = True
            direct_cards.append((md_file.name, art_title, art_summary))

    if not is_root and not subdir_summaries and not direct_cards:
        if dir_index.is_file() and not dir_index.is_symlink():
            dir_index.unlink(missing_ok=True)
        with suppress(OSError):
            if not any(directory.iterdir()):
                directory.rmdir()
        return None

    if is_root:
        heading = (
            title_override.strip()
            if title_override and title_override.strip()
            else (existing_heading or ("知识索引" if dir_has_cjk else "Knowledge Index"))
        )
    else:
        heading = existing_heading or parent_heading_hint or _humanize_category_slug(directory.name)
    if contains_cjk(heading):
        dir_has_cjk = True

    summary = _render_and_write_dir_index(
        directory,
        is_root=is_root,
        subdir_summaries=subdir_summaries,
        direct_cards=direct_cards,
        leading_comment=eff_comment,
        heading=heading,
        lead_line=existing_lead,
        has_cjk=dir_has_cjk,
    )
    if not is_root and not existing_lead and parent_overview_hint and not direct_cards:
        return _DirIndexSummary(
            slug=summary.slug,
            heading=summary.heading,
            card_count=summary.card_count,
            overview=parent_overview_hint,
            has_cjk=summary.has_cjk,
        )
    return summary


def rebuild_knowledge_index(
    root: Path,
    *,
    title: str | None = None,
    dirty_paths: Iterable[Path | str] | None = None,
) -> Path:
    """Build compact per-directory recursive `index.md` files (full or $O(\\text{depth})$ incremental).

    When `dirty_paths` is supplied and `<root>/index.md` already exists, only the touched
    directories and their ancestor chain up to `root` are rebuilt, reusing untouched sibling
    subdirectories' cached `(title, card_count, overview)` entries directly from each parent
    `index.md` in $O(1)$.
    """
    resolved_root = root.expanduser().resolve()
    resolved_root.mkdir(mode=0o755, parents=True, exist_ok=True)
    index_path = resolved_root / INDEX_FILENAME
    root_comment, existing_top_title, _, _, _ = _read_existing_dir_index_metadata(index_path)

    if is_multi_package_collection_dir(resolved_root):
        return _rebuild_multi_package_collection_index(
            resolved_root,
            title=title,
            leading_comment=root_comment,
            existing_top_title=existing_top_title,
        )

    if dirty_paths is None or not index_path.is_file() or index_path.is_symlink():
        _rebuild_single_dir(
            resolved_root,
            resolved_root=resolved_root,
            is_root=True,
            title_override=title,
            leading_comment_fallback=root_comment,
        )
        return index_path

    affected_dirs, _ = _normalize_dirty_paths(resolved_root, dirty_paths)
    if not affected_dirs:
        return index_path

    rebuilt_summaries: dict[Path, _DirIndexSummary | None] = {}
    for directory in sorted(affected_dirs, key=lambda p: (-len(p.parts), str(p))):
        is_root = directory == resolved_root
        parent_hint_title: str | None = None
        parent_hint_overview = ""
        if not is_root:
            _, _, _, p_subdirs, _ = _read_existing_dir_index_metadata(
                directory.parent / INDEX_FILENAME
            )
            parent_hint_title, _, parent_hint_overview = p_subdirs.get(
                directory.name, (None, None, "")
            )
        rebuilt_summaries[directory] = _rebuild_single_dir(
            directory,
            resolved_root=resolved_root,
            is_root=is_root,
            title_override=title if is_root else None,
            leading_comment_fallback=root_comment,
            parent_heading_hint=parent_hint_title,
            parent_overview_hint=parent_hint_overview,
            rebuilt_summaries=rebuilt_summaries,
        )
    return index_path


def locate_public_knowledge_anchor(root: Path) -> tuple[Path, tuple[str, ...]] | None:
    """Return `(enclosing_base, rel_package_parts)` when `root` sits under a public `knowledge/` tree."""
    resolved = Path(root).expanduser().resolve()
    with suppress(ImportError, OSError):
        from forersi.config import user_config_dir

        user_kb_root = (user_config_dir() / KNOWLEDGE_DIR_NAME).resolve()
        if resolved == user_kb_root or resolved.is_relative_to(user_kb_root):
            return None

    parts = resolved.parts
    for idx in range(len(parts) - 1):
        if (parts[idx], parts[idx + 1]) in (
            ("local", KNOWLEDGE_DIR_NAME),
            ("runtime", KNOWLEDGE_DIR_NAME),
            ("outputs", KNOWLEDGE_DIR_NAME),
        ):
            return None
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx] != KNOWLEDGE_DIR_NAME:
            continue
        if idx > 0 and parts[idx - 1] in ("local", "runtime", "outputs"):
            return None
        prefix_parts = parts[:idx]
        if "outputs" in prefix_parts or "remote_sessions" in prefix_parts:
            return None
        rel_parts = parts[idx + 1 :]
        if not rel_parts or any(
            seg in ("local", "runtime", "outputs", "templates") for seg in rel_parts
        ):
            return None
        return ((Path(*prefix_parts) if prefix_parts else Path("/")).resolve(), tuple(rel_parts))
    return None


def infer_knowledge_tree_visibility(
    root: Path,
    *,
    source: Literal["session", "builtin"] = "builtin",
) -> Literal["public", "private", "session"]:
    """Classify a knowledge tree as `'public'`, `'private'`, or `'session'` for leak-guard checks."""
    if source == "session":
        return "session"
    resolved = Path(root).expanduser().resolve()
    parts = resolved.parts
    for idx in range(len(parts) - 1):
        pair = (parts[idx], parts[idx + 1])
        if pair == ("local", KNOWLEDGE_DIR_NAME):
            return "private"
        if pair == ("runtime", KNOWLEDGE_DIR_NAME):
            _, snap_origin, _ = read_snapshot_package_provenance(resolved)
            if snap_origin in ("local", "user"):
                return "private"
            return "public" if snap_origin in ("project", "builtin") else "session"
        if pair == ("outputs", KNOWLEDGE_DIR_NAME):
            return "session"
    with suppress(ImportError, OSError):
        from forersi.config import user_config_dir

        user_kb_root = (user_config_dir() / KNOWLEDGE_DIR_NAME).resolve()
        if resolved == user_kb_root or resolved.is_relative_to(user_kb_root):
            return "private"
    if locate_public_knowledge_anchor(resolved) is not None:
        return "public"
    if resolved.name == KNOWLEDGE_DIR_NAME:
        if (
            (resolved.parent / "workflow.py").is_file()
            and "outputs" not in parts
            and "local" not in parts
        ):
            return "public"
        return "session"
    return "private"


def is_companion_overlay_only_dir(directory: Path) -> bool:
    """Return `True` when `directory` is a non-symlink companion overlay tree with zero `index.md` files."""
    with suppress(OSError):
        if (
            directory.is_symlink()
            or not directory.is_dir()
            or directory.parent.name == "templates"
            or (directory / INDEX_FILENAME).exists()
            or (directory / INDEX_FILENAME).is_symlink()
        ):
            return False
        stack = [directory.resolve()]
        while stack:
            current = stack.pop()
            for child in current.iterdir():
                if (
                    child.name.startswith(".")
                    or child.name in IGNORED_KNOWLEDGE_ASSET_NAMES
                    or child.name in ("templates", "node_modules")
                    or child.is_symlink()
                    or not child.is_dir()
                ):
                    continue
                if (child / INDEX_FILENAME).exists() or (child / INDEX_FILENAME).is_symlink():
                    return False
                stack.append(child)
        return True
    return False


def resolve_sibling_local_overlay_path(package_root: Path) -> Path | None:
    """Return `<base>/local/knowledge/[<group>/]<pkg>` candidate path for a writable public package."""
    anchor = locate_public_knowledge_anchor(package_root)
    if anchor is None:
        return None
    base_dir, rel_parts = anchor
    if base_dir.name == "forersi" and base_dir.parent.name == "share":
        return None
    return base_dir / "local" / KNOWLEDGE_DIR_NAME / Path(*rel_parts)


def resolve_sibling_local_overlay_dir(package_root: Path) -> Path | None:
    """Return `<base>/local/knowledge/[<group>/]<pkg>` when present on disk as a pure companion overlay."""
    candidate = resolve_sibling_local_overlay_path(package_root)
    if candidate is not None and is_companion_overlay_only_dir(candidate):
        return candidate.resolve()
    return None


def _build_overlay_prefix_sets(
    valid_pairs: set[tuple[str, str]],
) -> tuple[set[str], set[str]]:
    """Return `(valid_card_dirs, valid_intermediate_dirs)` as POSIX relative paths."""
    valid_card_dirs = {f"{cat}/{slug}".strip("/") for cat, slug in valid_pairs}
    valid_prefixes: set[str] = set()
    for card_rel in valid_card_dirs:
        parts = card_rel.split("/")
        for depth in range(1, len(parts)):
            valid_prefixes.add("/".join(parts[:depth]))
    return valid_card_dirs, valid_prefixes


def prune_orphan_companion_overlays(
    overlay_root: Path,
    valid_pairs: set[tuple[str, str]],
) -> bool:
    """Remove `<dir/...>/<slug>/` overlay folders not in `valid_pairs` (or empty); return `True` if files remain."""
    if overlay_root.is_symlink() or not overlay_root.is_dir():
        return False
    resolved_overlay = overlay_root.resolve()
    valid_card_dirs, valid_prefixes = _build_overlay_prefix_sets(valid_pairs)

    def _prune_dir(current: Path, rel_prefix: str) -> bool:
        has_files = False
        for child in list(current.iterdir()):
            if child.name in IGNORED_KNOWLEDGE_ASSET_NAMES or child.name.startswith("."):
                continue
            if child.is_symlink() or not child.is_dir():
                continue
            rel = f"{rel_prefix}/{child.name}" if rel_prefix else child.name
            if rel in valid_card_dirs:
                if any(
                    p.is_file()
                    and not p.is_symlink()
                    and not _is_ignored_asset_parts(p.relative_to(child).parts)
                    for p in _iter_tree_paths(child)
                ):
                    has_files = True
                else:
                    remove_directory_tree(child, ignore_errors=True)
            elif rel in valid_prefixes:
                if _prune_dir(child, rel):
                    has_files = True
                else:
                    with suppress(OSError):
                        if not any(child.iterdir()):
                            child.rmdir()
            else:
                remove_directory_tree(child, ignore_errors=True)
        return has_files

    return _prune_dir(resolved_overlay, "")


def validate_companion_overlay_tree(
    overlay_root: Path,
    *,
    base_package_root: Path,
) -> dict[str, tuple[Path, ...]]:
    """Validate a zero-fork `local/knowledge/<pkg>/<dir/...>/<slug>/` companion overlay against `base_package_root`."""
    candidate_overlay = Path(overlay_root)
    if candidate_overlay.is_symlink():
        raise ValueError(f"Local companion overlay {candidate_overlay} must not be a symlink.")
    resolved_overlay = candidate_overlay.resolve(strict=True)
    if not resolved_overlay.is_dir():
        raise ValueError(f"Local companion overlay {resolved_overlay} is not a directory.")
    if (resolved_overlay / INDEX_FILENAME).exists():
        raise ValueError(
            f"Overlay directory {resolved_overlay} contains `{INDEX_FILENAME}`; remove it for a "
            f"companion-only overlay on `{base_package_root}`."
        )

    valid_pairs = {
        (e.category, e.slug) for e in validate_knowledge_tree(base_package_root, source="builtin")
    }
    valid_card_dirs, valid_prefixes = _build_overlay_prefix_sets(valid_pairs)
    overlay_files_by_card: dict[str, tuple[Path, ...]] = {}

    def _walk_overlay(current: Path, rel_prefix: str) -> None:
        for child in sorted(current.iterdir(), key=lambda p: p.name):
            if child.name in IGNORED_KNOWLEDGE_ASSET_NAMES or child.name.startswith("."):
                continue
            if child.is_symlink() or not child.is_dir():
                raise ValueError(
                    f"Invalid entry {child} in companion overlay {resolved_overlay}; place "
                    "private companion files inside `<category>/<slug>/`."
                )
            rel = f"{rel_prefix}/{child.name}" if rel_prefix else child.name
            if rel in valid_card_dirs:
                overlay_files_by_card[rel] = tuple(_validate_entry_assets_directory(child))
            elif rel in valid_prefixes:
                _walk_overlay(child, rel)
            else:
                raise ValueError(
                    f"Local overlay `{rel}/` under {resolved_overlay} "
                    f"has no matching indexed card in `{base_package_root}`."
                )

    _walk_overlay(resolved_overlay, "")
    return overlay_files_by_card


def _validate_single_dir_index_strict(
    directory: Path,
    *,
    resolved_root: Path,
) -> tuple[str, set[str], dict[str, tuple[str, str]]]:
    """Validate one directory's `index.md` and direct entries without recursing into sibling subdirs."""
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f"Knowledge directory {directory} must be a non-symlink directory.")
    resolved_dir = directory.resolve(strict=True)
    if not resolved_dir.is_relative_to(resolved_root):
        raise ValueError(f"Knowledge directory {directory} escapes {resolved_root}.")
    idx_path = resolved_dir / INDEX_FILENAME
    if idx_path.is_symlink() or not idx_path.is_file():
        raise ValueError(f"Missing required knowledge index {idx_path}.")
    resolved_idx = idx_path.resolve(strict=True)
    if not resolved_idx.is_relative_to(resolved_root):
        raise ValueError(f"Knowledge index {idx_path} escapes {resolved_root}.")

    raw_index = _HTML_COMMENT_RE.sub("", resolved_idx.read_text(encoding="utf-8").lstrip("\ufeff"))
    top_heading: str | None = None
    indexed_subdirs: set[str] = set()
    indexed_cards: dict[str, tuple[str, str]] = {}
    is_root = resolved_dir == resolved_root

    for line_no, raw_line in enumerate(raw_index.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        if top_heading is None:
            m_top = _INDEX_TOP_HEADING_RE.match(raw_line)
            if m_top is None or raw_line.startswith("## "):
                raise ValueError(
                    f"{resolved_idx}:{line_no}: start index.md with a top-level `# <Title>` heading."
                )
            top_heading = m_top.group(1).strip()
            continue
        if m_hier := _HIERARCHICAL_INDEX_BULLET_RE.match(raw_line):
            _, rel_sub_idx, _, _ = m_hier.groups()
            sub_slug = rel_sub_idx.split("/", 1)[0]
            if not _SLUG_SEGMENT_RE.match(sub_slug):
                raise ValueError(
                    f"{resolved_idx}:{line_no}: invalid directory segment `{sub_slug}`."
                )
            if sub_slug in indexed_subdirs:
                raise ValueError(
                    f"{resolved_idx}:{line_no}: duplicate directory entry `{sub_slug}`."
                )
            sub_idx = resolved_dir / sub_slug / INDEX_FILENAME
            if sub_idx.is_symlink() or not sub_idx.is_file():
                raise ValueError(
                    f"{resolved_idx}:{line_no}: indexed directory `{rel_sub_idx}` does not exist."
                )
            if not sub_idx.resolve(strict=True).is_relative_to(resolved_root):
                raise ValueError(
                    f"{resolved_idx}:{line_no}: directory index `{rel_sub_idx}` escapes `{resolved_root}`."
                )
            indexed_subdirs.add(sub_slug)
            continue
        if m_card := _CATEGORY_INDEX_BULLET_RE.match(raw_line):
            c_title, fname, c_sum = m_card.groups()
            if is_root:
                raise ValueError(
                    f"{resolved_idx}:{line_no}: place articles inside a category directory, not at package root."
                )
            if fname in indexed_cards:
                raise ValueError(f"{resolved_idx}:{line_no}: duplicate index entry `{fname}`.")
            card_path = resolved_dir / fname
            if card_path.is_symlink() or not card_path.is_file():
                raise ValueError(
                    f"{resolved_idx}:{line_no}: indexed article `{fname}` does not exist as a regular file."
                )
            if not card_path.resolve(strict=True).is_relative_to(resolved_root):
                raise ValueError(
                    f"{resolved_idx}:{line_no}: indexed article `{fname}` escapes `{resolved_root}`."
                )
            indexed_cards[fname] = (c_title.strip(), (c_sum or "").strip())

    if top_heading is None:
        raise ValueError(f"{resolved_idx} is empty; include a top-level `# <Title>` heading.")

    card_stems = {fname.removesuffix(".md") for fname in indexed_cards}
    with os.scandir(resolved_dir) as it:
        for entry in it:
            name = entry.name
            if name in IGNORED_KNOWLEDGE_ASSET_NAMES or name.endswith((".pyc", ".pyo")):
                continue
            cand = Path(entry.path)
            if entry.is_symlink():
                raise ValueError(f"Symlink {cand} is not permitted inside {resolved_root}.")
            if name == INDEX_FILENAME:
                continue
            if entry.is_dir(follow_symlinks=False):
                if name in indexed_subdirs or name in card_stems:
                    continue
                raise ValueError(
                    f"Orphan directory {cand} under {resolved_root}; companion directories must "
                    "match an indexed `<category>/<slug>.md` article."
                )
            if name not in indexed_cards:
                raise ValueError(
                    f"Unindexed file {cand} under {resolved_root}; rebuild `{INDEX_FILENAME}` or place "
                    "companion files inside `<category>/<slug>/`."
                )
    return top_heading, indexed_subdirs, indexed_cards


def validate_knowledge_tree(
    root: Path,
    *,
    source: Literal["session", "builtin"] = "builtin",
    visibility: _KnowledgeTreeVisibility = "auto",
    dirty_paths: Iterable[Path | str] | None = None,
) -> list[KnowledgeEntry]:
    """Validate path safety and link existence across a recursive (or legacy flat) knowledge tree.

    When `dirty_paths` is supplied, validates only the affected directories along each dirty path's
    ancestor chain and the dirty cards/companions themselves in $O(\\text{depth} + |\\text{dirty}|)$.
    """
    candidate_root = Path(root)
    if candidate_root.is_symlink():
        raise ValueError(f"Knowledge root {candidate_root} must not be a symlink.")
    resolved_root = candidate_root.resolve(strict=True)
    if not resolved_root.is_dir():
        raise ValueError(f"Knowledge root {resolved_root} is not a directory.")

    index_path = resolved_root / INDEX_FILENAME
    if index_path.is_symlink() or not index_path.is_file():
        raise ValueError(f"Missing required knowledge index {index_path}.")

    manifest_name, manifest_origin, manifest_overlays = (
        read_snapshot_package_provenance(resolved_root)
        if source == "builtin"
        else (None, None, frozenset())
    )
    effective_visibility = (
        infer_knowledge_tree_visibility(resolved_root, source=source)
        if visibility == "auto"
        else visibility
    )
    pkg_origin: _KnowledgePackageOrigin = (
        manifest_origin
        if manifest_origin is not None
        else (
            "session"
            if effective_visibility == "session"
            else ("local" if effective_visibility == "private" else "builtin")
        )
    )
    pkg_name = (manifest_name or resolved_root.name) if source == "builtin" else ""

    if dirty_paths is not None:
        affected_dirs, normalized_dirty = _normalize_dirty_paths(resolved_root, dirty_paths)
        affected_dirs.add(resolved_root)
        dir_headings: dict[Path, str] = {}
        dir_cards: dict[Path, dict[str, tuple[str, str]]] = {}
        for directory in sorted(affected_dirs, key=lambda p: (len(p.parts), str(p))):
            if not directory.exists():
                continue
            heading, _, indexed_cards = _validate_single_dir_index_strict(
                directory,
                resolved_root=resolved_root,
            )
            dir_headings[directory] = heading
            dir_cards[directory] = indexed_cards

        dirty_cards: set[Path] = set()
        deleted_rels: set[str] = set()
        for cand in normalized_dirty:
            if cand.is_symlink():
                raise ValueError(f"Symlink {cand} is not permitted inside {resolved_root}.")
            owner_card = find_enclosing_companion_card(cand, resolved_root)
            if owner_card is not None:
                dirty_cards.add(owner_card)
                if not cand.exists():
                    rel = cand.relative_to(resolved_root).as_posix()
                    if not _is_auto_index_rel(rel):
                        deleted_rels.add(rel)
                continue
            if not cand.exists():
                rel = cand.relative_to(resolved_root).as_posix()
                if rel and rel != "." and not _is_auto_index_rel(rel):
                    deleted_rels.add(rel)
                continue
            if cand.is_file() and cand.suffix == ".md" and cand.name != INDEX_FILENAME:
                dirty_cards.add(cand.resolve(strict=True))

        validated_entries: list[KnowledgeEntry] = []
        for card_path in sorted(dirty_cards):
            if card_path.is_symlink() or not card_path.is_file():
                continue
            rel_dir = card_path.parent.relative_to(resolved_root).as_posix()
            slug = card_path.stem
            _validate_category_and_slug(rel_dir, slug, root=resolved_root)
            raw_article = card_path.read_text(encoding="utf-8")
            actual_title, extracted_summary = validate_knowledge_markdown(
                raw_article,
                source_label=str(card_path),
            )
            _validate_article_relative_links(card_path, raw_article, resolved_root=resolved_root)
            if effective_visibility == "public":
                _validate_public_no_local_path_leaks(card_path, raw_article)
            assets_dir = card_path.with_suffix("")
            validated_assets = _validate_entry_assets_directory(assets_dir)
            if effective_visibility == "public":
                for asset_path in validated_assets:
                    if asset_path.relative_to(resolved_root).as_posix() not in manifest_overlays:
                        _validate_public_companion_file_no_leaks(asset_path)
            card_prefix = f"{rel_dir}/{slug}/"
            card_overlay_rels = frozenset(
                ov[len(card_prefix) :] for ov in manifest_overlays if ov.startswith(card_prefix)
            )
            indexed_meta = dir_cards.get(card_path.parent, {}).get(card_path.name)
            raw_summary = indexed_meta[1] if indexed_meta is not None else ""
            cat_title = dir_headings.get(card_path.parent) or _humanize_category_slug(
                card_path.parent.name
            )
            validated_entries.append(
                KnowledgeEntry(
                    category=rel_dir,
                    category_title=cat_title,
                    slug=slug,
                    title=actual_title,
                    summary=" ".join(raw_summary.split()) or extracted_summary,
                    path=card_path,
                    source=source,
                    package_name=pkg_name,
                    package_origin=pkg_origin,
                    companion_assets=_collect_companion_assets(
                        article_path=card_path,
                        containment_root=resolved_root,
                        source=source,
                        package_origin=pkg_origin,
                        overlay_assets_directory=None,
                        local_overlay_relpaths=card_overlay_rels,
                    ),
                )
            )

        if deleted_rels:
            _validate_reverse_links_for_deletions(
                resolved_root,
                deleted_rels,
                already_validated=dirty_cards,
            )
        return validated_entries

    allowed_index_files: set[Path] = {index_path.resolve(strict=True)}
    entries: list[KnowledgeEntry] = []
    seen_relpaths: set[str] = set()
    article_texts: list[tuple[Path, str]] = []

    for cat, cat_title, filename, _, raw_summary, src_idx, line_no in _iter_index_rows(
        resolved_root,
        strict=True,
        allowed_index_files=allowed_index_files,
    ):
        slug = filename.removesuffix(".md")
        rel_posix = f"{cat}/{filename}"
        if rel_posix in seen_relpaths:
            raise ValueError(f"{src_idx}:{line_no}: duplicate index entry {rel_posix!r}.")
        _validate_category_and_slug(cat, slug, root=resolved_root)
        target_path = resolved_root / cat / filename
        if target_path.is_symlink() or not target_path.is_file():
            raise ValueError(
                f"{src_idx}:{line_no}: indexed article `{rel_posix}` does not exist as a regular file."
            )
        resolved_article = target_path.resolve(strict=True)
        if not resolved_article.is_relative_to(resolved_root):
            raise ValueError(
                f"{src_idx}:{line_no}: indexed article `{rel_posix}` escapes `{resolved_root}`."
            )
        raw_article = resolved_article.read_text(encoding="utf-8")
        actual_title, extracted_summary = validate_knowledge_markdown(
            raw_article,
            source_label=str(resolved_article),
        )
        seen_relpaths.add(rel_posix)
        article_texts.append((resolved_article, raw_article))
        card_prefix = f"{cat}/{slug}/"
        card_overlay_rels = frozenset(
            ov[len(card_prefix) :] for ov in manifest_overlays if ov.startswith(card_prefix)
        )
        entries.append(
            KnowledgeEntry(
                category=cat,
                category_title=cat_title or _humanize_category_slug(cat.rsplit("/", 1)[-1]),
                slug=slug,
                title=actual_title,
                summary=" ".join(raw_summary.split()) or extracted_summary,
                path=resolved_article,
                source=source,
                package_name=pkg_name,
                package_origin=pkg_origin,
                companion_assets=_collect_companion_assets(
                    article_path=resolved_article,
                    containment_root=resolved_root,
                    source=source,
                    package_origin=pkg_origin,
                    overlay_assets_directory=None,
                    local_overlay_relpaths=card_overlay_rels,
                ),
            )
        )

    valid_asset_dirs: set[Path] = set()
    public_companion_files: list[Path] = []
    for entry in entries:
        validated_assets = _validate_entry_assets_directory(entry.assets_directory)
        if entry.assets_directory.is_dir():
            valid_asset_dirs.add(entry.assets_directory.resolve(strict=True))
            if effective_visibility == "public":
                public_companion_files.extend(
                    f
                    for f in validated_assets
                    if f.relative_to(resolved_root).as_posix() not in manifest_overlays
                )

    valid_topic_dirs: set[Path] = {idx.parent for idx in allowed_index_files}
    for entry in entries:
        cur = entry.path.parent.resolve(strict=True)
        while cur != resolved_root and cur.is_relative_to(resolved_root):
            valid_topic_dirs.add(cur)
            cur = cur.parent

    stack = [resolved_root]
    while stack:
        current = stack.pop()
        with os.scandir(current) as it:
            for dir_entry in it:
                name = dir_entry.name
                if name in IGNORED_KNOWLEDGE_ASSET_NAMES or name.endswith((".pyc", ".pyo")):
                    continue
                path = Path(dir_entry.path)
                if dir_entry.is_symlink():
                    raise ValueError(f"Symlink {path} is not permitted inside {resolved_root}.")
                resolved_candidate = path.resolve(strict=True)
                if not resolved_candidate.is_relative_to(resolved_root):
                    raise ValueError(f"Path {path} escapes knowledge root {resolved_root}.")
                if resolved_candidate in allowed_index_files:
                    continue
                if dir_entry.is_dir(follow_symlinks=False):
                    if resolved_candidate in valid_asset_dirs:
                        continue
                    if resolved_candidate not in valid_topic_dirs:
                        raise ValueError(
                            f"Orphan directory {path} under {resolved_root}; companion directories must "
                            "match an indexed `<category>/<slug>.md` article."
                        )
                    stack.append(resolved_candidate)
                    continue
                if resolved_candidate.relative_to(resolved_root).as_posix() not in seen_relpaths:
                    raise ValueError(
                        f"Unindexed file {path} under {resolved_root}; rebuild `{INDEX_FILENAME}` or place "
                        "companion files inside `<category>/<slug>/`."
                    )

    for article_path, raw_article in article_texts:
        _validate_article_relative_links(article_path, raw_article, resolved_root=resolved_root)
        if effective_visibility == "public":
            _validate_public_no_local_path_leaks(article_path, raw_article)
    if effective_visibility == "public":
        for asset_path in public_companion_files:
            _validate_public_companion_file_no_leaks(asset_path)

    return entries


def _validate_reverse_links_for_deletions(
    resolved_root: Path,
    deleted_rels: set[str],
    *,
    already_validated: set[Path],
) -> None:
    """Reject any surviving card that still links to a deleted or moved relative target."""
    needles: set[bytes] = set()
    for rel in deleted_rels:
        base_name = rel.rsplit("/", 1)[-1]
        if base_name:
            needles.add(base_name.encode("utf-8"))
            if base_name.endswith(".md"):
                needles.add(f"{base_name[:-3]}/".encode())
            else:
                needles.add(f"{base_name}/".encode())
    if not needles:
        return
    needle_tuple = tuple(needles)

    stack: list[tuple[str, bool]] = [(str(resolved_root), True)]
    while stack:
        cur_dir, is_root = stack.pop()
        md_paths: list[str] = []
        subdirs: list[tuple[str, str]] = []
        try:
            with os.scandir(cur_dir) as it:
                for entry in it:
                    name = entry.name
                    if name.startswith(".") or name in IGNORED_KNOWLEDGE_ASSET_NAMES:
                        continue
                    if entry.is_symlink():
                        continue
                    if entry.is_file(follow_symlinks=False):
                        if not is_root and name.endswith(".md") and name != INDEX_FILENAME:
                            md_paths.append(entry.path)
                    elif entry.is_dir(follow_symlinks=False):
                        subdirs.append((name, entry.path))
        except OSError:
            continue

        card_stems = {os.path.basename(p)[:-3] for p in md_paths}
        for md_path_str in md_paths:
            card_p = Path(md_path_str)
            if card_p in already_validated:
                continue
            try:
                raw_bytes = card_p.read_bytes()
            except OSError:
                continue
            if any(needle in raw_bytes for needle in needle_tuple):
                _validate_article_relative_links(
                    card_p,
                    raw_bytes.decode("utf-8"),
                    resolved_root=resolved_root,
                )
        for name, sub_path in subdirs:
            if name not in card_stems:
                stack.append((sub_path, False))


def stat_knowledge_files(
    root: Path,
    *,
    overlay_root: Path | None = None,
    reject_symlinks: bool = False,
) -> dict[str, tuple[int, int, int]]:
    """Collect lightweight `{rel_posix: (size_bytes, mtime_ns, inode)}` metadata via `os.scandir`."""
    stats: dict[str, tuple[int, int, int]] = {}
    targets: list[tuple[Path, str]] = [(root.expanduser(), "")]
    if overlay_root is not None:
        targets.append(
            (Path(os.path.abspath(overlay_root.expanduser())), LOCAL_OVERLAY_SNAPSHOT_PREFIX)
        )
    for base_path, prefix in targets:
        if base_path.is_symlink():
            if reject_symlinks:
                raise ValueError(f"Symlink {base_path} is not permitted inside knowledge root.")
            continue
        if not base_path.is_dir():
            continue
        resolved = base_path.resolve()
        stack: list[tuple[str, str]] = [(str(resolved), "")]
        while stack:
            cur_dir, rel_dir = stack.pop()
            try:
                with os.scandir(cur_dir) as it:
                    for entry in it:
                        name = entry.name
                        if name in IGNORED_KNOWLEDGE_ASSET_NAMES or name.endswith((".pyc", ".pyo")):
                            continue
                        if entry.is_symlink():
                            if reject_symlinks:
                                raise ValueError(
                                    f"Symlink {entry.path} is not permitted inside {resolved}."
                                )
                            continue
                        rel = f"{rel_dir}/{name}" if rel_dir else name
                        if entry.is_dir(follow_symlinks=False):
                            stack.append((entry.path, rel))
                        elif entry.is_file(follow_symlinks=False):
                            st = entry.stat(follow_symlinks=False)
                            stats[f"{prefix}{rel}"] = (st.st_size, st.st_mtime_ns, st.st_ino)
            except OSError:
                continue
    return stats


def snapshot_knowledge_files(
    root: Path,
    *,
    overlay_root: Path | None = None,
) -> dict[str, bytes]:
    """Read `{rel_posix: raw_bytes}` across `root` (and optional `@local/` `overlay_root`) in `<0.5ms`."""
    snapshot: dict[str, bytes] = {}
    targets: list[tuple[Path, str]] = [(root.expanduser(), "")]
    if overlay_root is not None:
        targets.append(
            (Path(os.path.abspath(overlay_root.expanduser())), LOCAL_OVERLAY_SNAPSHOT_PREFIX)
        )
    for base_path, prefix in targets:
        if not base_path.is_dir() or base_path.is_symlink():
            continue
        resolved = base_path.resolve()
        for candidate in _iter_tree_paths(resolved):
            if (
                _is_ignored_asset_parts(candidate.relative_to(resolved).parts)
                or candidate.is_symlink()
                or not candidate.is_file()
            ):
                continue
            snapshot[f"{prefix}{candidate.relative_to(resolved).as_posix()}"] = (
                candidate.read_bytes()
            )
    return snapshot


def _restore_single_tree_files(
    target_root: Path,
    snapshot: Mapping[str, bytes],
    *,
    prune_empty_ancestors_to: Path | None = None,
) -> None:
    if target_root.is_symlink():
        target_root.unlink(missing_ok=True)
    if not snapshot:
        if target_root.is_file():
            target_root.unlink(missing_ok=True)
        elif target_root.is_dir():
            remove_directory_tree(target_root)
        if prune_empty_ancestors_to is not None:
            cur = target_root.parent
            stop = Path(os.path.abspath(prune_empty_ancestors_to.expanduser()))
            while cur != stop and cur.is_relative_to(stop):
                with suppress(OSError):
                    if not cur.is_symlink() and cur.is_dir() and not any(cur.iterdir()):
                        cur.rmdir()
                        cur = cur.parent
                        continue
                break
        return

    target_root.mkdir(mode=0o755, parents=True, exist_ok=True)
    resolved = target_root.resolve()
    for existing in reversed(_iter_tree_paths(resolved)):
        if existing == resolved:
            continue
        rel = existing.relative_to(resolved).as_posix()
        if existing.is_symlink() or (existing.is_file() and rel not in snapshot):
            existing.unlink(missing_ok=True)
    for rel_posix, payload in sorted(snapshot.items()):
        target = resolved / rel_posix
        target.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
        if not target.is_file() or target.read_bytes() != payload:
            write_private_bytes(target, payload)
            with suppress(OSError):
                target.chmod(0o644)
    for directory in sorted(
        (p for p in _iter_tree_paths(resolved) if p.is_dir() and not p.is_symlink()),
        key=lambda p: len(p.parts),
        reverse=True,
    ):
        with suppress(OSError):
            if not any(directory.iterdir()):
                directory.rmdir()


def restore_knowledge_files(
    root: Path,
    snapshot: Mapping[str, bytes],
    *,
    overlay_root: Path | None = None,
) -> None:
    """Losslessly restore `root` (and optional `overlay_root`) to `snapshot` in `<1ms`."""
    _restore_single_tree_files(
        Path(os.path.abspath(root.expanduser())),
        {k: v for k, v in snapshot.items() if not k.startswith(LOCAL_OVERLAY_SNAPSHOT_PREFIX)},
    )
    if overlay_root is not None:
        ov_path = Path(os.path.abspath(overlay_root.expanduser()))
        stop_root = next(
            (
                parent.parent
                for parent in ov_path.parents
                if parent.name == KNOWLEDGE_DIR_NAME and parent.parent.name == "local"
            ),
            None,
        )
        _restore_single_tree_files(
            ov_path,
            {
                k.removeprefix(LOCAL_OVERLAY_SNAPSHOT_PREFIX): v
                for k, v in snapshot.items()
                if k.startswith(LOCAL_OVERLAY_SNAPSHOT_PREFIX)
            },
            prune_empty_ancestors_to=stop_root,
        )


def _is_auto_index_rel(rel_posix: str) -> bool:
    if rel_posix.startswith(LOCAL_OVERLAY_SNAPSHOT_PREFIX):
        return False
    return rel_posix == INDEX_FILENAME or rel_posix.endswith(f"/{INDEX_FILENAME}")


def _is_card_rel(rel_posix: str, all_paths: Mapping[str, object] | set[str]) -> bool:
    if (
        rel_posix.startswith(LOCAL_OVERLAY_SNAPSHOT_PREFIX)
        or not rel_posix.endswith(".md")
        or _is_auto_index_rel(rel_posix)
        or "/" not in rel_posix
    ):
        return False
    parts = rel_posix.split("/")
    for depth in range(2, len(parts)):
        ancestor_card = "/".join(parts[:depth]) + ".md"
        if ancestor_card in all_paths:
            return False
    return True


def diff_knowledge_snapshots(
    before_files: Mapping[str, bytes],
    after_files: Mapping[str, bytes],
) -> KnowledgeTurnDiff:
    """Compute card counts, added/modified/removed paths, and `difflib` unified diff across snapshots."""
    added = tuple(
        sorted(k for k in after_files if k not in before_files and not _is_auto_index_rel(k))
    )
    removed = tuple(
        sorted(k for k in before_files if k not in after_files and not _is_auto_index_rel(k))
    )
    modified = tuple(
        sorted(
            k
            for k in after_files
            if k in before_files and not _is_auto_index_rel(k) and after_files[k] != before_files[k]
        )
    )
    diff_chunks: list[str] = []
    added_lines = 0
    removed_lines = 0
    for rel_key in sorted(
        k for k in (set(before_files) | set(after_files)) if not _is_auto_index_rel(k)
    ):
        old_b, new_b = before_files.get(rel_key), after_files.get(rel_key)
        if old_b == new_b:
            continue
        try:
            old_l = old_b.decode("utf-8").splitlines() if old_b is not None else []
            new_l = new_b.decode("utf-8").splitlines() if new_b is not None else []
        except UnicodeDecodeError:
            diff_chunks.append(
                f"Binary file {rel_key} changed ({len(old_b or b'')} -> {len(new_b or b'')} bytes)"
            )
            continue
        hunk = list(
            difflib.unified_diff(
                old_l,
                new_l,
                fromfile=f"a/{rel_key}" if old_b is not None else "/dev/null",
                tofile=f"b/{rel_key}" if new_b is not None else "/dev/null",
                lineterm="",
            )
        )
        added_lines += sum(1 for ln in hunk if ln.startswith("+") and not ln.startswith("+++"))
        removed_lines += sum(1 for ln in hunk if ln.startswith("-") and not ln.startswith("---"))
        if hunk:
            diff_chunks.append("\n".join(hunk))

    return KnowledgeTurnDiff(
        added=added,
        modified=modified,
        removed=removed,
        cards_before=sum(1 for k in before_files if _is_card_rel(k, before_files)),
        cards_after=sum(1 for k in after_files if _is_card_rel(k, after_files)),
        added_lines=added_lines,
        removed_lines=removed_lines,
        unified_diff="\n\n".join(diff_chunks),
    )


def initialize_empty_knowledge_tree(
    destination_dir: Path,
    *,
    title: str = "Knowledge Index",
) -> Path:
    """Create a schema-valid empty knowledge directory with `<destination_dir>/index.md`."""
    resolved = destination_dir.expanduser().resolve()
    resolved.mkdir(mode=0o755, parents=True, exist_ok=True)
    index_file = resolved / INDEX_FILENAME
    if not index_file.is_file():
        write_private_text(index_file, f"# {title.strip() or 'Knowledge Index'}\n")
        with suppress(OSError):
            index_file.chmod(0o644)
    validate_knowledge_tree(resolved, source="builtin")
    return resolved


def _ignore_knowledge_noise(_directory: str, names: list[str]) -> set[str]:
    return {n for n in names if n in IGNORED_KNOWLEDGE_ASSET_NAMES or n.endswith((".pyc", ".pyo"))}


_FICLONE = 0x40049409
_UNSUPPORTED_REFLINK_ERRNOS: frozenset[int] = frozenset(
    code
    for code in (
        errno.EOPNOTSUPP,
        errno.ENOTTY,
        errno.EINVAL,
        errno.EXDEV,
        errno.ENOSYS,
        getattr(errno, "ENOTSUP", errno.EOPNOTSUPP),
    )
)
_REFLINK_DEV_PAIR_SUPPORT: dict[tuple[int, int], bool] = {}
_REFLINK_LOCK = threading.Lock()
_DARWIN_CLONEFILE_FN: Callable[[bytes, bytes, int], int] | Literal[False] | None = None


def _get_darwin_clonefile() -> Callable[[bytes, bytes, int], int] | None:
    global _DARWIN_CLONEFILE_FN
    if _DARWIN_CLONEFILE_FN is False:
        return None
    if _DARWIN_CLONEFILE_FN is not None:
        return _DARWIN_CLONEFILE_FN
    try:
        libc = ctypes.CDLL("libSystem.B.dylib", use_errno=True)
        fn = libc.clonefile
        fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32]
        fn.restype = ctypes.c_int
        _DARWIN_CLONEFILE_FN = fn
        return fn
    except (OSError, AttributeError):
        _DARWIN_CLONEFILE_FN = False
        return None


def _try_reflink_to_temp(
    src_file: Path,
    dst_parent: Path,
    src_stat: os.stat_result,
    dst_dev: int | None,
) -> Path | None:
    """Attempt true kernel CoW reflink (Linux `FICLONE` or macOS APFS `clonefile`), never `os.link`."""
    if sys.platform not in ("linux", "darwin"):
        return None
    dev_pair = (src_stat.st_dev, dst_dev if dst_dev is not None else src_stat.st_dev)
    with _REFLINK_LOCK:
        if _REFLINK_DEV_PAIR_SUPPORT.get(dev_pair) is False:
            return None

    tmp_path = dst_parent / f".cow-{os.getpid()}-{secrets.token_hex(6)}.tmp"
    if sys.platform == "linux":
        try:
            import fcntl
        except ImportError:
            return None
        try:
            with src_file.open("rb") as src_f, tmp_path.open("wb") as dst_f:
                fcntl.ioctl(dst_f.fileno(), _FICLONE, src_f.fileno())
            os.utime(tmp_path, ns=(src_stat.st_atime_ns, src_stat.st_mtime_ns))
            with suppress(OSError):
                tmp_path.chmod(src_stat.st_mode & 0o777 or 0o644)
            with _REFLINK_LOCK:
                _REFLINK_DEV_PAIR_SUPPORT[dev_pair] = True
            return tmp_path
        except OSError as error:
            with suppress(OSError):
                tmp_path.unlink(missing_ok=True)
            if error.errno in _UNSUPPORTED_REFLINK_ERRNOS:
                with _REFLINK_LOCK:
                    _REFLINK_DEV_PAIR_SUPPORT[dev_pair] = False
            return None

    clonefile = _get_darwin_clonefile()
    if clonefile is None:
        return None
    rc = clonefile(os.fsencode(src_file), os.fsencode(tmp_path), 0)
    if rc == 0:
        with suppress(OSError):
            os.utime(tmp_path, ns=(src_stat.st_atime_ns, src_stat.st_mtime_ns))
        with _REFLINK_LOCK:
            _REFLINK_DEV_PAIR_SUPPORT[dev_pair] = True
        return tmp_path
    err_no = ctypes.get_errno()
    with suppress(OSError):
        tmp_path.unlink(missing_ok=True)
    if err_no in _UNSUPPORTED_REFLINK_ERRNOS:
        with _REFLINK_LOCK:
            _REFLINK_DEV_PAIR_SUPPORT[dev_pair] = False
    return None


def _copy_file_cow(
    src_file: Path,
    dst_file: Path,
    *,
    prefer_reflink: bool = True,
    allow_hardlink: bool = False,
    dst_dev: int | None = None,
) -> None:
    """Install `src_file` at `dst_file` atomically with strict inode isolation by default.

    True kernel CoW reflinks (`FICLONE` / APFS `clonefile`) are tried when `prefer_reflink=True`
    and never fall back to `os.link`. Hardlinks require explicit `allow_hardlink=True` (strictly
    for read-only snapshots, never writable drafts or published targets).
    """
    dst_file.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
    src_stat = src_file.stat(follow_symlinks=False)
    effective_dst_dev = dst_dev
    if effective_dst_dev is None:
        with suppress(OSError):
            effective_dst_dev = dst_file.parent.stat().st_dev
    same_device = effective_dst_dev is not None and src_stat.st_dev == effective_dst_dev

    if prefer_reflink and same_device:
        reflinked_tmp = _try_reflink_to_temp(src_file, dst_file.parent, src_stat, effective_dst_dev)
        if reflinked_tmp is not None:
            try:
                replace_path(reflinked_tmp, dst_file)
                return
            except BaseException:
                with suppress(OSError):
                    reflinked_tmp.unlink(missing_ok=True)
                raise

    if allow_hardlink and same_device:
        tmp_link = dst_file.parent / f".link-{os.getpid()}-{secrets.token_hex(6)}.tmp"
        try:
            os.link(src_file, tmp_link)
            replace_path(tmp_link, dst_file)
            return
        except OSError:
            with suppress(OSError):
                tmp_link.unlink(missing_ok=True)

    tmp_copy: Path | None = None
    try:
        with (
            src_file.open("rb") as src_f,
            NamedTemporaryFile(mode="wb", dir=dst_file.parent, delete=False) as dst_f,
        ):
            tmp_copy = Path(dst_f.name)
            shutil.copyfileobj(src_f, dst_f, length=65536)
        os.utime(tmp_copy, ns=(src_stat.st_atime_ns, src_stat.st_mtime_ns))
        with suppress(OSError):
            tmp_copy.chmod(src_stat.st_mode & 0o777 or 0o644)
        replace_path(tmp_copy, dst_file)
    finally:
        if tmp_copy is not None:
            with suppress(OSError):
                tmp_copy.unlink(missing_ok=True)


def _prune_empty_dirs_upward(directory: Path, *, stop_root: Path) -> None:
    cur = directory
    while cur != stop_root and cur.is_relative_to(stop_root):
        with suppress(OSError):
            if not cur.is_symlink() and cur.is_dir() and not any(cur.iterdir()):
                cur.rmdir()
                cur = cur.parent
                continue
        break


def _collect_dirty_sync_relpaths(
    src_root: Path,
    dst_root: Path,
    dirty_paths: Iterable[Path | str],
) -> tuple[list[str], list[str], list[str]]:
    """Expand `dirty_paths` into `(content_updates, index_updates_deepest_first, removed_relpaths)`."""
    affected_dirs, normalized_dirty = _normalize_dirty_paths(src_root, dirty_paths)
    candidate_rels: set[str] = set()

    def _add_subtree_rels(base_root: Path, target_dir: Path) -> None:
        if not target_dir.is_dir() or target_dir.is_symlink():
            return
        stack = [target_dir]
        while stack:
            cur = stack.pop()
            try:
                with os.scandir(cur) as it:
                    for entry in it:
                        name = entry.name
                        if name in IGNORED_KNOWLEDGE_ASSET_NAMES or name.endswith((".pyc", ".pyo")):
                            continue
                        if entry.is_symlink():
                            continue
                        entry_p = Path(entry.path)
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(entry_p)
                        elif entry.is_file(follow_symlinks=False):
                            candidate_rels.add(entry_p.relative_to(base_root).as_posix())
            except OSError:
                continue

    for cand in normalized_dirty:
        rel = cand.relative_to(src_root).as_posix()
        if rel in ("", "."):
            continue
        src_p = src_root / rel
        dst_p = dst_root / rel
        if src_p.is_dir() and not src_p.is_symlink():
            _add_subtree_rels(src_root, src_p)
        if dst_p.is_dir() and not dst_p.is_symlink():
            _add_subtree_rels(dst_root, dst_p)
        if (src_p.is_file() and not src_p.is_symlink()) or (
            dst_p.is_file() and not dst_p.is_symlink()
        ):
            candidate_rels.add(rel)
            if rel.endswith(".md") and not _is_auto_index_rel(rel):
                comp_rel = rel.removesuffix(".md")
                _add_subtree_rels(src_root, src_root / comp_rel)
                _add_subtree_rels(dst_root, dst_root / comp_rel)

    for directory in affected_dirs:
        rel_dir = directory.relative_to(src_root).as_posix()
        idx_rel = INDEX_FILENAME if rel_dir in ("", ".") else f"{rel_dir}/{INDEX_FILENAME}"
        candidate_rels.add(idx_rel)

    # Include any newly generated `index.md` files missing in `dst_root` (for example when
    # `rebuild_knowledge_index` migrates a legacy-flat tree into recursive `<category>/index.md`
    # files), ensuring `dst_root/index.md` never links to uncopied sibling index files.
    idx_scan_stack = [src_root]
    while idx_scan_stack:
        cur_dir = idx_scan_stack.pop()
        src_idx = cur_dir / INDEX_FILENAME
        if src_idx.is_file() and not src_idx.is_symlink():
            idx_rel = src_idx.relative_to(src_root).as_posix()
            if not (dst_root / idx_rel).is_file():
                candidate_rels.add(idx_rel)
        try:
            with os.scandir(cur_dir) as it:
                for entry in it:
                    name = entry.name
                    if (
                        name.startswith(".")
                        or name in IGNORED_KNOWLEDGE_ASSET_NAMES
                        or entry.is_symlink()
                    ):
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        idx_scan_stack.append(Path(entry.path))
        except OSError:
            continue

    content_updates: list[str] = []
    index_updates: list[str] = []
    removed: list[str] = []
    for rel in sorted(candidate_rels):
        src_f = src_root / rel
        dst_f = dst_root / rel
        if src_f.is_file() and not src_f.is_symlink():
            if _is_auto_index_rel(rel):
                index_updates.append(rel)
            else:
                content_updates.append(rel)
        elif dst_f.exists() or dst_f.is_symlink():
            removed.append(rel)

    index_updates.sort(key=lambda r: (-r.count("/"), r))
    return content_updates, index_updates, removed


def copy_knowledge_tree(
    source_dir: Path,
    destination_dir: Path,
    *,
    prefer_reflink: bool = True,
    allow_hardlink: bool = False,
    dirty_paths: Iterable[Path | str] | None = None,
) -> Path:
    """Copy or incrementally sync a knowledge tree into `destination_dir` with strict inode isolation."""
    src, dst = source_dir.expanduser().resolve(), destination_dir.expanduser().resolve()
    if not src.is_dir():
        raise ValueError(f"Source knowledge directory does not exist: {src}")
    if src == dst:
        return dst
    dst.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
    dst_dev: int | None = None
    same_dev = False
    with suppress(OSError):
        dst_dev = dst.parent.stat().st_dev
        same_dev = src.stat().st_dev == dst_dev

    if dst.is_dir() and not dst.is_symlink():
        if dirty_paths is not None:
            content_upd, index_upd, removed = _collect_dirty_sync_relpaths(src, dst, dirty_paths)
            for rel in (*content_upd, *index_upd):
                _copy_file_cow(
                    src / rel,
                    dst / rel,
                    prefer_reflink=prefer_reflink,
                    allow_hardlink=allow_hardlink,
                    dst_dev=dst_dev,
                )
            for rel in removed:
                target_f = dst / rel
                if target_f.is_symlink() or target_f.is_file():
                    target_f.unlink(missing_ok=True)
                elif target_f.is_dir():
                    remove_directory_tree(target_f, ignore_errors=True)
                _prune_empty_dirs_upward(target_f.parent, stop_root=dst)
            return dst

        src_stats = stat_knowledge_files(src)
        dst_stats = stat_knowledge_files(dst)
        for rel, (s_size, s_mtime, s_ino) in sorted(src_stats.items()):
            d_meta = dst_stats.get(rel)
            if d_meta is not None:
                d_size, d_mtime, d_ino = d_meta
                if (same_dev and s_ino == d_ino) or (s_size == d_size and s_mtime == d_mtime):
                    continue
            _copy_file_cow(
                src / rel,
                dst / rel,
                prefer_reflink=prefer_reflink,
                allow_hardlink=allow_hardlink,
                dst_dev=dst_dev,
            )
        for rel in sorted(set(dst_stats) - set(src_stats)):
            target_f = dst / rel
            target_f.unlink(missing_ok=True)
            _prune_empty_dirs_upward(target_f.parent, stop_root=dst)
        if not (dst / INDEX_FILENAME).is_file():
            rebuild_knowledge_index(dst)
        return dst

    if dst.exists() or dst.is_symlink():
        remove_directory_tree(dst)
    dst.mkdir(mode=0o755, parents=True, exist_ok=True)
    stack: list[tuple[str, str]] = [(str(src), "")]
    while stack:
        cur_src, rel_dir = stack.pop()
        cur_dst = dst / rel_dir if rel_dir else dst
        cur_dst.mkdir(mode=0o755, parents=True, exist_ok=True)
        with os.scandir(cur_src) as it:
            for entry in it:
                name = entry.name
                if name in IGNORED_KNOWLEDGE_ASSET_NAMES or name.endswith((".pyc", ".pyo")):
                    continue
                if entry.is_symlink():
                    continue
                rel = f"{rel_dir}/{name}" if rel_dir else name
                if entry.is_dir(follow_symlinks=False):
                    stack.append((entry.path, rel))
                elif entry.is_file(follow_symlinks=False):
                    _copy_file_cow(
                        Path(entry.path),
                        dst / rel,
                        prefer_reflink=prefer_reflink,
                        allow_hardlink=allow_hardlink,
                        dst_dev=dst_dev,
                    )
    if not (dst / INDEX_FILENAME).is_file():
        rebuild_knowledge_index(dst)
    return dst


def cleanup_knowledge_bytecode_artifacts(root: Path) -> int:
    """Remove Python `__pycache__` directories and `.pyc`/`.pyo` files under `root`."""
    expanded = root.expanduser()
    try:
        if expanded.is_symlink() or not expanded.is_dir():
            return 0
        resolved_root = expanded.resolve(strict=True)
    except OSError:
        return 0
    removed = 0
    for candidate in reversed(_iter_tree_paths(resolved_root)):
        if candidate == resolved_root or candidate.is_symlink():
            continue
        with suppress(OSError):
            if candidate.is_file() and candidate.name.endswith((".pyc", ".pyo")):
                candidate.unlink(missing_ok=True)
                removed += 1
            elif candidate.is_dir() and candidate.name == "__pycache__":
                remove_directory_tree(candidate, ignore_errors=True)
                removed += 1
    return removed


def _matches_category_prefix(entry_category: str, clean_prefix: str) -> bool:
    if not clean_prefix:
        return True
    return entry_category == clean_prefix or entry_category.startswith(f"{clean_prefix}/")


def list_knowledge_companion_files(root: Path, *, category: str | None = None) -> tuple[Path, ...]:
    """Return `<category>/<slug>/*` companion scripts/examples interleaved across categories."""
    clean_cat = (category or "").strip().strip("/")
    tiers_by_cat: tuple[dict[str, list[Path]], ...] = ({}, {}, {}, {})
    for entry in _read_indexed_entries(root, source="builtin"):
        if not entry.companion_assets or not _matches_category_prefix(entry.category, clean_cat):
            continue
        for path in sorted((a.path for a in entry.companion_assets), key=lambda p: p.name):
            suf = path.suffix.lower()
            tier_idx = (
                (1 if "probe" in path.stem.lower() else 0)
                if suf == ".py"
                else (3 if suf == ".md" else 2)
            )
            tiers_by_cat[tier_idx].setdefault(entry.category, []).append(path)

    interleaved: list[Path] = []
    for by_cat in tiers_by_cat:
        buckets = [items for _, items in sorted(by_cat.items())]
        idx = 0
        while True:
            added = False
            for bucket in buckets:
                if idx < len(bucket):
                    interleaved.append(bucket[idx])
                    added = True
            if not added:
                break
            idx += 1
    return tuple(interleaved)


def _atomic_swap_directory(staging: Path, dst: Path) -> Path:
    """Swap validated `staging` directory into `dst` atomically with rollback on failure."""
    backup = dst.parent / f".{dst.name}.backup-{os.getpid()}"
    if backup.exists():
        remove_directory_tree(backup)
    had_existing = dst.exists()
    if had_existing:
        replace_path(dst, backup)
    try:
        replace_path(staging, dst)
    except BaseException:
        if had_existing and backup.exists() and not dst.exists():
            replace_path(backup, dst)
        raise
    finally:
        if staging.exists():
            remove_directory_tree(staging)
        if backup.exists():
            remove_directory_tree(backup)
    return dst


def mirror_knowledge_tree(
    source_dir: Path,
    target_dir: Path,
    *,
    dirty_paths: Iterable[Path | str] | None = None,
) -> Path:
    """Validate `source_dir` and incrementally publish changes into `target_dir` with atomic per-file swaps.

    When `dirty_paths` is supplied and `target_dir` already exists, executes in $O(\\text{depth} + |\\text{dirty}|)$
    without scanning or copying untouched cards: writes added/updated cards first, replaces affected
    `index.md` files from leaf to root, and removes deleted files last (never mutating any
    hardlinked source inode in place).
    """
    src, dst = source_dir.expanduser().resolve(), target_dir.expanduser().resolve()
    if src == dst:
        validate_knowledge_tree(src, source="builtin", dirty_paths=dirty_paths)
        return dst
    dst.parent.mkdir(mode=0o755, parents=True, exist_ok=True)

    if dst.is_dir() and not dst.is_symlink():
        dst_dev: int | None = None
        with suppress(OSError):
            dst_dev = dst.stat().st_dev
        if dirty_paths is not None:
            validate_knowledge_tree(src, source="builtin", dirty_paths=dirty_paths)
            content_upd, index_upd, removed = _collect_dirty_sync_relpaths(src, dst, dirty_paths)
            for rel in content_upd:
                _copy_file_cow(
                    src / rel,
                    dst / rel,
                    prefer_reflink=True,
                    allow_hardlink=False,
                    dst_dev=dst_dev,
                )
            for rel in index_upd:
                _copy_file_cow(
                    src / rel,
                    dst / rel,
                    prefer_reflink=True,
                    allow_hardlink=False,
                    dst_dev=dst_dev,
                )
            for rel in removed:
                target_f = dst / rel
                if target_f.is_symlink() or target_f.is_file():
                    target_f.unlink(missing_ok=True)
                elif target_f.is_dir():
                    remove_directory_tree(target_f, ignore_errors=True)
                _prune_empty_dirs_upward(target_f.parent, stop_root=dst)
            return dst

        validate_knowledge_tree(src, source="builtin")
        same_dev: bool | None = None
        with suppress(OSError):
            same_dev = src.stat().st_dev == dst.stat().st_dev
        src_stats = stat_knowledge_files(src)
        dst_stats = stat_knowledge_files(dst)
        changed_content: list[str] = []
        changed_indexes: list[str] = []
        for rel, (s_size, s_mtime, s_ino) in sorted(src_stats.items()):
            d_meta = dst_stats.get(rel)
            if d_meta is not None:
                d_size, d_mtime, d_ino = d_meta
                if (same_dev and s_ino == d_ino) or (s_size == d_size and s_mtime == d_mtime):
                    continue
            if _is_auto_index_rel(rel):
                changed_indexes.append(rel)
            else:
                changed_content.append(rel)
        changed_indexes.sort(key=lambda r: (-r.count("/"), r))
        for rel in changed_content:
            _copy_file_cow(
                src / rel,
                dst / rel,
                prefer_reflink=True,
                allow_hardlink=False,
                dst_dev=dst_dev,
            )
        for rel in changed_indexes:
            _copy_file_cow(
                src / rel,
                dst / rel,
                prefer_reflink=True,
                allow_hardlink=False,
                dst_dev=dst_dev,
            )
        for rel in sorted(set(dst_stats) - set(src_stats)):
            target_f = dst / rel
            target_f.unlink(missing_ok=True)
            _prune_empty_dirs_upward(target_f.parent, stop_root=dst)
        return dst

    validate_knowledge_tree(src, source="builtin")
    staging = dst.parent / f".{dst.name}.staging-{os.getpid()}"
    if staging.exists():
        remove_directory_tree(staging)
    try:
        copy_knowledge_tree(src, staging, prefer_reflink=True, allow_hardlink=False)
        return _atomic_swap_directory(staging, dst)
    except BaseException:
        if staging.exists():
            remove_directory_tree(staging)
        raise


def mirror_companion_overlay_tree(
    source_overlay_dir: Path,
    target_overlay_dir: Path,
    *,
    base_package_root: Path,
) -> Path | None:
    """Prune orphan card overlays and atomically swap `source_overlay_dir` into `target_overlay_dir`."""
    dst = Path(os.path.abspath(target_overlay_dir.expanduser()))
    src = Path(os.path.abspath(source_overlay_dir.expanduser()))
    valid_pairs = {
        (e.category, e.slug) for e in validate_knowledge_tree(base_package_root, source="builtin")
    }
    if not prune_orphan_companion_overlays(src, valid_pairs):
        if dst.is_symlink():
            dst.unlink(missing_ok=True)
        elif dst.is_dir():
            remove_directory_tree(dst, ignore_errors=True)
        return None
    validate_companion_overlay_tree(src, base_package_root=base_package_root)
    if src == dst:
        return dst
    dst.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
    staging = dst.parent / f".{dst.name}.staging-{os.getpid()}"
    if staging.exists():
        remove_directory_tree(staging)
    try:
        shutil.copytree(src, staging, symlinks=False, ignore=_ignore_knowledge_noise)
        validate_companion_overlay_tree(staging, base_package_root=base_package_root)
        return _atomic_swap_directory(staging, dst)
    except BaseException:
        if staging.exists():
            remove_directory_tree(staging)
        raise


def discover_persisted_session_knowledge_roots(session_directory: Path) -> tuple[Path, ...]:
    """Return snapshotted `<session>/runtime/knowledge/<slug>/` package roots on disk."""
    runtime_kb_root = session_directory.expanduser().resolve() / "runtime" / KNOWLEDGE_DIR_NAME
    if not runtime_kb_root.is_dir():
        return ()
    ordered: list[Path] = []
    seen: set[Path] = set()
    manifest_file = runtime_kb_root / "manifest.json"
    if manifest_file.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            payload = json.loads(manifest_file.read_text(encoding="utf-8"))
            for item in payload.get("knowledge", ()) if isinstance(payload, dict) else ():
                if not isinstance(item, dict):
                    continue
                slug = str(item.get("slug") or "").strip()
                if not slug or "/" in slug or "\\" in slug:
                    continue
                cand = (runtime_kb_root / slug).resolve()
                if cand not in seen and (cand / INDEX_FILENAME).is_file():
                    seen.add(cand)
                    ordered.append(cand)
    with suppress(OSError):
        for child in sorted(runtime_kb_root.iterdir(), key=lambda p: p.name):
            if child.is_dir() and not child.is_symlink() and (child / INDEX_FILENAME).is_file():
                resolved_child = child.resolve()
                if resolved_child not in seen:
                    seen.add(resolved_child)
                    ordered.append(resolved_child)
    return tuple(ordered)


def resolve_session_knowledge_directory(
    session_directory: Path,
    raw_checkpoint: Mapping[str, object] | None = None,
) -> Path:
    """Resolve the output `knowledge/` directory owned or curated by `session_directory`."""
    resolved = session_directory.expanduser().resolve()
    own_kb = (resolved / KNOWLEDGE_DIR_NAME).resolve()
    shares_parent_kb = resolved.parent.name == "subworkflows" and resolved.name.startswith(
        "sidecar-knowledge"
    )
    parent_kb = (
        (resolved.parent.parent / KNOWLEDGE_DIR_NAME).resolve() if shares_parent_kb else None
    )
    ckpt = raw_checkpoint
    if ckpt is None:
        ckpt_path = resolved / "runtime" / "workflow" / "checkpoint.json"
        if ckpt_path.is_file():
            with suppress(OSError, UnicodeError, json.JSONDecodeError):
                parsed = json.loads(ckpt_path.read_text(encoding="utf-8"))
                if isinstance(parsed, Mapping):
                    ckpt = parsed
    if (
        isinstance(ckpt, Mapping)
        and isinstance(raw_out := ckpt.get("output_target_dir"), str)
        and raw_out.strip()
    ):
        cand = Path(raw_out.strip()).expanduser()
        if cand.exists():
            return cand.resolve()
        if (own_kb / INDEX_FILENAME).is_file():
            return own_kb
        if parent_kb is not None and (parent_kb / INDEX_FILENAME).is_file():
            return parent_kb
        return cand.resolve()
    if (own_kb / INDEX_FILENAME).is_file():
        return own_kb
    if parent_kb is not None and ((parent_kb / INDEX_FILENAME).is_file() or not own_kb.is_dir()):
        return parent_kb
    return own_kb


def discover_effective_session_knowledge_roots(session_directory: Path) -> tuple[Path, ...]:
    """Return snapshotted `runtime/knowledge/*` package roots, inheriting parent roots on sidecars."""
    resolved = session_directory.expanduser().resolve()
    roots = discover_persisted_session_knowledge_roots(resolved)
    if roots:
        return roots
    if resolved.parent.name == "subworkflows":
        return discover_persisted_session_knowledge_roots(resolved.parent.parent)
    return ()


# ------------------------------------------------------------------
# Shared index parser, path/link checks, and low-level helpers
# ------------------------------------------------------------------


def _iter_index_rows(
    resolved_root: Path,
    *,
    strict: bool,
    allowed_index_files: set[Path] | None = None,
) -> Iterator[tuple[str, str, str, str, str, Path, int]]:
    """Yield `(category_path, dir_title, filename, card_title, summary, index_file, line_no)` recursively."""
    visited: set[Path] = set()

    def _walk(
        index_path: Path,
        rel_prefix: str,
        dir_title_hint: str,
    ) -> Iterator[tuple[str, str, str, str, str, Path, int]]:
        resolved_idx = index_path.resolve(strict=True)
        if resolved_idx in visited:
            return
        visited.add(resolved_idx)
        if allowed_index_files is not None:
            allowed_index_files.add(resolved_idx)

        raw_index = _HTML_COMMENT_RE.sub(
            "", resolved_idx.read_text(encoding="utf-8").lstrip("\ufeff")
        )
        top_heading: str | None = None
        current_cat_title = ""
        dir_title = dir_title_hint
        is_root = rel_prefix == ""

        for line_no, raw_line in enumerate(raw_index.splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            if top_heading is None:
                m_top = _INDEX_TOP_HEADING_RE.match(raw_line)
                if m_top is None or raw_line.startswith("## "):
                    if strict:
                        raise ValueError(
                            f"{resolved_idx}:{line_no}: start index.md with a top-level `# <Title>` heading."
                        )
                    continue
                top_heading = m_top.group(1).strip()
                if not is_root and top_heading:
                    dir_title = top_heading
                continue

            if m_hier := _HIERARCHICAL_INDEX_BULLET_RE.match(raw_line):
                sub_title, rel_sub_idx, _, _ = m_hier.groups()
                sub_slug = rel_sub_idx.split("/", 1)[0]
                if strict and not _SLUG_SEGMENT_RE.match(sub_slug):
                    raise ValueError(
                        f"{resolved_idx}:{line_no}: invalid directory segment `{sub_slug}`."
                    )
                sub_idx_path = resolved_idx.parent / sub_slug / INDEX_FILENAME
                if sub_idx_path.is_symlink() or not sub_idx_path.is_file():
                    if strict:
                        raise ValueError(
                            f"{resolved_idx}:{line_no}: indexed directory `{rel_sub_idx}` does not exist."
                        )
                    continue
                resolved_sub_idx = sub_idx_path.resolve(strict=True)
                if not resolved_sub_idx.is_relative_to(resolved_root):
                    if strict:
                        raise ValueError(
                            f"{resolved_idx}:{line_no}: directory index `{rel_sub_idx}` escapes `{resolved_root}`."
                        )
                    continue
                next_prefix = f"{rel_prefix}/{sub_slug}" if rel_prefix else sub_slug
                try:
                    yield from _walk(resolved_sub_idx, next_prefix, sub_title.strip())
                except (OSError, UnicodeError):
                    if strict:
                        raise
                continue

            if m_card := _CATEGORY_INDEX_BULLET_RE.match(raw_line):
                c_title, fname, c_sum = m_card.groups()
                if is_root:
                    if strict:
                        raise ValueError(
                            f"{resolved_idx}:{line_no}: place articles inside a category directory, not at package root."
                        )
                    continue
                yield (
                    rel_prefix,
                    dir_title,
                    fname,
                    c_title,
                    c_sum or "",
                    resolved_idx,
                    line_no,
                )
                continue

            if is_root:
                if m_cat := _INDEX_CATEGORY_HEADING_RE.match(raw_line):
                    if not raw_line.startswith("### "):
                        current_cat_title = m_cat.group(1).strip()
                    continue
                if m_flat := _LEGACY_FLAT_BULLET_RE.match(raw_line):
                    card_title, rel_posix, raw_sum = m_flat.groups()
                    cat_path, fname = rel_posix.rsplit("/", 1)
                    yield (
                        cat_path,
                        current_cat_title,
                        fname,
                        card_title,
                        raw_sum or "",
                        resolved_idx,
                        line_no,
                    )

        if strict and top_heading is None:
            raise ValueError(f"{resolved_idx} is empty; include a top-level `# <Title>` heading.")

    yield from _walk(resolved_root / INDEX_FILENAME, "", "")


def _validate_category_and_slug(category: str, slug: str, *, root: Path) -> None:
    if slug == "index" or slug.endswith("_zh"):
        raise ValueError(f"Reserved entry filename `{category}/{slug}.md` under {root}.")
    segments = category.split("/") if category else []
    if (
        not segments
        or not all(_SLUG_SEGMENT_RE.match(seg) for seg in segments)
        or not _SLUG_SEGMENT_RE.match(slug)
    ):
        raise ValueError(
            f"Use lowercase kebab-case ASCII `<category/...>/<slug>.md`; got `{category}/{slug}.md` under {root}."
        )


def _read_existing_dir_index_metadata(
    index_path: Path,
) -> tuple[str, str | None, str, dict[str, tuple[str, int | None, str]], dict[str, str]]:
    """Read `(leading_comment, heading, lead_line, subdir_entries, legacy_cat_titles)` from one `index.md`."""
    leading_comment = ""
    top_title: str | None = None
    lead_lines: list[str] = []
    subdir_entries: dict[str, tuple[str, int | None, str]] = {}
    legacy_cat_titles: dict[str, str] = {}
    if not index_path.is_file() or index_path.is_symlink():
        return leading_comment, top_title, "", subdir_entries, legacy_cat_titles
    with suppress(OSError, UnicodeError):
        full_text = index_path.read_text(encoding="utf-8")
        if m_comment := _LEADING_HTML_COMMENT_RE.match(full_text):
            leading_comment = m_comment.group(1).strip()
        seen_body_list = False
        last_cat_heading: str | None = None
        for raw_line in _HTML_COMMENT_RE.sub("", full_text).splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            if top_title is None and (m_top := _INDEX_TOP_HEADING_RE.match(raw_line)):
                if not raw_line.startswith("## "):
                    top_title = m_top.group(1).strip()
                continue
            if m_hier := _HIERARCHICAL_INDEX_BULLET_RE.match(raw_line):
                seen_body_list = True
                s_title, rel_idx, raw_cnt, s_overview = m_hier.groups()
                sub_slug = rel_idx.split("/", 1)[0]
                parsed_cnt = int(raw_cnt) if raw_cnt is not None else None
                subdir_entries.setdefault(
                    sub_slug,
                    (s_title.strip(), parsed_cnt, (s_overview or "").strip()),
                )
            elif m_cat := _INDEX_CATEGORY_HEADING_RE.match(raw_line):
                seen_body_list = True
                if not raw_line.startswith("### "):
                    last_cat_heading = m_cat.group(1).strip()
            elif m_flat := _LEGACY_FLAT_BULLET_RE.match(raw_line):
                seen_body_list = True
                if last_cat_heading:
                    legacy_cat_titles.setdefault(
                        m_flat.group(2).rsplit("/", 1)[0], last_cat_heading
                    )
            elif stripped.startswith(("- ", "* ")):
                seen_body_list = True
            elif top_title is not None and not seen_body_list:
                lead_lines.append(stripped)
    lead_text = " ".join(" ".join(lead_lines).split())[:_MAX_CATEGORY_OVERVIEW_CHARS]
    return leading_comment, top_title, lead_text, subdir_entries, legacy_cat_titles


def _synthesize_directory_overview(
    subdirs: Sequence[_DirIndexSummary],
    cards: Sequence[tuple[str, str, str]],
) -> str:
    labels = [s.heading.strip() for s in subdirs if s.heading.strip()]
    if not labels:
        labels = [art_title.strip() for _, art_title, _ in cards if art_title.strip()]
    if not labels:
        return ""
    joined = "; ".join(labels[:3]) + (f" (+{len(labels) - 3} more)" if len(labels) > 3 else "")
    if len(joined) <= _MAX_CATEGORY_OVERVIEW_CHARS:
        return joined
    return joined[: _MAX_CATEGORY_OVERVIEW_CHARS - 1].rsplit(" ", 1)[0].rstrip(",;:") + "…"


def _dir_contains_any_card(directory: Path) -> bool:
    stack = [directory]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    name = entry.name
                    if name.startswith(".") or name in IGNORED_KNOWLEDGE_ASSET_NAMES:
                        continue
                    if entry.is_symlink():
                        continue
                    if entry.is_file(follow_symlinks=False):
                        if name.endswith(".md") and name != INDEX_FILENAME:
                            return True
                    elif entry.is_dir(follow_symlinks=False):
                        stack.append(Path(entry.path))
        except OSError:
            continue
    return False


def _rebuild_multi_package_collection_index(
    resolved_root: Path,
    *,
    title: str | None,
    leading_comment: str,
    existing_top_title: str | None,
) -> Path:
    """Rebuild each child package under `resolved_root` using its package name and write a collection index."""
    index_path = resolved_root / INDEX_FILENAME
    pkg_rows: list[tuple[str, str, int, int, str]] = []
    all_cjk = False
    for child in sorted(resolved_root.iterdir(), key=lambda p: p.name):
        if (
            not child.is_dir()
            or child.is_symlink()
            or child.name.startswith(".")
            or child.name in IGNORED_KNOWLEDGE_ASSET_NAMES
            or not _SLUG_SEGMENT_RE.match(child.name)
        ):
            continue
        if not _dir_contains_any_card(child):
            continue
        _, existing_pkg_title, _, _, _ = _read_existing_dir_index_metadata(child / INDEX_FILENAME)
        effective_pkg_title = (
            existing_pkg_title
            if existing_pkg_title and existing_pkg_title not in _GENERIC_INDEX_TITLES
            else _humanize_category_slug(child.name)
        )
        rebuild_knowledge_index(child, title=effective_pkg_title)
        pkg_entries = _read_indexed_entries(child, source="builtin")
        if not pkg_entries:
            continue
        categories = list(dict.fromkeys(e.category_title for e in pkg_entries))
        if any(contains_cjk(c) for c in categories) or contains_cjk(effective_pkg_title):
            all_cjk = True
        cat_preview = ", ".join(categories[:5]) + (
            f" (+{len(categories) - 5} more)" if len(categories) > 5 else ""
        )
        pkg_rows.append(
            (child.name, effective_pkg_title, len(pkg_entries), len(categories), cat_preview)
        )

    lines: list[str] = [leading_comment, ""] if leading_comment else []
    top_heading = (
        title.strip()
        if title and title.strip()
        else (existing_top_title or ("知识包总览" if all_cjk else "Knowledge Packages"))
    )
    lines.append(f"# {top_heading}")
    if pkg_rows:
        lines.append("")
    for pkg_slug, display_title, card_n, cat_n, cat_preview in pkg_rows:
        count_label = (
            f"{card_n} 张卡，{cat_n} 个大类"
            if all_cjk
            else f"{card_n} {'card' if card_n == 1 else 'cards'}, {cat_n} {'category' if cat_n == 1 else 'categories'}"
        )
        lines.append(
            f"- [{display_title}]({pkg_slug}/{INDEX_FILENAME}) ({count_label}): {cat_preview}"
        )
    write_private_text(index_path, "\n".join(lines).rstrip() + "\n")
    with suppress(OSError):
        index_path.chmod(0o644)
    return index_path


def _validate_article_relative_links(
    article_path: Path,
    markdown_text: str,
    *,
    resolved_root: Path,
) -> None:
    without_comments = _HTML_COMMENT_RE.sub(
        lambda m: "\n" * m.group(0).count("\n"),
        markdown_text.lstrip("\ufeff"),
    )
    active_fence: str | None = None
    article_dir = article_path.parent.resolve(strict=True)
    for line_no, raw_line in enumerate(without_comments.splitlines(), start=1):
        stripped = raw_line.strip()
        if m_fence := FENCE_RE.match(stripped):
            marker = m_fence.group(1)
            if active_fence is None:
                active_fence = marker[0] * len(marker)
            elif stripped.startswith(active_fence[0]) and len(marker) >= len(active_fence):
                active_fence = None
            continue
        if active_fence is not None or not stripped:
            continue
        targets = [
            m.group(1).strip()
            for m in _MARKDOWN_LINK_RE.finditer(_INLINE_CODE_RE.sub(" ", raw_line))
        ]
        companion_prefix = f"./{article_path.stem}/"
        for m in _INLINE_REL_LINK_RE.finditer(raw_line):
            inline_target = m.group(1).strip()
            clean_target = inline_target.split("#", 1)[0].split("?", 1)[0]
            if inline_target.startswith(companion_prefix) or (
                inline_target.startswith("../") and clean_target.endswith(".md")
            ):
                targets.append(inline_target)
        for raw_target in targets:
            if not raw_target or raw_target.startswith(
                ("http://", "https://", "mailto:", "#", "file://")
            ):
                continue
            path_part = raw_target.split("#", 1)[0].split("?", 1)[0].strip()
            if not path_part or any(ch in path_part for ch in "<>{"):
                continue
            resolved_target = (article_dir / path_part).resolve(strict=False)
            if not resolved_target.is_relative_to(resolved_root):
                raise ValueError(
                    f"{article_path}:{line_no}: relative link `{raw_target}` escapes knowledge root `{resolved_root}`."
                )
            exists = (
                resolved_target.is_dir() if path_part.endswith("/") else resolved_target.is_file()
            ) and not resolved_target.is_symlink()
            if not exists:
                raise ValueError(
                    f"{article_path}:{line_no}: broken relative knowledge link `{raw_target}` "
                    f"(missing `{resolved_target.relative_to(resolved_root).as_posix()}`)."
                )


def _validate_entry_assets_directory(assets_directory: Path) -> list[Path]:
    if assets_directory.is_symlink():
        raise ValueError(f"Companion asset directory {assets_directory} must not be a symlink.")
    if not assets_directory.exists():
        return []
    if not assets_directory.is_dir():
        raise ValueError(f"Companion asset path {assets_directory} must be a directory.")
    resolved_assets = assets_directory.resolve(strict=True)
    total_bytes = 0
    files: list[Path] = []
    for candidate in _iter_tree_paths(resolved_assets):
        if _is_ignored_asset_parts(candidate.relative_to(resolved_assets).parts):
            continue
        if candidate.is_symlink():
            raise ValueError(f"Symlink {candidate} is not permitted inside {resolved_assets}.")
        if candidate.is_dir():
            continue
        if not candidate.is_file():
            raise ValueError(f"Companion asset {candidate} must be a regular file.")
        size = candidate.stat().st_size
        if size > _MAX_ASSET_FILE_BYTES:
            raise ValueError(f"Companion asset {candidate} ({size:,} bytes) exceeds 2 MiB limit.")
        total_bytes += size
        if total_bytes > _MAX_ENTRY_ASSETS_BYTES:
            raise ValueError(
                f"Companion assets under {resolved_assets} ({total_bytes:,} bytes) exceed 16 MiB limit."
            )
        files.append(candidate)
    if not files:
        raise ValueError(f"Empty companion directory {resolved_assets}; remove it or add files.")
    return files


def _validate_public_no_local_path_leaks(file_path: Path, text: str) -> None:
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        if match := _PUBLIC_LOCAL_PATH_LEAK_RE.search(raw_line):
            raise ValueError(
                f"{file_path}:{line_no}: public knowledge package contains machine-local or private "
                f"path `{match.group(0)}`; place local files under `local/knowledge/<pkg>/<cat>/<slug>/`."
            )


def _validate_public_companion_file_no_leaks(asset_path: Path) -> None:
    try:
        raw_bytes = asset_path.read_bytes()
    except OSError:
        return
    if b"\x00" in raw_bytes[:8192]:
        return
    with suppress(UnicodeDecodeError):
        _validate_public_no_local_path_leaks(asset_path, raw_bytes.decode("utf-8"))


def read_snapshot_package_provenance(
    package_root: Path,
) -> tuple[str | None, _KnowledgePackageOrigin | None, frozenset[str]]:
    """Read `(name, origin, local_overlay_files)` from `<session>/runtime/knowledge/manifest.json`."""
    resolved_root = Path(package_root).expanduser().resolve()
    manifest_file = resolved_root.parent / "manifest.json"
    if not manifest_file.is_file() or manifest_file.is_symlink():
        return (None, None, frozenset())
    with suppress(OSError, UnicodeError, json.JSONDecodeError):
        payload = json.loads(manifest_file.read_text(encoding="utf-8"))
        for item in payload.get("knowledge", ()) if isinstance(payload, dict) else ():
            if (
                not isinstance(item, dict)
                or str(item.get("slug") or "").strip() != resolved_root.name
            ):
                continue
            raw_origin = str(item.get("origin") or "").strip()
            origin: _KnowledgePackageOrigin | None = (
                raw_origin  # type: ignore[assignment]
                if raw_origin in ("local", "project", "user", "builtin", "explicit")
                else None
            )
            raw_ov = item.get("local_overlay_files")
            overlays = (
                frozenset(
                    str(r).strip().strip("/") for r in raw_ov if isinstance(r, str) and r.strip()
                )
                if isinstance(raw_ov, list)
                else frozenset()
            )
            return (str(item.get("name") or "").strip() or None, origin, overlays)
    return (None, None, frozenset())


_COMPANION_LINE_COUNT_LOCK = threading.Lock()
_COMPANION_LINE_COUNT_CACHE: OrderedDict[tuple[Path, int, int], int | None] = OrderedDict()


def _stat_companion_asset(
    candidate: Path,
    *,
    relative_path: str,
    containment_root: Path,
    origin: _CompanionAssetOrigin,
) -> CompanionAsset:
    try:
        st = candidate.stat()
        mtime_ns, size_bytes = st.st_mtime_ns, st.st_size
    except OSError:
        return CompanionAsset(relative_path, candidate, containment_root, origin)

    cache_key = (candidate, mtime_ns, size_bytes)
    with _COMPANION_LINE_COUNT_LOCK:
        if cache_key in _COMPANION_LINE_COUNT_CACHE:
            _COMPANION_LINE_COUNT_CACHE.move_to_end(cache_key)
            return CompanionAsset(
                relative_path,
                candidate,
                containment_root,
                origin,
                mtime_ns,
                size_bytes,
                _COMPANION_LINE_COUNT_CACHE[cache_key],
            )

    line_count: int | None = 0
    if size_bytes > 0:
        try:
            with candidate.open("rb") as stream:
                sample = stream.read(min(size_bytes, _MAX_ASSET_FILE_BYTES))
            line_count = None if b"\x00" in sample[:8192] else len(sample.splitlines())
        except OSError:
            line_count = 0

    with _COMPANION_LINE_COUNT_LOCK:
        _COMPANION_LINE_COUNT_CACHE[cache_key] = line_count
        _COMPANION_LINE_COUNT_CACHE.move_to_end(cache_key)
        while len(_COMPANION_LINE_COUNT_CACHE) > 2048:
            _COMPANION_LINE_COUNT_CACHE.popitem(last=False)
    return CompanionAsset(
        relative_path, candidate, containment_root, origin, mtime_ns, size_bytes, line_count
    )


def _collect_companion_assets(
    *,
    article_path: Path,
    containment_root: Path | None = None,
    source: Literal["session", "builtin"],
    package_origin: _KnowledgePackageOrigin,
    overlay_assets_directory: Path | None,
    overlay_containment_root: Path | None = None,
    local_overlay_relpaths: frozenset[str],
) -> tuple[CompanionAsset, ...]:
    by_rel: dict[str, CompanionAsset] = {}
    default_origin: _CompanionAssetOrigin = (
        "session"
        if (source == "session" or package_origin == "session")
        else ("local" if package_origin in ("local", "user") else "public")
    )
    scan_roots: list[tuple[Path, bool, Path | None]] = [
        (article_path.with_suffix(""), False, containment_root)
    ]
    if overlay_assets_directory is not None:
        scan_roots.append((overlay_assets_directory, True, overlay_containment_root))
    for scan_dir, force_local, explicit_root in scan_roots:
        with suppress(OSError):
            if scan_dir.is_symlink() or not scan_dir.is_dir():
                continue
            resolved_dir = scan_dir.resolve(strict=True)
            containment = (
                explicit_root.resolve()
                if explicit_root is not None
                else resolved_dir.parent.parent.resolve()
            )
            for candidate in _iter_tree_paths(resolved_dir):
                if (
                    _is_ignored_asset_parts(candidate.relative_to(resolved_dir).parts)
                    or candidate.is_symlink()
                    or not candidate.is_file()
                ):
                    continue
                rel_posix = candidate.relative_to(resolved_dir).as_posix()
                origin: _CompanionAssetOrigin = (
                    "local"
                    if (force_local or rel_posix in local_overlay_relpaths)
                    else default_origin
                )
                by_rel[rel_posix] = _stat_companion_asset(
                    candidate,
                    relative_path=rel_posix,
                    containment_root=containment,
                    origin=origin,
                )
    return tuple(by_rel[k] for k in sorted(by_rel))


def _read_indexed_entries(
    root: Path, *, source: Literal["session", "builtin"]
) -> list[KnowledgeEntry]:
    index_path = root / INDEX_FILENAME
    if (
        not root.is_dir()
        or root.is_symlink()
        or not index_path.is_file()
        or index_path.is_symlink()
    ):
        return []
    try:
        resolved_root = root.resolve(strict=True)
        rows = list(_iter_index_rows(resolved_root, strict=False))
    except (OSError, UnicodeError):
        return []

    manifest_name, manifest_origin, manifest_overlays = (
        read_snapshot_package_provenance(resolved_root)
        if source == "builtin"
        else (None, None, frozenset())
    )
    pkg_name = (manifest_name or resolved_root.name) if source == "builtin" else ""
    if source == "session":
        pkg_origin: _KnowledgePackageOrigin = "session"
        live_sibling_overlay: Path | None = None
    elif manifest_origin is not None:
        pkg_origin = manifest_origin
        live_sibling_overlay = None
    else:
        vis = infer_knowledge_tree_visibility(resolved_root, source="builtin")
        pkg_origin = "local" if vis == "private" else "builtin"
        live_sibling_overlay = (
            resolve_sibling_local_overlay_dir(resolved_root) if vis == "public" else None
        )

    entries: list[KnowledgeEntry] = []
    seen: set[str] = set()
    for cat, cat_title, filename, card_title, raw_summary, _, _ in rows:
        rel_posix = f"{cat}/{filename}"
        if rel_posix in seen:
            continue
        target_path = resolved_root / cat / filename
        if target_path.is_symlink() or not target_path.is_file():
            continue
        resolved_target = target_path.resolve()
        if not resolved_target.is_relative_to(resolved_root):
            continue
        seen.add(rel_posix)
        slug = filename.removesuffix(".md")
        card_prefix = f"{cat}/{slug}/"
        card_overlay_rels = frozenset(
            ov[len(card_prefix) :] for ov in manifest_overlays if ov.startswith(card_prefix)
        )
        ov_dir: Path | None = None
        if live_sibling_overlay is not None:
            cand_ov = live_sibling_overlay / cat / slug
            with suppress(OSError):
                if cand_ov.is_dir() and not cand_ov.is_symlink():
                    ov_dir = cand_ov.resolve()
        entries.append(
            KnowledgeEntry(
                category=cat,
                category_title=cat_title or _humanize_category_slug(cat.rsplit("/", 1)[-1]),
                slug=slug,
                title=" ".join(card_title.split()),
                summary=" ".join(raw_summary.split()),
                path=resolved_target,
                source=source,
                package_name=pkg_name,
                package_origin=pkg_origin,
                companion_assets=_collect_companion_assets(
                    article_path=resolved_target,
                    containment_root=resolved_root,
                    source=source,
                    package_origin=pkg_origin,
                    overlay_assets_directory=ov_dir,
                    overlay_containment_root=live_sibling_overlay,
                    local_overlay_relpaths=card_overlay_rels,
                ),
            )
        )
    return entries


def _tree_signature(directory: Path, *, prefix: str) -> tuple[tuple[str, int, int], ...]:
    if not directory.is_dir() or directory.is_symlink():
        return ()
    rows: list[tuple[str, int, int]] = []
    with suppress(OSError):
        resolved = directory.resolve()
        for candidate in _iter_tree_paths(resolved):
            if (
                _is_ignored_asset_parts(candidate.relative_to(resolved).parts)
                or candidate.is_symlink()
                or not candidate.is_file()
            ):
                continue
            st = candidate.stat()
            rows.append(
                (
                    f"{prefix}:{candidate.relative_to(resolved).as_posix()}",
                    st.st_mtime_ns,
                    st.st_size,
                )
            )
    return tuple(rows)


def _iter_tree_paths(root: Path) -> list[Path]:
    found: list[Path] = []
    stack = [root]
    while stack:
        current = stack.pop()
        try:
            children = sorted(current.iterdir())
        except OSError:
            continue
        for child in children:
            found.append(child)
            if not child.is_symlink() and child.is_dir():
                stack.append(child)
    found.sort()
    return found


def _humanize_category_slug(category: str) -> str:
    return category.replace("-", " ").replace("_", " ").strip().capitalize() or "General"


def _is_ignored_asset_parts(parts: Sequence[str]) -> bool:
    return any(
        part in IGNORED_KNOWLEDGE_ASSET_NAMES or part.endswith((".pyc", ".pyo")) for part in parts
    )
