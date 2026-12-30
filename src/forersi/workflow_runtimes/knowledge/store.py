# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Two-level hierarchical 9-section Markdown knowledge store, path/link safety validator, and atomic mirror.

Layout for every knowledge package (`knowledge/<pkg>/`, `local/knowledge/<pkg>/`, `<session>/knowledge/`):

    <root>/
    ├── index.md                 # Level 1: package title + one line per <category>/ (count + overview)
    └── <category>/
        ├── index.md             # Level 2: category title + card titles & 1-2 sentence summaries
        ├── <slug>.md            # 9-section Markdown article (frontmatter-free)
        └── <slug>/              # optional companion code_refs.md or real code examples

Reads accept both two-level and legacy flat `<root>/index.md` packages; `rebuild_knowledge_index()`
always writes the two-level index (or a collection index for multi-package roots). Validation guards
strictly two physical bottom lines: path safety (no symlinks, no root escape, no public local-path
leaks) and link existence (every indexed file and relative link resolves on disk).
"""

from __future__ import annotations

import difflib
import json
import os
import re
import shutil
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from forersi.utils.math_text import contains_cjk
from forersi.utils.paths import remove_directory_tree, replace_path, write_private_text

__all__ = [
    "HTML_COMMENT_RE",
    "IGNORED_KNOWLEDGE_ASSET_NAMES",
    "INDEX_FILENAME",
    "KNOWLEDGE_DIR_NAME",
    "KNOWLEDGE_SECTIONS_EN",
    "KNOWLEDGE_SECTIONS_ZH",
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
    "extract_lead_summary",
    "initialize_empty_knowledge_tree",
    "is_companion_overlay_only_dir",
    "is_multi_package_collection_dir",
    "knowledge_template_path",
    "list_knowledge_companion_directories",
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
    "validate_companion_overlay_tree",
    "validate_knowledge_markdown",
    "validate_knowledge_tree",
]

KNOWLEDGE_DIR_NAME = "knowledge"
INDEX_FILENAME = "index.md"
LOCAL_OVERLAY_SNAPSHOT_PREFIX = "@local/"
_TEMPLATES_DIR = (Path(__file__).resolve().parent / "templates").resolve()

KNOWLEDGE_SECTIONS_EN: tuple[str, ...] = (
    "Motivation",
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
    "动机",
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

_SLUG_SEGMENT_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_INDEX_TOP_HEADING_RE = re.compile(r"^#\s+(.+?)\s*$")
_INDEX_CATEGORY_HEADING_RE = re.compile(r"^##\s+(.+?)\s*$")
_HIERARCHICAL_INDEX_BULLET_RE = re.compile(
    r"^[-*]\s+\[(.+?)\]\((?:\./)?([a-z0-9][a-z0-9-]*/index\.md)\)"
    r"(?:\s*[（(](\d+)\s*(?:cards?|articles?|张卡|篇)[^)）]*[)）])?"
    r"(?:\s*[:：]\s*(.+?))?\s*$"
)
_CATEGORY_INDEX_BULLET_RE = re.compile(
    r"^[-*]\s+\[(.+?)\]\((?:\./)?([a-z0-9][a-z0-9-]*\.md)\)(?:\s*[:：]\s*(.+?))?\s*$"
)
_LEGACY_FLAT_BULLET_RE = re.compile(
    r"^[-*]\s+\[(.+?)\]\((?:\./)?([a-z0-9][a-z0-9-]*/[a-z0-9][a-z0-9-]*\.md)\)"
    r"(?:\s*[:：]\s*(.+?))?\s*$"
)
_FENCE_RE = re.compile(r"^(`{3,}|~{3,})")
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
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
    r"(?<![A-Za-z0-9_])(?:/Users/[A-Za-z0-9._-]+/|/home/[A-Za-z0-9._-]+/|/private/var/folders/|/var/folders/|/export/[A-Za-z0-9._-]+/)"
    r"|[A-Za-z]:[\\/][Uu]sers[\\/][A-Za-z0-9._-]+[\\/]"
    r"|(?<![A-Za-z0-9_.-])local/knowledge/[a-z0-9_-]+/"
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
        if m_fence := _FENCE_RE.match(stripped):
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


def is_multi_package_collection_dir(directory: Path) -> bool:
    """Return `True` when `directory` contains child knowledge packages (`<pkg>/<cat>/<slug>.md`) and no direct cards."""
    if not directory.is_dir() or directory.is_symlink():
        return False
    has_child_packages = False
    with suppress(OSError):
        for child in directory.iterdir():
            if (
                not child.is_dir()
                or child.is_symlink()
                or child.name.startswith(".")
                or child.name in IGNORED_KNOWLEDGE_ASSET_NAMES
            ):
                continue
            if any(
                p.is_file() and not p.is_symlink() and p.name != INDEX_FILENAME
                for p in child.glob("*.md")
            ):
                return False
            for grand in child.iterdir():
                if (
                    grand.is_dir()
                    and not grand.is_symlink()
                    and not grand.name.startswith(".")
                    and any(
                        p.is_file() and not p.is_symlink() and p.name != INDEX_FILENAME
                        for p in grand.glob("*.md")
                    )
                ):
                    has_child_packages = True
                    break
    return has_child_packages


def rebuild_knowledge_index(root: Path, *, title: str | None = None) -> Path:
    """Build two-level hierarchical indexes (`<root>/index.md` + `<root>/<category>/index.md`)."""
    resolved_root = root.expanduser().resolve()
    resolved_root.mkdir(mode=0o755, parents=True, exist_ok=True)
    index_path = resolved_root / INDEX_FILENAME
    leading_comment, existing_top_title, existing_cat_titles, existing_cat_overviews = (
        _read_existing_root_index_metadata(index_path)
    )

    if is_multi_package_collection_dir(resolved_root):
        return _rebuild_multi_package_collection_index(
            resolved_root,
            title=title,
            leading_comment=leading_comment,
            existing_top_title=existing_top_title,
        )

    entries_by_cat: dict[str, list[tuple[str, str, str]]] = {}
    all_cjk = False
    for cat_dir in sorted(resolved_root.iterdir(), key=lambda p: p.name):
        if (
            not cat_dir.is_dir()
            or cat_dir.is_symlink()
            or cat_dir.name.startswith(".")
            or cat_dir.name in IGNORED_KNOWLEDGE_ASSET_NAMES
        ):
            continue
        card_files = sorted(
            (p for p in cat_dir.glob("*.md") if not p.is_symlink() and p.name != INDEX_FILENAME),
            key=lambda p: p.name,
        )
        if not card_files:
            stale_cat_index = cat_dir / INDEX_FILENAME
            if stale_cat_index.is_file() and not stale_cat_index.is_symlink():
                stale_cat_index.unlink(missing_ok=True)
            with suppress(OSError):
                if not any(cat_dir.iterdir()):
                    cat_dir.rmdir()
            continue

        for md_file in card_files:
            _validate_category_and_slug(cat_dir.name, md_file.stem, root=resolved_root)
            art_title, art_summary = validate_knowledge_markdown(
                md_file.read_text(encoding="utf-8"),
                source_label=str(md_file),
            )
            if contains_cjk(art_title) or contains_cjk(art_summary):
                all_cjk = True
            entries_by_cat.setdefault(cat_dir.name, []).append(
                (md_file.name, art_title, art_summary)
            )

    root_lines: list[str] = [leading_comment, ""] if leading_comment else []
    top_heading = (
        title.strip()
        if title and title.strip()
        else (existing_top_title or ("知识索引" if all_cjk else "Knowledge Index"))
    )
    root_lines.append(f"# {top_heading}")
    if entries_by_cat:
        root_lines.append("")

    for cat_slug in sorted(entries_by_cat):
        cat_cards = entries_by_cat[cat_slug]
        cat_index_path = resolved_root / cat_slug / INDEX_FILENAME
        cat_comment, existing_cat_heading, existing_cat_lead = (
            _read_existing_category_index_metadata(cat_index_path)
        )
        cat_heading = (
            existing_cat_heading
            or existing_cat_titles.get(cat_slug)
            or _humanize_category_slug(cat_slug)
        )
        cat_overview = (
            existing_cat_lead
            or existing_cat_overviews.get(cat_slug)
            or _synthesize_category_overview(cat_cards)
        )

        eff_comment = cat_comment or leading_comment
        cat_lines: list[str] = [eff_comment, ""] if eff_comment else []
        cat_lines.append(f"# {cat_heading}")
        if existing_cat_lead:
            cat_lines.extend(("", existing_cat_lead))
        cat_lines.append("")
        cat_lines.extend(
            f"- [{art_title}]({filename}){f': {art_summary}' if art_summary else ''}"
            for filename, art_title, art_summary in cat_cards
        )
        write_private_text(cat_index_path, "\n".join(cat_lines).rstrip() + "\n")
        with suppress(OSError):
            cat_index_path.chmod(0o644)

        count = len(cat_cards)
        count_label = f"{count} 张卡" if all_cjk else ("1 card" if count == 1 else f"{count} cards")
        root_lines.append(
            f"- [{cat_heading}]({cat_slug}/{INDEX_FILENAME}) ({count_label})"
            f"{f': {cat_overview}' if cat_overview else ''}"
        )

    write_private_text(index_path, "\n".join(root_lines).rstrip() + "\n")
    with suppress(OSError):
        index_path.chmod(0o644)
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


def _infer_knowledge_tree_visibility(
    root: Path,
    *,
    source: Literal["session", "builtin"] = "builtin",
) -> Literal["public", "private", "session"]:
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


def prune_orphan_companion_overlays(
    overlay_root: Path,
    valid_pairs: set[tuple[str, str]],
) -> bool:
    """Remove `<cat>/<slug>/` overlay folders not in `valid_pairs` (or empty); return `True` if files remain."""
    if overlay_root.is_symlink() or not overlay_root.is_dir():
        return False
    has_files = False
    for cat_entry in list(overlay_root.iterdir()):
        if (
            cat_entry.name in IGNORED_KNOWLEDGE_ASSET_NAMES
            or cat_entry.name.startswith(".")
            or cat_entry.is_symlink()
            or not cat_entry.is_dir()
        ):
            continue
        for slug_entry in list(cat_entry.iterdir()):
            if slug_entry.name in IGNORED_KNOWLEDGE_ASSET_NAMES or slug_entry.name.startswith("."):
                continue
            if slug_entry.is_dir() and not slug_entry.is_symlink():
                if (cat_entry.name, slug_entry.name) not in valid_pairs or not any(
                    p.is_file()
                    and not p.is_symlink()
                    and not _is_ignored_asset_parts(p.relative_to(slug_entry).parts)
                    for p in _iter_tree_paths(slug_entry)
                ):
                    remove_directory_tree(slug_entry, ignore_errors=True)
                else:
                    has_files = True
        with suppress(OSError):
            if not any(cat_entry.iterdir()):
                cat_entry.rmdir()
    return has_files


def validate_companion_overlay_tree(
    overlay_root: Path,
    *,
    base_package_root: Path,
) -> dict[str, tuple[Path, ...]]:
    """Validate a zero-fork `local/knowledge/<pkg>/<cat>/<slug>/` companion overlay against `base_package_root`."""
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
    overlay_files_by_card: dict[str, tuple[Path, ...]] = {}
    for cat_entry in sorted(resolved_overlay.iterdir(), key=lambda p: p.name):
        if cat_entry.name in IGNORED_KNOWLEDGE_ASSET_NAMES or cat_entry.name.startswith("."):
            continue
        if cat_entry.is_symlink() or not cat_entry.is_dir():
            raise ValueError(
                f"Invalid entry {cat_entry} at root of companion overlay {resolved_overlay}."
            )
        for slug_entry in sorted(cat_entry.iterdir(), key=lambda p: p.name):
            if slug_entry.name in IGNORED_KNOWLEDGE_ASSET_NAMES or slug_entry.name.startswith("."):
                continue
            if slug_entry.is_symlink() or not slug_entry.is_dir():
                raise ValueError(
                    f"Invalid entry {slug_entry} in companion overlay {resolved_overlay}; place "
                    "private companion files inside `<category>/<slug>/`."
                )
            if (cat_entry.name, slug_entry.name) not in valid_pairs:
                raise ValueError(
                    f"Local overlay `{cat_entry.name}/{slug_entry.name}/` under {resolved_overlay} "
                    f"has no matching indexed card in `{base_package_root}`."
                )
            overlay_files_by_card[f"{cat_entry.name}/{slug_entry.name}"] = tuple(
                _validate_entry_assets_directory(slug_entry)
            )
    return overlay_files_by_card


def validate_knowledge_tree(
    root: Path,
    *,
    source: Literal["session", "builtin"] = "builtin",
    visibility: _KnowledgeTreeVisibility = "auto",
) -> list[KnowledgeEntry]:
    """Validate path safety and link existence across a two-level (or legacy flat) knowledge tree."""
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
        _infer_knowledge_tree_visibility(resolved_root, source=source)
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
                category_title=cat_title or _humanize_category_slug(cat),
                slug=slug,
                title=actual_title,
                summary=" ".join(raw_summary.split()) or extracted_summary,
                path=resolved_article,
                source=source,
                package_name=pkg_name,
                package_origin=pkg_origin,
                companion_assets=_collect_companion_assets(
                    article_path=resolved_article,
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

    valid_category_dirs = {(resolved_root / e.category).resolve(strict=True) for e in entries}
    for path in _iter_tree_paths(resolved_root):
        if _is_ignored_asset_parts(path.relative_to(resolved_root).parts):
            continue
        if path.is_symlink():
            raise ValueError(f"Symlink {path} is not permitted inside {resolved_root}.")
        resolved_candidate = path.resolve(strict=True)
        if not resolved_candidate.is_relative_to(resolved_root):
            raise ValueError(f"Path {path} escapes knowledge root {resolved_root}.")
        if resolved_candidate in allowed_index_files or any(
            resolved_candidate == ar or resolved_candidate.is_relative_to(ar)
            for ar in valid_asset_dirs
        ):
            continue
        if path.is_dir():
            if resolved_candidate not in valid_category_dirs:
                raise ValueError(
                    f"Orphan directory {path} under {resolved_root}; companion directories must "
                    "match an indexed `<category>/<slug>.md` article."
                )
            continue
        if path.relative_to(resolved_root).as_posix() not in seen_relpaths:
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
            target.write_bytes(payload)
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
    parts = rel_posix.split("/")
    return rel_posix == INDEX_FILENAME or (len(parts) == 2 and parts[1] == INDEX_FILENAME)


def diff_knowledge_snapshots(
    before_files: Mapping[str, bytes],
    after_files: Mapping[str, bytes],
) -> KnowledgeTurnDiff:
    """Compute card counts, added/modified/removed paths, and `difflib` unified diff across snapshots."""

    def is_card(rel: str) -> bool:
        parts = rel.split("/")
        return len(parts) == 2 and parts[1].endswith(".md") and parts[1] != INDEX_FILENAME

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
        cards_before=sum(1 for k in before_files if is_card(k)),
        cards_after=sum(1 for k in after_files if is_card(k)),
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


def copy_knowledge_tree(source_dir: Path, destination_dir: Path) -> Path:
    """Copy a knowledge tree cleanly into `destination_dir`, omitting cache noise."""
    src, dst = source_dir.expanduser().resolve(), destination_dir.expanduser().resolve()
    if not src.is_dir():
        raise ValueError(f"Source knowledge directory does not exist: {src}")
    if src == dst:
        return dst
    if dst.exists():
        remove_directory_tree(dst)
    dst.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
    shutil.copytree(src, dst, symlinks=False, ignore=_ignore_knowledge_noise)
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


def list_knowledge_companion_directories(
    root: Path, *, category: str | None = None
) -> tuple[Path, ...]:
    """Return existing non-empty `<category>/<slug>/` companion directories under `root`."""
    clean_cat = (category or "").strip().strip("/")
    return tuple(
        e.assets_directory
        for e in _read_indexed_entries(root, source="builtin")
        if e.companion_assets and (not clean_cat or e.category == clean_cat)
    )


def list_knowledge_companion_files(root: Path, *, category: str | None = None) -> tuple[Path, ...]:
    """Return `<category>/<slug>/*` companion scripts/examples interleaved across categories."""
    clean_cat = (category or "").strip().strip("/")
    tiers_by_cat: tuple[dict[str, list[Path]], ...] = ({}, {}, {}, {})
    for entry in _read_indexed_entries(root, source="builtin"):
        if not entry.companion_assets or (clean_cat and entry.category != clean_cat):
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


def mirror_knowledge_tree(source_dir: Path, target_dir: Path) -> Path:
    """Validate `source_dir` and atomically swap it into `target_dir`, removing all stale shadow files."""
    src, dst = source_dir.expanduser().resolve(), target_dir.expanduser().resolve()
    validate_knowledge_tree(src, source="builtin")
    if src == dst:
        return dst
    dst.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
    staging = dst.parent / f".{dst.name}.staging-{os.getpid()}"
    if staging.exists():
        remove_directory_tree(staging)
    try:
        copy_knowledge_tree(src, staging)
        validate_knowledge_tree(staging, source="builtin")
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
    """Yield `(category, cat_title, filename, card_title, summary, index_file, line_no)` for two-level & flat indexes."""
    index_path = resolved_root / INDEX_FILENAME
    raw_index = _HTML_COMMENT_RE.sub("", index_path.read_text(encoding="utf-8").lstrip("\ufeff"))
    top_heading: str | None = None
    current_cat_title = ""

    for line_no, raw_line in enumerate(raw_index.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        if top_heading is None:
            m_top = _INDEX_TOP_HEADING_RE.match(raw_line)
            if m_top is None or raw_line.startswith("## "):
                if strict:
                    raise ValueError(
                        f"{index_path}:{line_no}: start index.md with a top-level `# <Title>` heading."
                    )
                continue
            top_heading = m_top.group(1).strip()
            continue

        if m_hier := _HIERARCHICAL_INDEX_BULLET_RE.match(raw_line):
            cat_title, rel_cat_idx, _, _ = m_hier.groups()
            cat_slug = rel_cat_idx.split("/", 1)[0]
            if strict and not _SLUG_SEGMENT_RE.match(cat_slug):
                raise ValueError(f"{index_path}:{line_no}: invalid category segment `{cat_slug}`.")
            cat_idx_path = resolved_root / cat_slug / INDEX_FILENAME
            if cat_idx_path.is_symlink() or not cat_idx_path.is_file():
                if strict:
                    raise ValueError(
                        f"{index_path}:{line_no}: indexed category `{rel_cat_idx}` does not exist."
                    )
                continue
            resolved_cat_idx = cat_idx_path.resolve(strict=True)
            if not resolved_cat_idx.is_relative_to(resolved_root):
                if strict:
                    raise ValueError(
                        f"{index_path}:{line_no}: category index `{rel_cat_idx}` escapes `{resolved_root}`."
                    )
                continue
            if allowed_index_files is not None:
                allowed_index_files.add(resolved_cat_idx)
            try:
                cat_raw = _HTML_COMMENT_RE.sub(
                    "", resolved_cat_idx.read_text(encoding="utf-8").lstrip("\ufeff")
                )
            except (OSError, UnicodeError):
                if strict:
                    raise
                continue
            parsed_cat_title = cat_title.strip()
            for c_ln, c_line in enumerate(cat_raw.splitlines(), start=1):
                if m_ct := _INDEX_TOP_HEADING_RE.match(c_line):
                    if not c_line.startswith("## "):
                        parsed_cat_title = m_ct.group(1).strip() or parsed_cat_title
                    continue
                if m_card := _CATEGORY_INDEX_BULLET_RE.match(c_line):
                    c_title, fname, c_sum = m_card.groups()
                    yield (
                        cat_slug,
                        parsed_cat_title,
                        fname,
                        c_title,
                        c_sum or "",
                        resolved_cat_idx,
                        c_ln,
                    )
            continue

        if m_cat := _INDEX_CATEGORY_HEADING_RE.match(raw_line):
            if not raw_line.startswith("### "):
                current_cat_title = m_cat.group(1).strip()
            continue
        if m_flat := _LEGACY_FLAT_BULLET_RE.match(raw_line):
            card_title, rel_posix, raw_sum = m_flat.groups()
            cat_slug, fname = rel_posix.split("/", 1)
            yield (
                cat_slug,
                current_cat_title,
                fname,
                card_title,
                raw_sum or "",
                index_path,
                line_no,
            )

    if strict and top_heading is None:
        raise ValueError(f"{index_path} is empty; include a top-level `# <Title>` heading.")


def _validate_category_and_slug(category: str, slug: str, *, root: Path) -> None:
    if slug == "index" or slug.endswith("_zh"):
        raise ValueError(f"Reserved entry filename `{category}/{slug}.md` under {root}.")
    if not _SLUG_SEGMENT_RE.match(category) or not _SLUG_SEGMENT_RE.match(slug):
        raise ValueError(
            f"Use lowercase kebab-case ASCII `<category>/<slug>.md`; got `{category}/{slug}.md` under {root}."
        )


def _read_existing_root_index_metadata(
    index_path: Path,
) -> tuple[str, str | None, dict[str, str], dict[str, str]]:
    leading_comment = ""
    top_title: str | None = None
    cat_titles: dict[str, str] = {}
    cat_overviews: dict[str, str] = {}
    if not index_path.is_file() or index_path.is_symlink():
        return leading_comment, top_title, cat_titles, cat_overviews
    with suppress(OSError, UnicodeError):
        full_text = index_path.read_text(encoding="utf-8")
        if m_comment := re.match(r"^\ufeff?(<!--.*?-->)[ \t]*\r?\n", full_text, re.DOTALL):
            leading_comment = m_comment.group(1).strip()
        last_cat_heading: str | None = None
        for raw_line in _HTML_COMMENT_RE.sub("", full_text).splitlines():
            if not raw_line.strip():
                continue
            if top_title is None and (m_top := _INDEX_TOP_HEADING_RE.match(raw_line)):
                if not raw_line.startswith("## "):
                    top_title = m_top.group(1).strip()
                continue
            if m_hier := _HIERARCHICAL_INDEX_BULLET_RE.match(raw_line):
                c_title, rel_idx, _, c_overview = m_hier.groups()
                cat_slug = rel_idx.split("/", 1)[0]
                cat_titles.setdefault(cat_slug, c_title.strip())
                if c_overview and c_overview.strip():
                    cat_overviews.setdefault(cat_slug, c_overview.strip())
            elif m_cat := _INDEX_CATEGORY_HEADING_RE.match(raw_line):
                if not raw_line.startswith("### "):
                    last_cat_heading = m_cat.group(1).strip()
            elif (m_flat := _LEGACY_FLAT_BULLET_RE.match(raw_line)) and last_cat_heading:
                cat_titles.setdefault(m_flat.group(2).split("/", 1)[0], last_cat_heading)
    return leading_comment, top_title, cat_titles, cat_overviews


def _read_existing_category_index_metadata(cat_index_path: Path) -> tuple[str, str | None, str]:
    leading_comment = ""
    cat_title: str | None = None
    lead_lines: list[str] = []
    if not cat_index_path.is_file() or cat_index_path.is_symlink():
        return leading_comment, cat_title, ""
    with suppress(OSError, UnicodeError):
        full_text = cat_index_path.read_text(encoding="utf-8")
        if m_comment := re.match(r"^\ufeff?(<!--.*?-->)[ \t]*\r?\n", full_text, re.DOTALL):
            leading_comment = m_comment.group(1).strip()
        for raw_line in _HTML_COMMENT_RE.sub("", full_text).splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            if cat_title is None and (m_top := _INDEX_TOP_HEADING_RE.match(raw_line)):
                if not raw_line.startswith("## "):
                    cat_title = m_top.group(1).strip()
                continue
            if stripped.startswith(("- ", "* ", "## ")):
                break
            if cat_title is not None:
                lead_lines.append(stripped)
    return (
        leading_comment,
        cat_title,
        " ".join(" ".join(lead_lines).split())[:_MAX_CATEGORY_OVERVIEW_CHARS],
    )


def _synthesize_category_overview(cards: Sequence[tuple[str, str, str]]) -> str:
    titles = [art_title.strip() for _, art_title, _ in cards if art_title.strip()]
    if not titles:
        return ""
    joined = "; ".join(titles[:3]) + (f" (+{len(titles) - 3} more)" if len(titles) > 3 else "")
    if len(joined) <= _MAX_CATEGORY_OVERVIEW_CHARS:
        return joined
    return joined[: _MAX_CATEGORY_OVERVIEW_CHARS - 1].rsplit(" ", 1)[0].rstrip(",;:") + "…"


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
        has_cards = any(
            grand.is_dir()
            and not grand.is_symlink()
            and any(
                p.is_file() and not p.is_symlink() and p.name != INDEX_FILENAME
                for p in grand.glob("*.md")
            )
            for grand in child.iterdir()
        )
        if not has_cards:
            continue
        _, existing_pkg_title, _, _ = _read_existing_root_index_metadata(child / INDEX_FILENAME)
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
        if m_fence := _FENCE_RE.match(stripped):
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
        targets.extend(m.group(1).strip() for m in _INLINE_REL_LINK_RE.finditer(raw_line))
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
    source: Literal["session", "builtin"],
    package_origin: _KnowledgePackageOrigin,
    overlay_assets_directory: Path | None,
    local_overlay_relpaths: frozenset[str],
) -> tuple[CompanionAsset, ...]:
    by_rel: dict[str, CompanionAsset] = {}
    default_origin: _CompanionAssetOrigin = (
        "session"
        if (source == "session" or package_origin == "session")
        else ("local" if package_origin in ("local", "user") else "public")
    )
    scan_roots: list[tuple[Path, bool]] = [(article_path.with_suffix(""), False)]
    if overlay_assets_directory is not None:
        scan_roots.append((overlay_assets_directory, True))
    for scan_dir, force_local in scan_roots:
        with suppress(OSError):
            if scan_dir.is_symlink() or not scan_dir.is_dir():
                continue
            resolved_dir = scan_dir.resolve(strict=True)
            containment = resolved_dir.parent.parent.resolve()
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
        vis = _infer_knowledge_tree_visibility(resolved_root, source="builtin")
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
                category_title=cat_title or _humanize_category_slug(cat),
                slug=slug,
                title=" ".join(card_title.split()),
                summary=" ".join(raw_summary.split()),
                path=resolved_target,
                source=source,
                package_name=pkg_name,
                package_origin=pkg_origin,
                companion_assets=_collect_companion_assets(
                    article_path=resolved_target,
                    source=source,
                    package_origin=pkg_origin,
                    overlay_assets_directory=ov_dir,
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
